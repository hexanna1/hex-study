from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Iterable
from typing import Any

from .hex_symmetry import ROTATIONS, D6, apply_transform_ax, offsets_within_distance_squared
from .pattern_notation import normalize_points

from .hex_board import (
    MIN_BOARD_SIZE, MAX_BOARD_SIZE, center_index, parse_cell, point_to_cell,
    position_state, select_available_pass_proxy_cell, serialize_position,
)

Point = tuple[int, int]  # (col, row) using board-style axial coordinates
BALANCE_MOVES = ("a1", "d2")


@dataclass(frozen=True, slots=True)
class ExtractedPattern:
    source_input: str
    board_size_source: int
    to_play_at_cursor: str  # red | blue
    plus_rel: tuple[Point, ...]
    minus_rel: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class Orientation:
    index: int
    transform_id: int
    norm_shift: Point
    plus_rel: tuple[Point, ...]
    minus_rel: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class Representative:
    orientation_index: int
    orientation_transform_id: int
    orientation_norm_shift: Point
    board_offset: Point
    to_play_at_cursor: str
    plus_abs: tuple[Point, ...]
    minus_abs: tuple[Point, ...]
    red_cells: tuple[Point, ...]
    blue_cells: tuple[Point, ...]
    position: str


def extract_pattern(source: str) -> ExtractedPattern:
    size, red, blue, to_play = position_state(source)
    if not red and not blue:
        raise ValueError("Source has zero occupied cells at cursor")
    plus, minus = (red, blue) if to_play == "red" else (blue, red)
    plus_rel, minus_rel, _ = normalize_points(plus, minus)
    return ExtractedPattern(
        source_input=source,
        board_size_source=size,
        to_play_at_cursor=to_play,
        plus_rel=plus_rel,
        minus_rel=minus_rel,
    )


def _apply_transform(pts: Iterable[Point], transform_id: int) -> tuple[Point, ...]:
    return tuple(apply_transform_ax(p, transform_id) for p in pts)


def _transform_ids_for_policy(symmetry: str) -> list[int]:
    policy = symmetry.strip().lower()
    if policy == "identity":
        return [0]
    if policy == "rotations":
        return list(range(len(ROTATIONS)))
    if policy == "d6":
        return list(range(len(D6)))
    raise ValueError("symmetry must be one of: identity, rotations, d6")


def expand_orientations(plus_rel: tuple[Point, ...], minus_rel: tuple[Point, ...], symmetry: str) -> list[Orientation]:
    transform_ids = _transform_ids_for_policy(symmetry)

    seen: set[tuple[tuple[Point, ...], tuple[Point, ...]]] = set()
    out: list[Orientation] = []
    for ti in transform_ids:
        plus_t = _apply_transform(plus_rel, ti)
        minus_t = _apply_transform(minus_rel, ti)
        plus_n, minus_n, shift = normalize_points(plus_t, minus_t)
        key = (plus_n, minus_n)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Orientation(
                index=len(out) + 1,
                transform_id=ti,
                norm_shift=shift,
                plus_rel=plus_n,
                minus_rel=minus_n,
            )
        )
    return out


def _local_key_orbit_for_pattern(
    *,
    plus_rel: tuple[Point, ...],
    minus_rel: tuple[Point, ...],
    symmetry: str,
) -> list[dict[str, Any]]:
    base_plus, base_minus, _base_shift = normalize_points(plus_rel, minus_rel)
    out: list[dict[str, Any]] = []
    for ti in _transform_ids_for_policy(symmetry):
        plus_t = _apply_transform(base_plus, ti)
        minus_t = _apply_transform(base_minus, ti)
        plus_n, minus_n, shift = normalize_points(plus_t, minus_t)
        if plus_n != base_plus or minus_n != base_minus:
            continue
        out.append(
            {
                "transform_id": int(ti),
                "norm_shift": [int(shift[0]), int(shift[1])],
            }
        )
    if not out:
        return [{"transform_id": 0, "norm_shift": [0, 0]}]
    return out


def _round_half_away(x: float) -> int:
    if x >= 0:
        return int(math.floor(x + 0.5))
    return int(math.ceil(x - 0.5))


def snap_hex(qf: float, rf: float) -> Point:
    x = qf
    z = rf
    y = -x - z

    rx = _round_half_away(x)
    ry = _round_half_away(y)
    rz = _round_half_away(z)

    dx = abs(rx - x)
    dy = abs(ry - y)
    dz = abs(rz - z)

    if dx >= dy and dx >= dz:
        rx = -ry - rz
    elif dy >= dz:
        ry = -rx - rz
    else:
        rz = -rx - ry

    return int(rx), int(rz)


def _centroid(points: tuple[Point, ...]) -> tuple[float, float]:
    if not points:
        raise ValueError("centroid requires at least one point")
    n = float(len(points))
    return sum(p[0] for p in points) / n, sum(p[1] for p in points) / n


def _translate(points: tuple[Point, ...], dq: int, dr: int) -> tuple[Point, ...]:
    return tuple((q + dq, r + dr) for q, r in points)


def _in_bounds(p: Point, size: int) -> bool:
    return 1 <= p[0] <= size and 1 <= p[1] <= size


def _validate_board_size(board_size: int) -> None:
    if not (MIN_BOARD_SIZE <= board_size <= MAX_BOARD_SIZE):
        raise ValueError(
            f"Target board size {board_size} out of supported range [{MIN_BOARD_SIZE}, {MAX_BOARD_SIZE}]"
        )


def board_offset(
    *,
    plus_rel: tuple[Point, ...],
    minus_rel: tuple[Point, ...],
    board_size: int,
) -> Point:
    all_rel = tuple(sorted(plus_rel + minus_rel))
    if not all_rel:
        raise ValueError("Pattern has no stones")

    c_q, c_r = _centroid(all_rel)
    s_q, s_r = snap_hex(c_q, c_r)
    center = center_index(board_size)
    return center - s_q, center - s_r


def generate_representatives(
    *,
    extracted: ExtractedPattern,
    board_size: int,
    symmetry: str,
) -> list[Representative]:
    _validate_board_size(board_size)

    orientations = expand_orientations(extracted.plus_rel, extracted.minus_rel, symmetry)
    balance_red, balance_blue = map(parse_cell, BALANCE_MOVES)
    out: list[Representative] = []
    seen_full: set[str] = set()

    for ori in orientations:
        dq, dr = board_offset(
            plus_rel=ori.plus_rel,
            minus_rel=ori.minus_rel,
            board_size=board_size,
        )

        plus_abs = _translate(ori.plus_rel, dq, dr)
        minus_abs = _translate(ori.minus_rel, dq, dr)

        if any(not _in_bounds(p, board_size) for p in plus_abs + minus_abs):
            continue

        plus_set = set(plus_abs)
        minus_set = set(minus_abs)
        if plus_set & minus_set:
            continue

        if extracted.to_play_at_cursor == "red":
            pattern_red = plus_set
            pattern_blue = minus_set
        else:
            pattern_red = minus_set
            pattern_blue = plus_set

        red_all = {balance_red} | pattern_red
        blue_all = {balance_blue} | pattern_blue
        if red_all & blue_all:
            continue

        position = serialize_position(
            board_size=board_size,
            red_cells=tuple(sorted(red_all)),
            blue_cells=tuple(sorted(blue_all)),
            to_play=extracted.to_play_at_cursor,
        )
        if position in seen_full:
            continue
        seen_full.add(position)

        out.append(
            Representative(
                orientation_index=ori.index,
                orientation_transform_id=ori.transform_id,
                orientation_norm_shift=ori.norm_shift,
                board_offset=(dq, dr),
                to_play_at_cursor=extracted.to_play_at_cursor,
                plus_abs=tuple(sorted(plus_abs)),
                minus_abs=tuple(sorted(minus_abs)),
                red_cells=tuple(sorted(red_all)),
                blue_cells=tuple(sorted(blue_all)),
                position=position,
            )
        )

    if not out:
        raise ValueError("All representatives filtered out")
    return out


def build_candidates_for_representative(
    *,
    rep: Representative,
    board_size: int,
    candidate_Δ_max: int,
) -> list[str]:
    occupied = set(rep.red_cells) | set(rep.blue_cells)
    proxy_cell = point_to_cell(
        *select_available_pass_proxy_cell(
            board_size=board_size,
            to_play=rep.to_play_at_cursor,
            occupied=occupied,
        )
    )

    if candidate_Δ_max < 0:
        raise ValueError("candidate_Δ_max must be >= 0")

    pattern_cells = set(rep.plus_abs) | set(rep.minus_abs)
    if not pattern_cells:
        raise ValueError("pattern cells empty")

    limit = min(candidate_Δ_max, 3 * (board_size - 1) ** 2)
    offsets = offsets_within_distance_squared(limit)
    nearby = {
        (q + dq, r + dr)
        for q, r in pattern_cells
        for dq, dr in offsets
        if 1 <= q + dq <= board_size and 1 <= r + dr <= board_size
    }
    out = [point_to_cell(*p) for p in sorted(nearby - occupied)]
    if not out:
        raise ValueError("Candidate set empty after auto-near-pattern generation")
    return [proxy_cell] + [move for move in out if move != proxy_cell]


def build_study_spec(
    *,
    extracted: ExtractedPattern,
    representatives: list[Representative],
    board_size: int,
    symmetry: str,
    candidate_Δ_max: int,
) -> dict[str, Any]:
    if not representatives:
        raise ValueError("No representatives provided")

    exps: list[dict[str, Any]] = []
    exp_meta: dict[str, dict[str, Any]] = {}
    local_key_orbit = _local_key_orbit_for_pattern(
        plus_rel=extracted.plus_rel,
        minus_rel=extracted.minus_rel,
        symmetry=symmetry,
    )

    for rep in representatives:
        candidates = build_candidates_for_representative(
            rep=rep,
            board_size=board_size,
            candidate_Δ_max=candidate_Δ_max,
        )
        name = f"b01-o{rep.orientation_index:02d}"
        exp_meta[name] = {
            "orientation_transform_id": int(rep.orientation_transform_id),
            "orientation_norm_shift": [int(rep.orientation_norm_shift[0]), int(rep.orientation_norm_shift[1])],
            "board_offset": [int(rep.board_offset[0]), int(rep.board_offset[1])],
            "local_key_orbit": [dict(x) for x in local_key_orbit],
        }
        exps.append(
            {
                "name": name,
                "label": f"balance={','.join(BALANCE_MOVES)} ori={rep.orientation_index}",
                "position": rep.position,
                "candidates": candidates,
            }
        )

    return {
        "experiments": exps,
        "generator_meta": {
            "source": extracted.source_input,
            "source_board_size": extracted.board_size_source,
            "source_to_play": extracted.to_play_at_cursor,
            "target_board_size": board_size,
            "symmetry_policy": symmetry.strip().lower(),
            "candidate_Δ_max": candidate_Δ_max,
            "representative_count": len(representatives),
            "experiment_meta": exp_meta,
        },
    }
