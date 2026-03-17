#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import math
import time
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from sys import intern
from typing import Any

from study import artifact_json as aj
from study import hex_board as hb
from study import native_tools as native
from study import pattern_scoring as scoring
from study import raw_nn as nn
from study import runtime


TOP_K_BY_PLY: dict[int, int] = {
    1: 4,
    2: 3,
}
DEFAULT_TOP_K = 2
DEFAULT_SMALL_BOARD_IMPORTANCE_MIN = 0.83
DEFAULT_LARGE_BOARD_IMPORTANCE_MIN = 0.87
IMPORTANCE_MIN_BY_BOARD_SIZE: dict[int, float] = {
    13: 0.84,
    14: 0.857,
}
PLY_DECAY = 0.994
EXTRA_CANDIDATE_PRIOR_MIN = 0.15
OUTSIDE_TOP_K_PRIOR_LOG_STEP = 0.06
OUTSIDE_TOP_K_EXPONENT_RANK_STEP = 0.012
OUTSIDE_TOP_K_EXPONENT_PLY_STEP = 0.024
OPENING_ROOT_IMPORTANCE_OVERRIDES: list[tuple[int, str, float]] = [
    (11, "a6", 0.94),
    (11, "a8", 0.93),
    (11, "a9", 0.95),
    (11, "a11", 0.96),
    (11, "c2", 0.99),
    (11, "i2", 0.96),
    (12, "b4", 0.94),
    (12, "c2", 0.98),
    (12, "j2", 0.99),
    (13, "a10", 0.94),
    (13, "b4", 0.96),
    (13, "c2", 0.98),
    (13, "f3", 0.95),
    (13, "g3", 1.00),
    (13, "h3", 0.96),
    (14, "a6", 0.96),
    (14, "a9", 0.96),
    (14, "a14", 0.97),
    (14, "b4", 0.98),
    (14, "c2", 0.98),
    (14, "f3", 0.99),
    (14, "g3", 0.98),
    (14, "h3", 0.99),
    (14, "i3", 0.98),
    (17, "a10", 0.96),
    (17, "a12", 0.96),
    (17, "a13", 0.96),
    (17, "a14", 0.96),
    (17, "a17", 0.97),
    (17, "b4", 0.97),
    (17, "b15", 0.94),
    (17, "c2", 0.96),
    (17, "e3", 0.97),
    (17, "k3", 0.97),
    (17, "l3", 0.97),
]
WINRATE_EPS = 1e-6
RAW_NN_CACHE_CHUNK_SIZE = 30000
EXPANSION_CHUNK_SIZE = 4096
RAW_NN_CACHE_MOVE_LIMIT = 36
POLICY_IMPORTANCE_HEADROOM = 1.04
POLICY_TOP_K_HEADROOM = 1
FAIR_ROOT_CACHE_KEY_PREFIX = "fair-root-candidate::s"
FAIR_REFERENCE_STONE_FRACTION = 0.75
FAIR_STONE_FRACTION_MIN = 0.36
FAIR_STONE_FRACTION_MAX = 0.64


def _importance_min(*, board_size: int) -> float:
    size = int(board_size)
    if size > 14:
        return float(IMPORTANCE_MIN_BY_BOARD_SIZE.get(size, DEFAULT_LARGE_BOARD_IMPORTANCE_MIN))
    return float(IMPORTANCE_MIN_BY_BOARD_SIZE.get(size, DEFAULT_SMALL_BOARD_IMPORTANCE_MIN))


@dataclass(slots=True)
class OpeningNode:
    position: str
    ply: int
    importance: float = 1.0
    parent: int | None = None
    move: str | None = None
    index: int = 0


@dataclass(slots=True)
class OpeningCandidate:
    move: str
    rank: int
    prior: float | None
    cleaned_rank: int
    child_position: str
    parent_to_play: str
    board_size: int


@dataclass(frozen=True, slots=True)
class OpeningPolicyProof:
    raw_rows: int
    cleaned_rank: int


def _default_output_path(*, board_size: int) -> Path:
    return Path("artifacts") / "openings" / f"openings-s{int(board_size)}.json.gz"


def _raw_nn_cache_path(*, board_size: int) -> Path:
    return Path(__file__).resolve().parent / "artifacts" / "openings" / f"openings_raw_nn_cache_s{int(board_size)}.json.gz"


def _is_special_raw_nn_cache_key(key: str) -> bool:
    key_s = str(key)
    return key_s.startswith(FAIR_ROOT_CACHE_KEY_PREFIX) and key_s.removeprefix(
        FAIR_ROOT_CACHE_KEY_PREFIX
    ).isdigit()


def _log(message: str, *, board_size: int | None = None) -> None:
    prefix = ""
    if isinstance(board_size, int):
        prefix = f"[{board_size}] "
    runtime.log(f"{prefix}{message}")


def _empty_position(*, board_size: int) -> str:
    return hb.serialize_position(
        board_size=int(board_size),
        red_cells=(),
        blue_cells=(),
        to_play="red",
    )


def _top_k_for_ply(ply: int) -> int:
    if int(ply) <= 0:
        top_k = DEFAULT_TOP_K
    else:
        top_k = TOP_K_BY_PLY.get(int(ply), DEFAULT_TOP_K)
    if int(top_k) > RAW_NN_CACHE_MOVE_LIMIT:
        raise ValueError(
            f"top-k policy exceeds raw-NN cache move limit: {top_k} > {RAW_NN_CACHE_MOVE_LIMIT}"
        )
    return int(top_k)


def _mover_winrate_from_child_payload(*, child_payload: dict[str, Any], parent_to_play: str) -> float:
    red_wr = nn.cached_red_winrate(child_payload)
    if not isinstance(red_wr, float):
        raise ValueError("child payload missing cached red winrate")
    if str(parent_to_play).strip().lower() == "red":
        return red_wr
    return 1.0 - red_wr


def _red_winrate_from_mover_winrate(*, mover_winrate: float, parent_ply: int) -> float:
    return mover_winrate if parent_ply % 2 == 0 else 1.0 - mover_winrate


def _mover_winrate_from_red_winrate(*, red_winrate: float, parent_ply: int) -> float:
    return red_winrate if parent_ply % 2 == 0 else 1.0 - red_winrate


def _winrate_to_elo(winrate: float) -> float:
    p = max(WINRATE_EPS, min(1.0 - WINRATE_EPS, float(winrate)))
    return 400.0 * math.log10(p / (1.0 - p))


def _rounded_float(value: float | None, *, digits: int = 6) -> float | None:
    return round(float(value), digits) if value is not None else None


def _full_stone_elo_from_root_study(root_study: dict[str, Any]) -> float:
    full_stone_elo = 4.0 * root_study["reference_elo"]
    if full_stone_elo <= 0.0:
        raise ValueError(f"bad full-stone Elo calibration: {full_stone_elo!r}")
    return full_stone_elo


def _root_stone_fraction_from_study(*, move: str, root_study: dict[str, Any]) -> float:
    by_move = {row["move"]: row["stone_fraction"] for row in root_study["rows"]}
    distance = abs(by_move[move] - 0.5)
    return math.sqrt(max(0.0, min(1.0, 1.0 - distance)))


def _root_importance_override(*, board_size: int, move: str) -> float | None:
    size = int(board_size)
    move_s = str(move).strip().lower()
    for rule_board_size, rule_move, importance in OPENING_ROOT_IMPORTANCE_OVERRIDES:
        if int(rule_board_size) != size:
            continue
        if str(rule_move).strip().lower() != move_s:
            continue
        return float(importance)
    return None


def _stone_fraction_from_elo_loss(*, elo_loss: float, full_stone_elo: float) -> float:
    return max(0.0, 1.0 - (float(elo_loss) / float(full_stone_elo)))


def _reference_root_move(*, board_size: int) -> str:
    size = int(board_size)
    if size < 3:
        raise ValueError(f"board size too small for fair-root reference: {size}")
    return hb.point_to_cell(2, size - 1)


def _rotate_180_move(move: str, *, board_size: int) -> str:
    col, row = hb.parse_cell(str(move).strip().lower())
    size = int(board_size)
    return hb.point_to_cell(size + 1 - int(col), size + 1 - int(row))


def _canonical_rotation_root_move(move: str, *, board_size: int) -> str:
    a = str(move).strip().lower()
    b = _rotate_180_move(a, board_size=board_size)
    a_col, a_row = hb.parse_cell(a)
    b_col, b_row = hb.parse_cell(b)
    size = int(board_size)

    def rep_key(col: int, row: int, cell: str) -> tuple[int, int, int, int, str]:
        on_preferred_side = int(row) + int(col) <= size + 1
        diagonal_tiebreak = 0 if int(row) >= int(col) else 1
        return (0 if on_preferred_side else 1, diagonal_tiebreak, int(row), int(col), cell)

    a_key = rep_key(int(a_col), int(a_row), a)
    b_key = rep_key(int(b_col), int(b_row), b)
    return a if a_key <= b_key else b


def _coarse_bucket_root_move(move: str, *, board_size: int) -> str:
    col, row = hb.parse_cell(str(move).strip().lower())
    size = int(board_size)
    if int(row) == 2:
        if int(col) <= 3:
            return hb.point_to_cell(3, 2)
        if int(col) >= size - 2:
            return hb.point_to_cell(size - 2, 2)
    return str(move).strip().lower()


def _canonical_fair_root_move(move: str, *, board_size: int) -> str:
    return _coarse_bucket_root_move(
        _canonical_rotation_root_move(move, board_size=board_size),
        board_size=board_size,
    )


def _canonical_fair_root_representatives(*, board_size: int) -> tuple[str, ...]:
    size = int(board_size)
    reps = {
        _canonical_fair_root_move(hb.point_to_cell(col, row), board_size=size)
        for col in range(1, size + 1)
        for row in range(1, size + 1)
    }
    return tuple(sorted(reps, key=lambda cell: tuple(int(x) for x in reversed(hb.parse_cell(cell)))))


def _fair_root_cache_key(*, board_size: int) -> str:
    return f"{FAIR_ROOT_CACHE_KEY_PREFIX}{int(board_size)}"


def _run_fair_root_candidate_sweep_cached(
    evaluator: nn.TreeEvaluator,
) -> tuple[dict[str, Any], int]:
    board_size = evaluator.board_size
    cache_key = _fair_root_cache_key(board_size=board_size)
    canonical_moves = list(_canonical_fair_root_representatives(board_size=board_size))
    reference_move = _reference_root_move(board_size=board_size)
    requested_moves: tuple[str, ...] = tuple(
        canonical_moves if reference_move in canonical_moves else (canonical_moves + [reference_move])
    )
    cached = evaluator.cache.get(cache_key)
    if nn.has_payload(cached):
        cached = nn.decode_payload(cached)
        cached_red_winrate_rows = cached.get("m")
        if isinstance(cached_red_winrate_rows, list):
            returned = {
                str(row[0] or "").strip().lower()
                for row in cached_red_winrate_rows
                if isinstance(row, list)
                and len(row) >= 2
                and str(row[0] or "").strip()
                and isinstance(row[1], (int, float))
            }
            if all(move in returned for move in requested_moves):
                return cached, 1
    root_position = _empty_position(board_size=board_size)
    child_positions = [hb.position_after_move(root_position, move) for move in requested_moves]
    child_payloads, _ = evaluator.ensure(
        position_inputs=child_positions, require_moves=False, checkpoint=False,
    )
    reduced = {"m": [
        [move, nn.cached_red_winrate(child_payloads[position])]
        for move, position in zip(requested_moves, child_positions)
    ]}
    evaluator.cache[cache_key] = nn.encode_payload(reduced)
    evaluator.checkpoint()
    return reduced, 0


def _derive_fair_root_study(
    *,
    board_size: int,
    sweep_payload: dict[str, Any],
) -> dict[str, Any]:
    red_winrate_rows = sweep_payload.get("m")
    if not isinstance(red_winrate_rows, list):
        raise ValueError("fair-root sweep payload missing moves list")
    rows_by_move = {
        str(row[0] or "").strip().lower(): float(row[1])
        for row in red_winrate_rows
        if isinstance(row, list)
        and len(row) >= 2
        and str(row[0] or "").strip()
        and isinstance(row[1], (int, float))
    }
    reference_move = _reference_root_move(board_size=board_size)
    reference_wr = rows_by_move.get(reference_move)
    if not isinstance(reference_wr, float):
        raise ValueError(f"fair-root reference move missing from sweep: {reference_move!r}")
    reference_elo = _winrate_to_elo(reference_wr)
    if abs(reference_elo) < 1e-9:
        raise ValueError(f"fair-root reference Elo is too small: {reference_move!r} -> {reference_wr}")
    rows: list[dict[str, Any]] = []
    root_openings: list[str] = []
    for move in _canonical_fair_root_representatives(board_size=board_size):
        wr = rows_by_move.get(move)
        if not isinstance(wr, float):
            raise ValueError(f"fair-root canonical move missing from sweep: {move!r}")
        elo = _winrate_to_elo(wr)
        stone_fraction = 0.5 + ((float(elo) / float(reference_elo)) * (FAIR_REFERENCE_STONE_FRACTION - 0.5))
        fair = bool(FAIR_STONE_FRACTION_MIN <= stone_fraction <= FAIR_STONE_FRACTION_MAX)
        row = {
            "move": move,
            "red_winrate": _rounded_float(wr),
            "elo": _rounded_float(elo),
            "stone_fraction": _rounded_float(stone_fraction),
            "fair": fair,
        }
        rows.append(row)
        if fair:
            root_openings.append(move)
    return {
        "reference_move": reference_move,
        "reference_red_winrate": _rounded_float(reference_wr),
        "reference_elo": _rounded_float(reference_elo),
        "reference_stone_fraction": _rounded_float(FAIR_REFERENCE_STONE_FRACTION),
        "fair_band": [_rounded_float(FAIR_STONE_FRACTION_MIN), _rounded_float(FAIR_STONE_FRACTION_MAX)],
        "rows": rows,
        "root_openings": root_openings,
    }


def _select_root_candidates(
    *,
    node: OpeningNode,
    board_size: int,
    root_openings: tuple[str, ...],
) -> list[OpeningCandidate]:
    size, red, blue, to_play = hb.serialized_position_state(node.position)
    if size != int(board_size) or to_play != "red":
        raise ValueError(f"unexpected root node state for board size {board_size}: {node.position!r}")
    return [
        OpeningCandidate(
            move=move, rank=idx, prior=None, cleaned_rank=idx,
            parent_to_play=to_play, board_size=size,
            child_position=hb.position_after_move_from_state(
                size=size, red=red, blue=blue, to_play=to_play, move=move,
            ),
        )
        for idx, move in enumerate(root_openings, start=1)
    ]


def _run_opening_expansion(
    *,
    nodes: tuple[OpeningNode, ...],
    payloads: dict[str, dict[str, Any]],
    board_size: int,
    proofs_only: bool = False,
) -> tuple[list[list[OpeningCandidate]], list[OpeningPolicyProof | None]]:
    plies = {node.ply for node in nodes}
    if len(plies) != 1:
        raise ValueError(f"Opening expansion requires one ply, got {sorted(plies)!r}")
    ply = next(iter(plies))
    config = [
        "opening-v1",
        str(ply),
        str(int(board_size)),
        str(_top_k_for_ply(ply)),
        repr(_importance_min(board_size=int(board_size))),
        repr(PLY_DECAY),
        repr(EXTRA_CANDIDATE_PRIOR_MIN),
        repr(OUTSIDE_TOP_K_PRIOR_LOG_STEP),
        repr(OUTSIDE_TOP_K_EXPONENT_RANK_STEP),
        repr(OUTSIDE_TOP_K_EXPONENT_PLY_STEP),
        repr(POLICY_IMPORTANCE_HEADROOM),
        str(POLICY_TOP_K_HEADROOM),
    ]
    input_lines = ["\t".join(config)]
    for node in nodes:
        payload = payloads.get(node.position)
        if not isinstance(payload, dict):
            raise ValueError(f"missing root payload for {node.position!r}")
        policy = [f"{move},{prior}" for move, prior in nn.cached_moves(payload)]
        input_lines.append(f"{node.position}\t{node.importance!r}\t{';'.join(policy)}")
    output_lines = native.expand_positions(input_lines, expected_rows=len(nodes))
    expanded: list[list[OpeningCandidate]] = []
    proofs: list[OpeningPolicyProof | None] = []
    for line in output_lines:
        encoded_rows = line.split("\t") if line else []
        if not encoded_rows or not encoded_rows[-1].startswith("@|"):
            raise ValueError(f"Opening expansion missing policy proof: {line!r}")
        proof_fields = encoded_rows.pop().split("|")
        if len(proof_fields) != 3:
            raise ValueError(f"Bad opening policy proof: {proof_fields!r}")
        proof_raw_rows = int(proof_fields[1])
        proof_cleaned_rank = int(proof_fields[2])
        if (proof_raw_rows == 0) != (proof_cleaned_rank == 0):
            raise ValueError(f"Inconsistent opening policy proof: {proof_fields!r}")
        proofs.append(
            None
            if proof_raw_rows == 0
            else OpeningPolicyProof(
                raw_rows=proof_raw_rows,
                cleaned_rank=proof_cleaned_rank,
            )
        )
        if proofs_only:
            continue
        candidates: list[OpeningCandidate] = []
        for encoded in encoded_rows:
            fields = encoded.split("|", 5)
            if len(fields) != 6:
                raise ValueError(f"Bad opening expansion candidate: {encoded!r}")
            move, rank, prior, cleaned_rank, parent_to_play, child_position = fields
            candidates.append(OpeningCandidate(
                move=intern(move), rank=int(rank), prior=nn.decode_millionths(int(prior)),
                cleaned_rank=int(cleaned_rank), child_position=child_position,
                parent_to_play=intern(parent_to_play), board_size=board_size,
            ))
        expanded.append(candidates)
    return expanded, proofs


def _candidate_importance_weight_for_rank(
    *,
    node: OpeningNode,
    board_size: int,
    cleaned_rank: int,
    prior: float,
    top_k: int,
) -> float:
    if int(cleaned_rank) <= int(top_k):
        return 1.0
    if float(prior) >= EXTRA_CANDIDATE_PRIOR_MIN:
        return 1.0
    prior_log10 = -math.log10(max(1e-6, float(prior)))
    rank_delta = int(cleaned_rank) - int(top_k)
    exponent = (
        (OUTSIDE_TOP_K_PRIOR_LOG_STEP * prior_log10)
        + (OUTSIDE_TOP_K_EXPONENT_RANK_STEP * max(0, rank_delta - 1))
        + (OUTSIDE_TOP_K_EXPONENT_PLY_STEP * max(0, node.ply - 1))
    )
    return _importance_min(board_size=int(board_size)) ** float(exponent)


def _candidate_importance_weight(*, node: OpeningNode, cand: OpeningCandidate) -> float:
    if node.ply == 0:
        return 1.0
    return _candidate_importance_weight_for_rank(
        node=node,
        board_size=cand.board_size,
        cleaned_rank=cand.cleaned_rank,
        prior=cand.prior,
        top_k=_top_k_for_ply(node.ply),
    )


def _opening_policy_required_moves(*, node: OpeningNode, board_size: int) -> int:
    occupied_count = node.ply
    return min(
        RAW_NN_CACHE_MOVE_LIMIT,
        max(0, (int(board_size) * int(board_size)) - occupied_count),
    )


def _opening_policy_coverage_rows(
    *,
    node: OpeningNode,
    board_size: int,
    payload: dict[str, Any],
) -> int | None:
    required_moves = _opening_policy_required_moves(
        node=node,
        board_size=int(board_size),
    )
    if required_moves == 0:
        return 0
    # Pass keeps its rank in the policy but is not a board move.
    if "pass" in payload["m"] and "pass" in payload["m"].split()[:required_moves]:
        required_moves += 1
    return required_moves if len(payload["p"]) >= required_moves else None


def _opening_policy_certificate_is_sufficient(
    *,
    node: OpeningNode,
    board_size: int,
    payload: dict[str, Any],
) -> bool:
    if _opening_policy_coverage_rows(node=node, board_size=board_size, payload=payload) is not None:
        return True
    cleaned_rank = payload.get("c")
    priors = payload["p"]
    if type(cleaned_rank) is not int or not 0 < cleaned_rank <= len(priors):
        return False
    prior = priors[0] - sum(priors[1:])
    candidate_weight = _candidate_importance_weight_for_rank(
        node=node,
        board_size=int(board_size),
        cleaned_rank=cleaned_rank,
        prior=nn.decode_millionths(prior),
        top_k=_top_k_for_ply(node.ply),
    )
    upper_bound = float(node.importance) * PLY_DECAY * candidate_weight
    return upper_bound < _importance_min(board_size=int(board_size))


def _ensure_opening_policy_cached(
    *,
    by_position: dict[str, OpeningNode],
    evaluator: nn.TreeEvaluator,
) -> tuple[dict[str, dict[str, Any]], int]:
    board_size = evaluator.board_size

    def validator(position: str, payload: dict[str, Any]) -> bool:
        return _opening_policy_certificate_is_sufficient(
            node=by_position[position], board_size=board_size, payload=payload,
        )

    payloads, cache_hits = evaluator.ensure(
        position_inputs=list(by_position), policy_validator=validator,
    )
    for position, payload in payloads.items():
        rows = _opening_policy_coverage_rows(
            node=by_position[position], board_size=board_size, payload=payload,
        )
        if rows is not None and len(payload["p"]) > rows:
            payloads[position] = nn.policy_prefix(payload, rows)
    return payloads, cache_hits


def _store_opening_policy_proofs(
    *,
    nodes: tuple[OpeningNode, ...],
    payloads: dict[str, dict[str, Any]],
    proofs: list[OpeningPolicyProof | None],
    board_size: int,
    raw_nn_cache: dict[str, dict[str, Any]],
) -> bool:
    changed = False
    for node, proof in zip(nodes, proofs, strict=True):
        position = node.position
        payload = payloads[position]
        if proof is not None:
            if proof.raw_rows <= 0 or proof.raw_rows > len(payload["p"]):
                raise ValueError(f"bad opening policy proof boundary for {position!r}")
            compact = nn.policy_prefix(payload, proof.raw_rows)
            compact["c"] = proof.cleaned_rank
        else:
            rows = _opening_policy_coverage_rows(node=node, board_size=board_size, payload=payload)
            if rows is not None:
                compact = nn.policy_prefix(payload, rows)
            elif _opening_policy_certificate_is_sufficient(node=node, board_size=board_size, payload=payload):
                # Expansion may already be using a shorter certified prefix.
                compact = payload
            else:
                raise ValueError(f"opening policy payload has insufficient coverage for {position!r}")
        key = hb.serialized_position_key(position)
        if raw_nn_cache.get(key) != compact:
            raw_nn_cache[key] = compact
            changed = True
    return changed


def _expand_opening_layer(
    evaluator: nn.TreeEvaluator, by_position: dict[str, OpeningNode], *, proofs_only: bool = False,
) -> tuple[dict[str, list[OpeningCandidate]], int]:
    # Transpositions have already merged at their maximum importance. Keep
    # NN batches unchanged and bound the native expander's temporary text.
    payloads, cache_hits = _ensure_opening_policy_cached(by_position=by_position, evaluator=evaluator)
    result = {}
    changed = False
    for nodes in batched(by_position.values(), EXPANSION_CHUNK_SIZE):
        candidates, proofs = _run_opening_expansion(
            nodes=nodes, payloads=payloads, board_size=evaluator.board_size, proofs_only=proofs_only,
        )
        changed |= _store_opening_policy_proofs(
            nodes=nodes, payloads=payloads, proofs=proofs,
            board_size=evaluator.board_size, raw_nn_cache=evaluator.cache,
        )
        if not proofs_only:
            result.update((node.position, rows) for node, rows in zip(nodes, candidates, strict=True))
    if changed:
        evaluator.checkpoint()
    return result, cache_hits


def _can_skip_child_expansion(*, node: OpeningNode, board_size: int) -> bool:
    return float(node.importance) * PLY_DECAY < _importance_min(board_size=int(board_size))


def _finalize_node(
    node: OpeningNode,
    *,
    candidates: list[OpeningCandidate],
    child_payloads: dict[str, dict[str, Any]],
    root_study: dict[str, Any],
    next_by_position: dict[str, OpeningNode],
    next_ply_start: int,
) -> dict[str, Any]:
    full_stone_elo = _full_stone_elo_from_root_study(root_study)
    evaluated: list[tuple[OpeningCandidate, float, float, float]] = []
    anchor_elos: list[float] = []
    for candidate in candidates:
        winrate = _mover_winrate_from_child_payload(
            child_payload=child_payloads[candidate.child_position],
            parent_to_play=candidate.parent_to_play,
        )
        elo = _winrate_to_elo(winrate)
        weight = _candidate_importance_weight(node=node, cand=candidate)
        if weight >= 1.0:
            anchor_elos.append(elo)
        evaluated.append((candidate, winrate, elo, weight))
    best_anchor_elo = max(anchor_elos or [elo for _, _, elo, _ in evaluated], default=None)

    candidate_rows: list[dict[str, Any]] = []
    for candidate, winrate, elo, weight in evaluated:
        move = candidate.move
        board_size = candidate.board_size
        if node.ply == 0:
            fraction = _root_importance_override(board_size=board_size, move=move)
            if fraction is None:
                fraction = _root_stone_fraction_from_study(move=move, root_study=root_study)
        else:
            fraction = _stone_fraction_from_elo_loss(
                elo_loss=max(0.0, best_anchor_elo - elo), full_stone_elo=full_stone_elo,
            )
        importance = (
            node.importance
            * scoring.stone_fraction_for_importance(stone_fraction=fraction, child_ply=node.ply + 1)
            * PLY_DECAY
            * weight
        )
        retained = importance >= _importance_min(board_size=board_size)
        child_index = None
        if retained:
            # The first incoming path fixes the index and parent. Later paths
            # to the same board can still raise its expansion budget.
            position = candidate.child_position
            child = next_by_position.get(position)
            if child is None:
                child = OpeningNode(
                    position=position, ply=node.ply + 1, importance=importance, parent=node.index,
                    move=move, index=next_ply_start + len(next_by_position),
                )
                next_by_position[position] = child
            elif importance > child.importance:
                child.importance = importance
            child_index = child.index
        candidate_rows.append({
            "move": move,
            "rank": candidate.rank,
            "prior": _rounded_float(candidate.prior),
            "raw_mover_winrate": _rounded_float(winrate),
            "stone_fraction": _rounded_float(fraction),
            "candidate_weight": _rounded_float(weight),
            "importance": _rounded_float(importance),
            "retained": retained,
            "child": child_index,
        })
    return {
        "parent": node.parent,
        "move": node.move,
        "ply": node.ply,
        "importance": _rounded_float(node.importance),
        "candidates": candidate_rows,
    }


def _apply_prior_weighted_graph_values(*, nodes: list[dict[str, Any]]) -> None:
    raw_red_winrates: list[float | None] = [None] * len(nodes)
    for node in nodes:
        for row in node["candidates"]:
            raw = row["raw_mover_winrate"]
            if not row["retained"]:
                row["tree_mover_winrate"] = _rounded_float(raw)
            child = row["child"]
            if child is not None and child < len(nodes):
                raw_red_winrates[child] = _red_winrate_from_mover_winrate(
                    mover_winrate=raw, parent_ply=node["ply"],
                )

    # Breadth-first construction places every materialized child after its parents.
    # Frontier edges still carry raw values when their child is not materialized.
    for index in range(len(nodes) - 1, -1, -1):
        node = nodes[index]
        weights = []
        products = []
        for row in node["candidates"]:
            if not row["retained"]:
                continue
            child = row["child"]
            red = nodes[child]["tree_red_winrate"] if child is not None and child < len(nodes) else None
            if red is None:
                red = _red_winrate_from_mover_winrate(
                    mover_winrate=row["raw_mover_winrate"], parent_ply=node["ply"],
                )
            row["tree_mover_winrate"] = _rounded_float(
                _mover_winrate_from_red_winrate(red_winrate=red, parent_ply=node["ply"])
            )
            if row["prior"] is not None:
                weights.append(row["prior"])
                products.append(row["prior"] * red)
        total_prior = sum(weights)
        red = sum(products) / total_prior if total_prior > 0.0 else raw_red_winrates[index]
        node["tree_red_winrate"] = _rounded_float(red)


def _build_output_payload(
    *,
    board_size: int,
    root_openings: tuple[str, ...],
    root_study: dict[str, Any] | None,
    nodes: list[dict[str, Any]],
    completed: bool,
    completed_ply: int,
) -> dict[str, Any]:
    return {
        "board_size": int(board_size),
        "root": (0 if nodes else None),
        "root_openings": list(root_openings),
        "root_study": (root_study if isinstance(root_study, dict) else None),
        "completed": bool(completed),
        "completed_ply": int(completed_ply),
        "nodes": nodes,
    }


def _opening_artifact_node(node: dict[str, Any]) -> dict[str, Any]:
    # Both pruning and export use the compressed schema. Build it in one
    # pass to avoid materializing a second, long-keyed copy of every edge.
    nk = aj.OPENING_NODE_KEYS
    ck = aj.OPENING_CANDIDATE_KEYS
    encode = aj.encode_thousandths
    retained, excluded = [], []
    for row in node["candidates"]:
        if row["retained"]:
            retained.append({
                ck["move"]: row["move"],
                ck["rank"]: row["rank"],
                ck["prior"]: aj.encode_optional_thousandths(row["prior"]),
                ck["stone_fraction"]: encode(row["stone_fraction"]),
                ck["candidate_weight"]: encode(row["candidate_weight"]),
                ck["importance"]: encode(row["importance"]),
                ck["child"]: row["child"],
                ck["tree_mover_winrate"]: encode(row["tree_mover_winrate"]),
            })
        else:
            excluded.append({ck["move"]: row["move"], ck["importance"]: encode(row["importance"])})
    record = {
        nk["parent"]: node["parent"],
        nk["move"]: node["move"],
        nk["ply"]: node["ply"],
        nk["importance"]: encode(node["importance"]),
        nk["tree_red_winrate"]: aj.encode_optional_thousandths(node["tree_red_winrate"]),
        nk["candidates"]: retained,
    }
    if excluded:
        record[nk["nonretained_candidates"]] = excluded
    return record


def _write_opening_artifact(path: Path, payload: dict[str, Any]) -> None:
    aj.dump_tree(path, payload, encode_node=_opening_artifact_node)


def _opening_node_positions(*, board_size: int, nodes: list[dict[str, Any]]) -> list[str]:
    node_keys = aj.OPENING_NODE_KEYS
    positions = [_empty_position(board_size=board_size)]
    for node in nodes[1:]:
        parent = node[node_keys["parent"]]
        move = node[node_keys["move"]]
        size, red, blue, to_play = hb.serialized_position_state(positions[parent])
        positions.append(hb.position_after_move_from_state(
            size=size, red=red, blue=blue, to_play=to_play, move=move,
        ))
    return positions


def _artifact_candidate_move(raw: Any, *, node_idx: int) -> str:
    if not isinstance(raw, dict):
        raise ValueError(f"bad opening candidate at node {node_idx}: {raw!r}")
    move = str(raw.get(aj.OPENING_CANDIDATE_KEYS["move"]) or "").strip().lower()
    if not move:
        raise ValueError(f"opening candidate missing move at node {node_idx}: {raw!r}")
    return move


def _prune_raw_nn_cache(*, output_path: Path) -> tuple[Path, Path, int, int, int, int]:
    if not output_path.exists():
        raise FileNotFoundError(f"opening output not found for cache pruning: {output_path}")
    payload = aj.load(output_path)
    if not isinstance(payload, dict):
        raise ValueError(f"opening artifact must be an object: {output_path}")
    root_keys = aj.OPENING_ROOT_KEYS
    node_keys = aj.OPENING_NODE_KEYS
    nodes = payload.get(root_keys["nodes"])
    if not isinstance(nodes, list) or not all(isinstance(node, dict) for node in nodes):
        raise ValueError(f"opening artifact requires object nodes: {output_path}")
    board_size = int(payload[root_keys["board_size"]])
    raw_nn_cache_path = _raw_nn_cache_path(board_size=board_size)
    raw_nn_cache = nn.load_cache(raw_nn_cache_path)
    positions = _opening_node_positions(board_size=board_size, nodes=nodes)

    # Every parent and child here comes from serialize_position. Keep the
    # corresponding cache keys directly, including for transposed children.
    keep_keys: set[str] = set()
    policy_keys: set[str] = set()
    missing_node_payloads = 0
    missing_child_payloads = 0
    for idx, record in enumerate(nodes):
        position = positions[idx]
        key = hb.serialized_position_key(position)
        keep_keys.add(key)
        if idx != 0:
            policy_keys.add(key)
            if not isinstance(raw_nn_cache.get(key), dict):
                missing_node_payloads += 1
        retained_candidates = record[node_keys["candidates"]]
        nonretained_candidates = record.get(node_keys["nonretained_candidates"], [])
        if not isinstance(retained_candidates, list) or not isinstance(nonretained_candidates, list):
            raise ValueError(f"opening node {idx} requires candidate lists")
        if not retained_candidates and not nonretained_candidates:
            continue
        size, red, blue, to_play = hb.serialized_position_state(position)
        for candidates, retained in ((retained_candidates, True), (nonretained_candidates, False)):
            for row in candidates:
                move = _artifact_candidate_move(row, node_idx=idx)
                child_position = hb.position_after_move_from_state(
                    size=size,
                    red=red,
                    blue=blue,
                    to_play=to_play,
                    move=move,
                )
                child_key = hb.serialized_position_key(child_position)
                keep_keys.add(child_key)
                if retained:
                    policy_keys.add(child_key)
                if not isinstance(raw_nn_cache.get(child_key), dict):
                    missing_child_payloads += 1

    before = len(raw_nn_cache)
    pruned: dict[str, dict[str, Any]] = {}
    for key, cache_payload in raw_nn_cache.items():
        if _is_special_raw_nn_cache_key(key):
            pruned[key] = cache_payload
        elif key in keep_keys:
            pruned[key] = (
                cache_payload
                if key in policy_keys or not nn.has_winrate(cache_payload)
                else {"r": cache_payload["r"]}
            )

    backup_path = nn.save_pruned_cache(raw_nn_cache_path, pruned)
    return backup_path, raw_nn_cache_path, before, len(pruned), missing_node_payloads, missing_child_payloads


def build_opening_database(
    *,
    board_size: int = 11,
    output_path: Path | None = None,
    stop_after_ply: int | None = None,
) -> dict[str, Any]:
    evaluator = nn.TreeEvaluator(
        board_size=int(board_size), path=_raw_nn_cache_path(board_size=board_size),
        chunk_size=RAW_NN_CACHE_CHUNK_SIZE, move_limit=RAW_NN_CACHE_MOVE_LIMIT,
    )
    with closing(evaluator):
        return _build_openings(evaluator, output_path, stop_after_ply)


def _build_openings(
    evaluator: nn.TreeEvaluator, output_path: Path | None, stop_after_ply: int | None,
) -> dict[str, Any]:
    started_at = time.time()
    board_size = evaluator.board_size
    raw_nn_cache = evaluator.cache
    frontier = [OpeningNode(position=_empty_position(board_size=board_size), ply=0)]
    nodes: list[dict[str, Any]] = []
    expandable: dict[str, OpeningNode] = {}
    sweep, root_hits = _run_fair_root_candidate_sweep_cached(evaluator)
    root_study = _derive_fair_root_study(board_size=board_size, sweep_payload=sweep)
    root_openings = tuple(root_study["root_openings"])
    if not root_openings:
        raise ValueError(f"no fair root openings derived for board size {board_size}")

    while frontier:
        current_ply = frontier[0].ply
        depth_started_at = time.time() if current_ply else started_at
        if current_ply == 0:
            cache_hits = root_hits
            candidates_by_position = {
                frontier[0].position: _select_root_candidates(
                    node=frontier[0], board_size=board_size, root_openings=root_openings,
                )
            }
        else:
            candidates_by_position, cache_hits = _expand_opening_layer(evaluator, expandable)

        child_positions = list(dict.fromkeys(
            row.child_position for rows in candidates_by_position.values() for row in rows
        ))
        cache_hits += nn.cached_winrate_count(raw_nn_cache, child_positions)
        cache_total = len(candidates_by_position) + len(child_positions)
        if cache_hits < cache_total:
            _log(
                f"starting ply={current_ply} "
                f"nodes={len(frontier)} cache={cache_hits}/{cache_total}",
                board_size=board_size,
            )
        child_payloads, _ = evaluator.ensure(
            position_inputs=child_positions, require_moves=False, store_moves=False,
        )
        del child_positions
        next_ply_start = len(nodes) + len(frontier)
        next_by_position: dict[str, OpeningNode] = {}
        for node in frontier:
            nodes.append(_finalize_node(
                node, candidates=candidates_by_position.pop(node.position, []),
                child_payloads=child_payloads, root_study=root_study,
                next_by_position=next_by_position, next_ply_start=next_ply_start,
            ))
        frontier_count = len(frontier)
        frontier = list(next_by_position.values())
        del candidates_by_position
        stopping = stop_after_ply is not None and current_ply >= stop_after_ply
        expandable = {
            position: node for position, node in next_by_position.items()
            if not _can_skip_child_expansion(node=node, board_size=board_size)
        }
        del next_by_position
        cache_changed = evaluator.keep_policies(expandable, child_payloads)
        for child in frontier:
            if child.position in expandable:
                continue
            key = hb.serialized_position_key(child.position)
            payload = raw_nn_cache.get(key)
            if nn.has_winrate(payload) and payload != {"r": payload["r"]}:
                raw_nn_cache[key] = {"r": payload["r"]}
                cache_changed = True
        del child_payloads
        if cache_changed:
            evaluator.checkpoint()
        # At a depth limit, store the frontier policy prefixes for resume
        # without constructing candidate lists for the next layer.
        if stopping and expandable:
            _expand_opening_layer(evaluator, expandable, proofs_only=True)
        _apply_prior_weighted_graph_values(nodes=nodes)
        payload = _build_output_payload(
            board_size=board_size, root_openings=root_openings, root_study=root_study,
            nodes=nodes, completed=not frontier, completed_ply=current_ply,
        )
        if output_path is not None:
            _write_opening_artifact(output_path, payload)
        _log(
            f"ply={current_ply} nodes={frontier_count}->{len(frontier)} "
            f"cache={cache_hits}/{cache_total} "
            f"elapsed={runtime.format_duration(max(0.0, time.time() - depth_started_at))}",
            board_size=board_size,
        )
        if stopping:
            break

    status_verb = "Stopped" if frontier else "Finished"
    _log(
        f"{status_verb} opening build size={board_size} nodes={len(nodes)} "
        f"elapsed={runtime.format_duration(max(0.0, time.time() - started_at))}",
        board_size=board_size,
    )
    return payload


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build a raw-NN opening database with a derived fair-opening root phase")
    ap.add_argument("--board-size", type=int, default=11)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stop-after-ply", type=int, default=None)
    ap.add_argument("--prune-cache", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    board_size = int(args.board_size)
    out_path = Path(str(args.out)) if args.out else _default_output_path(board_size=board_size)
    if bool(args.prune_cache):
        backup_path, cache_path, before, after, missing_nodes, missing_children = _prune_raw_nn_cache(
            output_path=out_path,
        )
        print(f"{cache_path} {before}->{after} backup={backup_path}")
        if missing_nodes or missing_children:
            print(
                f"missing_node_payloads={missing_nodes} "
                f"missing_child_payloads={missing_children}"
            )
        return 0
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        # The build creates many short-lived acyclic objects alongside a large cache;
        # reference counting handles them without cyclic-GC scans of the cache.
        gc.disable()
    try:
        build_opening_database(
            board_size=board_size,
            output_path=out_path,
            stop_after_ply=args.stop_after_ply,
        )
    finally:
        if gc_was_enabled:
            gc.enable()
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
