#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import traceback
from collections.abc import Iterable, Iterator
from functools import cache
from itertools import combinations, groupby
from pathlib import Path

from study import artifact_json as aj
from study import pattern_output_utils as sout
from study.hex_board import serialize_position
from study.hex_symmetry import hex_distance_squared, offsets_within_distance_squared
from study.local_pattern_representative import board_offset
from study.pattern_notation import LabeledPattern, format_pattern, normalized_orientations


Point = tuple[int, int]
Geometry = tuple[Point, ...]

DEFAULT_PNG_PATTERN_LIMIT = 2000
DEFAULT_MAX_MOVES = 5
DEFAULT_MAX_PAIR_DELTA = 13
DEFAULT_LOCAL_HEXHEX_SIDE = 7
DEFAULT_MULTI_STONE_CANDIDATE_Δ_CAP = 7
DEFAULT_PAGE_COLUMNS = 10
DEFAULT_PAGE_ROWS = 10
DEFAULT_CANDIDATE_Δ_FLOOR = 4
DEFAULT_STUDY_WORKERS = 2


def _move_cap_label(*, max_moves: int) -> str:
    return f"m{int(max_moves)}"


def _max_pair_hex_span(points: Iterable[Point]) -> int:
    pts = tuple(points)
    if len(pts) <= 1:
        return 0
    qs = [int(q) for q, _r in pts]
    rs = [int(r) for _q, r in pts]
    ss = [int(q) + int(r) for q, r in pts]
    return int(max(max(qs) - min(qs), max(rs) - min(rs), max(ss) - min(ss)))


def _hexhex_radius(side: int) -> int:
    side_i = int(side)
    if side_i <= 0 or side_i % 2 == 0:
        raise ValueError("local_hexhex_side must be a positive odd integer")
    return side_i - 1


def _first_outside_delta_for_slack(rho: int) -> int:
    if rho < 0:
        raise ValueError("rho must be >= 0")
    k = int(rho) + 1
    return int((3 * k * k + 3) // 4)


@cache
def _largest_loschian_below(limit: int) -> int:
    limit_i = int(limit)
    if limit_i <= 0:
        raise ValueError("limit must be positive")
    best = 0
    coord_limit = math.isqrt(limit_i) + 2
    for q in range(-coord_limit, coord_limit + 1):
        for r in range(-coord_limit, coord_limit + 1):
            d = hex_distance_squared((0, 0), (q, r))
            if d < limit_i:
                best = max(best, d)
    return int(best)


def _to_play_for_labeled_family(plus_count: int, minus_count: int) -> str:
    return "red" if int(plus_count) >= int(minus_count) else "blue"


def _moves_for_labeled_family(plus_count: int, minus_count: int) -> int:
    diff = int(minus_count) - int(plus_count)
    tenuki_used = diff in {-1, 2}
    return int(plus_count) + int(minus_count) + (1 if tenuki_used else 0)


def _candidate_cutoff(
    points: Geometry, *, radius: int, floor: int, cap: int,
) -> int:
    span_h = _max_pair_hex_span(points)
    if span_h > radius:
        raise ValueError(
            f"Pattern hex-ring span h={span_h} exceeds local hexhex radius {radius}"
        )

    rho = radius - span_h
    first_outside = _first_outside_delta_for_slack(rho)
    safe = _largest_loschian_below(first_outside)
    candidate = min(safe, cap)
    if candidate < floor:
        raise ValueError(
            f"Pattern hex-ring span h={span_h} leaves candidate_Δ_max={candidate}, "
            f"below requested minimum {floor}"
        )
    return candidate


def _canonical_families(max_moves: int) -> list[tuple[int, int]]:
    family_order: list[tuple[int, int]] = []
    for total in range(1, int(max_moves) + 1):
        if total % 2 == 0:
            families = [(total // 2, total // 2)]
            if total >= 2:
                families.append(((total // 2) - 1, (total // 2) + 1))
        else:
            families = [
                ((total - 1) // 2, (total + 1) // 2),
                ((total + 1) // 2, (total - 1) // 2),
            ]
        for plus_count, minus_count in families:
            if _moves_for_labeled_family(plus_count, minus_count) <= int(max_moves):
                family_order.append((plus_count, minus_count))
    return family_order


def _hexworld_url(
    plus_rel: Iterable[Point],
    minus_rel: Iterable[Point],
    *,
    to_play: str,
    board_size: int = 21,
) -> str:
    plus = tuple(plus_rel)
    minus = tuple(minus_rel)
    dq, dr = board_offset(
        plus_rel=plus,
        minus_rel=minus,
        board_size=int(board_size),
    )
    plus_abs = tuple((q + dq, r + dr) for q, r in plus)
    minus_abs = tuple((q + dq, r + dr) for q, r in minus)
    side = str(to_play).strip().lower()
    if side == "red":
        red_abs, blue_abs = plus_abs, minus_abs
    elif side == "blue":
        red_abs, blue_abs = minus_abs, plus_abs
    else:
        raise ValueError(f"Unsupported to_play value: {to_play!r}")
    return serialize_position(
        board_size=int(board_size),
        red_cells=red_abs,
        blue_cells=blue_abs,
        to_play=str(to_play),
    )


def _geometry_orbits(total: int, max_delta: int) -> Iterator[tuple[Geometry, ...]]:
    """Visit each unlabeled shape once, retaining point indices across D6 images."""
    origin = (0, 0)
    if total == 1:
        yield ((origin,),)
        return
    domain = tuple(p for p in offsets_within_distance_squared(max_delta) if p > origin)

    def extend(points: Geometry, candidates: Geometry) -> Iterator[Geometry]:
        # Candidates already satisfy the distance bound to every chosen point.
        need = total - len(points)
        for i, p in enumerate(candidates):
            if len(candidates) - i < need:
                break
            if need == 1:
                yield points + (p,)
            else:
                remaining = tuple(
                    q for q in candidates[i + 1:] if hex_distance_squared(p, q) <= max_delta
                )
                yield from extend(points + (p,), remaining)

    for geom in extend((origin,), domain):
        # Any smaller normalized image is itself an anchored clique.
        images = []
        for image, _ in normalized_orientations(geom):
            if tuple(sorted(image)) < geom:
                break
            images.append(image)
        else:
            yield tuple(images)


def _colored_patterns(images: tuple[Geometry, ...], plus_count: int) -> Iterator[LabeledPattern]:
    indices = range(len(images[0]))
    seen = set()
    for own in combinations(indices, plus_count):
        other = tuple(i for i in indices if i not in own)
        canonical = None
        for image in images:
            plus = tuple(sorted([image[i] for i in own]))
            if canonical is not None and plus > canonical[0]:
                continue
            minus = tuple(sorted([image[i] for i in other]))
            if canonical is None or (plus, minus) < canonical:
                canonical = plus, minus
        # Several colorings can coincide when the shape has a symmetry.
        if canonical not in seen:
            seen.add(canonical)
            yield LabeledPattern(*canonical)


def enumerate_patterns(
    *,
    max_moves: int = DEFAULT_MAX_MOVES,
    max_pair_delta: int = DEFAULT_MAX_PAIR_DELTA,
    candidate_Δ_floor: int = DEFAULT_CANDIDATE_Δ_FLOOR,
    multi_stone_candidate_Δ_cap: int = DEFAULT_MULTI_STONE_CANDIDATE_Δ_CAP,
    local_hexhex_side: int = DEFAULT_LOCAL_HEXHEX_SIDE,
) -> dict[str, object]:
    max_moves = int(max_moves)
    if max_moves <= 0:
        raise ValueError("max_moves must be >= 1")
    max_pair_delta = int(max_pair_delta)
    if max_pair_delta < 0:
        raise ValueError("max_pair_delta must be >= 0")
    candidate_Δ_floor = int(candidate_Δ_floor)
    if candidate_Δ_floor < 0:
        raise ValueError("candidate_Δ_floor must be >= 0")
    if candidate_Δ_floor > max_pair_delta:
        raise ValueError("candidate_Δ_floor must be <= max_pair_delta")
    multi_stone_candidate_Δ_cap = int(multi_stone_candidate_Δ_cap)
    if multi_stone_candidate_Δ_cap < 0:
        raise ValueError("multi_stone_candidate_Δ_cap must be >= 0")
    radius = _hexhex_radius(local_hexhex_side)

    records = []
    counts_by_family = []
    for total, group in groupby(_canonical_families(max_moves), key=sum):
        by_family = {family: [] for family in group}
        cap = max_pair_delta if total == 1 else min(multi_stone_candidate_Δ_cap, max_pair_delta)
        for images in _geometry_orbits(total, max_pair_delta):
            # Neither color assignment nor D6 orientation changes the span.
            cutoff = _candidate_cutoff(images[0], radius=radius, floor=candidate_Δ_floor, cap=cap)
            for (plus_count, minus_count), family in by_family.items():
                to_play = _to_play_for_labeled_family(plus_count, minus_count)
                for canon in _colored_patterns(images, plus_count):
                    family.append({
                        "pattern": format_pattern(canon),
                        "plus": plus_count,
                        "minus": minus_count,
                        "candidate_Δ_max": cutoff,
                        "to_play": to_play,
                        "hexworld_21": _hexworld_url(canon.plus, canon.minus, to_play=to_play),
                    })
        for (plus_count, minus_count), family in by_family.items():
            counts_by_family.append({
                "plus": plus_count,
                "minus": minus_count,
                "to_play": _to_play_for_labeled_family(plus_count, minus_count),
                "count": len(family),
            })
            family.sort(key=lambda rec: rec["pattern"])
            records.extend(family)

    return {
        "max_moves": max_moves,
        "max_pair_delta": max_pair_delta,
        "candidate_Δ_floor": candidate_Δ_floor,
        "multi_stone_candidate_Δ_cap": multi_stone_candidate_Δ_cap,
        "local_hexhex_side": int(local_hexhex_side),
        "total_patterns": len(records),
        "counts_by_family": counts_by_family,
        "patterns": records,
    }


def _default_artifact_dir(
    *,
    max_moves: int,
    candidate_Δ_floor: int,
    max_pair_delta: int,
) -> Path:
    stem = (
        f"patterns_{_move_cap_label(max_moves=max_moves)}"
        f"_d{int(candidate_Δ_floor)}_span{int(max_pair_delta)}"
    )
    return Path("artifacts") / stem


def _catalog_move_cap_label(catalog: dict[str, object]) -> str:
    total = catalog.get("max_moves")
    if isinstance(total, int):
        return _move_cap_label(max_moves=total)
    return "?"


def write_catalog_png_pages(
    catalog: dict[str, object],
    out_dir: Path,
    *,
    columns: int = DEFAULT_PAGE_COLUMNS,
    rows_per_page: int = DEFAULT_PAGE_ROWS,
) -> list[str]:
    patterns = catalog.get("patterns")
    if not isinstance(patterns, list) or not patterns:
        return []
    items = []
    for record in patterns:
        if not isinstance(record, dict):
            continue
        pattern = str(record.get("pattern") or "").strip()
        to_play = str(record.get("to_play") or "").strip().lower()
        if not pattern:
            continue
        if to_play not in {"red", "blue"}:
            raise ValueError("Catalog PNG rendering requires explicit to_play per pattern")
        items.append(
            {
                "spec": sout.build_local_map_spec_from_pattern(pattern, to_play=to_play),
                "title": pattern,
            }
        )
    return sout.write_local_map_contact_sheet_pages(
        items,
        out_dir,
        item_count=len(items),
        columns=int(columns),
        rows_per_page=int(rows_per_page),
        suptitle_prefix=(
            "Patterns"
            f"  cap={_catalog_move_cap_label(catalog)}"
            f"  span={catalog.get('max_pair_delta')}"
            f"  hex={catalog.get('local_hexhex_side')}"
            f"  total={int(catalog.get('total_patterns', 0))}"
        ),
    )


def _run_study_batch_from_catalog(
    *,
    catalog_path: Path,
    out_dir: Path,
    workers: int,
    no_png: bool,
    reuse_from: Path | None = None,
) -> dict[str, object]:
    import pattern_study_batch

    argv = [
        "--catalog",
        str(catalog_path.resolve()),
        "--workers",
        str(int(workers)),
        "--out-dir",
        str(out_dir.resolve()),
    ]
    if no_png:
        argv.append("--no-png")
    if reuse_from is not None:
        argv.extend(["--reuse-from", str(reuse_from.resolve())])
    manifest_path = out_dir / sout.BATCH_MANIFEST_NAME
    manifest_summary: dict[str, object] | None = None
    # The batch driver owns signal handling and all native workers.
    try:
        returncode = pattern_study_batch.main(argv)
    except Exception:
        # A prior completed batch may have left its manifest in this directory.
        traceback.print_exc()
        returncode = 1
    else:
        raw = aj.load(manifest_path)
        manifest_summary = {key: raw[key] for key in ("targets_total", "targets_ok", "png_page_count", "png_pages")}
    return {
        "ok": returncode == 0,
        "returncode": int(returncode),
        "out_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "manifest": manifest_summary,
        "command": ["python3", str(Path(pattern_study_batch.__file__).resolve()), *argv],
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Enumerate canonical local patterns")
    ap.add_argument("--max-moves", type=int, default=DEFAULT_MAX_MOVES)
    ap.add_argument("--max-pair-delta", type=int, default=DEFAULT_MAX_PAIR_DELTA)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--force-png", action="store_true")
    ap.add_argument("--run-study", action="store_true")
    ap.add_argument("--study-workers", type=int, default=DEFAULT_STUDY_WORKERS)
    ap.add_argument("--study-out-dir", default=None)
    ap.add_argument("--reuse-from", type=Path, help="With --run-study, reuse matching tiles from this study directory")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    out_dir = (
        Path(str(args.out_dir))
        if args.out_dir
        else _default_artifact_dir(
            max_moves=int(args.max_moves),
            candidate_Δ_floor=DEFAULT_CANDIDATE_Δ_FLOOR,
            max_pair_delta=int(args.max_pair_delta),
        )
    )
    out_json = out_dir / sout.CATALOG_NAME
    catalog = enumerate_patterns(
        max_moves=int(args.max_moves),
        max_pair_delta=int(args.max_pair_delta),
    )
    sout.write_batch_json(out_json, catalog)
    total_patterns = int(catalog["total_patterns"])

    png_pages: list[str] = []
    png_skipped_reason: str | None = None
    if args.no_png:
        png_skipped_reason = "disabled by --no-png"
    elif total_patterns > DEFAULT_PNG_PATTERN_LIMIT and not args.force_png:
        png_skipped_reason = (
            f"skipped by default because total_patterns={total_patterns} exceeds "
            f"png_limit={DEFAULT_PNG_PATTERN_LIMIT}; rerun with --force-png"
        )
    else:
        png_pages = write_catalog_png_pages(catalog, out_dir)
        if not png_pages:
            png_skipped_reason = "matplotlib unavailable or render failed"

    summary = {key: catalog[key] for key in ("max_moves", "max_pair_delta", "local_hexhex_side", "total_patterns")}
    del catalog
    study_result: dict[str, object] | None = None
    if args.run_study:
        study_out_dir = (
            Path(str(args.study_out_dir))
            if args.study_out_dir
            else out_dir
        )
        study_result = _run_study_batch_from_catalog(
            catalog_path=out_json,
            out_dir=study_out_dir,
            workers=int(args.study_workers),
            no_png=bool(args.no_png),
            reuse_from=args.reuse_from,
        )

    print(
        json.dumps(
            {
                "ok": (study_result is None or bool(study_result.get("ok"))),
                **summary,
                "out_dir": str(out_dir),
                "out_json": str(out_json),
                "png_page_count": int(len(png_pages)),
                "png_pages": png_pages,
                "png_skipped_reason": png_skipped_reason,
                "study": study_result,
            },
            ensure_ascii=True,
        )
    )
    return 0 if study_result is None or bool(study_result.get("ok")) else int(study_result.get("returncode") or 1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
