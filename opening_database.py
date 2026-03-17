#!/usr/bin/env python3
"""Build a transposition-sharing opening book with one new node per descent."""

from __future__ import annotations

import argparse
import math
import subprocess
from collections.abc import Iterator
from itertools import batched
from pathlib import Path
from typing import Any

from study import artifact_json as aj
from study import hex_board as hb
from study import native_tools
from study import search


OPENING_ALLOCATION_MULTIPLIERS = {
    11: {
        "a9": 0.5,
        "a11": 2.0,
        "c2": 2.0,
        "i2": 2.0,
    },
    12: {
        "a7": 2.0,
        "a12": 1.5,
        "c2": 3.0,
        "j2": 2.0,
    },
    13: {
        "a13": 1.5,
        "b4": 1.5,
        "c2": 3.0,
        "f3": 0.8,
        "h3": 0.5,
    },
    14: {
        "a6": 1.5,
        "a9": 1.5,
        "a14": 2.0,
        "b4": 2.0,
        "c2": 2.5,
        "f3": 0.6,
        "g3": 0.8,
        "h3": 1.5,
    },
    17: {
        "a10": 3.0,
        "a12": 2.0,
        "a14": 1.5,
        "a17": 2.0,
        "b4": 2.5,
        "b15": 1.5,
        "c2": 1.5,
        "e3": 0.6,
        "k3": 0.6,
        "l3": 0.6,
    },
}
HALF_WEIGHT_DISTANCE = .035
ALLOCATION_EXPONENT = math.log(.5) / math.log1p(-HALF_WEIGHT_DISTANCE)
FAIR_BAND = (.36, .64)
REFERENCE_FRACTION = .75


def _root_representatives(size: int) -> list[str]:
    cells = set()
    for row in range(1, size + 1):
        for col in range(1, size + 1):
            if row + col > size + 1 or (row + col == size + 1 and col > row):
                continue
            cells.add((row, max(3, col) if row == 2 else col))
    return [hb.point_to_cell(col, row) for row, col in sorted(cells)]


def _elo(probability: float) -> float:
    p = min(1 - 1e-6, max(1e-6, probability))
    return 400 * math.log10(p / (1 - p))


def _calibrate(moves: list[str], reference: str, scores: dict[str, float]) -> dict[str, Any]:
    reference_elo = _elo(scores[reference])
    if not reference_elo:
        raise ValueError(f"Cannot calibrate against an even reference move {reference}")
    rows = []
    for move in moves:
        elo = _elo(scores[move])
        fraction = .5 + elo / reference_elo * (REFERENCE_FRACTION - .5)
        rows.append(dict(move=move, red_winrate=scores[move], elo=elo, stone_fraction=round(fraction, 6),
                         fair=FAIR_BAND[0] <= fraction <= FAIR_BAND[1]))
    return dict(reference_move=reference, reference_red_winrate=scores[reference],
                reference_elo=reference_elo, reference_stone_fraction=REFERENCE_FRACTION,
                fair_band=list(FAIR_BAND), rows=rows)


def _allocation(size: int, move: str, stone_fraction: float) -> float:
    weight = (1 - abs(stone_fraction - .5)) ** ALLOCATION_EXPONENT
    return weight * OPENING_ALLOCATION_MULTIPLIERS.get(size, {}).get(move, 1.0)


def _records(proc: subprocess.Popen[str], roots: dict[str, str], limit: int, total: int) -> Iterator[dict[str, Any]]:
    yield dict(ply=0, visits=total, core=False, candidates=[
        dict(move=move, child=i) for i, move in enumerate(roots, 1)
    ])
    for _ in range(limit):
        ply, visits, red, core, *edges = proc.stdout.readline().split()
        yield dict(ply=int(ply), visits=int(visits), tree_red_winrate=float(red), candidates=[
            dict(move=move, prior=float(prior), child=int(child))
            for move, prior, child in batched(edges, 3)
        ], core=core == "1")
    if proc.wait():
        raise RuntimeError("Opening search failed")


def build(evaluator: search.Evaluator, out: Path, public: int, private: int) -> None:
    size = evaluator.size
    moves = _root_representatives(size)
    reference = hb.point_to_cell(2, size - 1)
    positions = {
        m: hb.serialize_position(board_size=size, red_cells=(hb.parse_cell(m),), blue_cells=(), to_play="blue")
        for m in dict.fromkeys([*moves, reference])
    }
    rows, hits = evaluator.evaluate(list(positions.values()))
    scores = {m: evaluator.codec.winrate(rows[p]) for m, p in positions.items()}
    study = _calibrate(moves, reference, scores)
    fair = {r["move"]: r["stone_fraction"] for r in study["rows"] if r["fair"]}
    roots = {move: positions[move] for move in fair}
    if not roots:
        raise ValueError("No fair first moves in the calibrated band")
    if public < len(roots):
        raise ValueError(f"Reserve at least {len(roots)} public nodes for the fair first moves")
    count = len(roots)

    with subprocess.Popen(
        [native_tools.compile_cpp("opening_search.cpp")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as proc:
        try:
            proc.stdin.write(f"{size} {count} {evaluator.width} {public} {private}\n")
            for move, position in roots.items():
                proc.stdin.write(f"{position}\t{_allocation(size, move, fair[move])}\n")
                proc.stdin.write(rows[position].hex() + "\n")
            count = search.run(proc, evaluator, private, count, initial_hits=len(hits.intersection(roots.values())))
            limit = min(public, count)
            records = _records(proc, roots, limit, count)
            aj.dump_tree(out, dict(board_size=size, root=0, root_study=study, public=limit,
                                   private=count, width=evaluator.width, nodes=records))
        except BaseException:
            proc.kill()
            raise
    evaluator.mark_published()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-size", type=int, default=11)
    parser.add_argument("--out", type=Path, help="Tree file. Its directory also holds the per-size cache.")
    parser.add_argument("--public", type=int, default=200_000, help="Public nodes excluding the empty board (default 200000)")
    parser.add_argument("--private", type=int, help="Total nodes including public nodes, excluding the empty board (defaults to --public)")
    parser.add_argument("--width", type=int, default=64, help="Deterministic selection batch size (default 64)")
    parser.add_argument("--prune-cache", action="store_true", help="Keep only evaluations used by the last completed build")
    args = parser.parse_args()
    size = args.board_size
    if not hb.MIN_BOARD_SIZE <= size <= hb.MAX_BOARD_SIZE:
        parser.error(f"Use a board size from {hb.MIN_BOARD_SIZE} to {hb.MAX_BOARD_SIZE}")
    private = args.private if args.private is not None else args.public
    if args.width < 1 or args.public < 1 or private < args.public:
        parser.error("Use a positive width and 0 < public <= private")
    out = args.out or Path("artifacts") / "openings" / f"openings-s{size}.json.gz"
    cache = out.with_name(f"openings_raw_nn_cache_s{size}.sqlite")
    try:
        with search.evaluator(cache, size, args.width, args.prune_cache) as evaluator:
            if evaluator is not None:
                build(evaluator, out, args.public, private)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
