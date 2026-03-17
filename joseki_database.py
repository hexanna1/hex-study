#!/usr/bin/env python3
"""Build a corner study with whole-board search and local coverage."""

from __future__ import annotations

import argparse
import math
import subprocess
from fractions import Fraction
from itertools import batched
from pathlib import Path
from typing import Any, TextIO

from study import artifact_json as aj
from study import hex_board as hb
from study import native_tools, search


# Relative coverage of each first move in local corner coordinates.
# Each corner's multipliers are scaled to an arithmetic mean of 1 before search.
JOSEKI_ALLOCATION_MULTIPLIERS = {
    "A": {
        (4, 3): 1.5,
        (5, 4): 2.0,
        (6, 5): 0.6,
        (7, 6): 1.5,
    },
    "O": {
        (4, 4): 2.0,
        (5, 5): 0.6,
        (6, 6): 0.4,
        (4, 2): 1.0,
    },
}


def _start_weights(family: str) -> dict[tuple[int, int], float]:
    starts = JOSEKI_ALLOCATION_MULTIPLIERS[family]
    if not starts or any(not math.isfinite(w) or w <= 0 for w in starts.values()):
        raise ValueError("Use positive, finite coverage multipliers for the corner starts")
    # Keep decimal edits exact. Recover simple ratios after floating-point
    # rescaling (e.g. by 1/3) so tiny errors cannot break search ties.
    scale = Fraction(str(max(starts.values())))
    weights = {}
    for move, w in starts.items():
        ratio = Fraction(str(w)) / scale
        simple = ratio.limit_denominator()
        weights[move] = simple if math.isclose(simple, ratio, rel_tol=1e-15) else ratio
    mean = sum(weights.values()) / len(weights)
    return {move: float(w / mean) for move, w in weights.items()}


def _records(stream: TextIO, family: str) -> list[dict[str, Any]]:
    count = int(stream.readline())
    lines: dict[int, tuple[str, ...]] = {0: ()}
    nodes = []
    for index in range(count):
        position, visits, *moves = stream.readline().split()
        entries = lines.pop(index)
        candidates = []
        for x, y, fraction, child in batched(moves, 4, strict=True):
            local = (int(x), int(y)) if x != "0" else None
            row = dict(kind="local" if local else "tenuki", stone_fraction=float(fraction))
            if local:
                row["local"] = list(local)
            target = int(child)
            if target >= 0:
                row["child"] = target
                lines.setdefault(target, entries + (f"{x},{y}" if local else "",))
            candidates.append(row)
        nodes.append(dict(
            line=f"{family}[{':'.join(entries)}]" if entries else "",
            canonicalized_position=position, visits=int(visits), candidates=candidates,
        ))
    # Count distinct public positions before the website interns equal subtrees.
    threshold = math.ceil(math.sqrt(count - 1))
    for index, node in enumerate(nodes):
        seen = {index}
        pending = [index]
        while pending and len(seen) < threshold:
            for move in nodes[pending.pop()]["candidates"]:
                child = move.get("child")
                if child is not None and child not in seen:
                    seen.add(child)
                    pending.append(child)
        node["core"] = len(seen) >= threshold
    return nodes


def build(evaluator: search.Evaluator, family: str, out: Path, public: int) -> None:
    starts = _start_weights(family)
    if public < len(starts):
        raise ValueError(f"Reserve at least {len(starts)} public positions for the starts")
    size = evaluator.size
    balance = ("d1", "c2") if family == "A" else (hb.point_to_cell(size, 4), hb.point_to_cell(size - 1, 2))
    root = hb.serialize_position(
        board_size=size, red_cells=(hb.parse_cell(balance[0]),), blue_cells=(hb.parse_cell(balance[1]),), to_play="red",
    )
    with subprocess.Popen(
        [native_tools.compile_cpp("joseki_search.cpp")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as proc:
        try:
            proc.stdin.write(f"{family} {size} {evaluator.width} {public} {len(starts)}\n{root}\n")
            for (x, y), multiplier in starts.items():
                proc.stdin.write(f"{x} {y} {multiplier}\n")
            total = search.run(proc, evaluator, public, family=family)
            nodes = _records(proc.stdout, family)
            if proc.wait():
                raise RuntimeError("Joseki search failed")
        except BaseException:
            proc.kill()
            raise
    aj.dump_tree(out, dict(
        family=family, board_size=size, balance_moves=list(balance), public=len(nodes) - 1,
        boards=total, width=evaluator.width, nodes=nodes,
    ))
    evaluator.mark_published()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, type=str.upper, choices=["A", "O"])
    parser.add_argument("--board-size", type=int, default=19)
    parser.add_argument("--out", type=Path, help="Tree file. Its directory also holds the study cache.")
    parser.add_argument("--public", type=int, default=25_000, help="Public position target excluding the setup (default 25000)")
    parser.add_argument("--width", type=int, default=64, help="Deterministic selection batch size")
    parser.add_argument("--prune-cache", action="store_true", help="Keep only evaluations used by the last completed build")
    args = parser.parse_args()
    size = args.board_size
    family = args.family
    if not 11 <= size <= hb.MAX_BOARD_SIZE:
        parser.error(f"Use a board size from 11 to {hb.MAX_BOARD_SIZE} for the corner geometry")
    if args.width < 1:
        parser.error("Use a positive width")
    name = f"joseki-{family.lower()}-s{size}"
    out = args.out or Path("artifacts") / "joseki" / f"{name}.json.gz"
    try:
        with search.evaluator(out.with_name(f"{name}.sqlite"), size, args.width, args.prune_cache) as evaluator:
            if evaluator is not None:
                build(evaluator, family, out, args.public)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
