from __future__ import annotations

import argparse
import os
import struct
from array import array
from pathlib import Path
from typing import Any

from study import artifact_json as aj
from study.metric_grid import metric_grids, phase_for
from study.website_bundle_utils import (
    PACKED_OPTIONAL_U10_NULL,
    cell_id_from_move,
    pack_little_endian_bits,
    process_map,
    write_gzip_bundle,
    write_uvarint,
)


OPENINGS_ARTIFACT_DIR = "openings"
BUNDLE_MAGIC = b"HOD"
HEADER_STRUCT = struct.Struct("<3sH5I")
GRIDS, NEAREST = zip(*metric_grids(160, 80))
EXACT_PARENT_COUNT = 10_000
PACKED_NODE_COUNT_BITS = 2
PACKED_NODE_COUNT_ESCAPE = (1 << PACKED_NODE_COUNT_BITS) - 1
ALTERNATIVE_RANKS = 5
MOVE_MODEL_BITS = 10
MOVE_MODEL_TOTAL = 1 << MOVE_MODEL_BITS
MOVE_STATE_FLOOR = 1 << 23
PARALLEL_INPUT_BYTES_MIN = 1_000_000


def _pack_metrics(values: list[int]) -> bytes:
    return pack_little_endian_bits((value & 3, 2) for value in values) + bytes(value >> 2 for value in values)


class _MetricStream:
    def __init__(self, groups: int):
        self.exact: list[list[int]] = [[] for _ in range(groups)]
        self.compact = [bytearray() for _ in range(groups)]

    def pack(self) -> bytes:
        counts = [len(group) for group in (*self.exact, *self.compact)]
        return b"".join((
            struct.pack(f"<{len(counts)}I", *counts),
            _pack_metrics([x for group in self.exact for x in group]),
            *self.compact,
        ))


def _encode_priors(stream: _MetricStream, start: int, priors: list[int], protected: bool) -> bool:
    exact = protected
    if not exact:
        phases = [phase_for(start + rank) for rank in range(len(priors))]
        indices = [NEAREST[f][p] for f, p in zip(phases, priors)]
        values = [GRIDS[f][i] for f, i in zip(phases, indices)]
        # Keep added excess below half a thousandth per positive prior.
        positive = sum(p > 0 for p in priors)
        exact = sum(values) > max(sum(priors), 1000 + (positive - 1) // 2)

    previous, remaining = 0, 1000
    for rank, value in enumerate(priors):
        group = 0 if len(priors) == 1 else min(3, rank + 1)
        midpoint = max(0, min(previous, remaining)) // 2
        if exact:
            stream.exact[group].append((value - midpoint) & PACKED_OPTIONAL_U10_NULL)
        else:
            phase = phases[rank]
            stream.compact[group].append((indices[rank] - NEAREST[phase][midpoint]) & 255)
            value = values[rank]
        previous = value
        remaining -= value
    return exact


def _candidate_move_id(raw: Any, *, board_size: int, move_ids: dict[str, int]) -> int:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"bad opening candidate move: {raw!r}")
    move_id = move_ids.get(raw)
    if move_id is None:
        move_id = cell_id_from_move(raw, board_size=board_size)
        move_ids[raw] = move_id
    return move_id


def _encode_moves(codes: array, cell_count: int) -> bytes:
    symbols = cell_count + ALTERNATIVE_RANKS
    low_bits = bytearray()
    if symbols > MOVE_MODEL_TOTAL:
        # One literal bit keeps the modeled alphabet within the 1024 rANS slots.
        stride = (symbols + 1) // 2
        low_bits = bytearray((len(codes) + 7) // 8)
        for i, code in enumerate(codes):
            context, symbol = divmod(code, symbols)
            low_bits[i >> 3] |= (symbol & 1) << (i & 7)
            codes[i] = context * stride + (symbol >> 1)
        symbols = stride
    table_size = (cell_count + 1) * symbols
    frequencies = [0] * table_size
    for code in codes:
        frequencies[code] += 1

    starts = [0] * table_size
    for base in range(0, table_size, symbols):
        counts = frequencies[base:base + symbols]
        total = sum(counts)
        if not total:
            continue
        # Largest remainder with a minimum frequency of one per observed symbol.
        budget = MOVE_MODEL_TOTAL - sum(count > 0 for count in counts)
        weights = [max(0, count * MOVE_MODEL_TOTAL - total) for count in counts]
        denominator = sum(weights) or 1
        remainders = []
        assigned = 0
        for cell, count in enumerate(counts):
            frequency, remainder = divmod(weights[cell] * budget, denominator)
            frequency += count > 0
            frequencies[base + cell] = frequency
            if remainder:
                remainders.append((remainder, cell))
            assigned += frequency
        remainders.sort(key=lambda pair: -pair[0])
        for _, cell in remainders[:MOVE_MODEL_TOTAL - assigned]:
            frequencies[base + cell] += 1
        start = 0
        for code in range(base, base + symbols):
            starts[code] = start
            start += frequencies[code]

    state = MOVE_STATE_FLOOR
    renormalize = (MOVE_STATE_FLOOR >> MOVE_MODEL_BITS) << 8
    stream = bytearray()
    for code in reversed(codes):
        frequency = frequencies[code]
        while state >= renormalize * frequency:
            stream.append(state & 255)
            state >>= 8
        quotient, remainder = divmod(state, frequency)
        state = (quotient << MOVE_MODEL_BITS) + remainder + starts[code]
    stream.reverse()
    present = bytearray((table_size + 7) // 8)
    common = bytearray()
    rare = bytearray()
    for code, frequency in enumerate(frequencies):
        if not frequency:
            continue
        present[code >> 3] |= 1 << (code & 7)
        value = frequency - 1
        common.append(min(255, value))
        if value >= 255:
            rare.extend(struct.pack("<H", value))
    section_size = 8 + len(low_bits) + len(present) + len(common) + len(rare) + len(stream)
    return b"".join((
        struct.pack("<II", section_size, len(common)),
        low_bits,
        present,
        common,
        rare,
        struct.pack("<I", state),
        stream,
    ))


def _build_opening_payload(nodes_raw: list[Any], *, board_size: int) -> bytes:
    node_keys = aj.OPENING_NODE_KEYS
    candidate_keys = aj.OPENING_CANDIDATE_KEYS
    cell_count = board_size * board_size
    transposed_moves = [
        (cell % board_size) * board_size + cell // board_size for cell in range(cell_count)
    ]
    move_ids: dict[str, int] = {}
    visit_deltas = array("i")
    node_order = [0]
    node_index_by_id = [-1] * len(nodes_raw)
    node_index_by_id[0] = 0
    node_counts = bytearray((len(nodes_raw) + 3) // 4)
    large_counts = bytearray()
    shape_flags = bytearray()
    shape_flag_count = 0
    previous_flag = -1
    incoming_moves = array("H", [cell_count])
    moves = array("H")
    symbols = cell_count + ALTERNATIVE_RANKS
    alternatives = [(0, 0, 0)]
    predictions = [(0, 0, 0)]
    move_codes = array("I")
    # Break visit ties in artifact order and protect children even through redirects.
    ranked = sorted(range(1, len(nodes_raw)), key=lambda i: -nodes_raw[i][node_keys["visits"]])
    selected = ranked[:EXACT_PARENT_COUNT]
    exact_parents = {0, *selected}
    cutoff = nodes_raw[selected[-1]][node_keys["visits"]] if selected else 0
    precision_exceptions = bytearray()
    exact_scores = exact_parents | {
        edge[candidate_keys["child"]]
        for i in exact_parents for edge in nodes_raw[i][node_keys["candidates"]]
    }
    scores = _MetricStream(16)
    prior_stream = _MetricStream(4)
    # Grouping and prediction must both see what the decoder reconstructed.
    decoded = [500]
    redirect_positions = bytearray()
    redirect_distances = bytearray()
    redirect_count = 0
    edge_index = 0
    previous_redirect = -1

    for node_index, node_id in enumerate(node_order):
        node = nodes_raw[node_id]
        if not isinstance(node, dict):
            raise ValueError(f"bad opening node payload: {node!r}")
        candidates = node.get(node_keys["candidates"])
        if not isinstance(candidates, list):
            raise ValueError(f"node missing candidates list: {node!r}")
        count = len(candidates)
        node_counts[node_index // 4] |= min(count, PACKED_NODE_COUNT_ESCAPE) << ((node_index & 3) * 2)
        if count >= 128:
            large_counts.extend((count >> 7, 128 | (count & 127)))
        elif count >= PACKED_NODE_COUNT_ESCAPE:
            large_counts.append(count)
        ply = node.get(node_keys["ply"])
        if isinstance(ply, bool) or not isinstance(ply, int) or ply < 0:
            raise ValueError(f"bad opening ply at node {node_id}: {ply!r}")
        if node[node_keys["core"]]:
            write_uvarint(shape_flags, node_index - previous_flag - 1)
            previous_flag = node_index
            shape_flag_count += 1
        parent_winrate = decoded[node_index]
        predicted_visits = 1
        first_move = len(moves)
        move_context = incoming_moves[node_index] * symbols
        start, length, omit = predictions[node_index]
        # The decoder keeps eight ranks in a single 32-bit word.
        pool = [moves[start + j] for j in range(min(9, length)) if j != omit][:8]
        priors: list[int] = []
        mover_winrate = 1000 - parent_winrate if ply & 1 else parent_winrate
        for rank, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                raise ValueError(f"bad candidate payload: {candidate!r}")
            move = _candidate_move_id(
                candidate.get(candidate_keys["move"]), board_size=board_size, move_ids=move_ids,
            )
            oriented_move = transposed_moves[move] if ply & 1 else move
            moves.append(move)
            prior = aj.thousandths(candidate[candidate_keys["prior"]]) if node_id else PACKED_OPTIONAL_U10_NULL
            if priors and prior > priors[-1]:
                raise ValueError("opening priors must be non-increasing within each node")
            priors.append(prior)
            child = candidate.get(candidate_keys["child"])
            if type(child) is not int or not node_id < child < len(nodes_raw):
                raise ValueError(f"bad opening child at node {node_id}: {child!r}")
            child_index = node_index_by_id[child]
            if child_index < 0:
                symbol = oriented_move
                if move in pool:
                    slot = pool.index(move)
                    if slot < ALTERNATIVE_RANKS:
                        pool.pop(slot)
                        symbol = cell_count + slot
                move_codes.append(move_context + symbol)
                predicted_visits += nodes_raw[child][node_keys["visits"]]
                score = aj.thousandths(nodes_raw[child][node_keys["tree_red_winrate"]])
                child_index = len(node_order)
                group = 2 * (mover_winrate >> 7) + (rank > 0)
                sign = -1 if ply & 1 else 1
                if child in exact_scores:
                    scores.exact[group].append((sign * (score - parent_winrate)) & 1023)
                else:
                    phase = phase_for(child_index)
                    nearest = NEAREST[phase]
                    delta = nearest[score] - nearest[parent_winrate]
                    scores.compact[group].append((sign * delta) & 255)
                    score = GRIDS[phase][nearest[score]]
                decoded.append(score)
                node_index_by_id[child] = child_index
                node_order.append(child)
                incoming_moves.append(transposed_moves[oriented_move])
                # Opening placements have no policy ranks.
                alternatives.append((first_move, count, rank) if node_index else (0, 0, 0))
                predictions.append(alternatives[node_index])
            else:
                write_uvarint(redirect_positions, edge_index - previous_redirect - 1)
                write_uvarint(redirect_distances, len(node_order) - 1 - child_index)
                previous_redirect = edge_index
                redirect_count += 1
            edge_index += 1
        visit_deltas.append(node[node_keys["visits"]] - predicted_visits)
        protected = node_id in exact_parents
        exact_priors = count and _encode_priors(prior_stream, first_move, priors, protected)
        if protected and node[node_keys["visits"]] <= cutoff:
            write_uvarint(precision_exceptions, node_index * 2)
        elif exact_priors and not protected:
            write_uvarint(precision_exceptions, node_index * 2 + 1)
    if len(node_order) != len(nodes_raw):
        raise ValueError("graph contains unreachable nodes")

    visits = bytearray()
    for delta in reversed(visit_deltas):
        write_uvarint(visits, (delta << 1) ^ (delta >> 31))
    return b"".join((
        HEADER_STRUCT.pack(
            BUNDLE_MAGIC, board_size, len(node_order), edge_index,
            redirect_count, len(large_counts), shape_flag_count,
        ),
        node_counts,
        large_counts,
        shape_flags,
        _encode_moves(move_codes, cell_count),
        struct.pack("<II", cutoff, len(precision_exceptions)),
        precision_exceptions,
        scores.pack(),
        prior_stream.pack(),
        redirect_positions,
        redirect_distances,
        visits,
    ))


def build_opening_bundle(*, artifacts_root: Path, board_size: int) -> bytes:
    artifact_path = Path(artifacts_root) / f"openings-s{int(board_size)}.json.gz"
    data = aj.load(artifact_path)
    if not isinstance(data, dict):
        raise ValueError(f"opening artifact must be an object: {artifact_path}")
    root_keys = aj.OPENING_ROOT_KEYS
    nodes_raw = data.get(root_keys["nodes"])
    if not isinstance(nodes_raw, list):
        raise ValueError(f"opening artifact missing nodes list: {artifact_path}")
    if not nodes_raw:
        raise ValueError(f"opening artifact missing root node: {artifact_path}")
    artifact_board_size = data.get(root_keys["board_size"])
    if not isinstance(artifact_board_size, int) or isinstance(artifact_board_size, bool) or artifact_board_size <= 0:
        raise ValueError(f"bad opening board size for {artifact_path}: {artifact_board_size!r}")
    if artifact_board_size != int(board_size):
        raise ValueError(
            f"opening artifact board size mismatch for {artifact_path}: "
            f"expected {int(board_size)}, got {artifact_board_size}"
        )
    if data.get(root_keys["root"]) != 0:
        raise ValueError(f"opening artifact root must be 0: {artifact_path}")
    return _build_opening_payload(nodes_raw, board_size=artifact_board_size)


def _build_opening_bundle_task(task: tuple[Path, int]) -> tuple[int, bytes]:
    artifacts_root, board_size = task
    return board_size, build_opening_bundle(
        artifacts_root=artifacts_root,
        board_size=board_size,
    )


def write_opening_bundles(
    *,
    artifacts_root: Path,
    out_dir: Path,
    board_sizes: list[int],
    workers: int = os.cpu_count() or 1,
) -> None:
    if int(workers) < 1:
        raise ValueError("workers must be positive")
    tasks = [(Path(artifacts_root), int(board_size)) for board_size in board_sizes]
    input_bytes = sum(
        (Path(artifacts_root) / f"openings-s{board_size}.json.gz").stat().st_size
        for _artifacts_root, board_size in tasks
    )
    if len(tasks) > 1 and input_bytes >= PARALLEL_INPUT_BYTES_MIN:
        built = list(process_map(_build_opening_bundle_task, tasks, workers=workers))
    else:
        built = [_build_opening_bundle_task(task) for task in tasks]
    for board_size, payload in built:
        write_gzip_bundle(out_dir / f"opening_index_{board_size}.bin.gz", payload)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _default_artifacts_root() -> Path:
    return _repo_root() / "artifacts" / OPENINGS_ARTIFACT_DIR


def _default_out_dir() -> Path:
    return _repo_root() / "docs" / "data"


def _parse_board_sizes(raw: Any) -> list[int]:
    values = str(raw or "").strip()
    if not values:
        raise ValueError("board sizes must not be empty")
    out: list[int] = []
    for item in values.split(","):
        size = int(str(item).strip())
        if size not in {11, 12, 13, 14, 17}:
            raise ValueError(f"unsupported board size: {size!r}")
        if size not in out:
            out.append(size)
    return out


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build compact binary bundles for opening websites")
    ap.add_argument("--artifacts-root", default=str(_default_artifacts_root()))
    ap.add_argument("--out-dir", type=Path, default=_default_out_dir())
    ap.add_argument("--board-sizes", default="11,12,13,14,17")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if int(args.workers) < 1:
        ap.error("--workers must be positive")
    return args


def main() -> int:
    args = _parse_args()
    write_opening_bundles(
        artifacts_root=Path(str(args.artifacts_root)),
        out_dir=args.out_dir,
        board_sizes=_parse_board_sizes(args.board_sizes),
        workers=int(args.workers),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
