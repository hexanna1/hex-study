from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path
from typing import Any, NamedTuple

from study import artifact_json as aj
from study.website_bundle_utils import (
    pack_little_endian_bits,
    process_map,
    write_gzip_bundle,
    write_uvarint,
)

BUNDLE_MAGIC = b"HJB"
FAMILY_CODE_BY_NAME = {
    "A": 1,
    "O": 2,
}
HEADER_STRUCT = struct.Struct("<3sBBIIIII")
CORE = 1
TENUKI_LINK = 2
LOCAL_COUNT_SHIFT = 2
PARALLEL_INPUT_BYTES_MIN = 1_000_000
WIDE_DROP = 0x80


class CompactNode(NamedTuple):
    control: int
    tenuki_drop: int | None
    local_rows: tuple[tuple[int, int], ...]
    children: tuple[int, ...]
    overlap: int


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _default_artifacts_root() -> Path:
    return _repo_root() / "artifacts" / "joseki"


def _default_out_dir() -> Path:
    return _repo_root() / "docs" / "data"


def _artifact_path(*, artifacts_root: Path, family: str, board_size: int) -> Path:
    family_s = str(family).strip().lower()
    return artifacts_root / f"joseki-{family_s}-s{int(board_size)}.json.gz"


def _encode_local_move_code(raw: Any) -> int:
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError(f"bad local move payload: {raw!r}")
    x, y = raw
    if not isinstance(x, int) or not isinstance(y, int):
        raise ValueError(f"bad local move coordinates: {raw!r}")
    if x < 1 or x > 10 or y < 1 or y > 10:
        raise ValueError(f"bad joseki local move payload: {raw!r}")
    return ((x - 1) * 10) + (y - 1)


def _compact_node(
    node: dict[str, Any],
    node_idx: int,
    canonical: list[int],
    descendants: list[set[int]],
) -> CompactNode:
    node_keys = aj.JOSEKI_NODE_KEYS
    candidate_keys = aj.JOSEKI_CANDIDATE_KEYS
    local_rows: list[tuple[int, int]] = []
    children: list[int] = []
    tenuki_child: int | None = None
    tenuki_drop: int | None = None

    reachable = descendants[node_idx]
    total = 0
    for row in node[node_keys["candidates"]]:
        drop = 1000 - aj.thousandths(row[candidate_keys["stone_fraction"]])
        if row[candidate_keys["kind"]] == "tenuki":
            tenuki_drop = drop
            child = row.get(candidate_keys["child"])
            if child is None:
                continue
            tenuki_child = canonical[child]
        else:
            child = row[candidate_keys["child"]]
            local_rows.append((_encode_local_move_code(row[candidate_keys["local"]]), drop))
            children.append(canonical[child])
        # Count study IDs before compression merges identical subtrees.
        reachable.add(child)
        reachable.update(descendants[child])
        total += 1 + len(descendants[child])

    if (tenuki_drop is None) != (node_idx == 0):
        raise ValueError("joseki tenuki presence must be absent only at the root")
    if tenuki_drop is not None and not 0 <= tenuki_drop < (1 << 10):
        raise ValueError(f"bad joseki tenuki drop: {tenuki_drop!r}")
    # The low two bits are flags. Up to 31 locals still fit in a single byte.
    control = len(local_rows) << LOCAL_COUNT_SHIFT
    if node[node_keys["core"]]:
        control |= CORE
    if tenuki_child is not None:
        control |= TENUKI_LINK
        children.append(tenuki_child)
    return CompactNode(control, tenuki_drop, tuple(local_rows), tuple(children), total - len(reachable))


def _intern_compact_nodes(nodes: list[dict[str, Any]]) -> dict[int, CompactNode]:
    # Interned child IDs make the node a signature for its entire ordered subgraph.
    representatives: dict[CompactNode, int] = {}
    canonical = [0] * len(nodes)
    descendants = [set() for _ in nodes]
    interned = {}
    for idx in reversed(range(len(nodes))):
        node = _compact_node(nodes[idx], idx, canonical, descendants)
        canonical[idx] = representatives.setdefault(node, idx)
        if canonical[idx] == idx:
            interned[idx] = node
    return interned


def build_family_bundle(*, artifacts_root: Path, family: str, board_size: int) -> bytes:
    family_s = str(family).strip().upper()
    family_code = FAMILY_CODE_BY_NAME.get(family_s)
    if family_code is None:
        raise ValueError(f"unsupported family: {family!r}")
    data = aj.load(
        _artifact_path(artifacts_root=artifacts_root, family=family_s, board_size=board_size)
    )
    if not isinstance(data, dict):
        raise ValueError("joseki artifact must be an object")
    root_keys = aj.JOSEKI_ROOT_KEYS
    node_keys = aj.JOSEKI_NODE_KEYS
    artifact_family = str(data.get(root_keys["family"]) or "").strip().upper()
    if artifact_family != family_s:
        raise ValueError(f"joseki artifact family mismatch: expected {family_s!r}, got {artifact_family!r}")
    artifact_board_size = data.get(root_keys["board_size"])
    if not isinstance(artifact_board_size, int) or isinstance(artifact_board_size, bool):
        raise ValueError(f"bad joseki artifact board size: {artifact_board_size!r}")
    if int(artifact_board_size) != int(board_size):
        raise ValueError(
            f"joseki artifact board size mismatch: expected {int(board_size)}, got {int(artifact_board_size)}"
        )
    nodes = data.get(root_keys["nodes"])
    if not isinstance(nodes, list) or not all(isinstance(node, dict) for node in nodes):
        raise ValueError("joseki artifact requires object nodes")
    if not nodes or nodes[0].get(node_keys["line"]) != "":
        raise ValueError("missing joseki root node")
    compact_by_node = _intern_compact_nodes(nodes)
    order, node_indices = _joseki_postorder(compact_by_node)
    node_controls = bytearray()
    tenuki_drops: tuple[list[int], list[int]] = ([], [])
    local_moves = bytearray()
    first_drop_flags: list[bool] = []
    local_drop_deltas = bytearray()
    redirect_flags: list[bool] = []
    redirects = bytearray()
    overlaps = bytearray()
    previous_overlap = -1
    for index, (node_idx, tree_edges) in enumerate(order):
        node_control, tenuki_drop, local_rows, children, overlap = compact_by_node[node_idx]
        if overlap:
            write_uvarint(overlaps, index - previous_overlap - 1)
            write_uvarint(overlaps, overlap)
            previous_overlap = index
        write_uvarint(node_controls, node_control)
        has_first_drop = bool(local_rows and local_rows[0][1])
        first_drop_flags.append(has_first_drop)
        tenuki_drops[has_first_drop].append(tenuki_drop or 0)
        previous_drop = 0
        for offset, (move_code, drop) in enumerate(local_rows):
            # The 10x10 corner leaves the top bit free for large drops
            # on curated moves. Encode the low byte relative to its sibling.
            local_moves.append(move_code | (WIDE_DROP if drop >= 256 else 0))
            if offset or has_first_drop:
                local_drop_deltas.append((drop - previous_drop) & 0xFF)
            if drop >= 256:
                local_drop_deltas.append(drop >> 8)
            previous_drop = drop
        for offset, child in enumerate(children):
            target = node_indices[child]
            redirect = not (tree_edges & (1 << offset))
            redirect_flags.append(redirect)
            if redirect:
                write_uvarint(redirects, index - target if target else 0)

    out = bytearray()
    out.extend(
        HEADER_STRUCT.pack(
            BUNDLE_MAGIC,
            family_code,
            int(artifact_board_size),
            len(order),
            len(local_moves),
            len(redirect_flags),
            len(overlaps),
            len(local_drop_deltas),
        )
    )
    out.extend(overlaps)
    out.extend(node_controls)
    out.extend(local_moves)
    out.extend(pack_little_endian_bits((flag, 1) for flag in first_drop_flags))
    out.extend(local_drop_deltas)
    # Read tenuki groups from opposite ends to avoid storing a split offset.
    drops = tenuki_drops[0] + tenuki_drops[1][::-1]
    out.extend(drop & 0xFF for drop in drops)
    out.extend(pack_little_endian_bits(((drop >> bit) & 1, 1) for bit in (9, 8) for drop in drops))
    out.extend(pack_little_endian_bits((flag, 1) for flag in redirect_flags))
    out.extend(redirects)
    return bytes(out)


def _joseki_postorder(nodes: dict[int, CompactNode]) -> tuple[list[tuple[int, int]], dict[int, int]]:
    order: list[tuple[int, int]] = []
    indices: dict[int, int] = {}

    def visit(node_id: int) -> None:
        children = nodes[node_id].children
        tree_edges = 0
        for offset in range(len(children) - 1, -1, -1):
            child = children[offset]
            if child not in indices:
                visit(child)
                tree_edges |= 1 << offset
        indices[node_id] = len(order)
        order.append((node_id, tree_edges))

    visit(0)
    if len(order) != len(nodes):
        raise ValueError("joseki graph contains unreachable nodes")
    return order, indices


def _build_family_bundle_task(task: tuple[Path, str, int]) -> tuple[str, bytes]:
    artifacts_root, family, board_size = task
    return family, build_family_bundle(
        artifacts_root=artifacts_root,
        family=family,
        board_size=board_size,
    )


def write_joseki_bundles(
    *,
    artifacts_root: Path,
    out_dir: Path,
    board_size: int,
    workers: int = os.cpu_count() or 1,
) -> None:
    if int(workers) < 1:
        raise ValueError("workers must be positive")
    tasks = [
        (Path(artifacts_root), family, int(board_size))
        for family in ("A", "O")
    ]
    input_bytes = sum(
        _artifact_path(
            artifacts_root=task_artifacts_root,
            family=family,
            board_size=task_board_size,
        ).stat().st_size
        for task_artifacts_root, family, task_board_size in tasks
    )
    if len(tasks) > 1 and input_bytes >= PARALLEL_INPUT_BYTES_MIN:
        built = list(process_map(_build_family_bundle_task, tasks, workers=workers))
    else:
        built = [_build_family_bundle_task(task) for task in tasks]
    for family, payload in built:
        write_gzip_bundle(out_dir / f"joseki_{family.lower()}.bin.gz", payload)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build compact binary bundles for the joseki website")
    ap.add_argument("--artifacts-root", default=str(_default_artifacts_root()))
    ap.add_argument("--out-dir", type=Path, default=_default_out_dir())
    ap.add_argument("--board-size", default="19")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if int(args.workers) < 1:
        ap.error("--workers must be positive")
    return args


def main() -> int:
    args = _parse_args()
    write_joseki_bundles(
        artifacts_root=Path(str(args.artifacts_root)),
        out_dir=args.out_dir,
        board_size=int(args.board_size),
        workers=int(args.workers),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
