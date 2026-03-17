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
CORE_IMPORTANCE_MIN_THOUSANDTHS = 825
HEADER_STRUCT = struct.Struct("<3sBBIIIII")
LOCAL_COUNT_MASK = 0x0F
CORE = 0x10
TENUKI_RETAINED = 0x20
TENUKI_CHILD = 0x40
LOCAL_CHILDREN = 0x80
PARALLEL_INPUT_BYTES_MIN = 1_000_000
PACKED_LOCAL_DROP_MAX = 0xFF


class CompactNode(NamedTuple):
    control: int
    tenuki_drop: int | None
    local_rows: tuple[tuple[int, int], ...]
    children: tuple[int | None, ...]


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
) -> CompactNode:
    node_keys = aj.JOSEKI_NODE_KEYS
    candidate_keys = aj.JOSEKI_CANDIDATE_KEYS
    local_rows: list[tuple[int, int]] = []
    children: list[int | None] = []
    tenuki_child: int | None = None
    tenuki_drop: int | None = None
    tenuki_retained = False

    for row in node.get(node_keys["candidates"]) or []:
        fraction = aj.optional_thousandths(row.get(candidate_keys["stone_fraction"]))
        if fraction is None:
            continue
        drop = 1000 - fraction
        child = row.get(candidate_keys["child"])
        target = None
        if child is not None:
            if isinstance(child, bool) or not isinstance(child, int) or child < 0:
                raise ValueError(f"bad joseki child at node {node_idx}: {child!r}")
            if child <= node_idx:
                raise ValueError(f"joseki child does not follow its parent at node {node_idx}")
            # A frontier edge retains the move without a materialized child.
            if child < len(canonical):
                target = canonical[child]
        kind = str(row.get(candidate_keys["kind"]) or "").strip()
        if kind == "local" and child is not None:
            if not 0 <= drop <= PACKED_LOCAL_DROP_MAX:
                raise ValueError(f"joseki local stone-fraction drop does not fit one byte: {drop!r}")
            local_rows.append((_encode_local_move_code(row.get(candidate_keys["local"])), drop))
            children.append(target)
        elif kind == "tenuki":
            tenuki_drop = drop
            tenuki_retained = child is not None
            tenuki_child = target

    if (tenuki_drop is None) != (node_idx == 0):
        raise ValueError("joseki tenuki presence must be absent only at the root")
    if tenuki_drop is not None and not 0 <= tenuki_drop < (1 << 10):
        raise ValueError(f"bad joseki tenuki drop: {tenuki_drop!r}")
    local_child_count = sum(target is not None for target in children)
    if local_child_count not in (0, len(children)):
        raise ValueError("joseki node has mixed local child presence")
    control = len(local_rows)
    if control > LOCAL_COUNT_MASK:
        raise ValueError(f"bad joseki local child count: {control!r}")
    if aj.thousandths(node.get(node_keys["importance"])) >= CORE_IMPORTANCE_MIN_THOUSANDTHS:
        control |= CORE
    if local_child_count:
        control |= LOCAL_CHILDREN
    if tenuki_retained:
        control |= TENUKI_RETAINED
        children.append(tenuki_child)
        if tenuki_child is not None:
            control |= TENUKI_CHILD
    return CompactNode(control, tenuki_drop, tuple(local_rows), tuple(children))


def _intern_compact_nodes(nodes: list[dict[str, Any]]) -> dict[int, CompactNode]:
    # Children follow their parents. With canonical children, the compact node
    # itself is the signature of the ordered subgraph rooted here.
    representatives: dict[CompactNode, int] = {}
    canonical = [0] * len(nodes)
    interned = {}
    for idx in reversed(range(len(nodes))):
        node = _compact_node(nodes[idx], idx, canonical)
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
    continuations: list[int] = []
    for index, (node_idx, tree_edges) in enumerate(order):
        node_control, tenuki_drop, local_rows, children = compact_by_node[node_idx]
        node_controls.append(node_control)
        has_first_drop = bool(local_rows and local_rows[0][1])
        first_drop_flags.append(has_first_drop)
        tenuki_drops[has_first_drop].append(tenuki_drop or 0)
        previous_drop = 0
        for offset, (move_code, drop) in enumerate(local_rows):
            local_moves.append(move_code)
            if offset or has_first_drop:
                local_drop_deltas.append((drop - previous_drop) & 0xFF)
            previous_drop = drop
        continuation_count = len(children)
        for offset, child in enumerate(children):
            if child is None:
                continue
            target = node_indices[child]
            redirect = not (tree_edges & (1 << offset))
            redirect_flags.append(redirect)
            if redirect:
                # The first postorder leaf is shared widely. Other redirects
                # typically point into a nearby subtree.
                write_uvarint(redirects, index - target if target else 0)
            continuation_count += continuations[target]
        continuations.append(continuation_count)

    out = bytearray()
    out.extend(
        HEADER_STRUCT.pack(
            BUNDLE_MAGIC,
            family_code,
            int(artifact_board_size),
            len(node_controls),
            len(local_moves),
            len(redirect_flags),
            continuations[-1],
            len(local_drop_deltas),
        )
    )
    out.extend(node_controls)
    out.extend(local_moves)
    out.extend(pack_little_endian_bits((flag, 1) for flag in first_drop_flags))
    out.extend(local_drop_deltas)
    # Both kinds of move share a score baseline. Group tenuki drops by leading
    # local score, reading from opposite ends to avoid a separate split offset.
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
        # Reverse candidate order so the first tree child sits just before the parent.
        for offset in range(len(children) - 1, -1, -1):
            child = children[offset]
            if child is not None and child not in indices:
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
