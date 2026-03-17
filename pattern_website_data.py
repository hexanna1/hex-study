from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import batched, chain, groupby
from pathlib import Path
from typing import Any

from study import artifact_json as aj
from study.metric_grid import metric_grids
from study.native_tools import compile_cpp
from study.local_pattern_cell_rules import captured_cells, dead_cells
from study import pattern_output_utils as sout
from study.pattern_notation import LabeledPattern, canonicalize, format_pattern, parse_pattern
from study.website_bundle_utils import (
    PACKED_OPTIONAL_U10_NULL,
    process_map,
    write_gzip_bundle,
)

PACKED_DEAD_CELL = 1001
PACKED_CAPTURED_CELL = 1002
PACKED_KEY_COORD_MIN = -8
PACKED_KEY_COORD_MAX = 7
ENCODER_INPUT_HEADER_STRUCT = struct.Struct("<3sII")
ENCODER_INPUT_CELL_STRUCT = struct.Struct("<bbH")
ENCODER_INPUT_MAGIC = b"HPI"
PARALLEL_TILE_COUNT_MIN = 1_000


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _default_out_dir() -> Path:
    return _repo_root() / "docs" / "data"


@dataclass(frozen=True, slots=True)
class CatalogTile:
    database: Path
    slug: str
    source_span: int


@dataclass(frozen=True, slots=True)
class WebsitePatternLayer:
    id: str
    min_moves: int
    max_moves: int


WEBSITE_PATTERN_LAYERS = (
    WebsitePatternLayer("base", 1, 5),
    WebsitePatternLayer("m6", 6, 6),
)


def _default_artifacts_roots() -> tuple[Path, ...]:
    root = _repo_root() / "artifacts"
    return (
        root / "patterns_m5_d4_span16",
        root / "patterns_m6_d4_span13",
    )


def _as_artifacts_roots(artifacts_roots: Iterable[Path]) -> tuple[Path, ...]:
    roots = tuple(Path(root) for root in artifacts_roots)
    if not roots:
        raise ValueError("At least one artifacts root is required")
    return roots


def _catalog_tiles(artifacts_root: Path) -> list[CatalogTile]:
    catalog_path = artifacts_root / sout.CATALOG_NAME
    if not catalog_path.exists():
        raise ValueError(f"Missing required {sout.CATALOG_NAME}: {catalog_path}")
    catalog = sout.load_catalog(catalog_path)
    source_span = catalog["max_pair_delta"]
    database = artifacts_root / sout.TILE_DATABASE_NAME
    available = set()
    if database.exists():
        with sout.open_tiles(database) as db:
            available = {slug for slug, in db.execute("SELECT slug FROM tiles")}
    slugs = (target.slug for target in sout.catalog_targets(catalog, catalog_path))
    tiles = []
    missing = 0
    for slug in slugs:
        if slug in available:
            tiles.append(CatalogTile(database, slug, source_span))
        else:
            missing += 1
    if missing:
        print(f"Packing a partial catalog from {artifacts_root.name} "
              f"({len(tiles):,} completed, {missing:,} missing).", file=sys.stderr)
    return tiles


def _move_count(pattern: LabeledPattern) -> int:
    diff = len(pattern.minus) - len(pattern.plus)
    if not -1 <= diff <= 2:
        raise ValueError(f"Unsupported labeled family for red-first play with at most one tenuki: {pattern!r}")
    return len(pattern.plus) + len(pattern.minus) + (diff in {-1, 2})


def _layer_for_pattern(pattern: LabeledPattern) -> str:
    move_count = _move_count(pattern)
    for layer in WEBSITE_PATTERN_LAYERS:
        if layer.min_moves <= move_count <= layer.max_moves:
            return layer.id
    raise ValueError(f"Pattern {pattern!r} has no website layer for {move_count} moves")


def _pack_key_coord(q: int, r: int) -> int:
    if (
        q < 0
        or q > PACKED_KEY_COORD_MAX
        or r < PACKED_KEY_COORD_MIN
        or r > PACKED_KEY_COORD_MAX
    ):
        raise ValueError(f"Pattern key coordinate out of packed range: {q!r},{r!r}")
    return q | ((r - PACKED_KEY_COORD_MIN) << 3)


def _pack_row(
    pattern: LabeledPattern, cells: list[tuple[int, int, int]], tenuki: int | None = None,
) -> bytes:
    plus_count, minus_count = len(pattern.plus), len(pattern.minus)
    if plus_count > 15 or minus_count > 15:
        raise ValueError(f"Pattern key has too many stones for binary bundle: {pattern!r}")
    out = bytearray([1 + plus_count + minus_count, plus_count | (minus_count << 4)])
    out.extend(_pack_key_coord(*point) for point in pattern.plus + pattern.minus)
    out.append(_move_count(pattern) <= 4)
    out.extend(struct.pack("<HH", PACKED_OPTIONAL_U10_NULL if tenuki is None else tenuki, len(cells)))
    pack = ENCODER_INPUT_CELL_STRUCT.pack
    for q, r, value in cells:
        out.extend(pack(q, r, value))
    return bytes(out)


def _pack_tile(tile: dict[str, Any], pattern: LabeledPattern) -> bytes:
    value_key = aj.PATTERN_CELL_KEYS["stone_fraction"]
    local_key = aj.PATTERN_CELL_KEYS["local_rel"]
    dead = dead_cells(pattern.plus, pattern.minus)
    captured = captured_cells(pattern.plus, pattern.minus)
    cells = []
    tenuki = None
    for cell in tile[aj.PATTERN_TILE_KEYS["cells"]]:
        local = cell.get(local_key)
        if local is None:
            tenuki = aj.encode_thousandths(cell[value_key], clamp=True)
            continue
        if dead and tuple(local) in dead:
            value = PACKED_DEAD_CELL
        elif captured and tuple(local) in captured:
            value = PACKED_CAPTURED_CELL
        else:
            value = aj.encode_thousandths(cell[value_key], clamp=True)
        cells.append((local[0], local[1], value))
    return _pack_row(pattern, cells, tenuki)


@dataclass(frozen=True, slots=True)
class PackedTile:
    layer_id: str
    row: bytes
    source_span: int


def _read_pattern_tiles(
    tiles: Iterable[CatalogTile],
) -> Iterator[tuple[CatalogTile, str, PackedTile]]:
    for path, group in groupby(tiles, key=lambda tile: tile.database):
        with sout.open_tiles(path) as db:
            for tile in group:
                data = sout.tile_payload(db, tile.slug)
                if data is None:
                    continue
                spec = sout.decode_tile(data)
                pattern = spec[aj.PATTERN_TILE_KEYS["pattern"]]
                parsed = parse_pattern(pattern)
                if not isinstance(parsed, LabeledPattern):
                    raise ValueError("Pattern website data requires labeled pattern notation")
                if format_pattern(canonicalize(parsed)) != pattern:
                    raise ValueError(f"Tile pattern is not canonical labeled notation: {pattern!r}")
                # Packing here avoids transferring millions of Python objects between workers.
                yield tile, pattern, PackedTile(_layer_for_pattern(parsed), _pack_tile(spec, parsed), tile.source_span)


def _read_pattern_tile_chunk(
    tiles: tuple[CatalogTile, ...],
) -> list[tuple[CatalogTile, str, PackedTile]]:
    return list(_read_pattern_tiles(tiles))


def _collect_tiles(
    *,
    artifacts_roots: Iterable[Path],
    workers: int = os.cpu_count() or 1,
) -> dict[str, PackedTile]:
    if int(workers) < 1:
        raise ValueError("workers must be positive")
    entries: dict[str, PackedTile] = {}
    tiles: list[CatalogTile] = []
    for artifacts_root in _as_artifacts_roots(artifacts_roots):
        tiles.extend(_catalog_tiles(artifacts_root))
    if int(workers) > 1 and len(tiles) >= PARALLEL_TILE_COUNT_MIN:
        worker_count = min(len(tiles), int(workers))
        chunk_size = (len(tiles) + worker_count - 1) // worker_count
        chunks = batched(tiles, chunk_size)
        loaded_tiles = chain.from_iterable(process_map(_read_pattern_tile_chunk, chunks, workers=worker_count))
    else:
        loaded_tiles = _read_pattern_tiles(tiles)
    for tile, pattern, packed in loaded_tiles:
        existing = entries.get(pattern)
        if existing is None or packed.source_span > existing.source_span:
            entries[pattern] = packed
        elif packed.source_span == existing.source_span and existing.row != packed.row:
            rel_path = os.path.relpath(tile.database, _repo_root())
            raise ValueError(f"Conflicting tile specs for pattern {pattern!r}: {rel_path}#{tile.slug}")
    return entries


def _build_pattern_bundle(rows: list[bytes], corpus_count: int) -> bytes:
    header = ENCODER_INPUT_HEADER_STRUCT.pack(ENCODER_INPUT_MAGIC, len(rows), corpus_count)
    tables = [nearest + struct.pack("<174H", *levels) for levels, nearest in metric_grids(153, 69)]
    proc = subprocess.run(
        [str(compile_cpp("pattern_bundle_encode.cpp"))],
        input=b"".join([header, *tables, *rows]),
        capture_output=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        suffix = f": {detail[-1]}" if detail else ""
        raise ValueError(f"Pattern bundle encoding failed{suffix}")
    return proc.stdout


def write_layered_pattern_index(
    *,
    artifacts_roots: Iterable[Path],
    out_dir: Path,
    workers: int = os.cpu_count() or 1,
) -> None:
    entries = _collect_tiles(artifacts_roots=artifacts_roots, workers=workers)
    layers = {layer.id: [] for layer in WEBSITE_PATTERN_LAYERS}
    for tile in entries.values():
        layers[tile.layer_id].append(tile.row)
    layer_bundles = {layer_id: _build_pattern_bundle(rows, len(entries)) for layer_id, rows in layers.items()}
    for layer_id, bundle in layer_bundles.items():
        write_gzip_bundle(out_dir / f"pattern_index_{layer_id}.bin.gz", bundle)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build layered binary bundles for the pattern website")
    ap.add_argument("--out-dir", type=Path, default=_default_out_dir())
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    if int(args.workers) < 1:
        ap.error("--workers must be positive")
    return args


def main() -> int:
    args = _parse_args()
    write_layered_pattern_index(
        artifacts_roots=_default_artifacts_roots(),
        out_dir=args.out_dir,
        workers=int(args.workers),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
