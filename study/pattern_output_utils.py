from __future__ import annotations

import json
import math
import re
import sqlite3
import zlib
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from . import artifact_json as aj
from .hex_symmetry import apply_transform_ax
from . import pattern_scoring as scoring
from .pattern_notation import LabeledPattern, canonical_frame, format_pattern, parse_pattern


CATALOG_NAME = "catalog.json.gz"
BATCH_MANIFEST_NAME = "manifest.json.gz"
TILE_DATABASE_NAME = "tiles.sqlite"


def write_batch_json(path: Path, payload: dict[str, Any]) -> None:
    with aj.atomic_writer(path, compresslevel=6) as stream:
        stream.write((json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode("ascii"))


def load_catalog(path: Path) -> dict[str, Any]:
    raw = aj.load(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Catalog must be a JSON object: {path}")
    if not isinstance(raw.get("patterns"), list):
        raise ValueError(f"Catalog missing patterns list: {path}")
    return raw


def _load_matplotlib_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    return plt


def movelist_slug_from_hexworld(hexworld: str) -> str:
    s = str(hexworld or "").strip().lower()
    frag = s.split("#", 1)[1] if "#" in s else s
    movelist = frag.split(",", 1)[1] if "," in frag else frag
    movelist = movelist.replace(":", "_")
    movelist = re.sub(r"[^a-z0-9_]", "", movelist)
    return movelist or "nomoves"


@dataclass(frozen=True, slots=True)
class StudyTarget:
    candidate_Δ_max: int
    hexworld: str

    @property
    def slug(self) -> str:
        # A database key can keep the complete board, cursor and ordered moves.
        fragment = self.hexworld.split("#", 1)[-1]
        return f"d{self.candidate_Δ_max:02d}-{fragment.strip()}"


def catalog_targets(catalog: dict[str, Any], path: Path) -> Iterator[StudyTarget]:
    for row in catalog["patterns"]:
        if not isinstance(row, dict):
            continue
        hexworld = str(row.get("hexworld_21") or "").strip()
        if not hexworld:
            raise ValueError(f"Catalog row missing hexworld_21: {path}")
        delta = row.get("candidate_Δ_max")
        # At distance zero every site is occupied. Catch an unusable override
        # before the batch replaces a catalog that points to completed tiles.
        if not isinstance(delta, int) or delta <= 0:
            raise ValueError(f"Catalog row requires a positive integer candidate_Δ_max: {path}")
        yield StudyTarget(int(delta), hexworld)


def initialize_tiles(
    path: Path, *, targets: Iterable[StudyTarget] = (), reuse_from: Path | None = None,
) -> None:
    # Set up the shared database once, before workers open their own connections.
    with closing(sqlite3.connect(path, uri=True)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS tiles(slug TEXT PRIMARY KEY, payload BLOB NOT NULL)")
        if reuse_from is not None and reuse_from.resolve() != path.parent.resolve():
            # Copy only exact requested inputs. Local results always take precedence.
            source = (reuse_from / TILE_DATABASE_NAME).resolve().as_uri()
            db.execute("ATTACH DATABASE ? AS source", (source + "?mode=ro",))
            db.executemany(
                "INSERT OR IGNORE INTO main.tiles SELECT slug, payload FROM source.tiles WHERE slug = ?",
                ((target.slug,) for target in targets),
            )
            db.commit()


@contextmanager
def open_tiles(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    mode = "rw" if write else "ro"
    uri = f"{path.resolve().as_uri()}?mode={mode}"
    # Commit one complete tile at a time. Never hold a transaction during evaluation.
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
        yield db


def tile_payload(db: sqlite3.Connection, slug: str) -> bytes | None:
    row = db.execute("SELECT payload FROM tiles WHERE slug=?", (slug,)).fetchone()
    return row[0] if row else None


def save_tile(db: sqlite3.Connection, slug: str, spec: dict[str, Any]) -> None:
    payload = zlib.compress(aj.encode_pattern_tile(spec), level=6)
    db.execute("INSERT OR REPLACE INTO tiles VALUES (?, ?)", (slug, payload))


def decode_tile(payload: bytes) -> dict[str, Any]:
    return aj.decode_pattern_tile(zlib.decompress(payload))


def reusable_pattern(db: sqlite3.Connection, slug: str) -> str | None:
    data = tile_payload(db, slug)
    if data is None:
        return None
    try:
        return local_map_spec(data)["pattern"]
    except (zlib.error, ValueError, TypeError, KeyError, IndexError, OverflowError):
        # Discard only malformed data we read, never a concurrent repair.
        db.execute("DELETE FROM tiles WHERE slug=? AND payload=?", (slug, data))
        return None


def _axial_to_xy(col: int, row: int) -> tuple[float, float]:
    x = (col - 1) + 0.5 * (row - 1)
    y = (3.0**0.5 / 2.0) * (row - 1)
    return x, y


def _parse_local_candidate_key(key: str) -> tuple[int, int] | None:
    try:
        q_s, r_s = str(key).split(",", 1)
        return int(q_s), int(r_s)
    except Exception:
        return None


def _abs_point_to_base_rel(col: int, row: int, exp_meta: dict[str, Any] | None) -> tuple[int, int] | None:
    if exp_meta is None:
        return None
    return scoring.base_relative_point((col, row), exp_meta)


def _minimal_square_board_layout(points: list[tuple[int, int]]) -> tuple[int, dict[tuple[int, int], tuple[int, int]]]:
    if not points:
        raise ValueError("board layout requires at least one point")
    min_q = min(q for q, _r in points)
    max_q = max(q for q, _r in points)
    min_r = min(r for _q, r in points)
    max_r = max(r for _q, r in points)
    width = int(max_q - min_q + 1)
    height = int(max_r - min_r + 1)
    board_size = max(width, height)
    shift_q = 1 - min_q + ((board_size - width) // 2)
    shift_r = 1 - min_r + ((board_size - height) // 2)
    mapped = {
        (int(q), int(r)): (int(q + shift_q), int(r + shift_r))
        for q, r in points
    }
    return int(board_size), mapped


def _pattern_points_from_rep(
    *,
    first_rep: Any,
    first_exp_meta: dict[str, Any] | None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    pattern_plus_rel: list[tuple[int, int]] = []
    pattern_minus_rel: list[tuple[int, int]] = []
    for col, row in sorted(set(getattr(first_rep, "plus_abs", ()))):
        rel = _abs_point_to_base_rel(int(col), int(row), first_exp_meta)
        if rel is not None:
            pattern_plus_rel.append(rel)
    for col, row in sorted(set(getattr(first_rep, "minus_abs", ()))):
        rel = _abs_point_to_base_rel(int(col), int(row), first_exp_meta)
        if rel is not None:
            pattern_minus_rel.append(rel)
    return pattern_plus_rel, pattern_minus_rel


def _pattern_points_from_spec(pattern: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    parsed = parse_pattern(pattern)
    if not isinstance(parsed, LabeledPattern):
        raise ValueError("Local map pattern must use labeled notation")
    return list(parsed.plus), list(parsed.minus)


def build_local_map_spec_from_pattern(
    pattern: str,
    *,
    to_play: str = "red",
) -> dict[str, Any]:
    pattern_text = str(pattern or "").strip()
    if not pattern_text:
        raise ValueError("pattern must be non-empty")
    _plus, _minus = _pattern_points_from_spec(pattern_text)
    return {
        "pattern": pattern_text,
        "to_play": str(to_play or "red").strip().lower() or "red",
        "cells": [],
    }


def _canonicalize_labeled_points(
    plus: list[tuple[int, int]],
    minus: list[tuple[int, int]],
) -> tuple[str, tuple[int, int], int]:
    pattern, anchor, transform_id = canonical_frame(LabeledPattern(tuple(plus), tuple(minus)))
    return format_pattern(pattern), anchor, transform_id


def _canonicalize_local_point(
    point: tuple[int, int],
    *,
    transform_id: int,
    anchor: tuple[int, int],
) -> tuple[int, int]:
    q_t, r_t = apply_transform_ax((int(point[0]), int(point[1])), int(transform_id))
    return int(q_t - anchor[0]), int(r_t - anchor[1])


def _build_local_map_spec(
    *,
    first_rep: Any,
    first_exp_meta: dict[str, Any] | None,
    pooled_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not isinstance(first_exp_meta, dict):
        return None

    pattern_plus_rel, pattern_minus_rel = _pattern_points_from_rep(
        first_rep=first_rep,
        first_exp_meta=first_exp_meta,
    )
    pattern_text, canonical_anchor, canonical_transform_id = _canonicalize_labeled_points(
        pattern_plus_rel,
        pattern_minus_rel,
    )

    local_cells: list[dict[str, Any]] = []
    tenuki_cells: list[dict[str, Any]] = []
    for prow in pooled_rows:
        key = str(prow.get("candidate_key_local") or "")
        if not key or key == "pass_proxy":
            continue
        base = {
            "kind": ("tenuki" if key == "tenuki" else "local"),
            "key": key,
            "stone_fraction": float(prow.get("mean_stone_fraction") or 0.0),
            "rank": int(prow.get("rank") or 0),
        }
        if key == "tenuki":
            tenuki_cells.append(base)
            continue
        rel = _parse_local_candidate_key(key)
        if rel is None:
            continue
        rel_can = _canonicalize_local_point(
            rel,
            transform_id=canonical_transform_id,
            anchor=canonical_anchor,
        )
        local_cells.append({**base, "local_rel": [int(rel_can[0]), int(rel_can[1])]})

    basis_points = list(pattern_plus_rel) + list(pattern_minus_rel) + [
        (int(cell["local_rel"][0]), int(cell["local_rel"][1])) for cell in local_cells
    ]
    if not basis_points:
        return None
    cells = sorted(
        local_cells + tenuki_cells,
        key=lambda row: (int(row.get("rank") or 0), str(row.get("key") or "")),
    )
    return {
        "pattern": pattern_text,
        "to_play": str(getattr(first_rep, "to_play_at_cursor", "") or ""),
        "cells": cells,
    }


def local_map_spec(payload: bytes) -> dict[str, Any]:
    raw = decode_tile(payload)
    tile_keys = aj.PATTERN_TILE_KEYS
    cell_keys = aj.PATTERN_CELL_KEYS
    pattern = str(raw.get(tile_keys["pattern"]) or "")
    parsed = parse_pattern(pattern)
    if not isinstance(parsed, LabeledPattern):
        raise ValueError(f"Expected a labeled pattern: {pattern!r}")
    cells: list[dict[str, Any]] = []
    for rank, row in enumerate(raw.get(tile_keys["cells"]) or [], start=1):
        local = row.get(cell_keys["local_rel"])
        cell: dict[str, Any] = {
            "kind": "local" if local is not None else "tenuki",
            "stone_fraction": float(row[cell_keys["stone_fraction"]]),
            "rank": rank,
        }
        if local is not None:
            cell["local_rel"] = [int(local[0]), int(local[1])]
        cells.append(cell)
    return {
        "pattern": pattern,
        "cells": cells,
    }


def _local_map_title_color(spec: dict[str, Any]) -> Any:
    to_play = str(spec.get("to_play") or "").strip().lower()
    if to_play == "red":
        return (220 / 255.0, 60 / 255.0, 60 / 255.0)
    if to_play == "blue":
        return (40 / 255.0, 100 / 255.0, 220 / 255.0)
    return "#111111"


def _draw_local_map_spec(
    ax: Any,
    spec: dict[str, Any],
    *,
    title: str | None = None,
    footer: str | None = None,
    show_cell_text: bool = True,
    cell_text_fontsize: float = 6.5,
    tenuki_text_fontsize: float = 6.0,
) -> bool:
    try:
        from matplotlib.collections import PolyCollection
        from matplotlib.patches import Polygon
    except Exception:
        return False
    pattern_text = str(spec.get("pattern") or "").strip()
    if not pattern_text:
        return False
    red, blue = _pattern_points_from_spec(pattern_text)
    if str(spec.get("to_play") or "").strip().lower() == "blue":
        red, blue = blue, red
    rows = spec.get("cells") or []
    candidates = [
        (tuple(map(int, row["local_rel"])), float(row["stone_fraction"]))
        for row in rows
        if isinstance(row, dict) and row.get("kind") == "local" and isinstance(row.get("local_rel"), list)
    ]
    tenuki = next((row for row in rows if isinstance(row, dict) and row.get("kind") == "tenuki"), None)
    basis_points = red + blue + [point for point, _ in candidates]
    if not basis_points:
        return False
    board_size, mapped = _minimal_square_board_layout(basis_points)

    # Keep labels readable on small boards and shrink them on larger ones.
    size_scale = (3.0 / float(board_size)) ** 0.5 if board_size > 0 else 1.0
    cell_text_fontsize_eff = max(4.2, min(float(cell_text_fontsize), float(cell_text_fontsize) * size_scale))
    tenuki_text_fontsize_eff = max(4.0, min(float(tenuki_text_fontsize), float(tenuki_text_fontsize) * size_scale))

    RED = (220 / 255.0, 60 / 255.0, 60 / 255.0)
    BLUE = (40 / 255.0, 100 / 255.0, 220 / 255.0)
    OFF_WHITE = (246 / 255.0, 241 / 255.0, 232 / 255.0)
    GRID_EDGE = (182 / 255.0, 182 / 255.0, 182 / 255.0)
    CANDIDATE_LOW = (244 / 255.0, 232 / 255.0, 250 / 255.0)
    CANDIDATE_HIGH = (170 / 255.0, 125 / 255.0, 210 / 255.0)

    def candidate_color(value: float) -> tuple[float, ...]:
        t = max(0.0, min(1.0, value)) ** 0.9
        return tuple(a + (b - a) * t for a, b in zip(CANDIDATE_LOW, CANDIDATE_HIGH))

    radius = 1.0 / math.sqrt(3.0)
    corners = [
        (radius * math.cos(angle), radius * math.sin(angle))
        for angle in map(math.radians, (90, 30, -30, -90, -150, 150))
    ]

    def vertices(cx: float, cy: float) -> list[tuple[float, float]]:
        return [(cx + dx, cy + dy) for dx, dy in corners]

    centers = {
        (col, row): _axial_to_xy(col, row)
        for row in range(1, board_size + 1)
        for col in range(1, board_size + 1)
    }
    grid = {cell: vertices(*center) for cell, center in centers.items()}
    # Agg renders singleton collections as markers with different edge pixels.
    if len(grid) == 1:
        ax.add_patch(Polygon(grid[1, 1], facecolor=OFF_WHITE, edgecolor=GRID_EDGE, linewidth=0.55, zorder=1))
    else:
        ax.add_collection(
            PolyCollection(
                list(grid.values()), facecolors=OFF_WHITE, edgecolors=GRID_EDGE,
                linewidths=0.55, joinstyle="miter", zorder=1,
            ),
            autolim=False,
        )

    def fill(points: Iterable[tuple[int, int]], colors: Any, zorder: int) -> None:
        ax.add_collection(
            PolyCollection(
                [grid[mapped[p]] for p in points], facecolors=colors,
                edgecolors="none", linewidths=0.0, zorder=zorder,
            ),
            autolim=False,
        )

    if candidates:
        fill((p for p, _ in candidates), [candidate_color(value) for _, value in candidates], 2)
    if red:
        fill(red, RED, 3)
    if blue:
        fill(blue, BLUE, 3)

    if show_cell_text:
        for point, value in candidates:
            ax.text(
                *centers[mapped[point]], f"{100.0 * value:.1f}", ha="center", va="center",
                fontsize=cell_text_fontsize_eff, color="#111111", zorder=4,
            )

    bounds = list(centers.values())
    if tenuki is not None:
        tx, ty = _axial_to_xy(-1, (board_size + 1) // 2)
        value = float(tenuki["stone_fraction"])
        ax.add_patch(
            Polygon(
                vertices(tx, ty), facecolor=candidate_color(value),
                edgecolor=GRID_EDGE, linewidth=0.7, zorder=2,
            )
        )
        if show_cell_text:
            ax.text(
                tx, ty, f"{100.0 * value:.1f}", ha="center", va="center",
                fontsize=tenuki_text_fontsize_eff, color="#111111", zorder=4,
            )
        bounds.append((tx, ty))

    if title:
        ax.text(
            0.5,
            1.02,
            str(title),
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=_local_map_title_color(spec),
            transform=ax.transAxes,
        )
    if footer:
        ax.text(0.5, -0.10, str(footer), ha="center", va="top", fontsize=6.5, transform=ax.transAxes)

    xs, ys = zip(*bounds)
    min_x, max_x = min(xs) - 0.95, max(xs) + 0.95
    min_y, max_y = min(ys) - 0.95, max(ys) + 0.95
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(max_y, min_y)
    ax.set_aspect("equal")
    ax.axis("off")
    return True


def write_local_map_contact_sheet(
    items: list[dict[str, Any]],
    out_path: Path,
    *,
    columns: int = 4,
    suptitle: str | None = None,
) -> bool:
    if not items:
        return False
    plt = _load_matplotlib_pyplot()
    if plt is None:
        return False

    cols = max(1, int(columns))
    rows = max(1, int(math.ceil(len(items) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.2))
    if hasattr(axes, "ravel"):
        axes_list = list(axes.ravel())
    else:
        axes_list = [axes]
    for ax in axes_list:
        ax.set_axis_off()
        ax.set_aspect("equal")

    for ax, item in zip(axes_list, items):
        spec = item.get("spec")
        if not isinstance(spec, dict):
            ax.set_visible(False)
            continue
        _draw_local_map_spec(
            ax,
            spec,
            title=str(item.get("title") or ""),
            footer=str(item.get("footer") or ""),
        )

    for ax in axes_list[len(items) :]:
        ax.set_visible(False)

    if suptitle:
        fig.suptitle(str(suptitle), fontsize=14, y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return True


def write_local_map_contact_sheet_pages(
    items: Iterable[dict[str, Any]],
    out_dir: Path,
    *,
    item_count: int,
    columns: int,
    rows_per_page: int,
    suptitle_prefix: str | None = None,
) -> list[str]:
    if not item_count:
        return []
    cols = max(1, int(columns))
    page_rows = max(1, int(rows_per_page))
    per_page = cols * page_rows
    page_count = (item_count + per_page - 1) // per_page
    remaining = iter(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    page_names: list[str] = []
    for page_index in range(page_count):
        page_name = f"{page_index + 1:03d}.png"
        suptitle = None
        if suptitle_prefix:
            suptitle = f"{suptitle_prefix}  page={page_index + 1}/{page_count}"
        ok = write_local_map_contact_sheet(
            list(islice(remaining, per_page)),
            out_dir / page_name,
            columns=cols,
            suptitle=suptitle,
        )
        if not ok:
            return []
        page_names.append(page_name)
    return page_names


def _write_local_pooled_map_artifacts(
    *,
    out_dir: Path,
    first_rep: Any,
    first_exp_meta: dict[str, Any] | None,
    pooled_rows: list[dict[str, Any]],
    file_suffix: str = "",
    output_png_name: str | None = None,
) -> dict[str, str]:
    spec = _build_local_map_spec(
        first_rep=first_rep,
        first_exp_meta=first_exp_meta,
        pooled_rows=pooled_rows,
    )
    if not isinstance(first_exp_meta, dict) or not isinstance(spec, dict):
        return {}
    plt = _load_matplotlib_pyplot()
    if plt is None:
        return {}

    suffix = str(file_suffix or "")
    png_path = out_dir / (str(output_png_name) if output_png_name else f"pooled_map{suffix}.png")
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern_plus_rel, pattern_minus_rel = _pattern_points_from_spec(str(spec["pattern"]))
    local_candidates = [
        cell
        for cell in list(spec.get("cells") or [])
        if isinstance(cell, dict) and str(cell.get("kind") or "") == "local" and isinstance(cell.get("local_rel"), list)
    ]
    board_size, _mapped = _minimal_square_board_layout(
        list(pattern_plus_rel) + list(pattern_minus_rel) + [
            tuple(int(x) for x in cell["local_rel"]) for cell in local_candidates
        ]
    )
    fig_w = max(5.0, 0.9 * board_size + 1.8)
    fig_h = max(4.0, 0.85 * board_size + 1.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor((246 / 255.0, 241 / 255.0, 232 / 255.0))
    ax.set_facecolor((246 / 255.0, 241 / 255.0, 232 / 255.0))
    if not _draw_local_map_spec(ax, spec):
        plt.close(fig)
        return {}
    fig.tight_layout(pad=0.2)
    fig.savefig(png_path, dpi=360, bbox_inches="tight")
    plt.close(fig)
    return {"png": png_path.name}


def _write_scored_outputs(
    *,
    out_dir: Path,
    first_rep: Any,
    first_exp_meta: dict[str, Any] | None,
    summary_rows: list[dict[str, Any]],
    total_representatives: int,
    file_suffix: str = "",
    value_field: str = "stone_fraction",
    save_json: bool = True,
    output_png_name: str | None = None,
) -> dict[str, Any]:
    suffix = str(file_suffix or "")
    pooled_rows = scoring.pool_candidates(
        summary_rows,
        total_representatives=total_representatives,
        value_field=value_field,
    )
    pooled_map_artifacts = _write_local_pooled_map_artifacts(
        out_dir=out_dir,
        first_rep=first_rep,
        first_exp_meta=first_exp_meta,
        pooled_rows=pooled_rows,
        file_suffix=suffix,
        output_png_name=output_png_name,
    )
    out: dict[str, Any] = {
        "file_suffix": suffix,
        "pooled_candidates_count": len(pooled_rows),
        "pooled_map_artifacts": pooled_map_artifacts,
    }
    if save_json:
        pooled_json = out_dir / f"pooled_candidates{suffix}.json"
        scoring.write_pooled_candidates_json(pooled_json, pooled_rows)
        out["pooled_candidates_json"] = pooled_json.name
    return out
