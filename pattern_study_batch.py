#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import math
import signal
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Any

from study.hex_board import position_state
from study import pattern_output_utils as sout
from study.pattern_output_utils import StudyTarget
import pattern_study
from study import raw_nn as nn
from study import runtime


DEFAULT_WORKERS = 2
DEFAULT_CATALOG_PAGE_SIDE = 10


STUDY_TARGETS: tuple[StudyTarget, ...] = (
    StudyTarget(candidate_Δ_max=12, hexworld="https://hexworld.org/board/#21c1,k11"),
    StudyTarget(candidate_Δ_max=12, hexworld="https://hexworld.org/board/#21c1,k11:p"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,k10k11"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,k12l10"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,k12k11l10"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,j13j11l10"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,k11k10k12"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,k11k10l12"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,j12j13k10m10"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,j11j12k12l10"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,j12k13k10l11"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,j11k11j12l10"),
    StudyTarget(candidate_Δ_max=3, hexworld="https://hexworld.org/board/#21c1,j11k10j12k11"),
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run the curated pattern study batch and merge the tile outputs")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--catalog", help="Study catalog in JSON or gzip-compressed JSON")
    ap.add_argument("--delta", type=int, default=None, help="Override candidate delta for all catalog-driven runs")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--reuse-from", type=Path, help="Copy matching tiles from a study with the same model and settings")
    ap.add_argument("--no-png", action="store_true", help="Skip merged eval_maps contact-sheet PNG generation")
    return ap.parse_args(argv)


def _default_out_dir(*, catalog_path: Path | None = None) -> Path:
    if isinstance(catalog_path, Path):
        return catalog_path.parent
    return Path("artifacts") / "study_batch"


def _run_one(
    target: StudyTarget, slug: str, db: sqlite3.Connection, engine: nn.BatchEngine,
) -> tuple[str, str]:
    pattern = sout.reusable_pattern(db, slug)
    if pattern is not None:
        return "reuse", pattern

    spec: dict[str, Any] = {}
    argv = ["--delta", str(target.candidate_Δ_max), f"--hexworld={target.hexworld}"]
    pattern_study.run_study(engine, argv, tile_out=spec)
    sout.save_tile(db, slug, spec)
    return "ok", spec["pattern"]


def _contact_sheet_items(targets: list[StudyTarget], path: Path) -> Iterator[dict[str, Any]]:
    with sout.open_tiles(path) as db:
        for target in targets:
            data = sout.tile_payload(db, target.slug)
            if data is None:
                raise ValueError(f"Missing tile {target.slug} in {path}")
            spec = sout.local_map_spec(data)
            # Swap and pass can change the mover without changing the stone counts.
            spec["to_play"] = position_state(target.hexworld)[3]
            yield {"spec": spec, "title": spec["pattern"]}


def _write_manifest(
    *,
    path: Path,
    targets: tuple[StudyTarget, ...],
    target_source: dict[str, Any],
    targets_ok: int,
    png_pages: list[str],
    page_side: int,
) -> None:
    payload = {
        "target_source": target_source,
        "targets": [{"candidate_Δ_max": int(t.candidate_Δ_max), "hexworld": str(t.hexworld)} for t in targets],
        "targets_total": len(targets),
        "targets_ok": targets_ok,
        "columns": page_side,
        "rows": page_side,
        "png_page_count": int(len(png_pages)),
        "png_pages": png_pages,
    }
    sout.write_batch_json(path, payload)


def _run_targets(targets: tuple[StudyTarget, ...], *, workers: int, database: Path) -> list[StudyTarget]:
    # Give each worker one lazy engine and one connection. Each new tile still
    # owns its evaluator and checkpoints its own raw-NN cache.
    jobs = SimpleQueue()
    for item in enumerate(targets):
        jobs.put(item)
    engines = [nn.BatchEngine() for _ in range(min(workers, len(targets)))]
    stopping = threading.Event()
    completed = [False] * len(targets)

    def run_worker(engine: nn.BatchEngine) -> None:
        # Engines inherit the mask. Let the main thread mark the batch as
        # stopping before a terminal interrupt can close their pipes.
        signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGINT, signal.SIGTERM))
        with closing(engine), sout.open_tiles(database, write=True) as db:
            while not stopping.is_set():
                try:
                    index, target = jobs.get_nowait()
                except Empty:
                    break
                slug = target.slug
                started = time.monotonic()
                try:
                    status, pattern = _run_one(target, slug, db, engine)
                except sqlite3.Error:
                    # Stop the batch if its shared store cannot accept new results.
                    raise
                except Exception as exc:
                    if stopping.is_set():
                        return
                    runtime.log(f"Study failed for {target.hexworld}: {exc}")
                    status, pattern = "fail", ""
                else:
                    completed[index] = True
                if stopping.is_set():
                    return
                elapsed = "" if status == "reuse" else f" runtime={runtime.format_duration(time.monotonic() - started)}"
                runtime.log(f"[{index + 1}/{len(targets)}] {status} {slug} {pattern}{elapsed}".rstrip())

    def interrupt(signum: int, _frame: Any) -> None:
        if not stopping.is_set():
            raise SystemExit(128 + signum)

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                futures = [pool.submit(run_worker, engine) for engine in engines]
                for task in concurrent.futures.as_completed(futures):
                    task.result()
            except BaseException:
                stopping.set()
                for engine in engines:
                    engine.cancel()
                raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return [target for target, ok in zip(targets, completed) if ok]


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    workers = max(1, int(args.workers))
    catalog_path = Path(str(args.catalog)) if args.catalog else None
    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir(catalog_path=catalog_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_catalog_path = out_dir / sout.CATALOG_NAME
    catalog = None
    if catalog_path is not None:
        catalog = sout.load_catalog(catalog_path)
        if args.delta is not None:
            for row in catalog["patterns"]:
                if isinstance(row, dict):
                    row["candidate_Δ_max"] = args.delta
        targets = tuple(sout.catalog_targets(catalog, catalog_path))
        target_source = {"kind": "catalog", "catalog": runtime_catalog_path.name}
    else:
        targets = STUDY_TARGETS
        target_source = {"kind": "manual", "count": len(targets)}
    # An override may replace the input catalog. Prepare the requested cache first.
    database = out_dir / sout.TILE_DATABASE_NAME
    sout.initialize_tiles(database, targets=targets, reuse_from=args.reuse_from)
    if catalog is not None and (args.delta is not None or catalog_path.resolve() != runtime_catalog_path.resolve()):
        sout.write_batch_json(runtime_catalog_path, catalog)
    del catalog
    print(f"Running {len(targets)} study targets with {workers} workers")
    completed = _run_targets(targets, workers=workers, database=database)
    targets_ok = len(completed)
    page_side = DEFAULT_CATALOG_PAGE_SIDE if catalog_path else max(1, math.ceil(math.sqrt(targets_ok)))
    png_pages: list[str] = []
    if targets_ok and not bool(args.no_png):
        png_names = sout.write_local_map_contact_sheet_pages(
            _contact_sheet_items(completed, database),
            out_dir / "eval_maps",
            item_count=targets_ok,
            columns=page_side,
            rows_per_page=page_side,
            suptitle_prefix=f"pattern study batch  total={targets_ok}",
        )
        png_pages = [f"eval_maps/{name}" for name in png_names]
    manifest_path = out_dir / sout.BATCH_MANIFEST_NAME
    _write_manifest(
        path=manifest_path,
        targets=targets,
        target_source=target_source,
        targets_ok=targets_ok,
        png_pages=png_pages,
        page_side=page_side,
    )
    failed = len(targets) - targets_ok

    if png_pages:
        print(str((out_dir / png_pages[0]).resolve()))
    else:
        print(f"Batch completed without merged image; failures={failed} manifest={manifest_path.resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
