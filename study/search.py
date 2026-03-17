"""Cached evaluations and batch transport for the native study search."""

from __future__ import annotations

import fcntl
import os
import sqlite3
import subprocess
import time
from array import array
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from itertools import batched
from pathlib import Path
from typing import Any

from study import hex_board as hb
from study import raw_nn as nn
from study import runtime


def _connected(position: str, ply: int, size: int) -> bool:
    if ply < 2 * size - 1:
        return False
    _, red, blue, _ = hb.serialized_position_state(position)
    stones = red if ply % 2 else {(y, x) for x, y in blue}
    path = [point for point in stones if point[1] == 1]
    stones.difference_update(path)
    for x, y in path:
        if y == size:
            return True
        for point in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1), (x - 1, y + 1), (x + 1, y - 1)):
            if point in stones:
                stones.remove(point)
                path.append(point)
    return False


def _uvarint(value: int) -> bytes:
    out = bytearray()
    while value >= 128:
        out.append(128 | (value & 127))
        value >>= 7
    out.append(value)
    return bytes(out)


_SMALL_VARINTS = tuple(map(_uvarint, range(256)))


class ProbeCodec:
    def __init__(self, size: int):
        cells = [hb.point_to_cell(x, y) for x in range(1, size + 1) for y in range(1, size + 1)]
        bits = (size * size).bit_length()
        self.codes = {m: format(i, f"0{bits}b") for i, m in enumerate([*cells, "pass"])}
        self.codes[":p"] = self.codes["pass"]

    def pack(self, moves: Iterable[str]) -> bytes:
        bits = "".join(map(self.codes.__getitem__, moves))
        return int(bits, 2).to_bytes((len(bits) + 7) // 8, "big")

    def key(self, position: str) -> bytes:
        # Keep the length so leading zero cells and byte padding cannot alias.
        moves = hb.SERIALIZED_MOVE_RE.findall(position, position.index(",") + 1)
        count = len(moves)
        length = _SMALL_VARINTS[count] if count < 256 else _uvarint(count)
        return length + self.pack(moves)

    @staticmethod
    def winrate(payload: bytes) -> float:
        return int.from_bytes(payload[:3], "little") / 1_000_000

    def encode(self, row: dict[str, Any]) -> bytes:
        # search.h reads the winrate, move count, packed cells, then
        # (distance, drop) pairs for nonzero prior differences in millionths.
        policy = row["m"]
        data = bytearray(round(row["r"] * 1_000_000).to_bytes(3, "little"))
        data.extend(len(policy).to_bytes(2, "little"))
        data.extend(self.pack(move for move, _ in policy))
        last = -1
        previous = None
        for i, (_, prior) in enumerate(policy):
            value = round(prior * 1_000_000)
            drop = value if previous is None else previous - value
            previous = value
            if drop:
                gap = i - last
                data.extend(_SMALL_VARINTS[gap] if gap < 256 else _uvarint(gap))
                data.extend(_SMALL_VARINTS[drop] if drop < 256 else _uvarint(drop))
                last = i
        return bytes(data)


class Evaluator:
    def __init__(self, db: sqlite3.Connection, engine: nn.BatchEngine, size: int, width: int):
        self.db = db
        self.cursor = db.cursor()
        self.engine = engine
        self.size = size
        self.codec = ProbeCodec(size)
        self.width = width
        self.used = array("q")
        db.execute("PRAGMA journal_mode = WAL")
        db.execute("PRAGMA synchronous = NORMAL")
        db.execute("PRAGMA cache_size = -8192")
        db.execute("CREATE TABLE IF NOT EXISTS probes (id INTEGER PRIMARY KEY, position BLOB UNIQUE, payload BLOB)")
        db.execute("CREATE TABLE IF NOT EXISTS published_run (id INTEGER PRIMARY KEY)")

    def lookup(self, key: bytes) -> tuple[int, bytes] | None:
        return self.cursor.execute("SELECT id, payload FROM probes WHERE position = ?", (key,)).fetchone()

    def evaluate(self, positions: list[str]) -> tuple[dict[str, bytes], set[str]]:
        # Reuse one SQLite snapshot across cache hits. The next write of
        # new probes or the published IDs closes the transaction.
        if not self.db.in_transaction:
            self.db.execute("BEGIN")
        rows = {}
        missing = {}
        for position in positions:
            key = self.codec.key(position)
            record = self.lookup(key)
            if record is None:
                missing[position] = key
            else:
                self.used.append(record[0])
                rows[position] = record[1]
        hits = set(rows)
        for batch in batched(missing, self.width):
            fetched = self.engine.evaluate(position_inputs=list(batch), board_size=self.size)
            with self.db:
                for position in batch:
                    payload = self.codec.encode(fetched[position])
                    rows[position] = payload
                    cursor = self.db.execute(
                        "INSERT INTO probes(position, payload) VALUES (?, ?)",
                        (missing[position], payload),
                    )
                    self.used.append(cursor.lastrowid)
        return rows, hits

    def mark_published(self) -> None:
        with self.db:
            self.db.execute("DELETE FROM published_run")
            self.db.executemany("INSERT INTO published_run VALUES (?)", ((i,) for i in self.used))


def _prune_cache(db: sqlite3.Connection, path: Path) -> None:
    if not db.execute("SELECT 1 FROM published_run LIMIT 1").fetchone():
        raise ValueError("No completed study to prune against")
    before = db.execute("SELECT count(*) FROM probes").fetchone()[0]
    after = db.execute("SELECT count(*) FROM published_run").fetchone()[0]
    if before == after:
        print(f"{path} already contains just the {after} probes used in the last build")
        return
    with db:
        db.execute("DELETE FROM probes WHERE id NOT IN (SELECT id FROM published_run)")
    db.execute("VACUUM")
    print(f"{path} {before}->{after}")


@contextmanager
def evaluator(cache_path: Path, size: int, width: int, prune: bool) -> Iterator[Evaluator | None]:
    if prune and not cache_path.is_file():
        raise ValueError(f"No study cache at {cache_path}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HEXWIKI_RAW_NN_WORKERS", str(width))
    with cache_path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Study cache already in use: {cache_path}") from None
        with closing(sqlite3.connect(cache_path)) as db, closing(nn.BatchEngine()) as engine:
            study = Evaluator(db, engine, size, width)
            if prune:
                _prune_cache(db, cache_path)
                yield None
            else:
                yield study


def run(
    proc: subprocess.Popen[str], evaluator: Evaluator, target: int, initial_count: int = 0,
    *, initial_hits: int = 0, family: str | None = None,
) -> int:
    """Serve batches until the native search begins publishing its results."""
    size = evaluator.size
    last = time.monotonic()
    cached = initial_hits
    count = total = initial_count

    label = f"{family}{size}" if family else str(size)
    ready = 0
    next_report = 1_000

    def report(status: str = "") -> None:
        nonlocal last
        now = time.monotonic()
        if family:
            status += f" public={min(ready, target)}/{target}"
        runtime.log(f"[{label}]{status} cache={cached}/{total} elapsed={runtime.format_duration(now - last)}")
        last = now

    while True:
        proc.stdin.flush()
        batch = {}
        for line in iter(proc.stdout.readline, "\n"):
            if not line:
                raise RuntimeError("Study search ended unexpectedly")
            if line.startswith("+"):
                # Only report newly crossed milestones. Rescoring can also
                # make previously eligible positions drop out of the study.
                ready = int(line[1:])
                continue
            if line.startswith("?"):
                # Reload the full policy without charging a second visit.
                _, payload = evaluator.lookup(evaluator.codec.key(line[1:].strip()))
                proc.stdin.write(payload.hex() + "\n")
                proc.stdin.flush()
                continue
            ply, position = line.rstrip().split()
            batch[position] = int(ply)
        if not batch:
            break
        if ready >= next_report:
            report()
            next_report = (ready // 1_000 + 1) * 1_000
        live = [p for p, ply in batch.items() if not _connected(p, ply, size)]
        rows, hits = evaluator.evaluate(live)
        cached += len(hits)
        total += len(live)
        proc.stdin.write("".join(rows.get(p, b"").hex() + "\n" for p in batch))
        count += len(batch)
        if not family and count < target and (count - len(batch)) // 10000 < count // 10000:
            report()
    report(" lines exhausted" if family and ready < target else " searched")
    return count
