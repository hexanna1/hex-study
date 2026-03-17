from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
import threading
from itertools import batched
from pathlib import Path
from typing import Any, TextIO

from . import artifact_json as aj
from . import hex_board as hb


def load_cache(path: Path) -> dict[str, Any]:
    return aj.load(path) if path.exists() else {}


def save_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        merged = load_cache(path)
        for key, value in cache.items():
            # Child winrates must never erase a persisted root policy.
            if not isinstance(merged.get(key), dict) or isinstance(value, dict):
                merged[key] = value
        _write_cache(path, merged)


def _write_cache(path: Path, cache: dict[str, Any]) -> None:
    with aj.atomic_writer(path) as stream:
        stream.write(b"{")
        for index, keys in enumerate(batched(sorted(cache), 2048)):
            if index:
                stream.write(b",")
            stream.write(aj.compact_json({key: cache[key] for key in keys})[1:-1])
        stream.write(b"}\n")


def batch_command(*, board_size: int) -> list[str]:
    home = Path.home()
    katago = Path(os.environ.get("HEXWIKI_KATAGO", home / "katahex" / "build-engine-42" / "katago")).expanduser()
    config = Path(os.environ.get("HEXWIKI_KATAGO_CONFIG", home / "lizzieyzy" / "engine.cfg")).expanduser()
    model = Path(os.environ.get("HEXWIKI_KATAGO_MODEL", home / "lizzieyzy" / "weights" / "hex27x3.bin.gz")).expanduser()
    workers = int(os.environ.get("HEXWIKI_RAW_NN_WORKERS", "128"))
    return [
        str(katago),
        "batchrawnn",
        "-config",
        str(config),
        "-model",
        str(model),
        "-board-size",
        str(int(board_size)),
        "-workers",
        str(workers),
        "-stream",
    ]


def position_request(position: str) -> dict[str, Any]:
    size, tokens = hb.serialized_moves(position)
    moves = [
        ["W" if i % 2 else "B", "pass" if move == ":p" else move]
        for i, move in enumerate(tokens)
    ]
    return {"id": position, "boardSize": size, "moves": moves}


_ENGINE_BANNER = re.compile(
    r"(?:\d{4}-\S+ \S+: )?(?:"
    r"nnRandSeed\d+ = .*|After dedups: nnModelFile\d+ = .*|"
    r"Initializing neural net buffer to be size .*|GPU -?\d+ finishing, processed .*|"
    r"Metal backend: direct (?:CNN|transformer) enabled|Native Metal: \S+)"
)


def _relay_diagnostics(stream: TextIO) -> None:
    for line in stream:
        if line.strip() and not _ENGINE_BANNER.fullmatch(line.rstrip()):
            sys.stderr.write(line)


class BatchEngine:
    def __init__(self) -> None:
        self._process: subprocess.Popen[str] | None = None
        self._diagnostics: threading.Thread
        self._board_size: int | None = None
        self._lock = threading.Lock()
        self._cancelled = False

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._process is not None:
                self._process.kill()

    def close(self) -> None:
        proc = self._process
        if proc is not None:
            try:
                # Keep the process available to cancel() while waiting for exit.
                with proc:
                    proc.stdin.close()
                    proc.stdout.close()
                    self._diagnostics.join()
            finally:
                self._process = None
            if proc.returncode and not self._cancelled:
                raise RuntimeError(f"Native raw-NN batch exited with status {proc.returncode}")

    def _start(self, board_size: int) -> subprocess.Popen[str]:
        if self._board_size != board_size:
            self.close()
        with self._lock:
            if self._cancelled:
                raise InterruptedError("Batch cancelled")
            if self._process is None:
                self._process = subprocess.Popen(
                    batch_command(board_size=board_size),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                self._process.stderr.reconfigure(errors="replace")
                self._diagnostics = threading.Thread(
                    target=_relay_diagnostics, args=(self._process.stderr,), daemon=True,
                )
                self._diagnostics.start()
                self._board_size = board_size
            return self._process

    def evaluate(
        self, *, position_inputs: list[str], board_size: int, include_policy: bool = True,
    ) -> dict[str, dict[str, Any]]:
        positions = [p.strip() for p in position_inputs if p.strip()]
        if not positions:
            return {}
        # A blank line ends the batch. Replies follow request order.
        request = "".join(json.dumps(position_request(p)) + "\n" for p in positions)
        proc = self._start(board_size)
        try:
            proc.stdin.write(request + "\n")
            proc.stdin.flush()
            records = {}
            for i in range(len(positions)):
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"Native raw-NN batch ended after {i} of {len(positions)} positions")
                if not include_policy:
                    line = re.sub(r',"policy":\{[^}]*\}', "", line, count=1)
                payload = json.loads(line)
                if "error" in payload:
                    raise ValueError(f"Native raw-NN evaluation failed: {payload['error']}")
                record = {"r": payload["winrate"]}
                if include_policy:
                    policy = payload["policy"]
                    # Stable sorting preserves the lexical tie-break for equal priors.
                    moves = sorted(policy)
                    moves.sort(key=policy.get, reverse=True)
                    record["m"] = [[move, policy[move]] for move in moves]
                records[payload["id"]] = record
            return records
        except BaseException:
            # Never let unread responses from a failed batch enter another tile.
            with proc:
                self._process = None
                proc.kill()
                self._diagnostics.join()
            raise
