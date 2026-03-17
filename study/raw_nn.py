"""JSON-lines raw NN evaluation and persistent Hex payloads in integer millionths."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from itertools import accumulate, batched, pairwise
from operator import sub
from pathlib import Path
from typing import Any, TextIO

from . import artifact_json as aj
from . import hex_board as hb


def load_cache(path: Path) -> dict[str, Any]:
    return aj.load(path) if path.exists() else {}


def save_cache(path: Path, cache: dict[str, Any], *, merge: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if merge:
        with path.with_suffix(path.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            merged = load_cache(path)
            for key, value in cache.items():
                # Child winrates must never erase a persisted root policy.
                if not isinstance(merged.get(key), dict) or isinstance(value, dict):
                    merged[key] = value
            _write_cache(path, merged)
    else:
        _write_cache(path, cache)


def _write_cache(path: Path, cache: dict[str, Any]) -> None:
    with aj.atomic_writer(path) as stream:
        stream.write(b"{")
        for index, keys in enumerate(batched(sorted(cache), 2048)):
            if index:
                stream.write(b",")
            stream.write(aj.compact_json({key: cache[key] for key in keys})[1:-1])
        stream.write(b"}\n")


def save_pruned_cache(path: Path, pruned: dict[str, Any]) -> Path:
    # Preserve the exact checkpoint before the atomic replacement. Re-encoding
    # a large unchanged policy cache just for its backup can be expensive.
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    suffix = "".join(path.suffixes)
    backup = path.with_name(f"{path.name.removesuffix(suffix)}.backup-{stamp}{suffix}")
    if path.exists():
        shutil.copyfile(path, backup)
    else:
        save_cache(backup, {})
    save_cache(path, pruned)
    return backup


def encode_millionths(value: float) -> int:
    return round(value * 1_000_000)


def decode_millionths(value: int) -> float:
    return value / 1_000_000


def encode_payload(payload: dict[str, Any]) -> dict[str, Any]:
    out = {}
    if "r" in payload:
        out["r"] = encode_millionths(payload["r"])
    moves = payload.get("m")
    if moves:
        # Keep ranked move names together. Adjacent millionths often differ
        # by only a few units, and a prefix needs no extra decoding state.
        out["m"] = " ".join(move for move, _ in moves)
        priors = [encode_millionths(prior) for _, prior in moves]
        out["p"] = [priors[0], *(a - b for a, b in pairwise(priors))]
    return out


def cached_moves(payload: dict[str, Any]) -> Iterator[tuple[str, int]]:
    return zip(payload["m"].split(), accumulate(payload["p"], sub))


def policy_prefix(payload: dict[str, Any], rows: int) -> dict[str, Any]:
    return {
        "r": payload["r"],
        "m": " ".join(payload["m"].split()[:rows]),
        "p": payload["p"][:rows],
    }


def decode_payload(payload: dict[str, Any]) -> dict[str, Any]:
    out = {}
    if "r" in payload:
        out["r"] = decode_millionths(payload["r"])
    if "m" in payload:
        out["m"] = [[move, decode_millionths(prior)] for move, prior in cached_moves(payload)]
    return out


def cached_red_winrate(payload: dict[str, Any]) -> float | None:
    return decode_millionths(payload["r"]) if "r" in payload else None


def policy_moves(payload: dict[str, Any]) -> list[Any]:
    return payload.get("m", [])


def has_payload(payload: Any) -> bool:
    return isinstance(payload, dict) and ("r" in payload or "m" in payload)


def has_winrate(payload: Any) -> bool:
    return isinstance(payload, dict) and "r" in payload


def has_policy(payload: Any) -> bool:
    return isinstance(payload, dict) and "m" in payload


def batch_command(*, board_size: int) -> list[str]:
    home = Path.home()
    katago = Path(os.environ.get("HEXWIKI_KATAGO", home / "KataGomo" / "build-engine-42" / "katago")).expanduser()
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


def position_request(position: str, *, serialized: bool = False) -> dict[str, Any]:
    # Generated study positions already have an ordered move stream. Human
    # links may also contain a cursor, a swap or other HexWorld commands.
    if serialized:
        size, tokens = hb.serialized_moves(position)
        moves = [
            ["W" if i % 2 else "B", "pass" if move == ":p" else move]
            for i, move in enumerate(tokens)
        ]
        return {"id": position, "boardSize": size, "moves": moves}
    board, _ = hb.replay_position(position)
    moves = []
    for move in board.history:
        if move.kind == hb.MoveKind.SWAP:
            continue
        vertex = "pass" if move.kind == hb.MoveKind.PASS else hb.coord_to_human(move.col, move.row)
        moves.append(["B" if move.side == hb.Side.RED else "W", vertex])
    return {"id": position, "boardSize": board.n, "moves": moves}


_ENGINE_BANNER = re.compile(
    r"(?:\d{4}-\S+ \S+: )?(?:"
    r"nnRandSeed\d+ = .*|After dedups: nnModelFile\d+ = .*|"
    r"Initializing neural net buffer to be size .*|GPU -?\d+ finishing, processed .*|"
    r"Metal backend: direct (?:CNN|transformer) enabled|Native Metal: \S+)"
)


def _relay_diagnostics(stream: TextIO) -> None:
    # Drain each engine separately so parallel workers emit complete lines.
    for line in stream:
        if line.strip() and not _ENGINE_BANNER.fullmatch(line.rstrip()):
            sys.stderr.write(line)


class BatchEngine:
    """One batchrawnn process for consecutive batches on a single worker."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[str] | None = None
        self._diagnostics: threading.Thread
        self._board_size: int | None = None
        self._lock = threading.Lock()
        self._cancelled = False

    def cancel(self) -> None:
        # The batch driver can interrupt a worker blocked on the engine pipes.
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
        self, *, position_inputs: list[str], board_size: int, move_limit: int, encode: bool = False,
    ) -> dict[str, dict[str, Any]]:
        positions = [p.strip() for p in position_inputs if p.strip()]
        if not positions:
            return {}
        # The blank line ends this batch. The engine emits exactly one line
        # per request in input order, then waits for the next batch.
        request = "".join(json.dumps(position_request(p, serialized=True)) + "\n" for p in positions)
        proc = self._start(board_size)
        try:
            proc.stdin.write(request + "\n")
            proc.stdin.flush()
            records = {}
            for i in range(len(positions)):
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"Native raw-NN batch ended after {i} of {len(positions)} positions")
                payload = json.loads(line)
                if "error" in payload:
                    raise ValueError(f"Native raw-NN evaluation failed: {payload['error']}")
                record = {"r": payload["winrate"]}
                if move_limit:
                    policy = payload["policy"]
                    # Stable sorting preserves the lexical tie-break for equal priors.
                    moves = sorted(policy)
                    moves.sort(key=policy.get, reverse=True)
                    # Coverage counts board moves. Keep pass in rank order, but
                    # don't let it consume the last requested board move.
                    head = moves[:move_limit]
                    if len(moves) > move_limit and "pass" in head:
                        head.append(moves[move_limit])
                    record["m"] = [[move, policy[move]] for move in head]
                records[payload["id"]] = encode_payload(record) if encode else record
            return records
        except BaseException:
            # Never let unread responses from a failed batch enter another tile.
            with proc:
                self._process = None
                proc.kill()
                self._diagnostics.join()
            raise


class TreeEvaluator:
    """Share an engine and integer cache across the layers of one study."""

    def __init__(self, *, board_size: int, path: Path, chunk_size: int, move_limit: int):
        self.board_size = board_size
        self.path = path
        self.chunk_size = chunk_size
        self.move_limit = move_limit
        self.cache = load_cache(path)
        self.engine = BatchEngine()

    def close(self) -> None:
        self.engine.close()

    def checkpoint(self) -> None:
        save_cache(self.path, self.cache)

    def ensure(
        self,
        *,
        position_inputs: list[str],
        require_moves: bool = True,
        store_moves: bool = True,
        policy_validator: Callable[[str, dict[str, Any]], bool] | None = None,
        checkpoint: bool = True,
    ) -> tuple[dict[str, dict[str, Any]], int]:
        """Return encoded payloads, including any newly fetched child policies.

        With store_moves=False, checkpoint only the winrates until the next
        frontier is known. keep_policies can then retain just its policies.
        """
        payloads: dict[str, dict[str, Any]] = {}
        hits = 0
        missing: dict[str, str] = {}
        for position in position_inputs:
            key = hb.serialized_position_key(position)
            cached = self.cache.get(key)
            if require_moves:
                covered = has_policy(cached) and (
                    policy_validator is None or policy_validator(position, cached)
                )
            else:
                covered = has_winrate(cached)
            if covered:
                payloads[position] = cached
                hits += 1
            else:
                missing[position] = key

        positions = list(missing)
        for start in range(0, len(positions), self.chunk_size):
            batch = positions[start : start + self.chunk_size]
            fetched = self.engine.evaluate(
                position_inputs=batch, board_size=self.board_size, move_limit=self.move_limit, encode=True,
            )
            for position in batch:
                key = missing[position]
                encoded = fetched.pop(position)
                # A policy refill can be batched differently after a restart.
                # Keep the winrate the parent was already scored with.
                previous = self.cache.get(key)
                if has_winrate(previous):
                    encoded["r"] = previous["r"]
                payloads[position] = encoded
                self.cache[key] = encoded if store_moves else {"r": encoded["r"]}
            if checkpoint:
                self.checkpoint()
        return payloads, hits

    def keep_policies(self, positions: Iterable[str], payloads: dict[str, dict[str, Any]]) -> bool:
        changed = False
        for position in positions:
            payload = payloads[position]
            if not has_policy(payload):
                continue
            key = hb.serialized_position_key(position)
            if self.cache.get(key) != payload:
                self.cache[key] = payload
                changed = True
        return changed


def cached_winrate_count(
    raw_nn_cache: dict[str, dict[str, Any]],
    positions: list[str],
) -> int:
    return sum(
        has_winrate(
            raw_nn_cache.get(hb.serialized_position_key(position))
        )
        for position in positions
    )
