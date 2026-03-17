"""Pattern-study evaluation with shared baselines and transient pattern samples."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Any, Iterator

from . import hex_board as hb
from . import pattern_scoring as scoring
from . import raw_nn as nn


RAW_NN_BATCH_CHUNK_SIZE = 5000


@dataclass(slots=True)
class PatternEvaluator:
    board_size: int
    to_play: str
    cache_path: Path
    engine: nn.BatchEngine
    cache: dict[str, Any] = field(init=False)
    candidate_keys: dict[str, dict[str, str]] = field(default_factory=dict, init=False)
    candidate_values: dict[str, float] = field(default_factory=dict, init=False)
    dirty: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        # Keep the same floats as a fresh probe. Rounding a shared baseline
        # on save can change the last displayed digit on a later tile.
        self.cache = nn.load_cache(self.cache_path)

    def checkpoint(self) -> None:
        if self.dirty:
            nn.save_cache(self.cache_path, self.cache, merge=True)
            self.dirty = False

    def roots(
        self, *, position_inputs: list[str], persistent_keys: set[str],
    ) -> tuple[dict[str, dict[str, Any]], int, float]:
        started = monotonic()
        payloads = {}
        missing = []
        hits = 0
        for position in dict.fromkeys(position_inputs):
            key = hb.serialized_position_key(position)
            cached = self.cache.get(key) if key in persistent_keys else None
            if isinstance(cached, dict):
                payloads[position] = cached
                hits += 1
            else:
                missing.append(position)
        if missing:
            fetched = self.engine.evaluate(
                position_inputs=missing, board_size=self.board_size,
                move_limit=self.board_size**2 + 1,
            )
            for position in missing:
                payload = fetched[position]
                key = hb.serialized_position_key(position)
                if key in persistent_keys:
                    self.cache[key] = payload
                    self.dirty = True
                payloads[position] = payload
        return payloads, hits, monotonic() - started

    def _children(self, position: str, moves: list[str]) -> Iterator[tuple[str, str, str]]:
        size, red, blue, to_play = hb.serialized_position_state(position)
        for move in moves:
            child = hb.position_after_move_from_state(
                size=size, red=red, blue=blue, to_play=to_play, move=move,
            )
            yield move, child, hb.serialized_position_key(child)

    def fill_candidates(
        self, requests: list[tuple[str, list[str]]], *, persistent_parent_positions: set[str],
    ) -> int:
        missing = {}
        persistent_keys = set()
        for position, moves in requests:
            persist = hb.serialized_position_key(position) in persistent_parent_positions
            keys = self.candidate_keys.setdefault(position, {})
            new_moves = [move for move in moves if move not in keys]
            if not new_moves:
                continue
            for move, child, key in self._children(position, new_moves):
                keys[move] = key
                if persist:
                    persistent_keys.add(key)
                cached = self.cache.get(key) if persist else None
                if cached is not None:
                    self.candidate_values[key] = cached["r"] if isinstance(cached, dict) else cached
                elif key not in self.candidate_values:
                    missing.setdefault(key, child)
        items = list(missing.items())
        for start in range(0, len(items), RAW_NN_BATCH_CHUNK_SIZE):
            chunk = items[start : start + RAW_NN_BATCH_CHUNK_SIZE]
            fetched = self.engine.evaluate(
                position_inputs=[child for _key, child in chunk],
                board_size=self.board_size, move_limit=0,
            )
            for key, child in chunk:
                winrate = fetched[child]["r"]
                self.candidate_values[key] = winrate
                if key in persistent_keys:
                    self.cache[key] = winrate
                    self.dirty = True
        return len(missing)

    def candidate_rows(
        self, *, position_input: str, moves: list[str],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        keys = self.candidate_keys[position_input]
        rows = scoring.candidate_rows(
            ((move, self.candidate_values[keys[move]]) for move in moves),
            board_size=self.board_size, to_play=self.to_play,
        )
        return rows, {"source": "raw_nn_cache_batchrawnn", "hexworld": position_input, "rows": rows}
