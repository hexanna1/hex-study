from __future__ import annotations

import fcntl
import os
import subprocess
import tempfile
from pathlib import Path


def compile_cpp(source_name: str) -> Path:
    source = Path(__file__).resolve().with_name(source_name)
    build_dir = Path(tempfile.gettempdir()) / "hexwiki-native" / source.parent.relative_to(source.anchor)
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / source.stem
    with binary.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inputs = [source]
        search = source.stem in ("opening_search", "joseki_search")
        if search:
            inputs.append(source.with_name("search.h"))
        if search or source.stem == "position_expand":
            inputs.append(source.with_name("position_expand.h"))
        if binary.exists() and binary.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in inputs):
            return binary
        pending = binary.with_suffix(f".{os.getpid()}.tmp")
        flags = ["-ffp-contract=off"] if search else []
        try:
            subprocess.run(
                ["c++", "-O3", "-std=c++17", *flags, str(source), "-o", str(pending)],
                capture_output=True, text=True, check=True,
            )
            pending.replace(binary)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Failed to compile {source.name}:\n{exc.stderr.strip()}") from None
        finally:
            pending.unlink(missing_ok=True)
    return binary


def expand_positions(input_lines: list[str], *, expected_rows: int) -> list[str]:
    proc = subprocess.run(
        [str(compile_cpp("position_expand.cpp"))],
        input="\n".join(input_lines) + "\n",
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip().splitlines()
        suffix = f": {detail[-1]}" if detail else ""
        raise ValueError(f"Position expansion failed{suffix}")
    output_lines = proc.stdout.splitlines()
    if len(output_lines) != expected_rows:
        raise ValueError(
            f"Position expansion returned {len(output_lines)} rows for {expected_rows} requests"
        )
    return output_lines


def _parse_rules(line: str) -> dict[str, str | None]:
    rules = {}
    for pair in line.split():
        cell, replacement = pair.split("=")
        rules[cell] = replacement or None
    return rules


def move_rules(*, positions: list[str], board_size: int) -> list[dict[str, str | None]]:
    """Return only occupied, dead or redirected cells. Other moves keep their name."""
    if not positions:
        return []
    lines = expand_positions(
        [str(board_size), *positions], expected_rows=len(positions),
    )
    return [_parse_rules(line) for line in lines]
