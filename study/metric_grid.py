from collections.abc import Iterator
from math import floor


PHASES = 64


def _level(index: int, phase: int, intervals: int, shoulder: int) -> int:
    # Fix the neighbors of the outer 1% so midpoint ties cannot round into it.
    if index <= 11:
        return index
    if index >= 9 + intervals:
        return index + 980 - intervals
    x = index - 10 + (phase + 0.5) / PHASES - 0.5
    z = min(x, intervals - x)
    t = min(1, z / shoulder)
    scale = (980 - intervals) / (intervals - 2 * shoulder / 3)
    offset = z + scale * (shoulder * t * t * (1 - t / 3) + max(0, z - shoulder))
    return floor((10 + offset if x < intervals / 2 else 990 - offset) + 0.5)


def _nearest(grid: tuple[int, ...], phase: int) -> bytes:
    indices = bytearray()
    i = 0
    for x in range(1001):
        if i + 1 < len(grid) and 2 * x >= grid[i] + grid[i + 1] + phase % 2:
            i += 1
        indices.append(i)
    return bytes(indices)


def metric_grids(intervals: int, shoulder: int) -> Iterator[tuple[tuple[int, ...], bytes]]:
    for phase in range(PHASES):
        grid = tuple(_level(i, phase, intervals, shoulder) for i in range(intervals + 21))
        yield grid, _nearest(grid, phase)


def phase_for(index: int) -> int:
    x = ((index ^ (index >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    return (((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF) >> 26
