"""
Truthful memory gauges for a unified-memory (UMA) box.

On a DGX Spark / GB10 / Jetson the GPU and system RAM are ONE pool, and a GPU
model load is charged through the driver where cgroups and ``nvidia-smi`` cannot
see it (``nvidia-smi`` reports ``N/A`` on UMA). The ONLY gauges that tell the
truth are ``/proc/meminfo`` (``MemAvailable`` + ``SwapFree``) and
``/proc/pressure/memory``. This module reads exactly those and nothing else.

Everything here is intentionally free of side effects and dependency-free so it
can be unit-tested against real ``/proc`` reads without ever allocating memory.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

KB = 1024
GB = 1024 * 1024 * 1024


@dataclass(frozen=True)
class MemSnapshot:
    """A point-in-time read of the shared unified-memory pool, in bytes."""

    total: int
    available: int
    free: int
    swap_total: int
    swap_free: int

    @property
    def available_gb(self) -> float:
        return self.available / GB

    @property
    def total_gb(self) -> float:
        return self.total / GB

    @property
    def swap_free_gb(self) -> float:
        return self.swap_free / GB

    @property
    def used_gb(self) -> float:
        return (self.total - self.available) / GB

    @property
    def used_pct(self) -> float:
        if self.total == 0:
            return 0.0
        return 100.0 * (self.total - self.available) / self.total


@dataclass(frozen=True)
class PressureSnapshot:
    """A read of ``/proc/pressure/memory`` — the early-warning signal."""

    some_avg10: float
    some_avg60: float
    full_avg10: float
    full_avg60: float


def read_meminfo(path: str = "/proc/meminfo") -> MemSnapshot:
    """Parse ``/proc/meminfo``. Values in the file are in kB; we store bytes."""
    fields: dict[str, int] = {}
    with open(path, "r", encoding="ascii") as fh:
        for line in fh:
            # e.g. "MemAvailable:   70430628 kB"
            parts = line.split(":", 1)
            if len(parts) != 2:
                continue
            key = parts[0].strip()
            m = re.search(r"(\d+)", parts[1])
            if m:
                fields[key] = int(m.group(1)) * KB
    return MemSnapshot(
        total=fields.get("MemTotal", 0),
        available=fields.get("MemAvailable", 0),
        free=fields.get("MemFree", 0),
        swap_total=fields.get("SwapTotal", 0),
        swap_free=fields.get("SwapFree", 0),
    )


def read_pressure(path: str = "/proc/pressure/memory") -> PressureSnapshot:
    """Parse ``/proc/pressure/memory``. Returns zeros if unavailable."""
    some = {"avg10": 0.0, "avg60": 0.0}
    full = {"avg10": 0.0, "avg60": 0.0}
    try:
        with open(path, "r", encoding="ascii") as fh:
            for line in fh:
                bucket = some if line.startswith("some") else full if line.startswith("full") else None
                if bucket is None:
                    continue
                for key in ("avg10", "avg60"):
                    m = re.search(rf"{key}=([\d.]+)", line)
                    if m:
                        bucket[key] = float(m.group(1))
    except FileNotFoundError:
        pass
    return PressureSnapshot(
        some_avg10=some["avg10"],
        some_avg60=some["avg60"],
        full_avg10=full["avg10"],
        full_avg60=full["avg60"],
    )
