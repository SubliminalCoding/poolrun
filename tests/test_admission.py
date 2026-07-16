"""
Unit tests for the admission ladder.

These NEVER touch a real model or allocate memory — they feed synthetic
MemSnapshots and SIMULATED footprints into the pure decision functions. This is
the whole point of keeping :mod:`admission` side-effect-free: we can prove the
guard refuses an oversized load without risking the box.

Run: python3 -m pytest tests/  (or: python3 tests/test_admission.py)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from poolrun.admission import Decision, decide, estimate_footprint_gb  # noqa: E402
from poolrun.config import GB, Config  # noqa: E402
from poolrun.meminfo import MemSnapshot, read_meminfo  # noqa: E402


def mk_mem(avail_gb: float, swap_gb: float = 8.0, total_gb: float = 128.0) -> MemSnapshot:
    return MemSnapshot(
        total=int(total_gb * GB),
        available=int(avail_gb * GB),
        free=int(avail_gb * GB),
        swap_total=int(16 * GB),
        swap_free=int(swap_gb * GB),
    )


def test_admit_when_ample_headroom():
    cfg = Config()
    mem = mk_mem(avail_gb=70)
    res = decide(cfg, mem, "small:latest", footprint_gb=3.0, resident_model=None, frozen=False)
    assert res.decision is Decision.ADMIT, res.reason


def test_refuse_oversized_simulated_load():
    """The load-bearing test: a simulated monster must be REFUSED, clearly."""
    cfg = Config()
    mem = mk_mem(avail_gb=70)  # real-ish available
    res = decide(cfg, mem, "monster:200b", footprint_gb=200.0, resident_model=None, frozen=False)
    assert res.decision is Decision.REFUSE
    assert "headroom" in res.reason.lower()
    assert res.projected_free_gb < 0


def test_refuse_when_projected_below_headroom():
    cfg = Config()  # headroom 16G
    mem = mk_mem(avail_gb=20)
    # footprint 10 => projected 10 < 16 => refuse
    res = decide(cfg, mem, "mid:30b", footprint_gb=10.0, resident_model=None, frozen=False)
    assert res.decision is Decision.REFUSE


def test_admit_resident_model_is_free():
    cfg = Config()
    mem = mk_mem(avail_gb=5)  # even a nearly-full pool
    res = decide(cfg, mem, "hot:latest", footprint_gb=99.0, resident_model="hot:latest", frozen=False)
    assert res.decision is Decision.ADMIT
    assert res.footprint_gb == 0.0


def test_refuse_below_hard_floor():
    cfg = Config()
    mem = mk_mem(avail_gb=2)  # below 4G floor
    res = decide(cfg, mem, "any:latest", footprint_gb=1.0, resident_model=None, frozen=False)
    assert res.decision is Decision.REFUSE
    assert "floor" in res.reason.lower()


def test_refuse_below_swap_min():
    cfg = Config()
    mem = mk_mem(avail_gb=70, swap_gb=1.0)  # swap below 4G
    res = decide(cfg, mem, "any:latest", footprint_gb=3.0, resident_model=None, frozen=False)
    assert res.decision is Decision.REFUSE
    assert "swap" in res.reason.lower()


def test_frozen_gate_refuses_everything():
    cfg = Config()
    mem = mk_mem(avail_gb=100)
    res = decide(cfg, mem, "tiny:latest", footprint_gb=1.0, resident_model=None, frozen=True)
    assert res.decision is Decision.FROZEN


def test_phantom_footprint_estimate():
    cfg = Config()
    cfg.phantom_models = {"monster:200b": 200.0}
    assert estimate_footprint_gb(cfg, "monster:200b", None) == 200.0


def test_footprint_from_disk_is_generous():
    cfg = Config()
    disk = int(24 * GB)  # 24G weights
    est = estimate_footprint_gb(cfg, "qwen3.6:latest", disk)
    assert est > 24.0  # factor + base overhead => strictly larger than weights


def test_reads_real_proc_meminfo():
    """Sanity: we can actually read this box's /proc/meminfo (no allocation)."""
    mem = read_meminfo()
    assert mem.total > 0
    assert 0 <= mem.available <= mem.total


if __name__ == "__main__":
    funcs = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in funcs:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(funcs) - failed}/{len(funcs)} passed")
    sys.exit(1 if failed else 0)
