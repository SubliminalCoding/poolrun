"""
The admission-control ladder — poolrun's load-bearing defense.

This is the productized version of the memguard skill's core insight: on a
unified-memory box you cannot *cap* your way to safety (the GPU allocation is
invisible to the cgroup), so you must *not start* the load that won't fit. Every
model load/switch passes through :func:`decide` first.

Pure functions: no I/O, no allocation. The caller supplies the memory snapshot
and the estimated footprint, so this is trivially unit-testable with a SIMULATED
oversized footprint and never touches a real model.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .config import GB, Config
from .meminfo import MemSnapshot


class Decision(str, Enum):
    ADMIT = "admit"      # resident already, or fits with headroom
    REFUSE = "refuse"    # would breach headroom / floor / swap-min => 503
    FROZEN = "frozen"    # PSI watchdog has frozen admissions => 503


@dataclass
class AdmissionResult:
    decision: Decision
    reason: str
    projected_free_gb: float
    footprint_gb: float
    available_gb: float

    @property
    def admitted(self) -> bool:
        return self.decision is Decision.ADMIT


def estimate_footprint_gb(cfg: Config, model: str, disk_size_bytes: int | None) -> float:
    """Estimate a model's resident footprint in GB, GENEROUSLY.

    Precedence: phantom ledger (test hook) > on-disk size * factor + base >
    conservative default. GPU weights are uncounted by the cgroup, so a generous
    estimate is the safe estimate.
    """
    if model in cfg.phantom_models:
        return float(cfg.phantom_models[model])
    if disk_size_bytes and disk_size_bytes > 0:
        return (disk_size_bytes / GB) * cfg.footprint_factor + cfg.footprint_base_gb
    return cfg.default_footprint_gb


def decide(
    cfg: Config,
    mem: MemSnapshot,
    model: str,
    footprint_gb: float,
    resident_model: str | None,
    frozen: bool,
) -> AdmissionResult:
    """Apply the decision ladder for a request to make ``model`` resident.

    Order of checks:
      1. watchdog freeze (PSI red)            -> FROZEN
      2. model already resident               -> ADMIT (no new footprint)
      3. hard floor: MemAvailable < FLOOR      -> REFUSE
      4. swap floor: SwapFree < SWAP_MIN       -> REFUSE
      5. headroom: projected_free < HEADROOM   -> REFUSE
      6. otherwise                             -> ADMIT

    Note the single-resident mutex: because a non-resident request implies the
    current model is evicted first, we do NOT add the resident model's footprint
    to the projection — one heavy model at a time is the invariant.
    """
    avail_gb = mem.available_gb

    if frozen:
        return AdmissionResult(
            Decision.FROZEN,
            "admissions frozen by PSI watchdog (memory pressure RED) — try again shortly",
            projected_free_gb=avail_gb,
            footprint_gb=footprint_gb,
            available_gb=avail_gb,
        )

    if resident_model is not None and model == resident_model:
        return AdmissionResult(
            Decision.ADMIT,
            f"'{model}' is already the resident model — no load required",
            projected_free_gb=avail_gb,
            footprint_gb=0.0,
            available_gb=avail_gb,
        )

    projected_free_gb = avail_gb - footprint_gb

    if mem.available < cfg.floor_b:
        return AdmissionResult(
            Decision.REFUSE,
            f"hard floor breached: MemAvailable {avail_gb:.1f}G < FLOOR {cfg.floor_gb:.0f}G "
            f"— the pool is nearly exhausted, refusing any load",
            projected_free_gb, footprint_gb, avail_gb,
        )

    if mem.swap_free < cfg.swap_min_b:
        return AdmissionResult(
            Decision.REFUSE,
            f"swap floor breached: SwapFree {mem.swap_free_gb:.1f}G < SWAP_MIN {cfg.swap_min_gb:.0f}G "
            f"— no reclaim runway, refusing to load '{model}' (would risk livelock)",
            projected_free_gb, footprint_gb, avail_gb,
        )

    if projected_free_gb < cfg.min_headroom_gb:
        return AdmissionResult(
            Decision.REFUSE,
            f"insufficient headroom for '{model}': need footprint {footprint_gb:.1f}G + "
            f"headroom {cfg.min_headroom_gb:.0f}G, but only {avail_gb:.1f}G available "
            f"(projected free after load {projected_free_gb:.1f}G < {cfg.min_headroom_gb:.0f}G). "
            f"Evict a model or free memory first.",
            projected_free_gb, footprint_gb, avail_gb,
        )

    swap_after = "ok"
    if resident_model is not None:
        swap_after = f"will evict '{resident_model}' first (single-resident mutex)"
    return AdmissionResult(
        Decision.ADMIT,
        f"admit '{model}': footprint ~{footprint_gb:.1f}G, {avail_gb:.1f}G available, "
        f"projected free {projected_free_gb:.1f}G ≥ headroom {cfg.min_headroom_gb:.0f}G; {swap_after}",
        projected_free_gb, footprint_gb, avail_gb,
    )
