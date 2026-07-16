"""
Configuration for poolrun.

Defaults are safe for a 128GB DGX Spark / GB10. Every threshold is
overridable via a TOML file (``--config``) or environment variables so the
same binary works on a 64GB Jetson or a 256GB box. Thresholds mirror the
``memguard`` skill's decision ladder (SOFT / HARD / FLOOR / SWAP_MIN).
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields

GB = 1024 * 1024 * 1024


@dataclass
class Config:
    # --- Networking ---------------------------------------------------------
    listen_host: str = "127.0.0.1"
    listen_port: int = 11453  # poolrun sits in FRONT of ollama (11434)
    ollama_url: str = "http://localhost:11434"

    # --- Admission ladder (GB), generalized from the memguard skill ---------
    # Keep requested_footprint + this headroom below MemAvailable to admit.
    min_headroom_gb: float = 16.0   # SOFT: projected free must clear this
    floor_gb: float = 4.0           # MemAvailable below this => hard abort
    swap_min_gb: float = 4.0        # SwapFree below this => never admit a load

    # --- Footprint estimation ----------------------------------------------
    # GPU weights are invisible to the cgroup, so we estimate GENEROUSLY from
    # the model's on-disk size. under-guessing is the one way to defeat the guard.
    footprint_factor: float = 1.25  # weights * this (KV cache / activations / ctx)
    footprint_base_gb: float = 1.5  # flat runtime/context overhead per resident model
    default_footprint_gb: float = 24.0  # unknown model => assume big & conservative

    # A phantom ledger for TESTING admission without ever loading anything:
    # name -> estimated footprint GB. Lets a curl simulate a 200GB monster.
    phantom_models: dict[str, float] = field(default_factory=dict)

    # --- Thinking-mode strip -----------------------------------------------
    strip_thinking: bool = True  # inject think:false — the local-chat latency tax

    # --- PSI watchdog -------------------------------------------------------
    watchdog_enabled: bool = True
    watchdog_interval_s: float = 2.0
    psi_red_full_avg10: float = 40.0   # sustained full pressure => freeze
    psi_red_ticks: int = 3             # consecutive red ticks before freeze
    psi_recover_ticks: int = 8         # calm ticks before thaw

    # --- Model residency ----------------------------------------------------
    keep_alive: str = "30m"  # how long ollama holds a model after last use

    @property
    def min_headroom_b(self) -> int:
        return int(self.min_headroom_gb * GB)

    @property
    def floor_b(self) -> int:
        return int(self.floor_gb * GB)

    @property
    def swap_min_b(self) -> int:
        return int(self.swap_min_gb * GB)


def load_config(path: str | None = None) -> Config:
    """Load config from TOML (if given) then apply POOLRUN_* env overrides."""
    cfg = Config()
    if path and os.path.exists(path):
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        _known = {f.name for f in fields(Config)}
        for key, val in data.items():
            if key in _known:
                setattr(cfg, key, val)
    # Env overrides: POOLRUN_MIN_HEADROOM_GB, POOLRUN_LISTEN_PORT, etc.
    for f in fields(Config):
        env = f"POOLRUN_{f.name.upper()}"
        if env in os.environ:
            raw = os.environ[env]
            cur = getattr(cfg, f.name)
            try:
                if isinstance(cur, bool):
                    setattr(cfg, f.name, raw.lower() in ("1", "true", "yes", "on"))
                elif isinstance(cur, int):
                    setattr(cfg, f.name, int(raw))
                elif isinstance(cur, float):
                    setattr(cfg, f.name, float(raw))
                else:
                    setattr(cfg, f.name, raw)
            except ValueError:
                pass
    return cfg
