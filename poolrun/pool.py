"""
The pool manager — single-resident mutex, hot-swap, and the PSI watchdog.

This is the stateful heart of poolrun. It owns:
  * the identity of the ONE resident heavy model (the mutex invariant),
  * a global lock serializing every admission + load/evict so two requests can
    never race a double-load onto the shared pool,
  * the PSI watchdog thread that freezes admissions when memory pressure goes RED.

The actual admit/refuse math lives in :mod:`admission` (pure functions); this
module applies it and performs the side effects (evict + load via Ollama).
"""
from __future__ import annotations

import threading
import time

from . import admission
from .admission import AdmissionResult, Decision
from .config import Config
from .meminfo import MemSnapshot, read_meminfo, read_pressure
from .ollama import OllamaClient


class PoolManager:
    def __init__(self, cfg: Config, client: OllamaClient):
        self.cfg = cfg
        self.client = client
        self._lock = threading.RLock()  # serializes admission + swap
        self._frozen = False            # set by watchdog on PSI red
        self._freeze_reason = ""
        self._last_admission: AdmissionResult | None = None
        self._watchdog: threading.Thread | None = None
        self._stop = threading.Event()

    # --- residency (truthful, from ollama) ---------------------------------
    def resident_model(self) -> str | None:
        try:
            running = self.client.running_models()
        except Exception:
            return None
        if not running:
            return None
        # single-resident invariant: report the first (and should-be-only) one
        return running[0].get("name") or running[0].get("model")

    # --- the guarded hot-swap ----------------------------------------------
    def ensure_resident(self, model: str, sim_footprint_gb: float | None = None) -> AdmissionResult:
        """Admission-gate a request for ``model`` and, if admitted, make it the
        single resident model (evicting the incumbent). Fully serialized.

        ``sim_footprint_gb`` overrides the estimate WITHOUT loading anything —
        the test hook for proving refusal against a simulated oversized model.
        """
        with self._lock:
            mem = read_meminfo()
            resident = self.resident_model()

            if sim_footprint_gb is not None:
                footprint = sim_footprint_gb
            else:
                disk = None
                try:
                    disk = self.client.disk_size(model)
                except Exception:
                    disk = None
                footprint = admission.estimate_footprint_gb(self.cfg, model, disk)

            result = admission.decide(
                self.cfg, mem, model, footprint, resident, self._frozen
            )
            self._last_admission = result

            if not result.admitted:
                return result

            # ADMIT. If this is a real (non-simulated) switch, enforce the mutex:
            # evict the incumbent, then load the requested model.
            if sim_footprint_gb is None and resident is not None and resident != model:
                try:
                    self.client.unload(resident)
                except Exception:
                    pass  # best-effort; ollama frees on load anyway
            return result

    # --- watchdog ----------------------------------------------------------
    def start_watchdog(self) -> None:
        if not self.cfg.watchdog_enabled or self._watchdog is not None:
            return
        self._watchdog = threading.Thread(target=self._watch_loop, daemon=True, name="poolrun-psi")
        self._watchdog.start()

    def stop_watchdog(self) -> None:
        self._stop.set()

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def freeze_reason(self) -> str:
        return self._freeze_reason

    def _watch_loop(self) -> None:
        red_ticks = 0
        calm_ticks = 0
        cfg = self.cfg
        while not self._stop.wait(cfg.watchdog_interval_s):
            mem = read_meminfo()
            psi = read_pressure()
            is_red = psi.full_avg10 >= cfg.psi_red_full_avg10 or (
                mem.available < cfg.floor_b and mem.swap_free < cfg.swap_min_b
            )
            is_calm = (
                mem.available_gb > cfg.min_headroom_gb
                and mem.swap_free >= cfg.swap_min_b
                and psi.full_avg10 <= 5.0
            )
            if is_red:
                red_ticks += 1
                calm_ticks = 0
                if red_ticks >= cfg.psi_red_ticks and not self._frozen:
                    self._frozen = True
                    self._freeze_reason = (
                        f"PSI red: full avg10={psi.full_avg10:.1f}, "
                        f"MemAvailable={mem.available_gb:.1f}G, SwapFree={mem.swap_free_gb:.1f}G"
                    )
            else:
                red_ticks = 0
                if is_calm:
                    calm_ticks += 1
                    if calm_ticks >= cfg.psi_recover_ticks and self._frozen:
                        self._frozen = False
                        self._freeze_reason = ""
                else:
                    calm_ticks = 0

    # --- status snapshot ---------------------------------------------------
    def status(self) -> dict:
        mem = read_meminfo()
        psi = read_pressure()
        try:
            running = self.client.running_models()
            ollama_ok = True
        except Exception:
            running = []
            ollama_ok = False
        return {
            "pool": {
                "total_gb": round(mem.total_gb, 1),
                "available_gb": round(mem.available_gb, 1),
                "used_gb": round(mem.used_gb, 1),
                "used_pct": round(mem.used_pct, 1),
                "swap_free_gb": round(mem.swap_free_gb, 1),
            },
            "pressure": {
                "some_avg10": psi.some_avg10,
                "full_avg10": psi.full_avg10,
            },
            "admissions": {
                "frozen": self._frozen,
                "freeze_reason": self._freeze_reason,
                "headroom_gb": self.cfg.min_headroom_gb,
                "floor_gb": self.cfg.floor_gb,
            },
            "resident": [
                {"name": m.get("name"), "size_vram_gb": round((m.get("size_vram") or m.get("size") or 0) / (1024**3), 1)}
                for m in running
            ],
            "ollama_reachable": ollama_ok,
            "ts": time.time(),
        }
