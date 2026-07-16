"""poolrun CLI: serve, status, check."""
from __future__ import annotations

import argparse
import json
import sys

from .admission import Decision, decide, estimate_footprint_gb
from .config import load_config
from .meminfo import read_meminfo, read_pressure
from .ollama import OllamaClient
from .pool import PoolManager
from .server import serve


def _bar(pct: float, width: int = 30) -> str:
    filled = int(round(width * pct / 100.0))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def cmd_status(cfg, args) -> int:
    client = OllamaClient(cfg.ollama_url)
    pool = PoolManager(cfg, client)
    st = pool.status()
    if args.json:
        print(json.dumps(st, indent=2))
        return 0
    p = st["pool"]
    psi = st["pressure"]
    adm = st["admissions"]
    print("poolrun — unified-memory pool status")
    print("=" * 52)
    print(f"  pool     {_bar(p['used_pct'])} {p['used_pct']:.0f}% used")
    print(f"           {p['used_gb']:.1f}G used / {p['total_gb']:.1f}G total  "
          f"({p['available_gb']:.1f}G available)")
    print(f"  swap     {p['swap_free_gb']:.1f}G free")
    print(f"  pressure some(avg10)={psi['some_avg10']:.1f}  full(avg10)={psi['full_avg10']:.1f}")
    gate = "FROZEN" if adm["frozen"] else "OPEN"
    print(f"  gate     {gate}   (headroom {adm['headroom_gb']:.0f}G, floor {adm['floor_gb']:.0f}G)")
    if adm["frozen"]:
        print(f"           reason: {adm['freeze_reason']}")
    print(f"  ollama   {'reachable' if st['ollama_reachable'] else 'UNREACHABLE'} at {cfg.ollama_url}")
    if st["resident"]:
        for m in st["resident"]:
            print(f"  RESIDENT {m['name']}  (~{m['size_vram_gb']:.1f}G in pool)")
    else:
        print("  RESIDENT (none — pool holds no heavy model)")
    return 0


def cmd_check(cfg, args) -> int:
    """Dry-run the admission ladder for a model without loading it."""
    client = OllamaClient(cfg.ollama_url)
    mem = read_meminfo()
    if args.sim_footprint_gb is not None:
        footprint = args.sim_footprint_gb
    else:
        disk = None
        try:
            disk = client.disk_size(args.model)
        except Exception:
            pass
        footprint = estimate_footprint_gb(cfg, args.model, disk)
    resident = None
    try:
        running = client.running_models()
        if running:
            resident = running[0].get("name")
    except Exception:
        pass
    res = decide(cfg, mem, args.model, footprint, resident, frozen=False)
    print(f"model      : {args.model}")
    print(f"footprint  : ~{res.footprint_gb:.1f}G")
    print(f"available  : {res.available_gb:.1f}G")
    print(f"projected  : {res.projected_free_gb:.1f}G free after load")
    print(f"decision   : {res.decision.value.upper()}")
    print(f"reason     : {res.reason}")
    return 0 if res.decision is Decision.ADMIT else 30


def cmd_serve(cfg, args) -> int:
    serve(cfg)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="poolrun",
        description="The local-model runtime for unified-memory boxes (DGX Spark / GB10 / Jetson).")
    ap.add_argument("--config", help="path to a poolrun.toml", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="run the OpenAI-compatible admission-gated proxy")
    sp.set_defaults(func=cmd_serve)

    st = sub.add_parser("status", help="truthful live view of the shared pool + resident model")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_status)

    ck = sub.add_parser("check", help="dry-run admission for a model (no load)")
    ck.add_argument("model")
    ck.add_argument("--sim-footprint-gb", type=float, default=None,
                    help="simulate a footprint instead of estimating from disk")
    ck.set_defaults(func=cmd_check)

    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    return args.func(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
