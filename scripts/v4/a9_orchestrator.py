"""A9 orchestrator: launch L3 ablation workers in 3 phases.

Memory-aware: pooled isolation feature builds + small bucket data don't
push RAM past safe limits with 2 parallel workers, but ES alone is
17 GB peak so it gets a solo phase.

Phases:
  Phase 1 (parallel): ZC (5 cells) + ZS (5 cells) — both small
  Phase 2 (parallel): CL (4 cells) + HE (1 cell)
  Phase 3 (solo):     ES (2 cells)

Total: 17 cells. Wall ETA ~2-3h.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "v4" / "a9_leakage_ablation.py"
OUT_DIR = ROOT / "results" / "final"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PYTHON = sys.executable

PHASES = [
    [
        ("zc", "zc:overnight,zc:full_session,zc:afternoon,zc:morning,zc:open"),
        ("zs", "zs:overnight,zs:full_session,zs:afternoon,zs:morning,zs:open"),
    ],
    [
        ("cl", "cl:asia_overnight,cl:europe_overnight,cl:afternoon_close,cl:full_session"),
        ("he", "he:afternoon"),
    ],
    [
        ("es", "es:asia_overnight,es:europe_overnight"),
    ],
]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    log("A9 orchestrator: 3 phases, 17 T1/T2 cells")
    for pi, phase in enumerate(PHASES, start=1):
        log(f"=== Phase {pi}/{len(PHASES)} ===")
        procs = []
        for inst, cells_str in phase:
            log_path = OUT_DIR / f"a9_run_{inst}.log"
            cmd = [PYTHON, "-u", str(RUNNER), "--cells", cells_str]
            f = log_path.open("w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
            procs.append((p, f, inst))
            log(f"  launched {inst} PID={p.pid} ({cells_str.count(':')} cells)")
        log(f"  waiting for phase {pi} to complete...")
        for p, f, inst in procs:
            rc = p.wait()
            f.close()
            log(f"  {inst} exited rc={rc}")
    log("ALL PHASES COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
