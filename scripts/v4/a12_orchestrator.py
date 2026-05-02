"""A12 orchestrator: run academic-signals worker in 3 memory-safe phases.

Phase 1 (parallel): ZC + ZS  (small grain data)
Phase 2 (parallel): CL + GC + HE + LE  (mid-size FIFO)
Phase 3 (parallel): NQ + ES split — NQ moderate, ES alone in last sub-phase
Phase 4 (solo):     ES
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "scripts" / "v4" / "a12_academic_signals.py"
OUT_DIR = ROOT / "results" / "final"
PYTHON = sys.executable

# 46 cells across 8 inst — list comes from A3 stats
PHASES = [
    [  # Phase 1
        ("zc", "zc:overnight,zc:full_session,zc:afternoon,zc:morning,zc:open"),
        ("zs", "zs:overnight,zs:full_session,zs:afternoon,zs:morning,zs:open"),
    ],
    [  # Phase 2
        ("cl", "cl:asia_overnight,cl:europe_overnight,cl:open,cl:morning,cl:midday,"
                "cl:afternoon_close,cl:full_session"),
        ("gc", "gc:asia_overnight,gc:europe_overnight,gc:open,gc:morning,gc:midday,"
                "gc:afternoon_close,gc:full_session"),
        ("he", "he:asia_overnight,he:morning,he:afternoon,he:full_session"),
        ("le", "le:asia_overnight,le:morning,le:afternoon,le:full_session"),
    ],
    [  # Phase 3
        ("nq", "nq:asia_overnight,nq:europe_overnight,nq:open,nq:morning,nq:midday,"
                "nq:afternoon_close,nq:full_session"),
    ],
    [  # Phase 4 solo
        ("es", "es:asia_overnight,es:europe_overnight,es:open,es:morning,es:midday,"
                "es:afternoon_close,es:full_session"),
    ],
]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> int:
    log("A12 orchestrator: 4 phases, 46 cells")
    for pi, phase in enumerate(PHASES, start=1):
        log(f"=== Phase {pi}/{len(PHASES)} ===")
        procs = []
        for inst, cells_str in phase:
            log_path = OUT_DIR / f"a12_run_{inst}.log"
            cmd = [PYTHON, "-u", str(RUNNER), "--cells", cells_str]
            f = log_path.open("w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
            procs.append((p, f, inst))
            log(f"  launched {inst} PID={p.pid}")
        log(f"  waiting for phase {pi}...")
        for p, f, inst in procs:
            rc = p.wait()
            f.close()
            log(f"  {inst} exited rc={rc}")
    log("=== all phases done; running summary ===")
    rc = subprocess.call([PYTHON, "-u", str(RUNNER), "--summary-only"], cwd=str(ROOT))
    log(f"summary rc={rc}")
    log("ALL PHASES COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
