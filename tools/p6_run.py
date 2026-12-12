"""P6 runner (12-12-2026) — same RAM rules as tools/d1_run.py (CLAUDE.md folder 17): start only with >= 4 GB free,
kill the process tree if free RAM < 2 GB for 3 consecutive polls (20 s); workers are never reduced; steps run one at a time.
Log: results/p6_run.log; stdout of each step: results/p6_<step>.out.  Usage: python tools/p6_run.py STEP [STEP ...]
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
TWIN = ROOT / "code" / "twin"
LOG = ROOT / "data" / "results" / "p6_run.log"
P6C = ROOT / "code" / "p6"
PRE_GB, RUN_GB, POLL, STRIKES = 4.0, 2.0, 20, 3
PY = sys.executable
DATASETS = os.environ.get("THS_DATASETS", "datasets")   # folder that holds the raw datasets
S1 = {"P17_SUT": "SUT1"}
S2 = {"P17_SUT": "SUT2"}
STEPS = {
    "validate_dump": ([PY, "p6_real.py", "--source", "dump", "--name", "sut1dump", "--workers", "3"], P6C, S1),
    "pilot_sut2": ([PY, "p6_real.py", "--source", "live", "--name", "sut2_pilot", "--workers", "3", "--pilot", "5"], P6C, S2),
    "real_sut2": ([PY, "p6_real.py", "--source", "live", "--name", "sut2", "--workers", "3"], P6C, S2),
    "real_sut1live": ([PY, "p6_real.py", "--source", "live", "--name", "sut1live", "--workers", "3", "--pilot", "5"], P6C, S1),
    "twin_sut2": ([PY, "build_twin.py", "v17", "--workers", "3", "--preview", "0", "--select", "aspect", "--profile", "none",
                   "--tag", "p6_sut2", "--tier", "main"], TWIN, S2),
    "null": ([PY, "p6_null.py", "--workers", "3"], P6C, S1),
}


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def avail_gb():
    return psutil.virtual_memory().available / 2**30


def kill_tree(p):
    try:
        parent = psutil.Process(p.pid)
        for c in parent.children(recursive=True):
            c.kill()
        parent.kill()
    except psutil.NoSuchProcess:
        pass


def run(step):
    cmd, cwd, env = STEPS[step]
    a = avail_gb()
    if a < PRE_GB:
        log(f"STOP {step}: free RAM {a:.2f} GB < {PRE_GB} GB before start (not starting; workers not reduced)")
        return False
    log(f"START {step} (free RAM {a:.2f} GB): {' '.join(cmd[1:])}")
    t0, strikes, low = time.time(), 0, a
    out = open(ROOT / "data" / "results" / f"p6_{step}.out", "a", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=str(cwd), stdout=out, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "THS_DATASETS": DATASETS, **env})   # Vietnamese text in tracker echo
    while p.poll() is None:
        time.sleep(POLL)
        a = avail_gb()
        low = min(low, a)
        strikes = strikes + 1 if a < RUN_GB else 0
        if strikes >= STRIKES:
            kill_tree(p)
            log(f"KILLED {step}: free RAM {a:.2f} GB < {RUN_GB} GB for {STRIKES} polls; min {low:.2f} GB")
            return False
    rc = p.returncode
    log(f"END {step} rc={rc} {time.time() - t0:.0f}s min free RAM {low:.2f} GB")
    return rc == 0


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if not run(s):
            log(f"ABORT sequence at {s}")
            sys.exit(1)
