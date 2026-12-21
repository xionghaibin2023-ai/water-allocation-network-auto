"""Subprocess memory and wall-clock watchdog for per-basin pipeline runs.

Samples the full process-tree RSS every 0.5 s and terminates the process tree if memory
exceeds --limit-gb or runtime exceeds --timeout-s. Appends a JSONL record to
<WAN_OUTPUT_ROOT>/verification/peak_memory_log.jsonl.

Usage:
  python scripts/pipeline/run_guard.py [--limit-gb 26] [--timeout-s 7200] <script.py> [args...]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG = Path(os.environ.get("WAN_OUTPUT_ROOT", REPO_ROOT / "outputs")) / "verification" / "peak_memory_log.jsonl"


def tree_rss(p: psutil.Process) -> int:
    total = 0
    try:
        procs = [p] + p.children(recursive=True)
    except psutil.Error:
        return 0
    for q in procs:
        try:
            total += q.memory_info().rss
        except psutil.Error:
            pass
    return total


def main() -> int:
    args = sys.argv[1:]
    limit_gb, timeout_s = 26.0, 7200.0
    while args and args[0].startswith("--"):
        if args[0] == "--limit-gb":
            limit_gb = float(args[1])
            args = args[2:]
        elif args[0] == "--timeout-s":
            timeout_s = float(args[1])
            args = args[2:]
        else:
            raise SystemExit(f"Unknown option: {args[0]}")
    cmd = [sys.executable, "-X", "utf8"] + args
    t0 = time.time()
    proc = subprocess.Popen(cmd)
    ps = psutil.Process(proc.pid)
    peak, killed = 0, ""
    while proc.poll() is None:
        peak = max(peak, tree_rss(ps))
        if peak > limit_gb * 1e9:
            killed = f"exceeded memory limit ({limit_gb} GB)"
        elif time.time() - t0 > timeout_s:
            killed = f"exceeded wall-clock timeout ({timeout_s} s)"
        if killed:
            for q in ps.children(recursive=True) + [ps]:
                try:
                    q.kill()
                except psutil.Error:
                    pass
            break
        time.sleep(0.5)
    code = proc.wait()
    rec = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "pid": proc.pid,
        "command": " ".join(args),
        "peak_gb": round(peak / 1e9, 3),
        "exit_code": code,
        "elapsed_sec": round(time.time() - t0, 1),
        "termination_reason": killed,
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[guard] peak={rec['peak_gb']} GB, exit_code={code}, elapsed={rec['elapsed_sec']} s {killed}", flush=True)
    return code if not killed else 99


if __name__ == "__main__":
    sys.exit(main())
