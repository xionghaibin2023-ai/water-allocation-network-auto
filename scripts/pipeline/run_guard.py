# -*- coding: utf-8 -*-
"""运行守护：以子进程运行脚本，0.5 s 采样进程树 RSS，记录峰值；超过上限立即终止。

用法：python run_guard.py [--limit-gb 26] [--timeout-s 7200] <脚本.py> [参数...]
记录追加到 ../4_验证/峰值内存记录.jsonl（时间、PID、命令、峰值 GB、退出码、耗时）。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

LOG = Path(__file__).resolve().parents[1] / "4_验证" / "峰值内存记录.jsonl"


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
            limit_gb = float(args[1]); args = args[2:]
        elif args[0] == "--timeout-s":
            timeout_s = float(args[1]); args = args[2:]
        else:
            raise SystemExit(f"未知参数 {args[0]}")
    cmd = [sys.executable, "-X", "utf8"] + args
    t0 = time.time()
    proc = subprocess.Popen(cmd)
    ps = psutil.Process(proc.pid)
    peak, killed = 0, ""
    while proc.poll() is None:
        peak = max(peak, tree_rss(ps))
        if peak > limit_gb * 1e9:
            killed = f"超过内存上限 {limit_gb} GB"
        elif time.time() - t0 > timeout_s:
            killed = f"超时 {timeout_s} s"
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
        "时间": datetime.now().isoformat(timespec="seconds"), "PID": proc.pid,
        "命令": " ".join(args), "峰值GB": round(peak / 1e9, 3), "退出码": code,
        "耗时秒": round(time.time() - t0, 1), "终止原因": killed,
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[guard] 峰值 {rec['峰值GB']} GB，退出码 {code}，耗时 {rec['耗时秒']} s {killed}", flush=True)
    return code if not killed else 99


if __name__ == "__main__":
    sys.exit(main())
