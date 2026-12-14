#!/usr/bin/env python3
"""Table 8 style from AWS logs in results/aws/."""
import re, statistics
from pathlib import Path

def medians(path):
    times = []
    with open(path, errors="ignore") as f:
        for line in f:
            m = re.search(r"elapsed time per iteration \(ms\):\s*([\d.]+)", line)
            if m:
                times.append(float(m.group(1)))
    return times[5:] if len(times) > 5 else times

aws = Path("results/aws")
print("=== Table 8 style (median of last 15 windows) ===")
for p in sorted(aws.glob("*.txt")):
    t = medians(p)
    if t:
        print(f"{p.name}: median {statistics.median(t):.1f} ms  (n={len(t)})")

# December 6, 2026: compare only runs within this session.
session = aws / "session_20261206"
runs = ("int8", "none", "fp8", "nvfp4", "nvfp4sr", "none-repeat")
expected_medians = (4421.8, 5483.6, 4188.3, 3740.9, 3757.0, 5768.9)

def session_windows(path):
    text = path.read_text(encoding="utf-8")
    records = re.findall(
        r"iteration\s+(\d+)\s*/\s*200\s*\|[^\n]*?elapsed time per iteration \(ms\):\s*([\d.]+)",
        text,
    )
    steps = [int(step) for step, _ in records]
    if steps != list(range(10, 201, 10)):
        raise ValueError(f"{path}: expected exactly 20 windows ending at steps 10..200, got {steps}")
    return [float(ms) for _, ms in records[5:]]

windows = {name: session_windows(session / name / "rank1.txt") for name in runs}
session_medians = {name: statistics.median(windows[name]) for name in runs}
for name, expected in zip(runs, expected_medians):
    if abs(session_medians[name] - expected) > 1e-6:
        raise ValueError(f"{name}: unexpected median {session_medians[name]} (expected {expected})")
print()
print("=== AWS session 20261206 (windows 6-20, n=15) ===")
print("run median_ms min_ms max_ms sd_ms speedup_vs_none speedup_vs_none_repeat")
for name in runs:
    w = windows[name]
    m = session_medians[name]
    print(f"{name} {m:.1f} {min(w):.1f} {max(w):.1f} {statistics.stdev(w):.1f} "
          f"{session_medians['none']/m:.3f} {session_medians['none-repeat']/m:.3f}")
