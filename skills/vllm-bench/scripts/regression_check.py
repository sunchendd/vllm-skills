#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
regression_check.py — Compare benchmark results against a baseline.

Usage:
    python3 regression_check.py <baseline.json> <current.json>

Exit code:
    0  all metrics within threshold
    1  one or more metrics regressed
"""

import json
import sys

# Thresholds for regression detection.
# Negative value = alert if metric drops more than this fraction (e.g. throughput).
# Positive value = alert if metric increases more than this fraction (e.g. latency).
THRESHOLDS: dict[str, float] = {
    "throughput":    -0.05,   # alert if throughput drops > 5%
    "mean_ttft_ms":  +0.10,   # alert if TTFT increases > 10%
    "mean_tpot_ms":  +0.10,   # alert if TPOT increases > 10%
    "mean_itl_ms":   +0.10,   # alert if ITL increases > 10%
}


def compare(baseline_path: str, current_path: str) -> bool:
    with open(baseline_path) as f:
        baseline = json.load(f)
    with open(current_path) as f:
        current = json.load(f)

    print(f"Baseline : {baseline_path}")
    print(f"Current  : {current_path}")
    print("-" * 60)

    passed = True
    for metric, threshold in THRESHOLDS.items():
        b = baseline.get(metric)
        c = current.get(metric)
        if b is None or c is None:
            print(f"  {metric:<20} SKIP (not in one of the result files)")
            continue
        if b == 0:
            print(f"  {metric:<20} SKIP (baseline is zero)")
            continue

        delta = (c - b) / abs(b)
        ok = (delta >= threshold) if threshold < 0 else (delta <= threshold)
        status = "OK" if ok else "REGRESSED"
        if not ok:
            passed = False
        print(f"  {metric:<20} {b:>10.2f} → {c:>10.2f}  ({delta:>+7.1%})  [{status}]")

    print("-" * 60)
    if passed:
        print("Result: PASS — no regressions detected")
    else:
        print("Result: FAIL — regression(s) detected")
    return passed


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <baseline.json> <current.json>")
        sys.exit(2)
    ok = compare(sys.argv[1], sys.argv[2])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
