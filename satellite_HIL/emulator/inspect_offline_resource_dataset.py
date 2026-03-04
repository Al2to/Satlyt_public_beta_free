# inspect_offline_resource_dataset.py
#
# Quick data-quality checks for offline resource routing datasets (.csv or .csv.gz).
# Computes missing-value counts and basic stats for numeric columns.
#
# Usage:
#   python inspect_offline_resource_dataset.py --in offline_resource_routing_stk.csv.gz
#
import argparse
import csv
import gzip
import math
import os
from typing import Dict, List, Tuple


def _open_maybe_gz(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", newline="")
    return open(path, "r", newline="")


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except Exception:
        return False


def _update_stats(stats: Dict[str, Dict[str, float]], col: str, val: float) -> None:
    st = stats[col]
    st["count"] += 1
    st["sum"] += val
    st["sum_sq"] += val * val
    st["min"] = val if val < st["min"] else st["min"]
    st["max"] = val if val > st["max"] else st["max"]


def _finalize_stats(stats: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for col, st in stats.items():
        cnt = st["count"]
        if cnt == 0:
            out[col] = {"count": 0}
            continue
        mean = st["sum"] / cnt
        var = max(0.0, (st["sum_sq"] / cnt) - (mean * mean))
        out[col] = {
            "count": cnt,
            "min": st["min"],
            "max": st["max"],
            "mean": mean,
            "std": math.sqrt(var),
        }
    return out


def inspect(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with _open_maybe_gz(path) as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError("Empty CSV")

        missing: Dict[str, int] = {h: 0 for h in header}
        stats: Dict[str, Dict[str, float]] = {
            h: {"count": 0, "sum": 0.0, "sum_sq": 0.0, "min": float("inf"), "max": float("-inf")}
            for h in header
        }

        rows = 0
        for row in reader:
            rows += 1
            for i, h in enumerate(header):
                val = row[i] if i < len(row) else ""
                if val == "" or val.lower() == "nan":
                    missing[h] += 1
                    continue
                if _is_float(val):
                    _update_stats(stats, h, float(val))

    finalized = _finalize_stats(stats)

    print(f"[OK] rows={rows} cols={len(header)}")
    print("\nMissing values:")
    for h in header:
        if missing[h]:
            print(f"  {h}: {missing[h]}")

    print("\nNumeric stats (min/max/mean/std):")
    for h in header:
        st = finalized.get(h, {})
        if st.get("count", 0) > 0:
            print(f"  {h}: min={st['min']:.6g} max={st['max']:.6g} mean={st['mean']:.6g} std={st['std']:.6g}")

    # Basic validity checks for common fields
    checks: List[Tuple[str, str]] = [
        ("delay_s", "should be >= 0"),
        ("snr_dB", "no strict bound, but large negatives indicate bad scaling"),
        ("time_to_next_down_s", "should be >= 0"),
        ("self_cpu_load", "expected [0,1]"),
        ("cand_cpu_load", "expected [0,1]"),
        ("self_health_bad", "expected [0,1]"),
        ("cand_health_bad", "expected [0,1]"),
    ]

    print("\nQuick validity notes:")
    for col, note in checks:
        st = finalized.get(col)
        if not st or st.get("count", 0) == 0:
            continue
        print(f"  {col}: min={st['min']:.6g} max={st['max']:.6g} ({note})")


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect offline resource routing datasets for basic sanity.")
    p.add_argument("--in", dest="inp", required=True, help="Path to .csv or .csv.gz dataset")
    args = p.parse_args()
    inspect(args.inp)


if __name__ == "__main__":
    main()
