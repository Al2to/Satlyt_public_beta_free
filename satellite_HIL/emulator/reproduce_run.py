"""
Reproduce a prior run from a benchmark manifest.

This executes benchmark_matrix.py for exactly one scenario/mode/seed config
from the source manifest, with optional port auto-selection.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce one benchmark run from manifest.json")
    parser.add_argument("--manifest", required=True, help="Path to run manifest.json")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--auto-port", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    if not manifest_path.exists():
        print(f"[ERR] Manifest not found: {manifest_path}")
        return 1
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[ERR] Failed to parse manifest: {exc}")
        return 1

    cfg = payload.get("config", {})
    if not isinstance(cfg, dict):
        print("[ERR] Manifest missing config object.")
        return 1

    scenario = cfg.get("scenario")
    mode = cfg.get("mode")
    seed = cfg.get("seed")
    run_seconds = cfg.get("run_seconds", 120)
    model_path = cfg.get("model_path", "model/model.pt")
    tick_interval_s = cfg.get("tick_interval_s", 1.0)
    traffic_prob = cfg.get("traffic_prob", 0.35)
    fault_plan = cfg.get("fault_plan", {})

    if not scenario or not mode or seed is None:
        print("[ERR] Manifest config is missing scenario/mode/seed.")
        return 1

    cmd = [
        sys.executable,
        str(HERE / "benchmark_matrix.py"),
        "--repeats",
        "1",
        "--run-seconds",
        str(int(run_seconds)),
        "--seed-base",
        str(int(seed)),
        "--scenarios",
        str(scenario),
        "--modes",
        str(mode),
        "--model-path",
        str(model_path),
        "--tick-interval",
        str(float(tick_interval_s)),
        "--traffic-prob",
        str(float(traffic_prob)),
        "--port",
        str(int(args.port)),
        "--allow-under-min-repeats",
        "--allow-incomplete-matrix",
    ]

    if args.auto_port:
        cmd.append("--auto-port")
    if isinstance(fault_plan, dict) and fault_plan:
        cmd.extend(["--fault-plan-json", json.dumps(fault_plan)])

    print("[RUN]", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(HERE))


if __name__ == "__main__":
    raise SystemExit(main())

