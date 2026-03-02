"""
Run benchmark matrix using minimum repeats from benchmark_requirements.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REQ = HERE / "benchmark_requirements.json"


def main() -> int:
    repeats = 3
    if REQ.exists():
        try:
            payload = json.loads(REQ.read_text(encoding="utf-8"))
            repeats = int(payload.get("min_repeats", repeats))
        except Exception:
            pass
    cmd = [
        sys.executable,
        str(HERE / "benchmark_matrix.py"),
        "--repeats",
        str(max(1, repeats)),
        "--auto-port",
    ]
    print("[RUN]", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(HERE))


if __name__ == "__main__":
    raise SystemExit(main())

