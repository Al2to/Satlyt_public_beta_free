"""
One-command CEN launcher with profile and preflight support.

Examples:
  python start_cen.py --profile demo
  python start_cen.py --scenario generated_scenario2.json --port 8000
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import requests


HERE = Path(__file__).resolve().parent
PROFILES_PATH = HERE / "run_profiles.json"


def load_profiles() -> dict[str, dict[str, Any]]:
    if not PROFILES_PATH.exists():
        return {}
    try:
        return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def resolve_scenario_path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = HERE / raw
    return path


def port_open(host: str, port: int, timeout_s: float = 0.8) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def check_cen_status(base_url: str, timeout_s: float = 1.5) -> bool:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/status", timeout=timeout_s)
        return r.status_code < 500
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Start CEN with run profile and preflight checks.")
    parser.add_argument("--profile", default="demo", help="Run profile in run_profiles.json")
    parser.add_argument("--scenario", default="", help="Override scenario JSON filename/path.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--check-only", action="store_true", help="Run preflight checks only.")
    args = parser.parse_args()

    profiles = load_profiles()
    profile = profiles.get(args.profile, {})
    scenario_raw = args.scenario.strip() or str(profile.get("scenario", "contacts_5sat_sameplane_1500km.json"))
    scenario_path = resolve_scenario_path(scenario_raw)

    errors: list[str] = []
    if not (HERE / "cen_server.py").exists():
        errors.append("Missing cen_server.py")
    if not scenario_path.exists():
        errors.append(f"Scenario not found: {scenario_path}")

    if errors:
        for e in errors:
            print(f"[ERR] {e}")
        return 1

    client_base = f"http://127.0.0.1:{args.port}"
    if port_open("127.0.0.1", args.port):
        if check_cen_status(client_base):
            print(f"[INFO] CEN already reachable at {client_base}.")
        else:
            print(f"[WARN] Port {args.port} is in use but /status is not healthy.")
        return 0

    print("[OK] Preflight passed.")
    print(f"[INFO] Scenario: {scenario_path.name}")
    print(f"[INFO] Bind: {args.host}:{args.port}")
    if args.check_only:
        return 0

    cmd = [
        sys.executable,
        "cen_server.py",
        "--oef",
        str(scenario_path.name),
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    print("[RUN]", " ".join(cmd))
    # Keep it attached for operator visibility/control.
    proc = subprocess.run(cmd, cwd=str(HERE), env=os.environ.copy())
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())

