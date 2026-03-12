"""
One-command node launcher with profile and preflight checks.

Examples:
  python start_node.py --id sat-01 --leader --profile demo
  python start_node.py --id sat-01 --use-hal --endpoint-kind hardware --profile pi-safe
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import requests


HERE = Path(__file__).resolve().parent
PROFILES_PATH = HERE / "run_profiles.json"
DEFAULT_NODE_CONFIG_PATH = HERE / "node_launch_config.json"
DEFAULT_ENV_PATH = HERE / ".env"


def load_profiles() -> dict[str, dict[str, Any]]:
    if not PROFILES_PATH.exists():
        return {}
    try:
        return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def check_cen(base_url: str, timeout_s: float = 2.0) -> tuple[bool, str]:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/status", timeout=timeout_s)
        if r.status_code >= 500:
            return False, f"CEN /status returned {r.status_code}"
        return True, "CEN reachable"
    except Exception as exc:
        return False, f"CEN unreachable: {exc}"


def load_json_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def load_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw or raw.startswith("#") or "=" not in raw:
                continue
            key, val = raw.split("=", 1)
            out[key.strip()] = val.strip().strip('"').strip("'")
    except Exception:
        return {}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Start node agent with preflight checks.")
    parser.add_argument("--id", default="", help="Node ID, e.g., sat-01 (optional if config provides it)")
    parser.add_argument("--leader", action="store_true")
    parser.add_argument("--profile", default="demo")
    parser.add_argument(
        "--config-source",
        default="auto",
        choices=["auto", "json", "env", "none"],
        help="Single config source for launch defaults.",
    )
    parser.add_argument("--config", default=str(DEFAULT_NODE_CONFIG_PATH), help="Path to JSON node config.")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_PATH), help="Path to .env file for node config.")
    parser.add_argument("--cen-base", default="", help="Override CEN base URL (e.g., http://192.168.1.10:8000)")
    parser.add_argument("--routing-mode", default=None, choices=["heuristic", "ml_shadow", "ml_live"])
    parser.add_argument("--model-path", default="")
    parser.add_argument("--resource-mode", default=None, choices=["simulated", "real", "hybrid"])
    parser.add_argument("--use-hal", action="store_true")
    parser.add_argument("--hal-mode", default=None, choices=["line_follow", "forward", "patrol", "stop"])
    parser.add_argument("--endpoint-kind", default=None, choices=["software", "hardware"])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    profiles = load_profiles()
    profile = profiles.get(args.profile, {})
    json_cfg = load_json_config(Path(args.config))
    env_cfg = load_env_file(Path(args.env_file))
    selected_cfg: dict[str, Any] = {}
    if args.config_source == "json":
        selected_cfg = json_cfg
    elif args.config_source == "env":
        selected_cfg = env_cfg
    elif args.config_source == "auto":
        selected_cfg = json_cfg if json_cfg else env_cfg

    node_id = args.id.strip() or str(selected_cfg.get("node_id", "")).strip()
    if not node_id:
        print("[ERR] Node ID missing. Provide --id or set node_id in config.")
        return 1

    leader_default = bool(selected_cfg.get("leader", False))
    use_hal_default = bool(selected_cfg.get("use_hal", False))
    hal_mode_default = str(selected_cfg.get("hal_mode", "line_follow"))
    endpoint_default = str(selected_cfg.get("endpoint_kind", "software"))
    resource_mode_default = str(selected_cfg.get("resource_mode", "hybrid"))
    routing_mode_default = str(selected_cfg.get("routing_mode", "heuristic"))
    model_path_default = str(selected_cfg.get("model_path", "model/model.pt"))

    cen_base = (
        args.cen_base.strip()
        or str(selected_cfg.get("cen_base", "")).strip()
        or os.getenv("CEN_BASE", "http://127.0.0.1:8000")
    )
    cen_ws = os.getenv("CEN_WS", cen_base.replace("http://", "ws://").replace("https://", "wss://") + "/ws_truth")
    traffic_prob = str(
        selected_cfg.get(
            "traffic_prob",
            env_cfg.get("SAT_HIL_NODE_TRAFFIC_PROB", profile.get("traffic_prob", 0.35)),
        )
    )

    routing_mode = args.routing_mode if args.routing_mode is not None else routing_mode_default
    model_path_raw = args.model_path.strip() if args.model_path else model_path_default
    resource_mode = args.resource_mode if args.resource_mode is not None else resource_mode_default
    hal_mode = args.hal_mode if args.hal_mode is not None else hal_mode_default
    endpoint_kind = args.endpoint_kind if args.endpoint_kind is not None else endpoint_default
    leader = bool(args.leader or leader_default)
    use_hal = bool(args.use_hal or use_hal_default)
    model_path = Path(model_path_raw)
    if not model_path.is_absolute():
        model_path = HERE / model_path

    errors: list[str] = []
    if not (HERE / "node_agent.py").exists():
        errors.append("Missing node_agent.py")
    if routing_mode in ("ml_shadow", "ml_live"):
        if not model_path.exists():
            errors.append(f"Model file not found: {model_path}")
    if hal_mode not in {"line_follow", "forward", "patrol", "stop"}:
        errors.append("hal_mode must be line_follow|forward|patrol|stop")
    if resource_mode not in {"simulated", "real", "hybrid"}:
        errors.append("resource_mode must be simulated|real|hybrid")
    if endpoint_kind not in {"software", "hardware"}:
        errors.append("endpoint_kind must be software|hardware")

    if use_hal and endpoint_kind == "software":
        endpoint_kind = "hardware"

    cen_ok, cen_msg = check_cen(cen_base)
    if not cen_ok:
        errors.append(cen_msg)

    if errors:
        for e in errors:
            print(f"[ERR] {e}")
        return 1

    print("[OK] Preflight passed.")
    print(f"[INFO] {cen_msg}")
    print(f"[INFO] Node: {node_id} | mode={routing_mode} | endpoint={endpoint_kind}")
    if selected_cfg:
        print(f"[INFO] Config source: {args.config_source}")
    if args.check_only:
        return 0

    cmd = [
        sys.executable,
        "node_agent.py",
        "--id",
        node_id,
        "--routing-mode",
        routing_mode,
        "--model-path",
        str(model_path),
        "--resource-mode",
        resource_mode,
        "--endpoint-kind",
        endpoint_kind,
        "--hal-mode",
        hal_mode,
    ]
    if leader:
        cmd.append("--leader")
    if use_hal:
        cmd.append("--use-hal")

    env = os.environ.copy()
    env["CEN_BASE"] = cen_base
    env["CEN_WS"] = cen_ws
    env["SAT_HIL_NODE_TRAFFIC_PROB"] = traffic_prob
    print("[RUN]", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(HERE), env=env)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
