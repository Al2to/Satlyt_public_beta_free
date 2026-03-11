"""
One-click benchmark runner for scenario x routing mode matrix.

Implements checklist items:
- one-click benchmark command
- run manifest hashing
- run registry
- comparison report + artifact bundle

Example:
  python benchmark_matrix.py --profile demo --run-seconds 120 --repeats 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests


HERE = Path(__file__).resolve().parent
PROFILES_PATH = HERE / "run_profiles.json"
REQUIREMENTS_PATH = HERE / "benchmark_requirements.json"
OUTPUT_ROOT = HERE / "logs" / "benchmarks"
REGISTRY_PATH = OUTPUT_ROOT / "run_registry.csv"
MODES = ["heuristic", "ml_shadow", "ml_live"]
DEFAULT_SCENARIOS = [
    "contacts_5sat_sameplane_1500km.json",
    "contacts_5sat_intermittent_1500km.json",
    "contacts_poliastro_full.json",
]
DEFAULT_REQUIREMENTS: dict[str, Any] = {
    "min_repeats": 3,
    "enforce_min_repeats": True,
    "enforce_scenario_matrix": True,
    "scenario_groups": {
        "same_plane": ["contacts_5sat_sameplane_1500km.json"],
        "multi_plane": ["contacts_poliastro_full.json"],
        "counter_rotating": ["contacts_5sat_intermittent_1500km.json"],
    },
    "thresholds": {
        "default": {
            "delivery_rate_min": 0.90,
            "drops_max": 25.0,
            "avg_latency_s_max": 2.5,
            "p95_latency_s_max": 5.0,
            "handoff_rate_max": 0.35,
            "cpu_load_p95_max": 0.95,
            "compute_queue_p95_max": 180.0,
            "control_loop_p95_ms_max": 250.0,
            "tick_overrun_rate_max": 0.10,
        },
        "demo": {
            "delivery_rate_min": 0.90,
            "drops_max": 25.0,
            "avg_latency_s_max": 2.5,
            "p95_latency_s_max": 5.0,
            "handoff_rate_max": 0.35,
            "cpu_load_p95_max": 0.95,
            "compute_queue_p95_max": 180.0,
            "control_loop_p95_ms_max": 250.0,
            "tick_overrun_rate_max": 0.10,
        },
        "stress": {
            "delivery_rate_min": 0.80,
            "drops_max": 100.0,
            "avg_latency_s_max": 3.5,
            "p95_latency_s_max": 6.5,
            "handoff_rate_max": 0.45,
            "cpu_load_p95_max": 0.98,
            "compute_queue_p95_max": 195.0,
            "control_loop_p95_ms_max": 400.0,
            "tick_overrun_rate_max": 0.20,
        },
        "long-run": {
            "delivery_rate_min": 0.92,
            "drops_max": 75.0,
            "avg_latency_s_max": 3.0,
            "p95_latency_s_max": 5.5,
            "handoff_rate_max": 0.40,
            "cpu_load_p95_max": 0.92,
            "compute_queue_p95_max": 160.0,
            "control_loop_p95_ms_max": 180.0,
            "tick_overrun_rate_max": 0.06,
        },
    },
}


@dataclass
class RunConfig:
    scenario: str
    mode: str
    repeat_idx: int
    run_seconds: int
    port: int
    traffic_prob: float
    tick_interval_s: float
    model_path: str
    seed: int
    fault_plan: dict[str, Any]


def sha256_file(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_json(data: dict[str, Any]) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_profiles() -> dict[str, dict[str, Any]]:
    if not PROFILES_PATH.exists():
        return {}
    try:
        return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def load_requirements(path: Path) -> dict[str, Any]:
    data = DEFAULT_REQUIREMENTS.copy()
    if not path.exists():
        return data
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return data
    if not isinstance(loaded, dict):
        return data
    for key in ("min_repeats", "enforce_min_repeats", "enforce_scenario_matrix", "scenario_groups", "thresholds"):
        if key in loaded:
            data[key] = loaded[key]
    return data


def find_missing_scenario_groups(
    scenarios: list[str],
    scenario_groups: dict[str, list[str]],
) -> list[str]:
    selected = set(scenarios)
    missing: list[str] = []
    for group, candidates in scenario_groups.items():
        if not isinstance(candidates, list):
            missing.append(group)
            continue
        if not any(isinstance(name, str) and name in selected for name in candidates):
            missing.append(group)
    return missing


def evaluate_threshold(value: Any, op: str, threshold: float) -> bool:
    if value is None or pd.isna(value):
        return False
    v = float(value)
    if op == "min":
        return v >= threshold
    if op == "max":
        return v <= threshold
    return False


def build_pass_fail_report(
    grouped_df: pd.DataFrame,
    profile: str,
    thresholds: dict[str, Any],
    min_repeats: int,
) -> pd.DataFrame:
    checks = [
        ("delivery_rate_mean", "min", "delivery_rate_min"),
        ("drops_mean", "max", "drops_max"),
        ("avg_latency_s_mean", "max", "avg_latency_s_max"),
        ("p95_latency_s_mean", "max", "p95_latency_s_max"),
        ("handoff_rate_mean", "max", "handoff_rate_max"),
        ("cpu_load_p95_mean", "max", "cpu_load_p95_max"),
        ("compute_queue_p95_mean", "max", "compute_queue_p95_max"),
        ("control_loop_p95_ms_mean", "max", "control_loop_p95_ms_max"),
        ("tick_overrun_rate_mean", "max", "tick_overrun_rate_max"),
    ]
    rows: list[dict[str, Any]] = []
    for _, row in grouped_df.iterrows():
        out: dict[str, Any] = {
            "scenario": row["scenario"],
            "routing_mode": row["routing_mode"],
            "runs": int(row["runs"]),
            "profile": profile,
            "meets_min_repeats": int(row["runs"]) >= int(min_repeats),
        }
        all_ok = out["meets_min_repeats"]
        for metric_col, op, threshold_key in checks:
            threshold_val = thresholds.get(threshold_key)
            ok_col = f"{metric_col}_pass"
            threshold_col = f"{threshold_key}_threshold"
            if threshold_val is None:
                out[ok_col] = True
            else:
                out[ok_col] = evaluate_threshold(row.get(metric_col), op, float(threshold_val))
            out[threshold_col] = threshold_val
            all_ok = all_ok and bool(out[ok_col])
        out["overall_pass"] = all_ok
        rows.append(out)
    return pd.DataFrame(rows)


def scenario_node_ids(path: Path) -> list[str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    nodes: set[str] = set()
    for tick in payload:
        if not isinstance(tick, dict):
            continue
        for v in tick.get("vehicles", []) or []:
            if isinstance(v, dict) and isinstance(v.get("id"), str):
                nodes.add(v["id"])
        for c in tick.get("contacts", []) or []:
            if not isinstance(c, dict):
                continue
            a, b = c.get("a"), c.get("b")
            if isinstance(a, str):
                nodes.add(a)
            if isinstance(b, str):
                nodes.add(b)
    return sorted(nodes)


def wait_http_ok(url: str, timeout_s: float = 10.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=1.5)
            if r.status_code < 500:
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def post_json(url: str, payload: dict[str, Any], timeout_s: float = 5.0) -> tuple[bool, dict[str, Any]]:
    try:
        r = requests.post(url, json=payload, timeout=timeout_s)
        try:
            data = r.json()
        except Exception:
            data = {"raw": r.text[:500]}
        return (r.status_code < 400), data
    except Exception as exc:
        return False, {"error": str(exc)}


def put_json(url: str, payload: dict[str, Any], timeout_s: float = 5.0) -> tuple[bool, dict[str, Any]]:
    try:
        r = requests.put(url, json=payload, timeout=timeout_s)
        try:
            data = r.json()
        except Exception:
            data = {"raw": r.text[:500]}
        return (r.status_code < 400), data
    except Exception as exc:
        return False, {"error": str(exc)}


def is_port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, int(port)))
            return True
        except OSError:
            return False


def find_free_port(start_port: int, host: str = "127.0.0.1", max_tries: int = 100) -> int:
    for offset in range(max_tries):
        candidate = int(start_port) + offset
        if is_port_available(host, candidate):
            return candidate
    raise RuntimeError(f"No free port found in [{start_port}, {start_port + max_tries - 1}]")


def clear_log_files() -> None:
    patterns = [
        "packet_log.csv",
        "packet_log_dropped_packet.csv",
        "packet_log_routing_decisions.csv",
        "sat-*_tick_timing_log.csv",
        "sat-*_packet_log.csv",
        "sat-*_packet_log_dropped_packet.csv",
        "sat-*_packet_log_routing_decisions.csv",
    ]
    for pattern in patterns:
        for p in HERE.glob(pattern):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass


def stop_process(proc: subprocess.Popen | None) -> None:
    if not proc:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def summarize_packets() -> dict[str, Any]:
    delivery_total = 0
    drop_total = 0
    latencies: list[float] = []
    hops: list[float] = []
    handoff_chosen_total = 0
    decision_chosen_total = 0

    for f in HERE.glob("sat-*_packet_log.csv"):
        df = pd.read_csv(f) if f.exists() and f.stat().st_size > 0 else pd.DataFrame()
        delivery_total += int(len(df))
        if not df.empty:
            if "latency_s" in df.columns:
                lat = pd.to_numeric(df["latency_s"], errors="coerce").dropna().tolist()
                latencies.extend(float(x) for x in lat)
            if "hops" in df.columns:
                hp = pd.to_numeric(df["hops"], errors="coerce").dropna().tolist()
                hops.extend(float(x) for x in hp)

    for f in HERE.glob("sat-*_packet_log_dropped_packet.csv"):
        df = pd.read_csv(f) if f.exists() and f.stat().st_size > 0 else pd.DataFrame()
        drop_total += int(len(df))

    for f in HERE.glob("sat-*_packet_log_routing_decisions.csv"):
        df = pd.read_csv(f) if f.exists() and f.stat().st_size > 0 else pd.DataFrame()
        if df.empty:
            continue
        if "chosen_flag" in df.columns:
            chosen = df[pd.to_numeric(df["chosen_flag"], errors="coerce").fillna(0).astype(int) == 1]
            decision_chosen_total += int(len(chosen))
            if "handoff_flag" in chosen.columns:
                handoff_chosen_total += int(
                    pd.to_numeric(chosen["handoff_flag"], errors="coerce").fillna(0).astype(int).sum()
                )

    total = delivery_total + drop_total
    return {
        "deliveries": delivery_total,
        "drops": drop_total,
        "total": total,
        "delivery_rate": (delivery_total / total) if total > 0 else 0.0,
        "avg_latency_s": (sum(latencies) / len(latencies)) if latencies else None,
        "p95_latency_s": float(pd.Series(latencies).quantile(0.95)) if latencies else None,
        "avg_hops": (sum(hops) / len(hops)) if hops else None,
        "handoff_rate": (handoff_chosen_total / decision_chosen_total) if decision_chosen_total > 0 else 0.0,
        "decision_count": decision_chosen_total,
        "handoff_count": handoff_chosen_total,
    }


def _to_num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return None


def summarize_resource_health() -> dict[str, Any]:
    cpu_samples: list[float] = []
    compute_q_samples: list[float] = []
    service_rate_samples: list[float] = []
    loop_latency_samples: list[float] = []
    overrun_total = 0
    missed_total = 0
    tick_rows_total = 0

    for f in HERE.glob("sat-*_packet_log_routing_decisions.csv"):
        if not f.exists() or f.stat().st_size <= 0:
            continue
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if df.empty or "features_json" not in df.columns:
            continue
        if "chosen_flag" in df.columns:
            chosen_mask = pd.to_numeric(df["chosen_flag"], errors="coerce").fillna(0).astype(int) == 1
            df = df[chosen_mask]
        for raw in df["features_json"].dropna().tolist():
            payload: dict[str, Any] = {}
            if isinstance(raw, dict):
                payload = raw
            elif isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        payload = parsed
                except Exception:
                    payload = {}
            if not payload:
                continue
            cpu = _to_num(payload.get("self_cpu_load"))
            cq = _to_num(payload.get("self_compute_queue"))
            sr = _to_num(payload.get("self_service_rate"))
            if cpu is not None:
                cpu_samples.append(cpu)
            if cq is not None:
                compute_q_samples.append(cq)
            if sr is not None:
                service_rate_samples.append(sr)

    for f in HERE.glob("sat-*_tick_timing_log.csv"):
        if not f.exists() or f.stat().st_size <= 0:
            continue
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if df.empty:
            continue
        tick_rows_total += int(len(df))
        if "control_loop_latency_ms" in df.columns:
            vals = pd.to_numeric(df["control_loop_latency_ms"], errors="coerce").dropna().tolist()
            loop_latency_samples.extend(float(x) for x in vals)
        if "tick_overrun_count" in df.columns:
            vals = pd.to_numeric(df["tick_overrun_count"], errors="coerce").dropna().tolist()
            if vals:
                overrun_total += int(vals[-1])
        if "tick_missed_count" in df.columns:
            vals = pd.to_numeric(df["tick_missed_count"], errors="coerce").dropna().tolist()
            if vals:
                missed_total += int(vals[-1])

    return {
        "cpu_load_p95": float(pd.Series(cpu_samples).quantile(0.95)) if cpu_samples else None,
        "compute_queue_p95": float(pd.Series(compute_q_samples).quantile(0.95)) if compute_q_samples else None,
        "service_rate_p05": float(pd.Series(service_rate_samples).quantile(0.05)) if service_rate_samples else None,
        "control_loop_p95_ms": float(pd.Series(loop_latency_samples).quantile(0.95)) if loop_latency_samples else None,
        "tick_overrun_total": int(overrun_total),
        "tick_missed_total": int(missed_total),
        "tick_rows_total": int(tick_rows_total),
        "tick_overrun_rate": (float(overrun_total) / float(tick_rows_total)) if tick_rows_total > 0 else None,
    }


def archive_run_files(run_dir: Path) -> int:
    run_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    patterns = [
        "packet_log.csv",
        "packet_log_dropped_packet.csv",
        "packet_log_routing_decisions.csv",
        "sat-*_tick_timing_log.csv",
        "sat-*_packet_log.csv",
        "sat-*_packet_log_dropped_packet.csv",
        "sat-*_packet_log_routing_decisions.csv",
    ]
    for pattern in patterns:
        for src in HERE.glob(pattern):
            if not src.exists():
                continue
            try:
                (run_dir / src.name).write_bytes(src.read_bytes())
                copied += 1
            except Exception:
                pass
    return copied


def bundle_dir(run_root: Path) -> Path:
    zip_path = run_root.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in run_root.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(run_root))
    return zip_path


def parse_fault_plan(raw: str) -> dict[str, Any]:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"invalid --fault-plan-json: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--fault-plan-json must be a JSON object")
    return parsed


def load_fault_plan(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def run_once(cfg: RunConfig, out_root: Path) -> dict[str, Any]:
    scenario_path = (HERE / cfg.scenario).resolve()
    node_ids = scenario_node_ids(scenario_path)
    if not node_ids:
        node_ids = [f"sat-{i:02d}" for i in range(1, 6)]

    clear_log_files()
    cen_cmd = [sys.executable, "cen_server.py", "--oef", scenario_path.name, "--port", str(cfg.port)]
    cen_proc = subprocess.Popen(cen_cmd, cwd=str(HERE), env=os.environ.copy())
    node_procs: dict[str, subprocess.Popen] = {}
    node_cmds: dict[str, tuple[list[str], dict[str, str]]] = {}
    run_started = datetime.now().isoformat(timespec="seconds")

    try:
        base = f"http://127.0.0.1:{cfg.port}"
        if not wait_http_ok(f"{base}/status", timeout_s=12.0):
            raise RuntimeError("CEN did not become reachable")

        post_json(
            f"{base}/mission/config",
            {"seed": cfg.seed, "tick_interval_s": cfg.tick_interval_s, "routing_mode": cfg.mode, "traffic_prob": cfg.traffic_prob},
        )
        post_json(f"{base}/mission/load_scenario", {"path": scenario_path.name})

        for idx, node_id in enumerate(node_ids):
            cmd = [
                sys.executable,
                "node_agent.py",
                "--id",
                node_id,
                "--routing-mode",
                cfg.mode,
                "--model-path",
                cfg.model_path,
            ]
            if idx == 0:
                cmd.append("--leader")
            env = os.environ.copy()
            env["CEN_BASE"] = base
            env["CEN_WS"] = f"ws://127.0.0.1:{cfg.port}/ws_truth"
            env["SAT_HIL_NODE_TRAFFIC_PROB"] = str(cfg.traffic_prob)
            node_cmds[node_id] = (cmd, env)
            node_procs[node_id] = subprocess.Popen(cmd, cwd=str(HERE), env=env)

        time.sleep(2.0)
        post_json(f"{base}/mission/start", {})

        fault_meta = {"applied_events": []}
        events: list[dict[str, Any]] = []

        dropout = cfg.fault_plan.get("node_dropout")
        if isinstance(dropout, dict):
            node_id = str(dropout.get("node_id", "")).strip()
            start_s = float(dropout.get("start_s", 0.0))
            duration_s = float(dropout.get("duration_s", 0.0))
            restart = bool(dropout.get("restart", True))
            if node_id:
                events.append({"at_s": max(0.0, start_s), "kind": "dropout_start", "node_id": node_id, "restart": restart})
                if restart and duration_s > 0:
                    events.append(
                        {"at_s": max(0.0, start_s + duration_s), "kind": "dropout_end", "node_id": node_id, "restart": restart}
                    )

        hb = cfg.fault_plan.get("heartbeat_delay")
        if isinstance(hb, dict):
            node_id = str(hb.get("node_id", "")).strip()
            start_s = float(hb.get("start_s", 0.0))
            duration_s = float(hb.get("duration_s", 0.0))
            delayed_interval_s = float(hb.get("interval_s", 15.0))
            baseline_interval_s = float(hb.get("baseline_interval_s", 5.0))
            if node_id:
                events.append(
                    {
                        "at_s": max(0.0, start_s),
                        "kind": "heartbeat_delay_start",
                        "node_id": node_id,
                        "interval_s": delayed_interval_s,
                    }
                )
                if duration_s > 0:
                    events.append(
                        {
                            "at_s": max(0.0, start_s + duration_s),
                            "kind": "heartbeat_delay_end",
                            "node_id": node_id,
                            "interval_s": baseline_interval_s,
                        }
                    )

        traffic = cfg.fault_plan.get("traffic_burst")
        if isinstance(traffic, dict):
            start_s = float(traffic.get("start_s", 0.0))
            duration_s = float(traffic.get("duration_s", 0.0))
            burst_prob = float(traffic.get("prob", cfg.traffic_prob))
            baseline_prob = float(traffic.get("baseline_prob", cfg.traffic_prob))
            events.append({"at_s": max(0.0, start_s), "kind": "traffic_burst_start", "traffic_prob": burst_prob})
            if duration_s > 0:
                events.append({"at_s": max(0.0, start_s + duration_s), "kind": "traffic_burst_end", "traffic_prob": baseline_prob})

        loss = cfg.fault_plan.get("loss_burst")
        if isinstance(loss, dict):
            start_s = float(loss.get("start_s", 0.0))
            duration_s = float(loss.get("duration_s", 0.0))
            mult = float(loss.get("multiplier", 1.0))
            baseline_mult = float(loss.get("baseline_multiplier", 1.0))
            events.append({"at_s": max(0.0, start_s), "kind": "loss_burst_start", "loss_multiplier": mult})
            if duration_s > 0:
                events.append({"at_s": max(0.0, start_s + duration_s), "kind": "loss_burst_end", "loss_multiplier": baseline_mult})

        leader = cfg.fault_plan.get("force_leader_handoff")
        if isinstance(leader, dict):
            at_s = float(leader.get("at_s", 0.0))
            leader_id = str(leader.get("leader_id", "")).strip()
            if leader_id:
                events.append({"at_s": max(0.0, at_s), "kind": "force_leader_handoff", "leader_id": leader_id})

        events.sort(key=lambda x: (float(x.get("at_s", 0.0)), str(x.get("kind", ""))))
        event_idx = 0
        start_clock = time.time()
        while (time.time() - start_clock) < cfg.run_seconds:
            elapsed = time.time() - start_clock
            while event_idx < len(events) and elapsed >= float(events[event_idx].get("at_s", 0.0)):
                evt = events[event_idx]
                event_idx += 1
                kind = evt.get("kind")
                if kind == "dropout_start":
                    node_id = evt.get("node_id")
                    proc = node_procs.get(node_id)
                    stop_process(proc)
                    fault_meta["applied_events"].append({"at_s": round(elapsed, 3), "event": kind, "node_id": node_id})
                elif kind == "dropout_end":
                    node_id = evt.get("node_id")
                    cmd_env = node_cmds.get(node_id)
                    if cmd_env:
                        cmd, env = cmd_env
                        node_procs[node_id] = subprocess.Popen(cmd, cwd=str(HERE), env=env)
                    fault_meta["applied_events"].append({"at_s": round(elapsed, 3), "event": kind, "node_id": node_id})
                elif kind in ("heartbeat_delay_start", "heartbeat_delay_end"):
                    ok, data = post_json(
                        f"{base}/mission/config",
                        {
                            "heartbeat_interval_s": float(evt.get("interval_s", 5.0)),
                            "heartbeat_target_node": str(evt.get("node_id", "")),
                        },
                    )
                    fault_meta["applied_events"].append(
                        {
                            "at_s": round(elapsed, 3),
                            "event": kind,
                            "ok": ok,
                            "response": data,
                            "node_id": evt.get("node_id"),
                            "interval_s": evt.get("interval_s"),
                        }
                    )
                elif kind in ("traffic_burst_start", "traffic_burst_end"):
                    ok, data = post_json(f"{base}/mission/config", {"traffic_prob": float(evt.get("traffic_prob", cfg.traffic_prob))})
                    fault_meta["applied_events"].append(
                        {
                            "at_s": round(elapsed, 3),
                            "event": kind,
                            "ok": ok,
                            "response": data,
                            "traffic_prob": evt.get("traffic_prob"),
                        }
                    )
                elif kind in ("loss_burst_start", "loss_burst_end"):
                    ok, data = post_json(
                        f"{base}/mission/config",
                        {"loss_burst_multiplier": float(evt.get("loss_multiplier", 1.0))},
                    )
                    fault_meta["applied_events"].append(
                        {
                            "at_s": round(elapsed, 3),
                            "event": kind,
                            "ok": ok,
                            "response": data,
                            "loss_multiplier": evt.get("loss_multiplier"),
                        }
                    )
                elif kind == "force_leader_handoff":
                    ok, data = post_json(f"{base}/set_leader", {"leader": str(evt.get("leader_id"))})
                    fault_meta["applied_events"].append(
                        {
                            "at_s": round(elapsed, 3),
                            "event": kind,
                            "ok": ok,
                            "response": data,
                            "leader_id": evt.get("leader_id"),
                        }
                    )
            time.sleep(0.2)
        post_json(f"{base}/mission/stop", {})

        metrics = {**summarize_packets(), **summarize_resource_health()}
        model_hash = sha256_file((HERE / cfg.model_path).resolve()) if cfg.mode != "heuristic" else ""
        config_obj = {
            "scenario": scenario_path.name,
            "mode": cfg.mode,
            "repeat_idx": cfg.repeat_idx,
            "run_seconds": cfg.run_seconds,
            "traffic_prob": cfg.traffic_prob,
            "tick_interval_s": cfg.tick_interval_s,
            "seed": cfg.seed,
            "node_ids": node_ids,
            "model_path": cfg.model_path,
            "fault_plan": cfg.fault_plan,
        }
        manifest = {
            "run_started": run_started,
            "run_finished": datetime.now().isoformat(timespec="seconds"),
            "scenario_sha256": sha256_file(scenario_path),
            "model_sha256": model_hash,
            "config_sha256": sha256_json(config_obj),
            "config": config_obj,
            "metrics": metrics,
            "faults": fault_meta,
        }

        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{cfg.mode}_{cfg.repeat_idx}_{scenario_path.stem}"
        run_dir = out_root / run_id
        raw_count = archive_run_files(run_dir)
        manifest["raw_files_copied"] = raw_count
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "run_id": run_id,
            "scenario": scenario_path.name,
            "routing_mode": cfg.mode,
            "repeat_idx": cfg.repeat_idx,
            "seed": cfg.seed,
            **metrics,
            "scenario_sha256": manifest["scenario_sha256"],
            "model_sha256": manifest["model_sha256"],
            "config_sha256": manifest["config_sha256"],
            "fault_plan": json.dumps(cfg.fault_plan, separators=(",", ":")),
            "run_dir": str(run_dir),
        }
    finally:
        for proc in node_procs.values():
            stop_process(proc)
        stop_process(cen_proc)


def append_registry(rows: list[dict[str, Any]]) -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame(rows)
    if REGISTRY_PATH.exists() and REGISTRY_PATH.stat().st_size > 0:
        df_old = pd.read_csv(REGISTRY_PATH)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(REGISTRY_PATH, index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run scenario x routing-mode benchmark matrix.")
    parser.add_argument("--profile", default="demo")
    parser.add_argument("--run-seconds", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--model-path", default="model/model.pt")
    parser.add_argument("--traffic-prob", type=float, default=-1.0)
    parser.add_argument("--tick-interval", type=float, default=-1.0)
    parser.add_argument("--modes", default="", help="Comma list of routing modes. Empty uses heuristic,ml_shadow,ml_live.")
    parser.add_argument("--auto-port", action="store_true", help="If the requested port is busy, auto-pick a free one.")
    parser.add_argument("--requirements-path", default=str(REQUIREMENTS_PATH))
    parser.add_argument("--fault-plan-path", default="", help="Path to JSON file with fault plan.")
    parser.add_argument("--fault-plan-json", default="", help="Inline JSON object with fault plan.")
    parser.add_argument(
        "--allow-under-min-repeats",
        action="store_true",
        help="Allow runs with repeats below configured minimum repeats.",
    )
    parser.add_argument(
        "--allow-incomplete-matrix",
        action="store_true",
        help="Allow scenario selections that do not cover all required scenario groups.",
    )
    parser.add_argument(
        "--scenarios",
        default="",
        help="Comma list of scenario json files. Empty uses default matrix.",
    )
    args = parser.parse_args()

    profiles = load_profiles()
    profile = profiles.get(args.profile, {})
    requirements = load_requirements(Path(args.requirements_path))
    run_seconds = args.run_seconds if args.run_seconds > 0 else int(profile.get("run_seconds", 120))
    traffic_prob = args.traffic_prob if args.traffic_prob >= 0 else float(profile.get("traffic_prob", 0.35))
    tick_interval = args.tick_interval if args.tick_interval > 0 else float(profile.get("tick_interval_s", 1.0))
    if args.scenarios.strip():
        scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    else:
        scenarios = [s for s in DEFAULT_SCENARIOS if (HERE / s).exists()]
    if args.modes.strip():
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    else:
        modes = list(MODES)
    invalid_modes = [m for m in modes if m not in MODES]
    if invalid_modes:
        print(f"[ERR] Invalid routing mode(s): {', '.join(invalid_modes)}")
        return 1
    fault_plan: dict[str, Any] = {}
    if args.fault_plan_path.strip():
        fault_plan = load_fault_plan(Path(args.fault_plan_path))
    if args.fault_plan_json.strip():
        inline = parse_fault_plan(args.fault_plan_json)
        fault_plan = {**fault_plan, **inline}
    if requirements.get("fault_plan") and isinstance(requirements.get("fault_plan"), dict):
        # Requirement file can define defaults; explicit CLI fault plan overrides keys.
        default_fault = requirements.get("fault_plan")
        fault_plan = {**default_fault, **fault_plan}

    if not scenarios:
        print("[ERR] No scenarios found for benchmark.")
        return 1
    selected_port = int(args.port)
    if args.auto_port:
        selected_port = find_free_port(selected_port)
        if selected_port != int(args.port):
            print(f"[INFO] Requested port {args.port} busy. Using free port {selected_port}.")
    elif not is_port_available("127.0.0.1", selected_port):
        print(f"[ERR] Port {selected_port} is busy. Stop the other process or use --port/--auto-port.")
        return 1
    min_repeats = int(requirements.get("min_repeats", 3))
    enforce_min_repeats = bool(requirements.get("enforce_min_repeats", True))
    if enforce_min_repeats and args.repeats < min_repeats and not args.allow_under_min_repeats:
        print(
            f"[ERR] repeats={args.repeats} is below min_repeats={min_repeats}. "
            "Use --allow-under-min-repeats to override."
        )
        return 1
    scenario_groups = requirements.get("scenario_groups", {})
    missing_groups = (
        find_missing_scenario_groups(scenarios, scenario_groups) if isinstance(scenario_groups, dict) and scenario_groups else []
    )
    enforce_matrix = bool(requirements.get("enforce_scenario_matrix", True))
    if enforce_matrix and missing_groups and not args.allow_incomplete_matrix:
        print(
            "[ERR] Scenario matrix is incomplete. Missing groups: "
            + ", ".join(missing_groups)
            + ". Use --allow-incomplete-matrix to override."
        )
        return 1

    bench_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = OUTPUT_ROOT / f"benchmark_{bench_id}"
    out_root.mkdir(parents=True, exist_ok=True)
    coverage_payload = {
        "selected_scenarios": scenarios,
        "scenario_groups": scenario_groups,
        "missing_groups": missing_groups,
        "min_repeats": min_repeats,
        "repeats_requested": args.repeats,
        "profile": args.profile,
        "port": selected_port,
        "fault_plan": fault_plan,
        "modes": modes,
    }
    (out_root / "matrix_coverage.json").write_text(json.dumps(coverage_payload, indent=2), encoding="utf-8")

    all_rows: list[dict[str, Any]] = []
    try:
        for scenario in scenarios:
            for mode in modes:
                for i in range(args.repeats):
                    seed = args.seed_base + i
                    cfg = RunConfig(
                        scenario=scenario,
                        mode=mode,
                        repeat_idx=i,
                        run_seconds=run_seconds,
                        port=selected_port,
                        traffic_prob=traffic_prob,
                        tick_interval_s=tick_interval,
                        model_path=args.model_path,
                        seed=seed,
                        fault_plan=fault_plan,
                    )
                    print(f"[RUN] scenario={scenario} mode={mode} rep={i} seed={seed}")
                    row = run_once(cfg, out_root)
                    all_rows.append(row)
                    pd.DataFrame(all_rows).to_csv(out_root / "runs_raw.csv", index=False)
    except KeyboardInterrupt:
        print("[WARN] Interrupted by user. Saving partial results.")
    except Exception as exc:
        print(f"[ERR] Benchmark failed: {exc}")

    if not all_rows:
        return 1

    runs_df = pd.DataFrame(all_rows)
    runs_df.to_csv(out_root / "runs_raw.csv", index=False)

    grouped = (
        runs_df.groupby(["scenario", "routing_mode"], dropna=False)
        .agg(
            deliveries_mean=("deliveries", "mean"),
            deliveries_std=("deliveries", "std"),
            drops_mean=("drops", "mean"),
            drops_std=("drops", "std"),
            delivery_rate_mean=("delivery_rate", "mean"),
            delivery_rate_std=("delivery_rate", "std"),
            avg_latency_s_mean=("avg_latency_s", "mean"),
            avg_latency_s_std=("avg_latency_s", "std"),
            p95_latency_s_mean=("p95_latency_s", "mean"),
            p95_latency_s_std=("p95_latency_s", "std"),
            avg_hops_mean=("avg_hops", "mean"),
            avg_hops_std=("avg_hops", "std"),
            handoff_rate_mean=("handoff_rate", "mean"),
            handoff_rate_std=("handoff_rate", "std"),
            cpu_load_p95_mean=("cpu_load_p95", "mean"),
            cpu_load_p95_std=("cpu_load_p95", "std"),
            compute_queue_p95_mean=("compute_queue_p95", "mean"),
            compute_queue_p95_std=("compute_queue_p95", "std"),
            control_loop_p95_ms_mean=("control_loop_p95_ms", "mean"),
            control_loop_p95_ms_std=("control_loop_p95_ms", "std"),
            tick_overrun_rate_mean=("tick_overrun_rate", "mean"),
            tick_overrun_rate_std=("tick_overrun_rate", "std"),
            tick_missed_total_mean=("tick_missed_total", "mean"),
            tick_missed_total_std=("tick_missed_total", "std"),
            runs=("run_id", "count"),
        )
        .reset_index()
    )
    std_cols = [c for c in grouped.columns if c.endswith("_std")]
    if std_cols:
        grouped[std_cols] = grouped[std_cols].fillna(0.0)
    grouped.to_csv(out_root / "comparison_report.csv", index=False)
    threshold_map = requirements.get("thresholds", {}) if isinstance(requirements.get("thresholds", {}), dict) else {}
    thresholds = threshold_map.get(args.profile) or threshold_map.get("default") or {}
    pass_fail_df = build_pass_fail_report(grouped, args.profile, thresholds, min_repeats=min_repeats)
    pass_fail_df.to_csv(out_root / "pass_fail_report.csv", index=False)
    append_registry(all_rows)
    zip_path = bundle_dir(out_root)

    print(f"[DONE] Benchmark raw runs: {out_root / 'runs_raw.csv'}")
    print(f"[DONE] Comparison report: {out_root / 'comparison_report.csv'}")
    print(f"[DONE] Pass/fail report: {out_root / 'pass_fail_report.csv'}")
    print(f"[DONE] Artifact bundle: {zip_path}")
    print(f"[DONE] Registry updated: {REGISTRY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
