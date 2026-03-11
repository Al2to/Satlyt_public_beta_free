"""
Process and API helpers for the satellite_HIL emulator stack.
"""
from __future__ import annotations

import os
import subprocess
import sys
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import requests

from core.config import (
    CEN_API_TIMEOUT_S,
    DEFAULT_CEN_BASE_URL,
    DEFAULT_CEN_PORT,
    DEFAULT_NODE_IDS,
    DEFAULT_NODE_ROUTING_MODE,
    DEFAULT_NODE_TRAFFIC_PROB,
    EMULATOR_DIR,
    EMULATOR_MODEL_PATH,
    EMULATOR_SCENARIO_PATH,
)


@dataclass
class ManagedProcess:
    name: str
    command: list[str]
    cwd: Path
    log_path: Path
    process: subprocess.Popen
    log_handle: Any


class EmulatorProcessManager:
    """Owns local emulator subprocesses across Streamlit reruns."""

    def __init__(self) -> None:
        self._processes: Dict[str, ManagedProcess] = {}

    def _is_running(self, key: str) -> bool:
        managed = self._processes.get(key)
        return bool(managed and managed.process.poll() is None)

    def _cleanup_dead(self) -> None:
        dead = []
        for key, managed in self._processes.items():
            if managed.process.poll() is not None:
                try:
                    managed.log_handle.close()
                except Exception:
                    pass
                dead.append(key)
        for key in dead:
            self._processes.pop(key, None)

    def _start(
        self,
        key: str,
        name: str,
        command: list[str],
        cwd: Path,
        log_path: Path,
        env: Optional[dict[str, str]] = None,
    ) -> Tuple[bool, str]:
        self._cleanup_dead()
        if self._is_running(key):
            existing = self._processes[key]
            return False, f"{name} already running (pid {existing.process.pid})"
        cwd.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(log_path, "a", encoding="utf-8")
        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)
        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=handle,
            stderr=handle,
            text=True,
            env=proc_env,
        )
        self._processes[key] = ManagedProcess(
            name=name,
            command=command,
            cwd=cwd,
            log_path=log_path,
            process=proc,
            log_handle=handle,
        )
        return True, f"Started {name} (pid {proc.pid})"

    def stop(self, key: str) -> Tuple[bool, str]:
        self._cleanup_dead()
        managed = self._processes.get(key)
        if not managed:
            return False, f"{key} is not running"
        try:
            managed.process.terminate()
            managed.process.wait(timeout=5)
        except Exception:
            managed.process.kill()
        finally:
            try:
                managed.log_handle.close()
            except Exception:
                pass
            self._processes.pop(key, None)
        return True, f"Stopped {managed.name}"

    def stop_prefix(self, prefix: str) -> list[str]:
        self._cleanup_dead()
        keys = [k for k in self._processes.keys() if k.startswith(prefix)]
        messages: list[str] = []
        for key in keys:
            _, msg = self.stop(key)
            messages.append(msg)
        if not messages:
            messages.append(f"No processes found for prefix '{prefix}'")
        return messages

    def start_cen(
        self,
        port: int = DEFAULT_CEN_PORT,
        scenario_path: str = EMULATOR_SCENARIO_PATH,
        host: str = "0.0.0.0",
    ) -> Tuple[bool, str]:
        script = EMULATOR_DIR / "cen_server.py"
        if not script.exists():
            return False, f"CEN server script not found: {script}"
        cmd = [
            sys.executable,
            str(script.name),
            "--oef",
            scenario_path,
            "--host",
            host,
            "--port",
            str(port),
        ]
        log_path = EMULATOR_DIR / "logs" / "cen_server.log"
        return self._start("cen", "CEN Server", cmd, EMULATOR_DIR, log_path)

    def start_node(
        self,
        node_id: str,
        leader: bool,
        routing_mode: str = DEFAULT_NODE_ROUTING_MODE,
        model_path: str = EMULATOR_MODEL_PATH,
        cen_base: str = DEFAULT_CEN_BASE_URL,
        traffic_prob: float = DEFAULT_NODE_TRAFFIC_PROB,
    ) -> Tuple[bool, str]:
        script = EMULATOR_DIR / "node_agent.py"
        if not script.exists():
            return False, f"Node agent script not found: {script}"
        cmd = [
            sys.executable,
            str(script.name),
            "--id",
            node_id,
            "--routing-mode",
            routing_mode,
            "--model-path",
            model_path,
        ]
        if leader:
            cmd.append("--leader")
        log_path = EMULATOR_DIR / "logs" / f"{node_id}.log"
        node_env = {
            "CEN_BASE": cen_base,
            "CEN_WS": self._to_ws_truth_url(cen_base),
            "SAT_HIL_NODE_TRAFFIC_PROB": str(traffic_prob),
        }
        return self._start(f"node:{node_id}", f"Node {node_id}", cmd, EMULATOR_DIR, log_path, env=node_env)

    def start_sweep(self) -> Tuple[bool, str]:
        script = EMULATOR_DIR / "run_and_collect.py"
        if not script.exists():
            return False, f"Sweep script not found: {script}"
        cmd = [sys.executable, str(script.name)]
        log_path = EMULATOR_DIR / "logs" / "run_and_collect.log"
        return self._start("job:sweep", "run_and_collect.py", cmd, EMULATOR_DIR, log_path)

    def start_offline_dataset_generation(self) -> Tuple[bool, str]:
        script = EMULATOR_DIR / "generate_dataset_offline.py"
        if not script.exists():
            return False, f"Dataset generator script not found: {script}"
        cmd = [sys.executable, str(script.name)]
        log_path = EMULATOR_DIR / "logs" / "generate_dataset_offline.log"
        return self._start("job:offline_dataset", "generate_dataset_offline.py", cmd, EMULATOR_DIR, log_path)

    def start_benchmark(
        self,
        profile: str = "demo",
        run_seconds: int = 120,
        repeats: int = 1,
        scenarios: Optional[list[str]] = None,
        modes: Optional[list[str]] = None,
        auto_port: bool = True,
        fault_plan_path: str = "",
        allow_under_min_repeats: bool = False,
        allow_incomplete_matrix: bool = False,
    ) -> Tuple[bool, str]:
        script = EMULATOR_DIR / "benchmark_matrix.py"
        if not script.exists():
            return False, f"Benchmark script not found: {script}"
        cmd = [
            sys.executable,
            str(script.name),
            "--profile",
            profile,
            "--run-seconds",
            str(int(run_seconds)),
            "--repeats",
            str(int(repeats)),
        ]
        if auto_port:
            cmd.append("--auto-port")
        if allow_under_min_repeats:
            cmd.append("--allow-under-min-repeats")
        if allow_incomplete_matrix:
            cmd.append("--allow-incomplete-matrix")
        if scenarios:
            clean = [s.strip() for s in scenarios if s and s.strip()]
            if clean:
                cmd.extend(["--scenarios", ",".join(clean)])
        if modes:
            clean_modes = [m.strip() for m in modes if m and m.strip()]
            if clean_modes:
                cmd.extend(["--modes", ",".join(clean_modes)])
        if fault_plan_path and fault_plan_path.strip():
            cmd.extend(["--fault-plan-path", fault_plan_path.strip()])
        log_path = EMULATOR_DIR / "logs" / "benchmark_matrix.log"
        return self._start("job:benchmark", "benchmark_matrix.py", cmd, EMULATOR_DIR, log_path)

    def start_minimum_matrix(self) -> Tuple[bool, str]:
        script = EMULATOR_DIR / "run_minimum_matrix.py"
        if not script.exists():
            return False, f"Minimum-matrix script not found: {script}"
        cmd = [sys.executable, str(script.name)]
        log_path = EMULATOR_DIR / "logs" / "run_minimum_matrix.log"
        return self._start("job:min_matrix", "run_minimum_matrix.py", cmd, EMULATOR_DIR, log_path)

    def start_reproduce_run(
        self,
        manifest_path: str,
        port: int = DEFAULT_CEN_PORT,
        auto_port: bool = True,
    ) -> Tuple[bool, str]:
        script = EMULATOR_DIR / "reproduce_run.py"
        if not script.exists():
            return False, f"Reproduce script not found: {script}"
        manifest = Path(manifest_path)
        if not manifest.is_absolute():
            manifest = (EMULATOR_DIR / manifest).resolve()
        if not manifest.exists():
            return False, f"Manifest not found: {manifest}"
        cmd = [
            sys.executable,
            str(script.name),
            "--manifest",
            str(manifest),
            "--port",
            str(int(port)),
        ]
        if auto_port:
            cmd.append("--auto-port")
        log_path = EMULATOR_DIR / "logs" / "reproduce_run.log"
        return self._start("job:reproduce", "reproduce_run.py", cmd, EMULATOR_DIR, log_path)

    def start_generate_scenario_pack(self) -> Tuple[bool, str]:
        script = EMULATOR_DIR / "generate_scenario_pack.py"
        if not script.exists():
            return False, f"Scenario pack generator script not found: {script}"
        out_dir = EMULATOR_DIR / "generated_scenarios"
        cmd = [sys.executable, str(script.name), "--out-dir", str(out_dir)]
        log_path = EMULATOR_DIR / "logs" / "generate_scenario_pack.log"
        return self._start("job:scenario_pack", "generate_scenario_pack.py", cmd, EMULATOR_DIR, log_path)

    def process_rows(self) -> list[dict[str, Any]]:
        self._cleanup_dead()
        rows: list[dict[str, Any]] = []
        for key, managed in sorted(self._processes.items()):
            rows.append(
                {
                    "key": key,
                    "name": managed.name,
                    "pid": managed.process.pid,
                    "running": managed.process.poll() is None,
                    "command": " ".join(managed.command),
                    "log_path": str(managed.log_path),
                }
            )
        return rows

    @staticmethod
    def _to_ws_truth_url(cen_base: str) -> str:
        parsed = urlparse(cen_base.rstrip("/"))
        scheme = "wss" if parsed.scheme == "https" else "ws"
        ws_path = "/ws_truth"
        return urlunparse((scheme, parsed.netloc, ws_path, "", "", ""))


class CenClient:
    def __init__(self, base_url: str = DEFAULT_CEN_BASE_URL, timeout_s: int = CEN_API_TIMEOUT_S):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request(
        self, method: str, path: str, payload: Optional[dict[str, Any]] = None
    ) -> Tuple[bool, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(method, url, json=payload, timeout=self.timeout_s)
            try:
                data = response.json()
            except Exception:
                raw_text = response.text or ""
                if raw_text.strip():
                    try:
                        # Some deployments may emit extra non-JSON bytes before valid JSON.
                        decoder = json.JSONDecoder()
                        parsed, _ = decoder.raw_decode(raw_text.lstrip())
                        data = parsed if isinstance(parsed, dict) else {"data": parsed}
                    except Exception:
                        data = {"raw_text": raw_text[:500]}
                else:
                    data = {}
            if response.status_code >= 400:
                return False, {"status_code": response.status_code, "error": data}
            return True, data
        except Exception as exc:
            return False, {"error": str(exc), "url": url}

    def health(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("GET", "/status")

    def nodes(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("GET", "/nodes")

    def telemetry(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("GET", "/telemetry")

    def mission_status(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("GET", "/mission/status")

    def mission_stats(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("GET", "/mission/stats")

    def mission_start(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("POST", "/mission/start")

    def mission_stop(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("POST", "/mission/stop")

    def mission_reset(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("POST", "/mission/reset")

    def mission_config(
        self, tick_interval_s: float, seed: Optional[int], routing_mode: str
    ) -> Tuple[bool, dict[str, Any]]:
        payload: dict[str, Any] = {
            "tick_interval_s": tick_interval_s,
            "routing_mode": routing_mode,
        }
        payload["seed"] = seed
        return self._request("POST", "/mission/config", payload)

    def mission_load_scenario(self, path: str) -> Tuple[bool, dict[str, Any]]:
        return self._request("POST", "/mission/load_scenario", {"path": path})

    def mission_generate_scenario(self, payload: dict[str, Any]) -> Tuple[bool, dict[str, Any]]:
        return self._request("POST", "/mission/generate_scenario", payload)

    def slm_create_job(self, payload: dict[str, Any]) -> Tuple[bool, dict[str, Any]]:
        return self._request("POST", "/slm/jobs", payload)

    def slm_list_jobs(self) -> Tuple[bool, dict[str, Any]]:
        return self._request("GET", "/slm/jobs")

    def slm_get_job(self, job_id: str) -> Tuple[bool, dict[str, Any]]:
        return self._request("GET", f"/slm/jobs/{job_id}")


_PROCESS_MANAGER: Optional[EmulatorProcessManager] = None


def get_process_manager() -> EmulatorProcessManager:
    global _PROCESS_MANAGER
    if _PROCESS_MANAGER is None:
        _PROCESS_MANAGER = EmulatorProcessManager()
    return _PROCESS_MANAGER


def discover_scenarios() -> list[str]:
    if not EMULATOR_DIR.exists():
        return []
    paths = sorted(p.name for p in EMULATOR_DIR.glob("*.json"))
    if not paths:
        paths = [EMULATOR_SCENARIO_PATH]
    return paths


def default_node_ids() -> list[str]:
    return list(DEFAULT_NODE_IDS)
