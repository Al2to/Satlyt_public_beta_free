"""
Streamlit UI section for integrated satellite_HIL mission operations.
"""
from __future__ import annotations

import time
import json
import base64
from typing import Any, Optional
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse, urlunparse

import pandas as pd
import streamlit as st

from core.config import (
    DEFAULT_CEN_BASE_URL,
    DEFAULT_CEN_PORT,
    DEFAULT_NODE_ROUTING_MODE,
    DEFAULT_NODE_TRAFFIC_PROB,
    EMULATOR_DIR,
    EMULATOR_MODEL_PATH,
    EMULATOR_SCENARIO_PATH,
)
from core.emulator_manager import CenClient, default_node_ids, discover_scenarios, get_process_manager

DISPLAY_NODE_IDS = [f"sat-{i:02d}" for i in range(1, 6)]
PACKET_RUNS_DIRNAME = "packet_runs"


def _safe_dataframe(df: pd.DataFrame) -> None:
    """Render dataframes across Streamlit versions with graceful fallback."""
    try:
        st.dataframe(df, use_container_width=True, hide_index=True)
    except TypeError:
        # Older Streamlit versions don't support hide_index.
        st.dataframe(df, use_container_width=True)


def _render_response(ok: bool, payload: dict[str, Any], success_label: str) -> None:
    if ok:
        st.success(success_label)
        st.json(payload)
    else:
        st.error("Operation failed.")
        st.json(payload)


def _to_int_or_none(raw: str) -> Optional[int]:
    value = raw.strip()
    if not value:
        return None
    return int(value)


def _fetch_mission_snapshot(client: CenClient) -> dict[str, tuple[bool, dict[str, Any]]]:
    return {
        "health": client.health(),
        "mission_status": client.mission_status(),
        "nodes": client.nodes(),
        "telemetry": client.telemetry(),
        "stats": client.mission_stats(),
    }


def _wait_for_cen(client: CenClient, timeout_s: float = 8.0) -> tuple[bool, dict[str, Any]]:
    deadline = time.time() + timeout_s
    last_payload: dict[str, Any] = {"error": "CEN did not become ready in time."}
    while time.time() < deadline:
        ok, payload = client.health()
        if ok:
            return True, payload
        last_payload = payload
        time.sleep(0.25)
    return False, last_payload


def _scenario_node_ids(scenario_name: str) -> list[str]:
    """Infer node IDs from scenario JSON (vehicles + contact endpoints)."""
    scenario_path = Path(scenario_name)
    if not scenario_path.is_absolute():
        scenario_path = EMULATOR_DIR / scenario_path
    if not scenario_path.exists():
        return []
    try:
        payload = json.loads(scenario_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    node_ids: set[str] = set()
    for tick in payload:
        if not isinstance(tick, dict):
            continue
        for vehicle in tick.get("vehicles", []) or []:
            if isinstance(vehicle, dict):
                vid = vehicle.get("id")
                if isinstance(vid, str) and vid.strip():
                    node_ids.add(vid.strip())
        for contact in tick.get("contacts", []) or []:
            if not isinstance(contact, dict):
                continue
            for key in ("a", "b"):
                val = contact.get(key)
                if isinstance(val, str) and val.strip():
                    node_ids.add(val.strip())
    return sorted(node_ids)


def _normalize_cen_base_for_local_client(raw_url: str) -> tuple[str, bool]:
    """Treat 0.0.0.0 as local loopback for client-side requests."""
    parsed = urlparse(raw_url.strip())
    if not parsed.scheme or not parsed.netloc:
        return raw_url, False
    host = parsed.hostname or ""
    if host != "0.0.0.0":
        return raw_url, False
    port = f":{parsed.port}" if parsed.port else ""
    userinfo = ""
    if parsed.username:
        userinfo = parsed.username
        if parsed.password:
            userinfo += f":{parsed.password}"
        userinfo += "@"
    netloc = f"{userinfo}127.0.0.1{port}"
    normalized = urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
    return normalized, True


def _render_dict_table(title: str, payload: dict[str, Any], index_name: str) -> None:
    st.markdown(f"**{title}**")
    if not payload:
        st.info(f"No {title.lower()} available yet.")
        return
    rows = []
    for key, values in payload.items():
        row = {index_name: key}
        if isinstance(values, dict):
            for inner_key, inner_value in values.items():
                row[inner_key] = _normalize_cell_value(inner_value)
        else:
            row["value"] = _normalize_cell_value(values)
        rows.append(row)
    _safe_dataframe(_to_arrow_safe_df(rows))


def _render_key_value_table(title: str, payload: dict[str, Any]) -> None:
    st.markdown(f"**{title}**")
    if not payload:
        st.info(f"No {title.lower()} available yet.")
        return
    rows = [{"field": key, "value": _normalize_cell_value(value)} for key, value in payload.items()]
    _safe_dataframe(_to_arrow_safe_df(rows))


def _render_rows_table(title: str, rows: list[dict[str, Any]], limit: int = 100) -> None:
    st.markdown(f"**{title}**")
    if not rows:
        st.info(f"No {title.lower()} available yet.")
        return
    shown = rows[:limit]
    _safe_dataframe(_to_arrow_safe_df(shown))
    if len(rows) > limit:
        st.caption(f"Showing first {limit} of {len(rows)} rows.")


def _normalize_cell_value(value: Any) -> Any:
    """Convert complex/mixed objects into Arrow-safe scalar values for Streamlit tables."""
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple, dict)):
        try:
            return json.dumps(value)
        except Exception:
            return str(value)
    return str(value)


def _to_arrow_safe_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a DataFrame with string/object columns normalized for Streamlit Arrow serialization."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for col in df.columns:
        # Keep plain numeric columns as-is; coerce mixed/object columns to string.
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(lambda v: "" if v is None else str(v))
    return df


def _filter_dict_by_node(payload: dict[str, Any], allowed_nodes: list[str]) -> dict[str, Any]:
    allowed = set(allowed_nodes)
    return {k: v for k, v in payload.items() if k in allowed}


def _filter_flow_matrix(rows: list[dict[str, Any]], allowed_nodes: list[str]) -> list[dict[str, Any]]:
    allowed = set(allowed_nodes)
    filtered: list[dict[str, Any]] = []
    for row in rows:
        src = row.get("src")
        dst = row.get("dst")
        if src in allowed and dst in allowed:
            filtered.append(row)
    return filtered


def _filter_source_skew(rows: list[dict[str, Any]], allowed_nodes: list[str]) -> list[dict[str, Any]]:
    allowed = set(allowed_nodes)
    return [row for row in rows if row.get("src") in allowed]


def _parse_age_seconds(iso_value: Any) -> Optional[float]:
    if not iso_value:
        return None
    text = str(iso_value).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except Exception:
        return None
    now = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
    try:
        age = (now - dt).total_seconds()
        return max(0.0, float(age))
    except Exception:
        return None


def _packet_runs_dir() -> Path:
    return EMULATOR_DIR / "logs" / PACKET_RUNS_DIRNAME


def _packet_run_index_path() -> Path:
    return _packet_runs_dir() / "run_index.csv"


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def _collect_packet_summaries() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for delivery_path in sorted(EMULATOR_DIR.glob("sat-*_packet_log.csv")):
        node_id = delivery_path.name.replace("_packet_log.csv", "")
        drops_path = delivery_path.with_name(f"{node_id}_packet_log_dropped_packet.csv")

        deliveries_df = _read_csv_safe(delivery_path)
        drops_df = _read_csv_safe(drops_path)
        deliveries = int(len(deliveries_df))
        drops = int(len(drops_df))
        total = deliveries + drops
        delivery_rate = (deliveries / total) if total > 0 else 0.0

        avg_latency = None
        p95_latency = None
        avg_hops = None
        ml_deliveries = 0
        if not deliveries_df.empty:
            if "latency_s" in deliveries_df.columns:
                latency_series = pd.to_numeric(deliveries_df["latency_s"], errors="coerce").dropna()
                if len(latency_series) > 0:
                    avg_latency = float(latency_series.mean())
                    p95_latency = float(latency_series.quantile(0.95))
            if "hops" in deliveries_df.columns:
                hops_series = pd.to_numeric(deliveries_df["hops"], errors="coerce").dropna()
                if len(hops_series) > 0:
                    avg_hops = float(hops_series.mean())
            if "was_ml_routing" in deliveries_df.columns:
                ml_deliveries = int(pd.to_numeric(deliveries_df["was_ml_routing"], errors="coerce").fillna(0).sum())

        rows.append(
            {
                "node_id": node_id,
                "deliveries": deliveries,
                "drops": drops,
                "total": total,
                "delivery_rate": delivery_rate,
                "avg_latency_s": avg_latency,
                "p95_latency_s": p95_latency,
                "avg_hops": avg_hops,
                "ml_deliveries": ml_deliveries,
            }
        )
    return pd.DataFrame(rows)


def _overall_from_per_node(per_node_df: pd.DataFrame) -> dict[str, Any]:
    if per_node_df.empty:
        return {
            "deliveries": 0,
            "drops": 0,
            "total": 0,
            "delivery_rate": 0.0,
            "avg_latency_s": None,
            "avg_hops": None,
            "ml_deliveries": 0,
        }
    deliveries = int(per_node_df["deliveries"].sum())
    drops = int(per_node_df["drops"].sum())
    total = deliveries + drops
    delivery_rate = (deliveries / total) if total > 0 else 0.0

    latency_values = pd.to_numeric(per_node_df["avg_latency_s"], errors="coerce").dropna()
    hops_values = pd.to_numeric(per_node_df["avg_hops"], errors="coerce").dropna()
    return {
        "deliveries": deliveries,
        "drops": drops,
        "total": total,
        "delivery_rate": delivery_rate,
        "avg_latency_s": float(latency_values.mean()) if len(latency_values) > 0 else None,
        "avg_hops": float(hops_values.mean()) if len(hops_values) > 0 else None,
        "ml_deliveries": int(per_node_df["ml_deliveries"].sum()),
    }


def _append_run_index(row: dict[str, Any]) -> None:
    index_path = _packet_run_index_path()
    index_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_csv_safe(index_path)
    updated = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
    updated.to_csv(index_path, index=False)


def _archive_raw_packet_logs(run_dir: Path) -> int:
    copied = 0
    patterns = [
        "sat-*_packet_log.csv",
        "sat-*_packet_log_dropped_packet.csv",
        "sat-*_packet_log_routing_decisions.csv",
        "packet_log.csv",
        "packet_log_dropped_packet.csv",
        "packet_log_routing_decisions.csv",
    ]
    for pattern in patterns:
        for src in EMULATOR_DIR.glob(pattern):
            if not src.exists():
                continue
            dst = run_dir / src.name
            try:
                dst.write_bytes(src.read_bytes())
                copied += 1
            except Exception:
                continue
    return copied


def _snapshot_packet_run(run_tag: str, routing_mode: str, scenario_name: str) -> tuple[bool, str]:
    per_node = _collect_packet_summaries()
    if per_node.empty:
        return False, "No satellite packet logs found yet."

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_tag = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in run_tag.strip()) or "run"
    run_dir = _packet_runs_dir() / f"{run_id}_{safe_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    per_node_path = run_dir / "per_node_summary.csv"
    per_node.to_csv(per_node_path, index=False)
    overall = _overall_from_per_node(per_node)
    meta = {
        "run_id": run_id,
        "run_tag": safe_tag,
        "routing_mode": routing_mode,
        "scenario": scenario_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        **overall,
    }
    pd.DataFrame([meta]).to_csv(run_dir / "run_summary.csv", index=False)
    raw_count = _archive_raw_packet_logs(run_dir)
    _append_run_index({**meta, "run_dir": str(run_dir), "raw_files_copied": raw_count})
    return True, f"Saved run snapshot: {run_dir.name} (raw files copied: {raw_count})"


def _load_run_index() -> pd.DataFrame:
    return _read_csv_safe(_packet_run_index_path())


def _load_per_node_summary(run_dir: str) -> pd.DataFrame:
    return _read_csv_safe(Path(run_dir) / "per_node_summary.csv")


def _latest_benchmark_dir() -> Optional[Path]:
    root = EMULATOR_DIR / "logs" / "benchmarks"
    if not root.exists():
        return None
    candidates = [p for p in root.glob("benchmark_*") if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _latest_benchmark_report() -> pd.DataFrame:
    run_dir = _latest_benchmark_dir()
    if run_dir is None:
        return pd.DataFrame()
    report = run_dir / "comparison_report.csv"
    return _read_csv_safe(report)


def _latest_benchmark_raw() -> pd.DataFrame:
    run_dir = _latest_benchmark_dir()
    if run_dir is None:
        return pd.DataFrame()
    raw = run_dir / "runs_raw.csv"
    return _read_csv_safe(raw)


def _recent_manifest_paths(limit: int = 100) -> list[Path]:
    root = EMULATOR_DIR / "logs" / "benchmarks"
    if not root.exists():
        return []
    manifests = [p for p in root.glob("benchmark_*/*/manifest.json") if p.is_file()]
    manifests = sorted(manifests, key=lambda p: p.stat().st_mtime, reverse=True)
    return manifests[:limit]


def render_mission_operations_tab(show_snapshots: bool = True) -> None:
    st.header("Mission Operations")
    st.caption("Unified controls for emulator runtime, mission APIs, and log-producing jobs.")

    if not EMULATOR_DIR.exists():
        st.error(f"Emulator directory not found: {EMULATOR_DIR}")
        st.info("Initialize submodule first: git submodule update --init --recursive")
        return

    process_mgr = get_process_manager()
    scenario_options = discover_scenarios()
    default_nodes = default_node_ids()

    section_tabs = [
        "Runtime & Processes",
        "Mission API & Stats",
        "Scenario Generator",
        "Batch Jobs",
        "Benchmarks",
        "Reproduces & Packs",
        "Packet Logs"
    ]
    ui_tab_selection = st.radio("Section", section_tabs, horizontal=True, label_visibility="collapsed")
    st.markdown("---")

    # Shared mission runtime state used by multiple tabs.
    scenario_choices = scenario_options if scenario_options else [EMULATOR_SCENARIO_PATH]
    if "mission_cen_port" not in st.session_state:
        st.session_state["mission_cen_port"] = int(DEFAULT_CEN_PORT)
    if "mission_cen_base" not in st.session_state:
        st.session_state["mission_cen_base"] = str(DEFAULT_CEN_BASE_URL)
    if "mission_selected_scenario" not in st.session_state:
        st.session_state["mission_selected_scenario"] = (
            EMULATOR_SCENARIO_PATH if EMULATOR_SCENARIO_PATH in scenario_choices else scenario_choices[0]
        )
    if "mission_cen_bind_host" not in st.session_state:
        st.session_state["mission_cen_bind_host"] = "0.0.0.0"

    # Keep scenario selection valid if files changed.
    if st.session_state["mission_selected_scenario"] not in scenario_choices:
        st.session_state["mission_selected_scenario"] = (
            EMULATOR_SCENARIO_PATH if EMULATOR_SCENARIO_PATH in scenario_choices else scenario_choices[0]
        )

    cen_port = int(st.session_state["mission_cen_port"])
    cen_base = str(st.session_state["mission_cen_base"])
    selected_scenario = str(st.session_state["mission_selected_scenario"])
    cen_bind_host = str(st.session_state["mission_cen_bind_host"])
    client_base_url, used_local_rewrite = _normalize_cen_base_for_local_client(cen_base)
    client = CenClient(client_base_url)
    scenario_nodes = _scenario_node_ids(selected_scenario)
    node_options = sorted(set(default_nodes) | set(scenario_nodes))

    if ui_tab_selection == section_tabs[0]:
        st.subheader("Runtime Configuration")
    
        with st.expander("Advanced Runtime Details", expanded=False):
            col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
            with col_cfg1:
                cen_port = st.number_input(
                    "CEN Port",
                    min_value=1,
                    max_value=65535,
                    key="mission_cen_port",
                )
            with col_cfg2:
                cen_base = st.text_input("CEN Base URL", key="mission_cen_base")
            with col_cfg3:
                selected_scenario = st.selectbox(
                    "Scenario (OEF JSON)",
                    options=scenario_choices,
                    key="mission_selected_scenario",
                )
            with col_cfg4:
                cen_bind_host = st.text_input("CEN Bind Host", key="mission_cen_bind_host")

            client_base_url, used_local_rewrite = _normalize_cen_base_for_local_client(cen_base)
            if used_local_rewrite:
                st.info(f"CEN Base URL `0.0.0.0` is a bind address. Using `{client_base_url}` for UI API calls.")

        scenario_nodes = _scenario_node_ids(selected_scenario)
        node_options = sorted(set(default_nodes) | set(scenario_nodes))
        if scenario_nodes:
            st.caption(f"Scenario nodes discovered: {', '.join(scenario_nodes)}")
        else:
            st.caption("Could not infer nodes from scenario JSON; using default node IDs.")

    if ui_tab_selection == section_tabs[0]:
        st.subheader("Process Control")
        col_proc1, col_proc2 = st.columns(2)

        with col_proc2:
            selected_nodes = st.multiselect(
                "Nodes to launch",
                options=node_options,
                default=node_options,
                key="selected_nodes_to_launch",
            )
            leader_node = st.selectbox(
                "Leader node",
                options=selected_nodes or node_options,
                key="leader_node_select",
            )
            node_routing_mode = st.selectbox(
                "Node routing mode",
                options=["heuristic", "ml_shadow", "ml_live"],
                index=["heuristic", "ml_shadow", "ml_live"].index(DEFAULT_NODE_ROUTING_MODE),
                key="node_routing_mode_select",
            )
            node_model_path = st.text_input("Node model path", value=EMULATOR_MODEL_PATH, key="node_model_path_input")
            node_traffic_prob = st.number_input(
                "Traffic generation prob/tick",
                min_value=0.0,
                max_value=1.0,
                value=float(DEFAULT_NODE_TRAFFIC_PROB),
                step=0.05,
                key="node_traffic_prob_input",
            )

        with col_proc1:
            if st.button("Start CEN Server", key="start_cen"):
                start_ok, start_msg = process_mgr.start_cen(
                    port=int(cen_port),
                    scenario_path=selected_scenario,
                    host=cen_bind_host.strip() or "0.0.0.0",
                )
                if start_ok:
                    st.success(start_msg)
                else:
                    st.info(f"{start_msg} Continuing with scenario reload and node sync.")

                healthy, health_payload = _wait_for_cen(client)
                if not healthy:
                    st.error("CEN server is not reachable yet; skipping scenario/node startup.")
                    st.json(health_payload)
                else:
                    load_ok, load_payload = client.mission_load_scenario(selected_scenario)
                    if load_ok:
                        st.success(f"Scenario loaded: {selected_scenario}")
                    else:
                        st.error("Failed to load scenario.")
                        st.json(load_payload)

                    nodes_to_start = scenario_nodes if scenario_nodes else node_options
                    if not nodes_to_start:
                        st.warning("No scenario nodes discovered; no node agents were started.")
                    else:
                        launch_leader = leader_node if leader_node in nodes_to_start else nodes_to_start[0]
                        st.info(
                            f"Launching all scenario nodes for emulation/handoff ({len(nodes_to_start)} total). "
                            f"Leader: {launch_leader}"
                        )
                        for node_id in nodes_to_start:
                            ok, msg = process_mgr.start_node(
                                node_id=node_id,
                                leader=node_id == launch_leader,
                                routing_mode=node_routing_mode,
                                model_path=node_model_path,
                                cen_base=client_base_url,
                                traffic_prob=float(node_traffic_prob),
                            )
                            if ok:
                                st.success(msg)
                            else:
                                st.info(msg)

                    mission_ok, mission_payload = client.mission_start()
                    if mission_ok:
                        st.success("Mission started.")
                    else:
                        st.error("Failed to start mission.")
                        st.json(mission_payload)

            if st.button("Stop CEN Server", key="stop_cen"):
                ok, msg = process_mgr.stop("cen")
                if ok:
                    st.success(msg)
                else:
                    st.info(msg)

            if st.button("Start Selected Nodes", key="start_nodes"):
                if not selected_nodes:
                    st.warning("Select at least one node.")
                else:
                    for node_id in selected_nodes:
                        ok, msg = process_mgr.start_node(
                            node_id=node_id,
                            leader=node_id == leader_node,
                            routing_mode=node_routing_mode,
                            model_path=node_model_path,
                            cen_base=client_base_url,
                            traffic_prob=float(node_traffic_prob),
                        )
                        if ok:
                            st.success(msg)
                        else:
                            st.info(msg)
            if st.button("Stop All Nodes", key="stop_nodes"):
                for message in process_mgr.stop_prefix("node:"):
                    st.info(message)

        process_rows = process_mgr.process_rows()
        if process_rows:
            _safe_dataframe(pd.DataFrame(process_rows))
        else:
            st.info("No managed emulator processes are running.")

    if ui_tab_selection == section_tabs[1]:
        st.subheader("Mission API Controls")
        col_api1, col_api2, col_api3 = st.columns(3)
        with col_api1:
            if st.button("Mission Start", key="mission_start"):
                _render_response(*client.mission_start(), success_label="Mission started.")
            if st.button("Mission Stop", key="mission_stop"):
                _render_response(*client.mission_stop(), success_label="Mission stopped.")
        with col_api2:
            if st.button("Mission Reset", key="mission_reset"):
                _render_response(*client.mission_reset(), success_label="Mission reset.")
            if st.button("Load Scenario", key="mission_load_scenario"):
                _render_response(
                    *client.mission_load_scenario(selected_scenario),
                    success_label=f"Scenario loaded: {selected_scenario}",
                )
        with col_api3:
            tick_interval_s = st.number_input("Tick interval (s)", min_value=0.01, value=1.0, step=0.1)
            mission_routing_mode = st.selectbox(
                "Mission routing mode",
                options=["heuristic", "ml_shadow", "ml_live"],
                index=["heuristic", "ml_shadow", "ml_live"].index(DEFAULT_NODE_ROUTING_MODE),
                key="mission_routing_mode",
            )
            seed_value = st.text_input("Seed (blank = random)", value="", key="mission_seed")
            if st.button("Apply Mission Config", key="mission_config"):
                try:
                    parsed_seed = _to_int_or_none(seed_value)
                    _render_response(
                        *client.mission_config(
                            tick_interval_s=float(tick_interval_s),
                            seed=parsed_seed,
                            routing_mode=mission_routing_mode,
                        ),
                        success_label="Mission config updated.",
                    )
                except ValueError:
                    st.error("Seed must be an integer or blank.")

        st.markdown("---")
        st.subheader("SLM Job Submission")
        slm_nodes = node_options if node_options else default_nodes
        if len(slm_nodes) < 2:
            st.warning("Need at least 2 nodes available to submit an SLM job.")
        else:
            slm_col1, slm_col2 = st.columns(2)
            with slm_col1:
                slm_src = st.selectbox("SLM Source Node", options=slm_nodes, key="slm_src_node")
            with slm_col2:
                slm_dst_options = [n for n in slm_nodes if n != slm_src] or slm_nodes
                slm_dst = st.selectbox("SLM Destination Node", options=slm_dst_options, key="slm_dst_node")

            slm_mode = st.radio(
                "Input source",
                options=["Upload file", "Paste text", "File path on CEN host"],
                horizontal=True,
                key="slm_input_mode",
            )
            payload: dict[str, Any] = {
                "src_node": slm_src,
                "dst_node": slm_dst,
                "mime_type": "text/plain",
            }
            valid_payload = False

            if slm_mode == "Upload file":
                uploaded = st.file_uploader(
                    "Upload text file",
                    type=["txt", "md", "log", "json", "csv"],
                    key="slm_upload_file",
                )
                if uploaded is not None:
                    content = uploaded.getvalue()
                    if content:
                        payload["filename"] = uploaded.name or "input.txt"
                        payload["content_b64"] = base64.b64encode(content).decode("ascii")
                        valid_payload = True
            elif slm_mode == "Paste text":
                text = st.text_area("Text content", value="", height=180, key="slm_text_content")
                filename = st.text_input("Filename label", value="input.txt", key="slm_text_filename")
                if text.strip():
                    payload["filename"] = filename.strip() or "input.txt"
                    payload["content_text"] = text
                    valid_payload = True
            else:
                file_path = st.text_input(
                    "File path on CEN host",
                    value="",
                    help="Path resolved on the machine running CEN.",
                    key="slm_file_path",
                )
                if file_path.strip():
                    payload["file_path"] = file_path.strip()
                    valid_payload = True

            if st.button("Submit SLM Job", key="slm_submit_job"):
                if not valid_payload:
                    st.warning("Provide file/text input before submitting.")
                else:
                    ok, data = client.slm_create_job(payload)
                    if ok:
                        st.success("SLM job submitted.")
                        st.json(data)
                        if isinstance(data, dict) and data.get("job_id"):
                            st.session_state["slm_last_job_id"] = data["job_id"]
                    else:
                        st.error("Failed to submit SLM job.")
                        st.json(data)

            st.markdown("**SLM Job Status**")
            jobs_col1, jobs_col2 = st.columns(2)
            with jobs_col1:
                if st.button("Refresh SLM Job List", key="slm_refresh_jobs"):
                    ok, data = client.slm_list_jobs()
                    if ok:
                        jobs = data.get("jobs", []) if isinstance(data, dict) else []
                        if jobs:
                            _safe_dataframe(_to_arrow_safe_df(jobs[:30]))
                        else:
                            st.info("No SLM jobs found.")
                    else:
                        st.error("Failed to fetch SLM jobs.")
                        st.json(data)
            with jobs_col2:
                job_id_default = str(st.session_state.get("slm_last_job_id", ""))
                job_id = st.text_input("Job ID", value=job_id_default, key="slm_job_id")
                if st.button("Get SLM Job Details", key="slm_get_job"):
                    if not job_id.strip():
                        st.warning("Enter a job ID.")
                    else:
                        ok, data = client.slm_get_job(job_id.strip())
                        if ok:
                            st.json(data)
                        else:
                            st.error("Failed to fetch SLM job.")
                            st.json(data)

    if ui_tab_selection == section_tabs[2]:
        st.subheader("Quick Scenario Generator")
    
        with st.expander("Quick Scenario Generator", expanded=False):
            st.caption("Create a JSON scenario quickly, then load it into mission controls.")
            gen_col1, gen_col2, gen_col3 = st.columns(3)
            with gen_col1:
                gen_name = st.text_input("File name", value="generated_scenario.json", key="gen_name")
                gen_sat_count = st.number_input("Satellites", min_value=2, max_value=64, value=5, step=1, key="gen_sat_count")
                gen_planes = st.number_input("Planes", min_value=1, max_value=16, value=1, step=1, key="gen_planes")
            with gen_col2:
                gen_duration = st.number_input("Duration (s)", min_value=60, max_value=86400, value=3600, step=60, key="gen_duration")
                gen_step = st.number_input("Step (s)", min_value=1, max_value=600, value=30, step=1, key="gen_step")
                gen_inclination = st.number_input(
                    "Inclination (deg)",
                    min_value=0.0,
                    max_value=180.0,
                    value=53.0,
                    step=1.0,
                    key="gen_inclination",
                )
            with gen_col3:
                gen_altitude = st.number_input(
                    "Altitude (km)",
                    min_value=100.0,
                    max_value=36000.0,
                    value=550.0,
                    step=10.0,
                    key="gen_altitude",
                )
                gen_cutoff = st.number_input(
                    "Contact cutoff (km)",
                    min_value=100.0,
                    max_value=100000.0,
                    value=1500.0,
                    step=100.0,
                    key="gen_cutoff",
                )
                gen_auto_load = st.checkbox("Auto-load after generate", value=True, key="gen_auto_load")

            if st.button("Generate Scenario JSON", key="mission_generate_scenario"):
                file_name = gen_name.strip() or "generated_scenario.json"
                if not file_name.endswith(".json"):
                    file_name = f"{file_name}.json"
                payload = {
                    "name": file_name,
                    "sat_count": int(gen_sat_count),
                    "planes": int(gen_planes),
                    "inclination_deg": float(gen_inclination),
                    "duration_s": int(gen_duration),
                    "step_s": int(gen_step),
                    "altitude_km": float(gen_altitude),
                    "contact_cutoff_km": float(gen_cutoff),
                    "auto_load": bool(gen_auto_load),
                }
                gen_ok, gen_payload = client.mission_generate_scenario(payload)
                if gen_ok:
                    generated_path = gen_payload.get("generated_path", file_name)
                    st.success(f"Scenario generated: {generated_path}")
                    if gen_auto_load:
                        st.success("Scenario auto-loaded into mission state.")
                    st.rerun()
                else:
                    st.error("Scenario generation failed.")
                    st.json(gen_payload)

    if ui_tab_selection == section_tabs[1]:
        st.subheader("Mission Telemetry and Stats")
        if not show_snapshots:
            st.info("Lite mode enabled: telemetry/stats tables are hidden for stability.")
            if st.button("Quick CEN Health Check", key="quick_health_check"):
                _render_response(*client.health(), success_label="CEN reachable.")

        live_col1, live_col2 = st.columns(2)
        with live_col1:
            live_mode = st.toggle("Live Telemetry", value=False, key="mission_live_mode")
        with live_col2:
            refresh_interval_s = st.slider(
                "Live refresh interval (seconds)",
                min_value=1,
                max_value=10,
                value=2,
                disabled=not live_mode,
                key="mission_live_interval_s",
            )

        action_col1, action_col2 = st.columns(2)
        with action_col1:
            manual_refresh = st.button("Refresh Mission Data", key="refresh_mission_data")
        with action_col2:
            if st.button("Reset Mission UI State", key="reset_mission_ui_state"):
                for key in ["mission_live_mode", "mission_snapshot_payload", "mission_snapshot_time"]:
                    st.session_state.pop(key, None)
                st.success("Mission UI state reset.")
        snapshot_key = "mission_snapshot_payload"
        snapshot_time_key = "mission_snapshot_time"
        should_fetch = manual_refresh or live_mode

        if should_fetch:
            st.session_state[snapshot_key] = _fetch_mission_snapshot(client)
            st.session_state[snapshot_time_key] = time.strftime("%Y-%m-%d %H:%M:%S")

        snapshot = st.session_state.get(snapshot_key)
        if snapshot:
            st.caption(f"Last updated: {st.session_state.get(snapshot_time_key, 'n/a')}")
            status_ok, status_payload = snapshot["health"]
            mission_ok, mission_payload = snapshot["mission_status"]
            nodes_ok, nodes_payload = snapshot["nodes"]
            telemetry_ok, telemetry_payload = snapshot["telemetry"]
            stats_ok, stats_payload = snapshot["stats"]

            if status_ok:
                _render_key_value_table("CEN Health", status_payload)
            else:
                st.markdown("**CEN Health**")
                _render_response(status_ok, status_payload, "CEN reachable.")
            if mission_ok:
                _render_key_value_table("Mission Status", mission_payload)
            else:
                st.markdown("**Mission Status**")
                _render_response(mission_ok, mission_payload, "Mission status loaded.")

            if nodes_ok:
                filtered_nodes = _filter_dict_by_node(
                    nodes_payload if isinstance(nodes_payload, dict) else {},
                    DISPLAY_NODE_IDS,
                )
                _render_dict_table("Nodes (Hardware Slots sat-01..sat-05)", filtered_nodes, "node_id")
            else:
                st.markdown("**Nodes**")
                _render_response(nodes_ok, nodes_payload, "Node snapshot loaded.")

            if telemetry_ok:
                filtered_telemetry = _filter_dict_by_node(
                    telemetry_payload if isinstance(telemetry_payload, dict) else {},
                    DISPLAY_NODE_IDS,
                )
                _render_dict_table("Telemetry (Hardware Slots sat-01..sat-05)", filtered_telemetry, "node_id")
            else:
                st.markdown("**Telemetry**")
                _render_response(telemetry_ok, telemetry_payload, "Telemetry loaded.")

            st.markdown("**Runtime Health (sat-01..sat-05)**")
            health_rows: list[dict[str, Any]] = []
            nodes_map = nodes_payload if isinstance(nodes_payload, dict) else {}
            telem_map = telemetry_payload if isinstance(telemetry_payload, dict) else {}
            mission_map = mission_payload if isinstance(mission_payload, dict) else {}
            tick_age_s = _parse_age_seconds(mission_map.get("last_tick_server_time"))
            for node_id in DISPLAY_NODE_IDS:
                node_info = nodes_map.get(node_id, {}) if isinstance(nodes_map.get(node_id), dict) else {}
                telem = telem_map.get(node_id, {}) if isinstance(telem_map.get(node_id), dict) else {}
                hb_age_s = _parse_age_seconds(node_info.get("last_heartbeat"))
                hb_ok = (hb_age_s is not None) and (hb_age_s <= 15.0)
                health_rows.append(
                    {
                        "node_id": node_id,
                        "connected": node_id in (mission_map.get("active_node_owners", {}) or {}),
                        "heartbeat_ok": hb_ok,
                        "heartbeat_age_s": round(hb_age_s, 2) if hb_age_s is not None else None,
                        "last_tick_age_s": round(tick_age_s, 2) if tick_age_s is not None else None,
                        "hal_state": (
                            f"{telem.get('hal_mode', 'none')} ({'on' if bool(telem.get('hal_enabled', False)) else 'off'})"
                        ),
                        "model_state": telem.get("model_state"),
                        "routing_mode": telem.get("effective_routing_mode"),
                        "safe_fallback": bool(telem.get("safe_fallback_active", False)),
                        "fallback_reason": telem.get("safe_fallback_reason"),
                        "health": telem.get("health"),
                    }
                )
            _safe_dataframe(_to_arrow_safe_df(health_rows))

            st.markdown("**Mission Stats**")
            if stats_ok:
                overall = stats_payload.get("overall", {}) if isinstance(stats_payload, dict) else {}
                per_node = stats_payload.get("per_node", {}) if isinstance(stats_payload, dict) else {}
                flow_matrix = stats_payload.get("flow_matrix", []) if isinstance(stats_payload, dict) else []
                source_skew = stats_payload.get("source_skew", []) if isinstance(stats_payload, dict) else []
                filtered_per_node = _filter_dict_by_node(per_node, DISPLAY_NODE_IDS)
                filtered_flow_matrix = _filter_flow_matrix(flow_matrix, DISPLAY_NODE_IDS)
                filtered_source_skew = _filter_source_skew(source_skew, DISPLAY_NODE_IDS)

                _render_key_value_table("Overall", overall)
                _render_dict_table("Per Node (sat-01..sat-05)", filtered_per_node, "node_id")
                _render_rows_table("Flow Matrix (sat-01..sat-05)", filtered_flow_matrix, limit=100)
                _render_rows_table("Source Skew (sat-01..sat-05)", filtered_source_skew, limit=100)
            else:
                _render_response(stats_ok, stats_payload, "Mission stats loaded.")
        else:
            st.info("Press 'Refresh Mission Data' to query CEN endpoints.")

        if live_mode:
            st.caption(
                f"Live telemetry is ON. Auto-refreshing every ~{refresh_interval_s}s."
            )
            time.sleep(float(refresh_interval_s))
            st.rerun()

    if ui_tab_selection == section_tabs[3]:
        st.subheader("Batch Jobs and Dataset Generation")
        col_job1, col_job2 = st.columns(2)
        with col_job1:
            if st.button("Run Sweep (run_and_collect.py)", key="run_sweep"):
                ok, msg = process_mgr.start_sweep()
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)
        with col_job2:
            if st.button("Generate Offline Dataset", key="run_offline_dataset"):
                ok, msg = process_mgr.start_offline_dataset_generation()
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

    if ui_tab_selection == section_tabs[4]:
        st.subheader("Benchmark Automation")
        st.caption("Run scenario x routing-mode benchmark matrix and view reports directly from UI.")
        bench_col1, bench_col2, bench_col3, bench_col4 = st.columns(4)
        with bench_col1:
            bench_profile = st.selectbox(
                "Benchmark profile",
                options=["demo", "stress", "long-run", "pi-safe"],
                index=0,
                key="bench_profile",
            )
            bench_repeats = st.number_input("Repeats", min_value=1, max_value=20, value=1, step=1, key="bench_repeats")
        with bench_col2:
            bench_run_seconds = st.number_input(
                "Run seconds per case",
                min_value=10,
                max_value=7200,
                value=120,
                step=10,
                key="bench_run_seconds",
            )
            bench_scenarios = st.multiselect(
                "Scenarios (empty = benchmark defaults)",
                options=scenario_choices,
                default=[],
                key="bench_scenarios",
            )
        with bench_col3:
            bench_modes = st.multiselect(
                "Routing modes",
                options=["heuristic", "ml_shadow", "ml_live"],
                default=["heuristic", "ml_shadow", "ml_live"],
                key="bench_modes",
            )
            bench_auto_port = st.checkbox("Auto-port", value=True, key="bench_auto_port")
        with bench_col4:
            bench_fault_plan = st.text_input(
                "Fault plan path (optional)",
                value=str(EMULATOR_DIR / "fault_plan_example.json"),
                key="bench_fault_plan",
            )
            bench_allow_under_min = st.checkbox("Allow under min repeats", value=False, key="bench_allow_under_min")
            bench_allow_incomplete = st.checkbox("Allow incomplete matrix", value=False, key="bench_allow_incomplete")

        action_col1, action_col2, action_col3 = st.columns(3)
        with action_col1:
            st.markdown(" ")
            if st.button("Start Benchmark Matrix", key="start_benchmark_matrix"):
                fault_plan = str(bench_fault_plan).strip()
                if not fault_plan or not Path(fault_plan).exists():
                    fault_plan = ""
                ok, msg = process_mgr.start_benchmark(
                    profile=str(bench_profile),
                    run_seconds=int(bench_run_seconds),
                    repeats=int(bench_repeats),
                    scenarios=list(bench_scenarios),
                    modes=list(bench_modes),
                    auto_port=bool(bench_auto_port),
                    fault_plan_path=fault_plan,
                    allow_under_min_repeats=bool(bench_allow_under_min),
                    allow_incomplete_matrix=bool(bench_allow_incomplete),
                )
                if ok:
                    st.success(msg)
                else:
                    st.info(msg)
        with action_col2:
            if st.button("Run Minimum Matrix", key="run_minimum_matrix"):
                ok, msg = process_mgr.start_minimum_matrix()
                if ok:
                    st.success(msg)
                else:
                    st.info(msg)
        with action_col3:
            if st.button("Stop Benchmark Matrix", key="stop_benchmark_matrix"):
                ok, msg = process_mgr.stop("job:benchmark")
                if ok:
                    st.success(msg)
                else:
                    st.info(msg)

        latest_bench_dir = _latest_benchmark_dir()
        if latest_bench_dir is not None:
            st.caption(f"Latest benchmark output: {latest_bench_dir}")
        report_df = _latest_benchmark_report()
        if not report_df.empty:
            st.markdown("**Latest Benchmark Comparison Report**")
            _safe_dataframe(report_df)
        raw_df = _latest_benchmark_raw()
        if not raw_df.empty:
            with st.expander("Latest Benchmark Raw Runs", expanded=False):
                _safe_dataframe(raw_df)

    if ui_tab_selection == section_tabs[5]:
        st.subheader("Reproduce and Scenario Packs")
        st.caption("Run reproduction and scenario-pack workflows without terminal commands.")
        manifests = _recent_manifest_paths(limit=100)
        manifest_labels = [str(p.relative_to(EMULATOR_DIR)) for p in manifests]
        rep_col1, rep_col2, rep_col3 = st.columns(3)
        with rep_col1:
            selected_manifest_label = st.selectbox(
                "Manifest to reproduce",
                options=manifest_labels if manifest_labels else ["(no manifests found)"],
                key="reproduce_manifest",
            )
            reproduce_port = st.number_input("Reproduce port", min_value=1, max_value=65535, value=8000, key="reproduce_port")
            reproduce_auto_port = st.checkbox("Reproduce auto-port", value=True, key="reproduce_auto_port")
        with rep_col2:
            st.markdown(" ")
            if st.button("Start Reproduce Run", key="start_reproduce_run"):
                if not manifests:
                    st.warning("No benchmark manifests found yet.")
                else:
                    idx = manifest_labels.index(selected_manifest_label)
                    manifest = manifests[idx]
                    ok, msg = process_mgr.start_reproduce_run(
                        manifest_path=str(manifest),
                        port=int(reproduce_port),
                        auto_port=bool(reproduce_auto_port),
                    )
                    if ok:
                        st.success(msg)
                    else:
                        st.info(msg)
            if st.button("Stop Reproduce Run", key="stop_reproduce_run"):
                ok, msg = process_mgr.stop("job:reproduce")
                if ok:
                    st.success(msg)
                else:
                    st.info(msg)
        with rep_col3:
            st.markdown(" ")
            if st.button("Generate Scenario Pack", key="start_generate_scenario_pack"):
                ok, msg = process_mgr.start_generate_scenario_pack()
                if ok:
                    st.success(msg)
                else:
                    st.info(msg)

    if ui_tab_selection == section_tabs[6]:
        st.subheader("Packet Logging and Comparison")
        st.caption("Capture packet-log snapshots and compare heuristic vs ML routing runs.")
        run_col1, run_col2, run_col3 = st.columns(3)
        with run_col1:
            run_tag = st.text_input("Run tag", value="baseline", key="packet_run_tag")
        with run_col2:
            run_mode = st.selectbox(
                "Run mode label",
                options=["heuristic", "ml_shadow", "ml_live"],
                index=["heuristic", "ml_shadow", "ml_live"].index(DEFAULT_NODE_ROUTING_MODE)
                if DEFAULT_NODE_ROUTING_MODE in ["heuristic", "ml_shadow", "ml_live"]
                else 0,
                key="packet_run_mode",
            )
        with run_col3:
            st.markdown(" ")
            if st.button("Snapshot Current Packet Logs", key="snapshot_packet_logs"):
                ok, msg = _snapshot_packet_run(run_tag, run_mode, selected_scenario)
                if ok:
                    st.success(msg)
                else:
                    st.warning(msg)

        run_index = _load_run_index()
        if not run_index.empty:
            st.markdown("**Saved Runs**")
            _safe_dataframe(run_index.sort_values("timestamp", ascending=False).head(20))

            compare_options = run_index[["run_id", "run_tag", "routing_mode", "scenario", "run_dir"]].copy()
            compare_options["label"] = compare_options.apply(
                lambda r: f"{r['run_id']} | {r['routing_mode']} | {r['run_tag']} | {r['scenario']}",
                axis=1,
            )
            labels = compare_options["label"].tolist()
            comp_col1, comp_col2 = st.columns(2)
            with comp_col1:
                left_label = st.selectbox("Run A", options=labels, key="compare_run_a")
            with comp_col2:
                right_label = st.selectbox("Run B", options=labels, index=min(1, len(labels) - 1), key="compare_run_b")

            if left_label and right_label:
                left_row = compare_options.loc[compare_options["label"] == left_label].iloc[0]
                right_row = compare_options.loc[compare_options["label"] == right_label].iloc[0]
                left_per_node = _load_per_node_summary(str(left_row["run_dir"]))
                right_per_node = _load_per_node_summary(str(right_row["run_dir"]))
                left_overall = _overall_from_per_node(left_per_node)
                right_overall = _overall_from_per_node(right_per_node)
                compare_df = pd.DataFrame(
                    [
                        {"metric": "deliveries", "run_a": left_overall["deliveries"], "run_b": right_overall["deliveries"]},
                        {"metric": "drops", "run_a": left_overall["drops"], "run_b": right_overall["drops"]},
                        {
                            "metric": "delivery_rate",
                            "run_a": left_overall["delivery_rate"],
                            "run_b": right_overall["delivery_rate"],
                        },
                        {
                            "metric": "avg_latency_s",
                            "run_a": left_overall["avg_latency_s"],
                            "run_b": right_overall["avg_latency_s"],
                        },
                        {"metric": "avg_hops", "run_a": left_overall["avg_hops"], "run_b": right_overall["avg_hops"]},
                        {
                            "metric": "ml_deliveries",
                            "run_a": left_overall["ml_deliveries"],
                            "run_b": right_overall["ml_deliveries"],
                        },
                    ]
                )
                compare_df["delta_b_minus_a"] = pd.to_numeric(compare_df["run_b"], errors="coerce") - pd.to_numeric(
                    compare_df["run_a"], errors="coerce"
                )
                st.markdown("**Run Comparison (Overall)**")
                _safe_dataframe(compare_df)
        else:
            st.info("No packet run snapshots yet. Capture one after running a mission.")

        st.caption(f"Emulator root: {EMULATOR_DIR}")
