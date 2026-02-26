"""
Streamlit UI section for integrated satellite_HIL mission operations.
"""
from __future__ import annotations

import time
import json
from typing import Any, Optional
from urllib.parse import urlparse, urlunparse

import pandas as pd
import streamlit as st

from core.config import (
    DEFAULT_CEN_BASE_URL,
    DEFAULT_CEN_PORT,
    DEFAULT_NODE_ROUTING_MODE,
    EMULATOR_DIR,
    EMULATOR_MODEL_PATH,
    EMULATOR_SCENARIO_PATH,
)
from core.emulator_manager import CenClient, default_node_ids, discover_scenarios, get_process_manager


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


def render_mission_operations_tab(show_snapshots: bool = True) -> None:
    st.header("Mission Operations")
    st.caption("Unified controls for emulator runtime, mission APIs, and log-producing jobs.")

    if not EMULATOR_DIR.exists():
        st.error(f"Emulator directory not found: {EMULATOR_DIR}")
        st.info("Initialize submodule first: git submodule update --init --recursive")
        return

    process_mgr = get_process_manager()
    scenario_options = discover_scenarios()
    node_options = default_node_ids()

    st.subheader("Runtime Configuration")
    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
    with col_cfg1:
        cen_port = st.number_input("CEN Port", min_value=1, max_value=65535, value=DEFAULT_CEN_PORT)
    with col_cfg2:
        cen_base = st.text_input("CEN Base URL", value=DEFAULT_CEN_BASE_URL)
    with col_cfg3:
        selected_scenario = st.selectbox(
            "Scenario (OEF JSON)",
            options=scenario_options if scenario_options else [EMULATOR_SCENARIO_PATH],
        )
    with col_cfg4:
        cen_bind_host = st.text_input("CEN Bind Host", value="0.0.0.0")

    client_base_url, used_local_rewrite = _normalize_cen_base_for_local_client(cen_base)
    if used_local_rewrite:
        st.info(f"CEN Base URL `0.0.0.0` is a bind address. Using `{client_base_url}` for UI API calls.")

    client = CenClient(client_base_url)

    st.subheader("Process Control")
    col_proc1, col_proc2 = st.columns(2)

    with col_proc1:
        if st.button("Start CEN Server", key="start_cen"):
            ok, msg = process_mgr.start_cen(
                port=int(cen_port),
                scenario_path=selected_scenario,
                host=cen_bind_host.strip() or "0.0.0.0",
            )
            if ok:
                st.success(msg)
            else:
                st.warning(msg)
        if st.button("Stop CEN Server", key="stop_cen"):
            ok, msg = process_mgr.stop("cen")
            if ok:
                st.success(msg)
            else:
                st.info(msg)

    with col_proc2:
        selected_nodes = st.multiselect(
            "Nodes to launch",
            options=node_options,
            default=node_options,
        )
        leader_node = st.selectbox("Leader node", options=selected_nodes or node_options)
        node_routing_mode = st.selectbox(
            "Node routing mode",
            options=["heuristic", "ml_shadow", "ml_live"],
            index=["heuristic", "ml_shadow", "ml_live"].index(DEFAULT_NODE_ROUTING_MODE),
        )
        node_model_path = st.text_input("Node model path", value=EMULATOR_MODEL_PATH)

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

    st.subheader("Mission Telemetry and Stats")
    if not show_snapshots:
        st.info("Lite mode enabled: telemetry/stats tables are hidden for stability.")
        if st.button("Quick CEN Health Check", key="quick_health_check"):
            _render_response(*client.health(), success_label="CEN reachable.")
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

        st.caption(f"Emulator root: {EMULATOR_DIR}")
        return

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
            _render_dict_table("Nodes", nodes_payload, "node_id")
        else:
            st.markdown("**Nodes**")
            _render_response(nodes_ok, nodes_payload, "Node snapshot loaded.")

        if telemetry_ok:
            _render_dict_table("Telemetry", telemetry_payload, "node_id")
        else:
            st.markdown("**Telemetry**")
            _render_response(telemetry_ok, telemetry_payload, "Telemetry loaded.")

        st.markdown("**Mission Stats**")
        if stats_ok:
            overall = stats_payload.get("overall", {}) if isinstance(stats_payload, dict) else {}
            per_node = stats_payload.get("per_node", {}) if isinstance(stats_payload, dict) else {}
            flow_matrix = stats_payload.get("flow_matrix", []) if isinstance(stats_payload, dict) else []
            source_skew = stats_payload.get("source_skew", []) if isinstance(stats_payload, dict) else []

            _render_key_value_table("Overall", overall)
            _render_dict_table("Per Node", per_node, "node_id")
            _render_rows_table("Flow Matrix", flow_matrix, limit=100)
            _render_rows_table("Source Skew", source_skew, limit=100)
        else:
            _render_response(stats_ok, stats_payload, "Mission stats loaded.")
    else:
        st.info("Press 'Refresh Mission Data' to query CEN endpoints.")

    if live_mode:
        st.caption(
            f"Live telemetry is ON. Click 'Refresh Mission Data' every ~{refresh_interval_s}s "
            "to avoid rerun loops."
        )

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

    st.caption(f"Emulator root: {EMULATOR_DIR}")
