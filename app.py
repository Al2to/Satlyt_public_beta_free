"""
Stable Streamlit entrypoint for unified operations.

Includes:
- Integrated mission controls for CEN + nodes
- Embedded original emulator mission UI (viz + stats)
- Embedded original ML routing UI (`app_improved.py`) on a secondary local port
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from core.config import DEFAULT_CEN_BASE_URL, EMULATOR_SCENARIO_PATH
from core.emulator_manager import get_process_manager
from core.mission_ui import render_mission_operations_tab
from core.ui.ml_routing_tab import render_ml_routing_tab


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_AUTOSTART_SCENARIO = "empty_scenario.json"


def _default_cen_scenario() -> str:
    scenario_path = REPO_ROOT / "satellite_HIL" / "emulator" / DEFAULT_AUTOSTART_SCENARIO
    if scenario_path.exists():
        return DEFAULT_AUTOSTART_SCENARIO
    return EMULATOR_SCENARIO_PATH


def _auto_start_cen_once() -> None:
    if st.session_state.get("cen_autostart_attempted", False):
        return
    st.session_state["cen_autostart_attempted"] = True

    process_mgr = get_process_manager()
    scenario = _default_cen_scenario()
    ok, msg = process_mgr.start_cen(scenario_path=scenario)
    label = "success" if ok else "info"
    st.session_state["cen_autostart_status"] = (label, f"{msg} | scenario: {scenario}")


st.set_page_config(
    page_title="Satlyt HIL Launcher",
    page_icon="SAT",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Satlyt HIL Launcher")
st.caption("Stable control surface for running CEN, nodes, and mission dashboards from Streamlit.")
_auto_start_cen_once()

status = st.session_state.get("cen_autostart_status")
if status:
    level, message = status
    if level == "success":
        st.success(f"Auto-start CEN: {message}")
    else:
        st.info(f"Auto-start CEN: {message}")

tab_ops, tab_ml_ui = st.tabs(
    ["Unified Mission Ops", "ML Routing UI (Original)"]
)

with tab_ops:
    st.caption("Unified mission operations control plane.")

    try:
        render_mission_operations_tab(show_snapshots=True)
    except Exception:
        with open("crash.log", "w") as f:
            f.write(traceback.format_exc())
        st.error("Mission controls crashed.")
        st.code(traceback.format_exc())



with tab_ml_ui:
    st.caption("Full ML routing UI with constellation preview, orbit configs, and route explorer.")

    try:
        render_ml_routing_tab()
    except Exception:
        st.error("ML Routing UI crashed.")
        st.code(traceback.format_exc())

