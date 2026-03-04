"""
Stable Streamlit entrypoint for unified operations.

Includes:
- Integrated mission controls for CEN + nodes
- Embedded original emulator mission UI (viz + stats)
- Embedded original ML routing UI (`app_improved.py`) on a secondary local port
"""
from __future__ import annotations

import os
import subprocess
import sys
import traceback
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from core.config import DEFAULT_CEN_BASE_URL, EMULATOR_SCENARIO_PATH
from core.emulator_manager import get_process_manager
from core.mission_ui import render_mission_operations_tab


REPO_ROOT = Path(__file__).resolve().parent
ML_UI_APP_PATH = REPO_ROOT / "app_improved.py"
ML_UI_PORT = 8502
DEFAULT_AUTOSTART_SCENARIO = "empty_scenario.json"


def _ml_ui_proc():
    return st.session_state.get("ml_ui_proc")


def _ml_ui_running() -> bool:
    proc = _ml_ui_proc()
    return bool(proc and proc.poll() is None)


def _start_ml_ui() -> tuple[bool, str]:
    if not ML_UI_APP_PATH.exists():
        return False, f"Missing ML UI file: {ML_UI_APP_PATH}"
    if _ml_ui_running():
        proc = _ml_ui_proc()
        return False, f"ML UI already running (pid {proc.pid})"

    logs_dir = REPO_ROOT / "artifacts" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "ml_ui.log"
    handle = open(log_path, "a", encoding="utf-8")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ML_UI_APP_PATH),
        "--server.port",
        str(ML_UI_PORT),
        "--server.headless",
        "true",
        "--server.fileWatcherType",
        "none",
        "--server.runOnSave",
        "false",
    ]
    env = os.environ.copy()
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=handle, stderr=handle, env=env, text=True)
    st.session_state["ml_ui_proc"] = proc
    st.session_state["ml_ui_log_handle"] = handle
    st.session_state["ml_ui_log_path"] = str(log_path)
    return True, f"Started ML UI on http://127.0.0.1:{ML_UI_PORT} (pid {proc.pid})"


def _stop_ml_ui() -> tuple[bool, str]:
    proc = _ml_ui_proc()
    if not proc:
        return False, "ML UI is not running."
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    finally:
        handle = st.session_state.pop("ml_ui_log_handle", None)
        if handle:
            try:
                handle.close()
            except Exception:
                pass
        st.session_state.pop("ml_ui_proc", None)
    return True, "Stopped ML UI."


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
    base_url = st.text_input("Mission UI Base URL", value=DEFAULT_CEN_BASE_URL)
    mission_url = f"{base_url.rstrip('/')}/mission/ui"
    mission_addons_url = f"{mission_url}?mode=addons"
    st.markdown(f"Original Mission UI URL: `{mission_url}`")
    st.markdown(f"[Open Original Mission UI in a new tab]({mission_url})")
    st.markdown(f"[Open Original Add-ons View in a new tab]({mission_addons_url})")
    st.caption("Merged mode: Streamlit is the control plane; original UI is embedded in add-ons mode.")

    try:
        render_mission_operations_tab(show_snapshots=True)
    except Exception:
        st.error("Mission controls crashed.")
        st.code(traceback.format_exc())

    st.markdown("---")
    st.subheader("Original Orbit Visualization")
    st.caption("Embedded original orbit canvas only (control/status panels are hidden for consistency).")
    components.iframe(mission_addons_url, height=560, scrolling=True)

    with st.expander("Show full original mission UI (debug/compatibility)", expanded=False):
        components.iframe(mission_url, height=980, scrolling=True)

with tab_ml_ui:
    st.caption("Full ML routing UI with constellation preview, orbit configs, and route explorer.")

    # Auto-start app_improved.py if not already running
    if not _ml_ui_running():
        ok, msg = _start_ml_ui()
        if ok:
            st.success(msg)
            import time
            time.sleep(3)  # Give it a moment to boot
            st.rerun()
        else:
            st.warning(msg)

    running = _ml_ui_running()
    ml_ui_url = f"http://127.0.0.1:{ML_UI_PORT}"

    if running:
        proc = _ml_ui_proc()
        cols = st.columns([6, 1])
        with cols[0]:
            st.markdown(f"**ML UI running** (pid {proc.pid}) — `{ml_ui_url}`")
        with cols[1]:
            if st.button("Stop ML UI", key="stop_ml_ui"):
                _stop_ml_ui()
                st.rerun()
        components.iframe(ml_ui_url, height=980, scrolling=True)
    else:
        st.info("ML UI is starting up... If it doesn't appear, click below.")
        if st.button("Start ML UI", key="start_ml_ui", type="primary"):
            ok, msg = _start_ml_ui()
            if ok:
                st.success(msg)
                import time
                time.sleep(3)
                st.rerun()
            else:
                st.error(msg)

