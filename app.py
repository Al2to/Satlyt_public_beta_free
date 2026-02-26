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

from core.config import DEFAULT_CEN_BASE_URL
from core.mission_ui import render_mission_operations_tab


REPO_ROOT = Path(__file__).resolve().parent
ML_UI_APP_PATH = REPO_ROOT / "app_improved.py"
ML_UI_PORT = 8502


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


st.set_page_config(
    page_title="Satlyt HIL Launcher",
    page_icon="SAT",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Satlyt HIL Launcher")
st.caption("Stable control surface for running CEN, nodes, and mission dashboards from Streamlit.")

tab_controls, tab_emulator_ui, tab_ml_ui = st.tabs(
    ["Mission Controls", "Original Emulator UI", "ML Routing UI (Original)"]
)

with tab_controls:
    try:
        render_mission_operations_tab(show_snapshots=False)
    except Exception:
        st.error("Mission controls crashed.")
        st.code(traceback.format_exc())

with tab_emulator_ui:
    base_url = st.text_input("Mission UI Base URL", value=DEFAULT_CEN_BASE_URL)
    mission_url = f"{base_url.rstrip('/')}/mission/ui"
    st.markdown(f"Embedded source: `{mission_url}`")
    components.iframe(mission_url, height=980, scrolling=True)

with tab_ml_ui:
    st.caption("Runs `app_improved.py` (original ML routing UI) on a separate local port and embeds it here.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Start ML UI", key="start_ml_ui"):
            ok, msg = _start_ml_ui()
            st.success(msg) if ok else st.warning(msg)
    with c2:
        if st.button("Stop ML UI", key="stop_ml_ui"):
            ok, msg = _stop_ml_ui()
            st.success(msg) if ok else st.info(msg)

    running = _ml_ui_running()
    ml_ui_url = f"http://127.0.0.1:{ML_UI_PORT}"
    st.markdown(f"ML UI URL: `{ml_ui_url}`")
    if running:
        proc = _ml_ui_proc()
        st.success(f"ML UI running (pid {proc.pid})")
        components.iframe(ml_ui_url, height=980, scrolling=True)
    else:
        st.info("ML UI is not running. Click 'Start ML UI'.")

    log_path = st.session_state.get("ml_ui_log_path")
    if log_path:
        st.caption(f"Log file: {log_path}")
