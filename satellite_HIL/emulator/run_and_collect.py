import subprocess
import time
import signal
import os
import glob
import pandas as pd

# ---------------------------------------
# CONFIGURATION
# ---------------------------------------
NUM_SATS = 5
LEADER_ID = "sat-01"
OEF_FILE = "contacts_5sat_sameplane_1500km.json"
RUN_MINUTES = 30
OUTPUT_DATASET = "ml_dataset.csv"
PYTHON = "python3"
ROUTING_MODE = "ml_shadow"   # heuristic | ml_shadow | ml_live
MODEL_PATH = "model/model.pt"
# ---------------------------------------

def start_cen():
    print("[RUN] Starting CEN server.")
    oef_path = os.path.abspath(OEF_FILE)
    return subprocess.Popen([PYTHON, "cen_server.py", "--oef", oef_path, "--port", "8000"])

def start_satellite(node_id, is_leader=False):
    print(f"[RUN] Starting satellite {node_id} (Leader={is_leader}, mode={ROUTING_MODE})...")
    cmd = [
        PYTHON, "node_agent.py",
        "--id", node_id,
        "--routing-mode", ROUTING_MODE,
        "--model-path", MODEL_PATH,
    ]
    if is_leader:
        cmd.append("--leader")
    return subprocess.Popen(cmd)

def load_oef():
    print("[RUN] Loading OEF into CEN...")
    import requests
    url = "http://localhost:8000/load_oef"
    r = requests.post(url, json={"path": OEF_FILE})
    print("[RUN] Load response:", r.text)

def merge_logs():
    print("[RUN] Collecting all routing decision logs...")
    files = glob.glob("sat-*_*routing_decisions*.csv")
    if not files:
        print("[WARN] No routing decision logs found.")
        return

    df_all = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df_all.to_csv(OUTPUT_DATASET, index=False)
    print(f"[DONE] Merged dataset written to {OUTPUT_DATASET}")
    print(f"[INFO] Total samples: {len(df_all)}")

def kill_processes(processes):
    print("[RUN] Stopping all processes...")
    for p in processes:
        try:
            p.send_signal(signal.SIGINT)
            p.wait(timeout=5)
        except Exception:
            p.kill()

if __name__ == "__main__":
    processes = []

    # Step 1: start CEN (CEN loads OEF from CLI arg)
    cen_proc = start_cen()
    processes.append(cen_proc)

    time.sleep(3)

    # Step 2: start satellites with leader assignment
    for i in range(1, NUM_SATS + 1):
        nid = f"sat-{i:02d}"
        is_leader = (nid == LEADER_ID)
        p = start_satellite(nid, is_leader=is_leader)
        processes.append(p)

    print(f"[RUN] Simulation running for {RUN_MINUTES} minutes...")
    time.sleep(RUN_MINUTES * 60)

    kill_processes(processes)
    merge_logs()

    print("[DONE] run_and_collect complete.")
