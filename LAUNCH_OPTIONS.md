# Emulator Launch Cheat Sheet

Canonical source of truth:
- `satellite_HIL/emulator/OPERATIONS_LAUNCH_LOGGING.md`

This is a copy-paste command guide for launching the Satlyt HIL emulator stack.

Assumptions:
- Repo root is current directory (`satlyt-hil`).
- Python deps installed.
- For Pi runs, CEN host machine is reachable on LAN.

## 1) Integrated UI (Fastest)

```powershell
streamlit run app.py
```

Then in UI:
- `Unified Mission Ops` -> select scenario -> `Start CEN Server`
- This will sync scenario + start/sync node agents + start mission.

## 2) Wrapper Scripts (Recommended CLI)

### Start CEN (profile-based)

```powershell
python satellite_HIL/emulator/start_cen.py --profile demo
```

Common variants:

```powershell
python satellite_HIL/emulator/start_cen.py --profile stress
python satellite_HIL/emulator/start_cen.py --scenario generated_scenario2.json
python satellite_HIL/emulator/start_cen.py --check-only --profile demo
```

### Start Node Agent (profile-based)

```powershell
python satellite_HIL/emulator/start_node.py --id sat-01 --leader --profile demo
```

Pi/Hardware endpoint example:

```powershell
python satellite_HIL/emulator/start_node.py --id sat-01 --use-hal --endpoint-kind hardware --profile pi-safe
```

Check-only preflight:

```powershell
python satellite_HIL/emulator/start_node.py --id sat-01 --check-only --profile demo
```

## 3) Raw Commands (Direct Control)

### Start CEN directly

```powershell
python satellite_HIL/emulator/cen_server.py --oef contacts_5sat_sameplane_1500km.json --host 0.0.0.0 --port 8000
```

### Start nodes directly

Leader:

```powershell
python satellite_HIL/emulator/node_agent.py --id sat-01 --leader --routing-mode heuristic --resource-mode hybrid
```

Follower:

```powershell
python satellite_HIL/emulator/node_agent.py --id sat-02 --routing-mode heuristic --resource-mode hybrid
```

ML live example:

```powershell
python satellite_HIL/emulator/node_agent.py --id sat-03 --routing-mode ml_live --model-path model/model.pt --resource-mode real
```

## 4) Legacy Multi-Sat Sweep

Edit constants in `satellite_HIL/emulator/run_and_collect.py`, then run:

```powershell
python satellite_HIL/emulator/run_and_collect.py
```

## 5) One-Click Benchmark Matrix

Runs scenario x mode (`heuristic`, `ml_shadow`, `ml_live`) x repeats.

```powershell
python satellite_HIL/emulator/benchmark_matrix.py --profile demo --run-seconds 120 --repeats 2
```

Custom scenario list:

```powershell
python satellite_HIL/emulator/benchmark_matrix.py --profile demo --run-seconds 120 --repeats 1 --scenarios contacts_5sat_sameplane_1500km.json,contacts_5sat_intermittent_1500km.json
```

Outputs:
- `satellite_HIL/emulator/logs/benchmarks/benchmark_<timestamp>/runs_raw.csv`
- `satellite_HIL/emulator/logs/benchmarks/benchmark_<timestamp>/comparison_report.csv`
- `satellite_HIL/emulator/logs/benchmarks/run_registry.csv`
- `satellite_HIL/emulator/logs/benchmarks/benchmark_<timestamp>.zip`

## 6) Pi HIL Minimal Recipe

### On laptop (CEN host)

```powershell
python satellite_HIL/emulator/start_cen.py --profile pi-safe
```

### On Pi (replace IP)

```bash
export CEN_BASE=http://<LAPTOP_IP>:8000
export CEN_WS=ws://<LAPTOP_IP>:8000/ws_truth
python node_agent.py --id sat-01 --use-hal --endpoint-kind hardware --resource-mode real --routing-mode heuristic
```

Notes:
- Keep CEN host bound to `0.0.0.0`.
- For hardware slots, use `sat-01`..`sat-05`.
- Additional scenario nodes can remain software-only for handoff topology.

## 7) Useful Endpoints

```text
GET  http://127.0.0.1:8000/status
GET  http://127.0.0.1:8000/mission/status
GET  http://127.0.0.1:8000/telemetry
GET  http://127.0.0.1:8000/mission/ui
```
