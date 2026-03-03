# Operations Runbook: Launch and Logging

This is the canonical launch and logging reference for the emulator project.

## 1) Common Working Directory

Run commands from:

```bash
~/satlyt-hil/satellite_HIL/emulator
```

On Windows PowerShell (repo root), prefix paths with `satellite_HIL/emulator/...`.

## 2) Standard Launch Paths

### A) Customer/UI path (recommended)

From repo root:

```powershell
streamlit run app_improved.py
```

Then use `Mission Operations` tab for CEN, nodes, benchmark, and reproduce actions.

### B) CLI wrapper path (recommended for operators)

Start CEN:

```bash
python3 start_cen.py --profile demo --port 8000
```

Start node (software endpoint):

```bash
python3 start_node.py --id sat-01 --profile demo --cen-base http://127.0.0.1:8000
```

Start node with HAL:

```bash
python3 start_node.py --id sat-01 --profile pi-safe --cen-base http://127.0.0.1:8000 --use-hal --endpoint-kind hardware --hal-mode line_follow
```

Pi node to laptop CEN:

```bash
python3 start_node.py --id sat-01 --profile pi-safe --cen-base http://<LAPTOP_IP>:8000
```

### C) Direct process path (debug)

```bash
python3 cen_server.py --oef contacts_5sat_sameplane_1500km.json --host 0.0.0.0 --port 8000
python3 node_agent.py --id sat-01 --leader --routing-mode heuristic --resource-mode hybrid
```

## 3) Node Config Source (single-source launch config)

`start_node.py` supports config-driven launch:

```bash
python3 start_node.py --config-source auto
python3 start_node.py --config-source json --config node_launch_config.json
python3 start_node.py --config-source env --env-file .env
```

Default config file:

- `node_launch_config.json`

Expected fields include:

- `node_id`, `cen_base`, `routing_mode`, `model_path`
- `resource_mode`, `use_hal`, `hal_mode`, `endpoint_kind`
- `traffic_prob`, `leader`

## 4) Benchmark and Reproduce

Minimum matrix run:

```bash
python3 run_minimum_matrix.py
```

Custom matrix run:

```bash
python3 benchmark_matrix.py --profile demo --repeats 3 --auto-port
```

With fault plan:

```bash
python3 benchmark_matrix.py --profile demo --repeats 3 --auto-port --fault-plan-path fault_plan_example.json
```

Reproduce from manifest:

```bash
python3 reproduce_run.py --manifest logs/benchmarks/benchmark_<ts>/<run_id>/manifest.json --auto-port
```

Generate scenario pack templates:

```bash
python3 generate_scenario_pack.py --out-dir generated_scenarios
```

## 5) Logging and Artifact Map

### Runtime process logs

- `logs/cen_server.log` - CEN server process output.
- `logs/sat-XX.log` - per-node process output when launched via manager/wrappers.
- `logs/benchmark_matrix.log` - benchmark runner output.
- `logs/reproduce_run.log` - reproduce runner output.
- `logs/run_minimum_matrix.log` - minimum matrix launcher output.
- `logs/generate_scenario_pack.log` - scenario pack generation output.

### Packet/routing data logs (repo-local)

- `sat-XX_packet_log.csv` - deliveries (latency/hops).
- `sat-XX_packet_log_dropped_packet.csv` - drop events and reasons.
- `sat-XX_packet_log_routing_decisions.csv` - candidate scoring/selection details.
- `packet_log.csv` - CEN-level packet log.
- `packet_log_dropped_packet.csv` - CEN-level drop log.
- `packet_log_routing_decisions.csv` - CEN-level routing decisions (if produced).

### Tick/HIL timing logs

- `sat-XX_tick_timing_log.csv` with:
  - `tick_dt_s`, `tick_jitter_s`
  - `tick_missed_count`, `tick_overrun_count`
  - `control_loop_latency_ms`

### Benchmark artifacts

Root:

- `logs/benchmarks/run_registry.csv`
- `logs/benchmarks/benchmark_<ts>.zip`

Per benchmark directory:

- `logs/benchmarks/benchmark_<ts>/runs_raw.csv`
- `logs/benchmarks/benchmark_<ts>/comparison_report.csv`
- `logs/benchmarks/benchmark_<ts>/pass_fail_report.csv`
- `logs/benchmarks/benchmark_<ts>/matrix_coverage.json`
- `logs/benchmarks/benchmark_<ts>/<run_id>/manifest.json`
- `logs/benchmarks/benchmark_<ts>/<run_id>/sat-*_packet_log*.csv`

### Packet snapshot comparison artifacts (UI feature)

- `logs/packet_runs/run_index.csv`
- `logs/packet_runs/<run_id>_<tag>/per_node_summary.csv`
- `logs/packet_runs/<run_id>_<tag>/run_summary.csv`
- `logs/packet_runs/<run_id>_<tag>/sat-*_packet_log*.csv`

## 6) Quick Health/API Checks

```bash
curl -s http://127.0.0.1:8000/status
curl -s http://127.0.0.1:8000/mission/status
curl -s http://127.0.0.1:8000/telemetry
curl -s http://127.0.0.1:8000/mission/stats
```

Mission UI endpoint:

```text
http://127.0.0.1:8000/mission/ui
```

## 7) Pi HIL Evidence Collection (5-10 min sample)

```bash
tail -n 150 logs/sat-01.log
head -n 2 sat-01_tick_timing_log.csv
tail -n 20 sat-01_tick_timing_log.csv
head -n 2 sat-01_packet_log.csv
head -n 2 sat-01_packet_log_routing_decisions.csv
head -n 2 sat-01_packet_log_dropped_packet.csv
```

Thermal/throttle snapshot:

```bash
python3 - << 'PY'
import psutil
print("cpu_percent:", psutil.cpu_percent(interval=1))
print("mem_percent:", psutil.virtual_memory().percent)
print("temp_c:", float(open('/sys/class/thermal/thermal_zone0/temp').read().strip())/1000.0)
PY
vcgencmd get_throttled || true
```

