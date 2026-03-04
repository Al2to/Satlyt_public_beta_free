# Satellite HIL Emulator
Emulates a constellation of satellites exchanging packets over time-varying links. A central emulator (CEN) streams "truth" data from an Orbital Ephemeris File (OEF), node agents react to it, forward packets, and log routing/ML data for analysis.

## What's Here
- `cen_server.py` - aiohttp server that streams OEF ticks over WebSocket, accepts REST heartbeats/telemetry, and relays packets between nodes with delay/loss models.
- `node_agent.py` - per-satellite process: consumes truth ticks, buffers/forwards packets, elects a leader, pushes telemetry, and logs routing decisions.
- `routing.py` - link-weighted graph routing (NetworkX) with resource penalties.
- `buffer.py`, `logger.py`, `routing_logger.py` - simple FIFO buffering and CSV logging for deliveries, drops, and routing choices.
- `run_and_collect.py` - convenience launcher for multi-sat runs and log merging.
- `generate_dataset_offline.py`, `ml_model_stub.py` - offline dataset generator and placeholder ML router.
- Contact/OEF JSONs - sample mobility/link traces (5-sat scenarios).

## Requirements
- Python 3.9+ recommended.
- Install deps (minimal): `pip install aiohttp networkx numpy pandas requests`
  - `requests` is only needed for `run_and_collect.py`; `pandas` for log merging.

## Quick Start (single machine)
1) (Optional) Create a venv  
   - PowerShell: `python -m venv .venv; .\\.venv\\Scripts\\Activate`

2) Install dependencies  
   - `pip install aiohttp networkx numpy pandas requests`

3) Start the CEN server (loads an OEF file and begins truth broadcasts)  
   - `python cen_server.py --oef contacts_5sat_intermittent_1500km.json --port 8000`
   - Health check: `curl http://127.0.0.1:8000/status`

4) Start one or more node agents (choose one leader)  
   - `python node_agent.py --id sat-01 --leader`
   - `python node_agent.py --id sat-02`
   - Agents auto-register/heartbeat via REST and consume truth via `ws://127.0.0.1:8000/ws_truth`.

5) Watch logs  
   - CEN delivery/drop log: `packet_log.csv`
   - Per-node logs: `sat-XX_packet_log.csv`, `sat-XX_packet_log_routing_decisions.csv`, `sat-XX_packet_log_dropped_packet.csv`

## Running a Multi-Satellite Sweep
`run_and_collect.py` will start the CEN, load an OEF, launch N satellites, run for a fixed duration, then merge routing decision logs into `ml_dataset.csv`.
- Edit the constants at the top (NUM_SATS, LEADER_ID, OEF_FILE, RUN_MINUTES, PYTHON).
- Run: `python run_and_collect.py`
- Requires `requests` (for `/load_oef`) and `pandas` (for merging).

## Changing Satellite Formations (poliastro)
You can generate new OEF/contact files with different counts, altitudes, inclinations, and RAAN spacing using the scripts in `poliastro/`. Extra deps: `pip install poliastro astropy numpy`.

### Fast path: tweak the 5-sat generator
`poliastro/make_5sats_contact.py` builds the bundled OEF files.
- Edit the parameters near the top:
  - `start_iso`, `duration_s`, `step_s` - start time, total sim time, tick spacing.
  - `contact_cutoff_km_short` - max link distance treated as "up".
- Pick a topology at the bottom with `topology = "same_plane" | "multi_plane" | "inter"`.
- Adjust formations:
  - Same plane: edit `same_plane_5sat` or `same_plane_cluster_5sat` (`n` or `phase_offsets`) to change count/spacing.
  - Multi-plane: change `raan_offsets` (list length = number of sats).
  - Intermittent: edit the mix of planes/retrograde sats in `intermittent_5sat`.
- Run: `python poliastro/make_5sats_contact.py`
  - Outputs contact JSON (for example `contacts_5sat_sameplane_1500km.json`) in the repo root.
  - Point CEN at it: `python cen_server.py --oef <your_file.json>` or POST `/load_oef` with the new path.
  - Update `run_and_collect.py` (NUM_SATS, LEADER_ID, OEF_FILE) and launch the matching number of `node_agent.py` processes.

### Custom formations from scratch
`poliastro/poliastro_dynamics.py` exposes `generate_contacts(...)` for arbitrary constellations.
- Define your satellites in a dict: `sat_def = {"sat-01": Orbit.circular(...), "sat-02": Orbit.from_classical(...), ...}`
- Call `generate_contacts` with your `sat_def`, `start_iso`, `duration_s`, `step_s`, and `contact_cutoff_km`.
- Save the returned list of ticks to a JSON file and point CEN to it.
- When adding more satellites, start matching node agents and adjust `NUM_SATS`/leader in `run_and_collect.py`.

## Configuration Notes
- CEN server (`cen_server.py`)
  - CLI: `--oef <path>` (default `contacts_5sat_intermittent_1500km.json`), `--port <int>` (default 8000). Host is fixed to `127.0.0.1` in code; adjust in `start_server()` if needed.
  - Endpoints:
    - `POST /register` `{node_id, meta?}` - track a node.
    - `POST /heartbeat` `{node_id}` - liveness.
    - `POST /load_oef` `{path}` - load/replace OEF trace at runtime.
    - `POST /set_leader` `{leader}` - set current leader and broadcast.
    - `GET /nodes` - snapshot of registered nodes.
    - `GET /telemetry` - last reported telemetry per node.
    - `GET /status` - leader, connected nodes, last tick time.
    - `GET /ws_truth` - WebSocket feed of truth ticks; also used to deliver packets and leader routing tables.
    - `POST /send_packet` - CEN relays a packet between nodes with simulated delay/loss based on current contact metrics.
- Node agent (`node_agent.py`)
  - CLI: `--id <sat-id>` (default `sat-01`), `--leader` to start as leader.
  - CEN addresses are hard-coded (`CEN_BASE`, `CEN_WS`); change if hosting elsewhere.
  - Routing: follower nodes use leader-pushed tables when available; otherwise local routing via `routing.py`.
  - Telemetry: CPU/RAM/health/queue_len sent each tick; leader uses it to weight routes.
  - Packet model: packets carry `path`, `ttl`, `created_at`; drops logged with reasons.
- Contact/OEF files
  - JSON list of ticks; each tick has `timestamp`, `vehicles` (id + position), and `contacts` (link metrics: `a/b`, `up`, `distance_km`, `delay_s`, `snr_dB`, `time_to_next_down_s`, etc.). CEN loops the trace when it reaches the end.

## Data Generation
- Online: run `run_and_collect.py` or manual runs; routing decisions and drops are appended per node and can be merged.
- Offline: `python generate_dataset_offline.py` builds `offline_routing_inter_dataset.csv` from any OEF JSON by enumerating candidate neighbors and marking the shortest-path choice.
- `ml_model_stub.py` illustrates where a learned router would plug in.

## Optional Channel Manager
`cm_service.py` can translate truth ticks into Linux `tc` netem rules on veth pairs to emulate the same links on a host network. Requires root and `tc`; interface naming must be adapted to your environment.

## Tips
- If you swap CEN host/port, update both CEN args and the constants in `node_agent.py`.
- Large OEF JSONs can be heavy; trim or downsample for quick tests.
- Logs are overwritten per run; move/rename them if you need to keep previous results.
