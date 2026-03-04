import asyncio
import json
import logging
import random
import os
import math
import subprocess
import sys
from pathlib import Path
import csv
import glob
import statistics
from aiohttp import web, WSMsgType
from state_manager import StateManager
from services.slm_job_service import SlmJobService
from services.scenario_generator import generate_oef
from cen_server_api.mission_routes import setup_mission_routes
from cen_server_api.node_routes import setup_node_routes
from cen_server_api.routing import websocket_handler_impl

import time
from logger import PacketLogger
packet_logger = PacketLogger(filename="packet_log.csv")

logging.basicConfig(level=logging.INFO)
ROOT = os.path.dirname(os.path.abspath(__file__))
state = StateManager()
SLM_MAX_CHUNK_BYTES = 1024
SLM_MAX_UPLOAD_BYTES = 2 * 1024 * 1024
slm_job_service = SlmJobService(
    state=state,
    max_chunk_bytes=SLM_MAX_CHUNK_BYTES,
    max_upload_bytes=SLM_MAX_UPLOAD_BYTES,
)

routes = web.RouteTableDef()
managed_soft_nodes = []
managed_scale_soft_nodes = {}
managed_soft_port = 8000
managed_soft_leader = "sat-01"
managed_soft_routing_mode = "heuristic"
traffic_prob_global = None
loss_burst_multiplier = 1.0


def _pick_active_session(node_id):
    sessions = state.node_ws_sessions.get(node_id, [])
    if not sessions:
        return None
    # Hardware endpoints have priority. Within same kind, latest connection wins.
    hardware = [s for s in sessions if s.get("kind") == "hardware"]
    candidates = hardware if hardware else sessions
    return max(candidates, key=lambda s: s.get("connected_at", 0.0))


async def _recompute_node_owner(node_id):
    active = _pick_active_session(node_id)
    sessions = state.node_ws_sessions.get(node_id, [])
    if not active:
        state.node_ws.pop(node_id, None)
    else:
        state.node_ws[node_id] = active["ws"]

    # Tell all duplicate sessions whether they are active or standby.
    active_kind = active.get("kind") if active else None
    for rec in list(sessions):
        ws = rec.get("ws")
        if ws is None:
            continue
        payload = {
            "type": "endpoint_active",
            "node_id": node_id,
            "active": bool(active and ws is active["ws"]),
            "active_kind": active_kind,
            "session_kind": rec.get("kind", "software"),
        }
        try:
            await ws.send_str(json.dumps(payload))
        except Exception:
            pass


async def _broadcast_role_update():
    msg = json.dumps({"type": "role_update", "leader_id": state.current_leader})
    for ws in list(state.subscribers):
        try:
            await ws.send_str(msg)
        except Exception:
            pass


async def _ensure_valid_leader():
    if state.current_leader and state.current_leader in state.node_ws:
        return
    if not state.node_ws:
        state.current_leader = None
        return
    state.current_leader = sorted(state.node_ws.keys())[0]
    await _broadcast_role_update()
    print(f"[CEN] Auto-elected leader: {state.current_leader}")


def _handoff_snapshot():
    out = {}
    for node_id, sessions in state.node_ws_sessions.items():
        active = _pick_active_session(node_id)
        active_ws = active.get("ws") if active else None
        session_rows = []
        for rec in sessions:
            session_rows.append({
                "kind": rec.get("kind", "software"),
                "connected_at": rec.get("connected_at"),
                "active": bool(active_ws is rec.get("ws")),
            })
        out[node_id] = {
            "active_kind": active.get("kind") if active else None,
            "session_count": len(session_rows),
            "sessions": session_rows,
        }
    return out

@routes.get('/ws_truth')
async def websocket_handler(request):
    return await websocket_handler_impl(request, state, _recompute_node_owner, _ensure_valid_leader)

async def truth_loop():
    """Continuously broadcasts truth ticks at a paced rate."""
    while True:
        if not state.running:
            await asyncio.sleep(0.2)
            continue
        tick = state.next_tick()
        if tick is None:
            # No OEF loaded; just wait and try again
            await asyncio.sleep(1.0)
            continue

        # Keep a copy of the last tick for status/debug
        state.last_tick = tick
        for v in tick.get("vehicles", []):
            vid = v.get("id")
            pos = v.get("pos_km", [0.0, 0.0, 0.0])
            if not isinstance(pos, list) or len(pos) < 2 or vid is None:
                continue
            hist = state.orbit_history.setdefault(vid, [])
            hist.append([float(pos[0]), float(pos[1])])
            if len(hist) > state.orbit_history_limit:
                del hist[0:len(hist) - state.orbit_history_limit]

        # Wrap tick in our standard envelope
        msg = json.dumps({"type": "truth", "payload": tick})

        # Broadcast to all current subscribers with backpressure
        to_remove = []
        for ws in list(state.subscribers):
            try:
                # IMPORTANT: await here, do NOT create_task
                await ws.send_str(msg)
            except Exception:
                to_remove.append(ws)

        for r in to_remove:
            state.subscribers.discard(r)

        print(f"[CEN] Tick broadcast: {tick.get('timestamp', '?')}, subs={len(state.subscribers)}")

        # Pace the broadcast so nodes have time to process
        await asyncio.sleep(state.tick_interval_s)

def _start_managed_soft_nodes(count, port, leader_id="sat-01", routing_mode="heuristic"):
    procs = []
    if count <= 0:
        return procs
    cen_base = f"http://127.0.0.1:{port}"
    cen_ws = f"ws://127.0.0.1:{port}/ws_truth"
    for i in range(1, count + 1):
        node_id = f"sat-{i:02d}"
        cmd = [
            sys.executable,
            "node_agent.py",
            "--id",
            node_id,
            "--endpoint-kind",
            "software",
            "--routing-mode",
            routing_mode,
        ]
        if node_id == leader_id:
            cmd.append("--leader")
        env = os.environ.copy()
        env["CEN_BASE"] = cen_base
        env["CEN_WS"] = cen_ws
        p = subprocess.Popen(cmd, cwd=ROOT, env=env)
        procs.append(p)
    return procs


def _start_single_soft_node(node_id, port, leader_id="sat-01", routing_mode="heuristic"):
    cen_base = f"http://127.0.0.1:{port}"
    cen_ws = f"ws://127.0.0.1:{port}/ws_truth"
    cmd = [
        sys.executable,
        "node_agent.py",
        "--id",
        node_id,
        "--endpoint-kind",
        "software",
        "--routing-mode",
        routing_mode,
    ]
    if node_id == leader_id:
        cmd.append("--leader")
    env = os.environ.copy()
    env["CEN_BASE"] = cen_base
    env["CEN_WS"] = cen_ws
    return subprocess.Popen(cmd, cwd=ROOT, env=env)


def _sat_sort_key(node_id):
    try:
        return int(str(node_id).split("-")[-1])
    except Exception:
        return 10**9


def _reconcile_scale_soft_nodes(target_node_ids, port, leader_id="sat-01", routing_mode="heuristic"):
    global managed_scale_soft_nodes
    target_set = set(target_node_ids or [])

    # Stop nodes no longer needed.
    for node_id in list(managed_scale_soft_nodes.keys()):
        proc = managed_scale_soft_nodes.get(node_id)
        dead = (proc is None) or (proc.poll() is not None)
        if node_id not in target_set or dead:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            managed_scale_soft_nodes.pop(node_id, None)

    # Start missing target nodes.
    for node_id in sorted(target_set, key=_sat_sort_key):
        proc = managed_scale_soft_nodes.get(node_id)
        if proc is not None and proc.poll() is None:
            continue
        managed_scale_soft_nodes[node_id] = _start_single_soft_node(
            node_id,
            int(port),
            leader_id=leader_id,
            routing_mode=routing_mode,
        )
    print(f"[CEN] Scaled software nodes active: {sorted(managed_scale_soft_nodes.keys(), key=_sat_sort_key)}")


def _stop_managed_soft_nodes(procs):
    for p in procs:
        try:
            if p.poll() is None:
                p.terminate()
        except Exception:
            pass
    for p in procs:
        try:
            if p.poll() is None:
                p.wait(timeout=3)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


async def start_server(
    oef_path,
    host="0.0.0.0",
    port=8000,
    auto_soft_nodes=0,
    auto_soft_leader="sat-01",
    auto_soft_routing_mode="heuristic",
):
    global managed_soft_port, managed_soft_leader, managed_soft_routing_mode
    managed_soft_port = int(port)
    managed_soft_leader = auto_soft_leader
    managed_soft_routing_mode = auto_soft_routing_mode
    state.load_oef(oef_path)

    app = web.Application()
    
    setup_mission_routes(app, state, managed_soft_port, managed_soft_leader, managed_soft_routing_mode, traffic_prob_global, loss_burst_multiplier, ROOT, generate_oef, _handoff_snapshot, _reconcile_scale_soft_nodes)
    setup_node_routes(app, state, ROOT, _handoff_snapshot, slm_job_service, _broadcast_role_update, contact_to_netparams, loss_burst_multiplier, find_contact_for_pair)
    app.router.add_get('/ws_truth', websocket_handler)
    

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=port)
    await site.start()

    print(f"[CEN] Server started at http://{host}:{port}")
    print(f"Loaded OEF entries: {len(state.oef)}")

    global managed_soft_nodes
    managed_soft_nodes = _start_managed_soft_nodes(
        int(auto_soft_nodes),
        int(port),
        leader_id=auto_soft_leader,
        routing_mode=auto_soft_routing_mode,
    )
    if managed_soft_nodes:
        print(
            f"[CEN] Auto-started {len(managed_soft_nodes)} software node(s). "
            f"leader={auto_soft_leader}, mode={auto_soft_routing_mode}"
        )

    # Start truth loop in the background
    asyncio.create_task(truth_loop())

    # Keep the server running forever
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        _stop_managed_soft_nodes(managed_soft_nodes)
        _stop_managed_soft_nodes(list(managed_scale_soft_nodes.values()))








C = 299792.458  # km/s

def compute_rtt_ms(distance_km):
    return 2.0 * distance_km / C * 1000.0

def find_contact_for_pair(src, dst):
    if not state.last_tick:
        return None
    for c in state.last_tick.get('contacts', []):
        if {c['a'], c['b']} == {src, dst}:
            return c
    return None

def contact_to_netparams(contact):
    """
    Convert physical contact metrics into network behavior parameters.
    Returns:
      - base_delay (seconds)
      - jitter (seconds)
      - loss_prob (0.0 to 1.0)
    """

    # Basic physical delay from OEF (already includes propagation)
    delay = contact.get("delay_s", 0.01)
    snr = contact.get("snr_dB", 5.0)
    range_rate = abs(contact.get("range_rate_km_s", 0.0))
    traffic = (contact.get("traffic_load_a", 0.0) + contact.get("traffic_load_b", 0.0)) / 2.0
    ttd = contact.get("time_to_next_down_s", 30.0) or 30.0

    # Normalize traffic into [0,1] assuming 0–10 is typical
    traffic_norm = max(0.0, min(1.0, traffic / 10.0))

    # 1) Base delay is propagation delay + small congestion factor
    base_delay = delay + 0.02 * traffic_norm

    # 2) Jitter increases when relative geometry is changing fast (handoff likely)
    geom_jitter = min(0.03, range_rate * 0.001)  # up to ~30ms
    jitter = 0.001 + 0.004 * traffic_norm + geom_jitter

    # 3) Convert SNR → loss probability
    # Low SNR = unreliable, high SNR = reliable
    loss_prob = 1.0 / (1.0 + math.exp((snr - 5.0) / 1.5))

    # 4) Approaching link-down increases loss
    #    If ttd < 30s, ramp loss up linearly.
    if ttd < 30.0:
        loss_prob += (30.0 - ttd) / 60.0  # +0 → +0.5 as ttd→0

    # 5) Congestion also increases loss a bit
    loss_prob += 0.2 * traffic_norm

    # Clip into [0,1]
    loss_prob = max(0.0, min(1.0, loss_prob))

    return base_delay, jitter, loss_prob


async def _deliver_later(dst, packet, delay):
    await asyncio.sleep(delay)

    # normalize packet
    if isinstance(packet, str):
        try:
            packet = json.loads(packet)
        except Exception:
            packet = {"id": "unknown", "src": "?", "dst": dst, "data": packet}

    ws = state.node_ws.get(dst)
    if ws:
        try:
            await ws.send_str(json.dumps({"type": "packet", "payload": packet}))
            print(f"[CEN] Delivered pkt {packet.get('id','?')} from {packet.get('src','?')} -> {dst}")
        except Exception as e:
            print(f"[CEN] Failed send to {dst}: {e}")
    else:
        print(f"[CEN] No WS for {dst}; drop pkt {packet.get('id','?')}")

async def _drop_later(src, dst, packet, delay):
    await asyncio.sleep(delay)
    print(f"[CEN] Emulated drop for pkt {packet.get('id','?')} from {src} -> {dst}")









if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    #parser.add_argument("--oef", default="./oef_examples/sample_oef.json")
    #parser.add_argument("--oef", default="./contacts_poliastro_full.json")
    parser.add_argument("--oef", default="./contacts_5sat_intermittent_1500km.json")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--auto-soft-nodes", type=int, default=0,
                        help="Auto-start N local software node_agent processes (sat-01..sat-N).")
    parser.add_argument("--auto-soft-leader", default="sat-01",
                        help="Leader node ID for auto-started software nodes.")
    parser.add_argument("--auto-soft-routing-mode", choices=["heuristic", "ml_shadow", "ml_live"], default="heuristic",
                        help="Routing mode for auto-started software nodes.")
    args = parser.parse_args()

    oef_full = os.path.join(ROOT, args.oef)
    if not os.path.exists(oef_full):
        print(f"[WARN] OEF file not found at {oef_full}, using empty state.")
    asyncio.run(
        start_server(
            oef_full,
            host=args.host,
            port=args.port,
            auto_soft_nodes=args.auto_soft_nodes,
            auto_soft_leader=args.auto_soft_leader,
            auto_soft_routing_mode=args.auto_soft_routing_mode,
        )
    )
