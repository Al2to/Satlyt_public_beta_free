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

@routes.post('/register')
async def register(request):
    data = await request.json()
    node_id = data.get('node_id')
    meta = data.get('meta', {})
    await state.register_node(node_id, meta)
    return web.json_response({'status': 'ok'})

@routes.post('/set_leader')
async def set_leader(request):
    body = await request.json()
    leader = body.get("leader")
    state.current_leader = leader
    # broadcast to all connected WS clients
    await _broadcast_role_update()
    return web.json_response({"status": "ok"})

@routes.post('/heartbeat')
async def hb(request):
    data = await request.json()
    node_id = data.get('node_id')
    await state.heartbeat(node_id)
    return web.json_response({'status':'ok'})

@routes.post('/load_oef')
async def load_oef(request):
    data = await request.json()
    path = data.get('path')
    if not path:
        return web.json_response({'status':'error', 'reason':'no path'}, status=400)
    state.load_oef(path)
    print("Loaded OEF entries:", len(state.oef))
    return web.json_response({'status':'ok', 'loaded_ticks': len(state.oef)})

# --- Mission Control API (safe defaults, opt-in usage) ---
@routes.get('/mission/status')
async def mission_status(request):
    handoff = _handoff_snapshot()
    last_tick = state.last_tick or {}
    return web.json_response({
        "running": state.running,
        "tick_interval_s": state.tick_interval_s,
        "current_seed": state.current_seed,
        "current_routing_mode": state.current_routing_mode,
        "traffic_prob_global": traffic_prob_global,
        "loss_burst_multiplier": loss_burst_multiplier,
        "tick_index": state.tick_index,
        "oef_len": len(state.oef),
        "last_tick_time": last_tick.get("timestamp", None),
        "last_tick_server_time": last_tick.get("server_time", None),
        "current_leader": state.current_leader,
        "handoff": handoff,
        "active_node_owners": {k: v.get("active_kind") for k, v in handoff.items()},
    })

@routes.get('/mission/orbits')
async def mission_orbits(request):
    vehicles = []
    tick = state.last_tick or {}
    for v in tick.get("vehicles", []):
        vid = v.get("id")
        pos = v.get("pos_km", [0.0, 0.0, 0.0])
        hist = state.orbit_history.get(vid, [])
        vehicles.append({
            "id": vid,
            "pos_km": pos,
            "history_xy": hist,
        })
    return web.json_response({
        "timestamp": tick.get("timestamp"),
        "vehicles": vehicles,
    })

@routes.post('/mission/start')
async def mission_start(request):
    state.running = True
    return web.json_response({"status": "ok", "running": state.running})

@routes.post('/mission/stop')
async def mission_stop(request):
    state.running = False
    return web.json_response({"status": "ok", "running": state.running})

@routes.post('/mission/reset')
async def mission_reset(request):
    state.tick_index = 0
    return web.json_response({"status": "ok", "tick_index": state.tick_index})

@routes.post('/mission/config')
async def mission_config(request):
    global traffic_prob_global, loss_burst_multiplier
    data = await request.json()
    if "tick_interval_s" in data:
        try:
            val = float(data["tick_interval_s"])
            if val <= 0:
                raise ValueError("tick_interval_s must be > 0")
            state.tick_interval_s = val
        except Exception as e:
            return web.json_response({"status": "error", "reason": str(e)}, status=400)
    if "seed" in data:
        try:
            if data["seed"] is None or str(data["seed"]).strip() == "":
                state.current_seed = None
            else:
                state.current_seed = int(data["seed"])
                random.seed(state.current_seed)
            # Propagate seed to all connected agents for consistent randomness.
            msg = json.dumps({"type": "seed_update", "seed": state.current_seed})
            for ws in list(state.subscribers):
                try:
                    await ws.send_str(msg)
                except Exception:
                    pass
        except Exception as e:
            return web.json_response({"status": "error", "reason": f"invalid seed: {e}"}, status=400)
    if "routing_mode" in data:
        mode = str(data.get("routing_mode", "")).strip()
        if mode not in {"heuristic", "ml_shadow", "ml_live"}:
            return web.json_response(
                {"status": "error", "reason": "routing_mode must be heuristic|ml_shadow|ml_live"},
                status=400,
            )
        state.current_routing_mode = mode
        msg = json.dumps({"type": "routing_mode_update", "routing_mode": state.current_routing_mode})
        for ws in list(state.subscribers):
            try:
                await ws.send_str(msg)
            except Exception:
                pass
    if "traffic_prob" in data:
        try:
            traffic_prob_global = max(0.0, min(1.0, float(data["traffic_prob"])))
            target_node = data.get("traffic_target_node")
            msg = json.dumps(
                {
                    "type": "traffic_prob_update",
                    "traffic_prob": traffic_prob_global,
                    "target_node": target_node,
                }
            )
            for ws in list(state.subscribers):
                try:
                    await ws.send_str(msg)
                except Exception:
                    pass
        except Exception as e:
            return web.json_response({"status": "error", "reason": f"invalid traffic_prob: {e}"}, status=400)
    if "heartbeat_interval_s" in data:
        try:
            hb_interval = float(data["heartbeat_interval_s"])
            if hb_interval <= 0:
                raise ValueError("heartbeat_interval_s must be > 0")
            target_node = data.get("heartbeat_target_node")
            msg = json.dumps(
                {
                    "type": "heartbeat_interval_update",
                    "heartbeat_interval_s": hb_interval,
                    "target_node": target_node,
                }
            )
            for ws in list(state.subscribers):
                try:
                    await ws.send_str(msg)
                except Exception:
                    pass
        except Exception as e:
            return web.json_response({"status": "error", "reason": f"invalid heartbeat_interval_s: {e}"}, status=400)
    if "loss_burst_multiplier" in data:
        try:
            loss_burst_multiplier = max(0.0, float(data["loss_burst_multiplier"]))
        except Exception as e:
            return web.json_response({"status": "error", "reason": f"invalid loss_burst_multiplier: {e}"}, status=400)
    return web.json_response({
        "status": "ok",
        "tick_interval_s": state.tick_interval_s,
        "current_seed": state.current_seed,
        "current_routing_mode": state.current_routing_mode,
        "traffic_prob_global": traffic_prob_global,
        "loss_burst_multiplier": loss_burst_multiplier,
    })

@routes.post('/mission/load_scenario')
async def mission_load_scenario(request):
    data = await request.json()
    path = data.get('path')
    if not path:
        return web.json_response({'status':'error', 'reason':'no path'}, status=400)
    state.load_oef(path)
    state.tick_index = 0
    state.stats_epoch = time.time()
    print("Loaded OEF entries:", len(state.oef))
    return web.json_response({'status':'ok', 'loaded_ticks': len(state.oef), 'tick_index': state.tick_index})

@routes.post('/mission/generate_scenario')
async def mission_generate_scenario(request):
    data = await request.json()
    name = (data.get("name") or "generated_scenario").strip()
    if not name.endswith(".json"):
        name += ".json"
    out_path = os.path.join(ROOT, name)

    try:
        gen = generate_oef(
            out_path=out_path,
            sat_count=int(data.get("sat_count", 5)),
            duration_s=int(data.get("duration_s", 3600)),
            step_s=int(data.get("step_s", 30)),
            altitude_km=float(data.get("altitude_km", 550.0)),
            contact_cutoff_km=float(data.get("contact_cutoff_km", 1500.0)),
            planes=int(data.get("planes", 1)),
            inclination_deg=float(data.get("inclination_deg", 53.0)),
            start_iso=data.get("start_iso"),
        )
    except Exception as e:
        return web.json_response({"status": "error", "reason": str(e)}, status=400)

    auto_load = bool(data.get("auto_load", True))
    if auto_load:
        state.load_oef(out_path)
        state.tick_index = 0
        state.stats_epoch = time.time()
        sat_count = int(data.get("sat_count", 5))
        target_soft_ids = [f"sat-{i:02d}" for i in range(6, sat_count + 1)]
        _reconcile_scale_soft_nodes(
            target_soft_ids,
            managed_soft_port,
            leader_id=managed_soft_leader,
            routing_mode=managed_soft_routing_mode,
        )
    else:
        sat_count = int(data.get("sat_count", 5))
        target_soft_ids = [f"sat-{i:02d}" for i in range(6, sat_count + 1)]

    return web.json_response({
        "status": "ok",
        "generated_path": out_path,
        "loaded": auto_load,
        "loaded_ticks": len(state.oef) if auto_load else None,
        "sat_ids": gen["sat_ids"],
        "ticks": gen["ticks"],
        "auto_soft_nodes": target_soft_ids,
    })

@routes.get('/nodes')
async def nodes(request):
    return web.json_response(state.get_nodes_snapshot())

@routes.get('/telemetry')
async def telemetry(request):
    # Return latest telemetry from all nodes
    return web.json_response(state.latest_telemetry)

@routes.get('/')
async def root(request):
    return web.Response(text="CEN server is running.")

@routes.get('/status')
async def status(request):
    handoff = _handoff_snapshot()
    last_tick = state.last_tick or {}
    return web.json_response({
        "current_leader": state.current_leader,
        "num_nodes": len(state.node_ws),
        "last_tick_time": last_tick.get("timestamp", None),
        "last_tick_server_time": last_tick.get("server_time", None),
        "known_nodes": list(state.node_ws.keys()),
        "handoff": handoff,
    })

@routes.get('/mission/ui')
async def mission_ui(request):
    ui_path = Path(ROOT) / "mission_ui.html"
    if not ui_path.exists():
        return web.Response(text="mission_ui.html not found", status=404)
    return web.Response(text=ui_path.read_text(encoding="utf-8"), content_type="text/html")

def _read_delivery_stats(csv_path, epoch=0.0):
    deliveries = 0
    latencies = []
    hops = []
    if not os.path.exists(csv_path):
        return {"deliveries": 0, "avg_latency_s": None, "avg_hops": None}
    with open(csv_path, "r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                delivered_at = float(row.get("delivered_at", "0") or 0)
            except Exception:
                delivered_at = 0
            if epoch and delivered_at < epoch:
                continue
            deliveries += 1
            try:
                latencies.append(float(row.get("latency_s", "")))
            except Exception:
                pass
            try:
                hops.append(float(row.get("hops", "")))
            except Exception:
                pass
    return {
        "deliveries": deliveries,
        "avg_latency_s": statistics.mean(latencies) if latencies else None,
        "avg_hops": statistics.mean(hops) if hops else None,
    }

def _read_drop_stats(csv_path, epoch=0.0):
    drops = 0
    reasons = {}
    if not os.path.exists(csv_path):
        return {"drops": 0, "top_reason": None}
    with open(csv_path, "r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                drop_time = float(row.get("drop_time", "0") or 0)
            except Exception:
                drop_time = 0
            if epoch and drop_time < epoch:
                continue
            drops += 1
            reason = row.get("reason", "unknown") or "unknown"
            reasons[reason] = reasons.get(reason, 0) + 1
    top_reason = None
    if reasons:
        top_reason = max(reasons.items(), key=lambda x: x[1])[0]
    return {"drops": drops, "top_reason": top_reason}

@routes.get('/mission/stats')
async def mission_stats(request):
    per_node = {}
    overall = {"deliveries": 0, "avg_latency_s": None, "avg_hops": None, "drops": 0}
    epoch = getattr(state, "stats_epoch", 0.0) or 0.0
    latency_weighted_sum = 0.0
    hops_weighted_sum = 0.0
    active_node_ids = set()
    if state.last_tick:
        active_node_ids = {v.get("id") for v in state.last_tick.get("vehicles", []) if v.get("id")}
    pos_by_id = {}
    if state.last_tick:
        for v in state.last_tick.get("vehicles", []):
            vid = v.get("id")
            pos = v.get("pos_km", [None, None, None])
            if vid and isinstance(pos, list) and len(pos) >= 3:
                pos_by_id[vid] = pos

    # src->dst flow-level stats so users can see destination distribution and skew.
    flow = {}

    for path in glob.glob("sat-*_packet_log.csv"):
        node_id = os.path.basename(path).split("_packet_log.csv")[0]
        if active_node_ids and node_id not in active_node_ids:
            continue
        delivery = _read_delivery_stats(path, epoch=epoch)
        drop = _read_drop_stats(path.replace("_packet_log.csv", "_packet_log_dropped_packet.csv"), epoch=epoch)
        per_node[node_id] = {
            **delivery,
            **drop,
        }
        overall["deliveries"] += delivery["deliveries"]
        overall["drops"] += drop["drops"]
        if delivery["avg_latency_s"] is not None and delivery["deliveries"] > 0:
            latency_weighted_sum += delivery["avg_latency_s"] * delivery["deliveries"]
        if delivery["avg_hops"] is not None and delivery["deliveries"] > 0:
            hops_weighted_sum += delivery["avg_hops"] * delivery["deliveries"]

        # Delivery contribution by src->dst.
        with open(path, "r", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    delivered_at = float(row.get("delivered_at", "0") or 0)
                except Exception:
                    delivered_at = 0
                if epoch and delivered_at < epoch:
                    continue
                src = row.get("src")
                dst = row.get("dst")
                if not src or not dst:
                    continue
                if active_node_ids and (src not in active_node_ids or dst not in active_node_ids):
                    continue
                key = f"{src}->{dst}"
                cur = flow.setdefault(key, {
                    "src": src,
                    "dst": dst,
                    "deliveries": 0,
                    "drops": 0,
                    "latency_sum": 0.0,
                    "hops_sum": 0.0,
                    "latency_count": 0,
                    "hops_count": 0,
                })
                cur["deliveries"] += 1
                try:
                    cur["latency_sum"] += float(row.get("latency_s", "0") or 0)
                    cur["latency_count"] += 1
                except Exception:
                    pass
                try:
                    cur["hops_sum"] += float(row.get("hops", "0") or 0)
                    cur["hops_count"] += 1
                except Exception:
                    pass

        # Drop contribution by src->dst.
        drop_path = path.replace("_packet_log.csv", "_packet_log_dropped_packet.csv")
        if os.path.exists(drop_path):
            with open(drop_path, "r", newline="") as f:
                r = csv.DictReader(f)
                for row in r:
                    try:
                        drop_time = float(row.get("drop_time", "0") or 0)
                    except Exception:
                        drop_time = 0
                    if epoch and drop_time < epoch:
                        continue
                    src = row.get("src")
                    dst = row.get("dst")
                    if not src or not dst:
                        continue
                    if active_node_ids and (src not in active_node_ids or dst not in active_node_ids):
                        continue
                    key = f"{src}->{dst}"
                    cur = flow.setdefault(key, {
                        "src": src,
                        "dst": dst,
                        "deliveries": 0,
                        "drops": 0,
                        "latency_sum": 0.0,
                        "hops_sum": 0.0,
                        "latency_count": 0,
                        "hops_count": 0,
                    })
                    cur["drops"] += 1
    # Fallback: if CEN cannot access local CSVs for a node (for example hardware Pi node),
    # use live telemetry counters reported by the active endpoint.
    for node_id in sorted(active_node_ids):
        rec = per_node.get(node_id, {})
        has_csv_counts = bool((rec.get("deliveries", 0) > 0) or (rec.get("drops", 0) > 0))
        if has_csv_counts:
            continue
        tel = state.latest_telemetry.get(node_id, {})
        if not isinstance(tel, dict):
            continue
        try:
            deliveries = int(tel.get("delivered_count", 0) or 0)
        except Exception:
            deliveries = 0
        try:
            drops = int(tel.get("drop_count", 0) or 0)
        except Exception:
            drops = 0
        avg_latency_s = tel.get("avg_delivery_latency_s")
        avg_hops = tel.get("avg_delivery_hops")
        try:
            avg_latency_s = float(avg_latency_s) if avg_latency_s is not None else None
        except Exception:
            avg_latency_s = None
        try:
            avg_hops = float(avg_hops) if avg_hops is not None else None
        except Exception:
            avg_hops = None

        top_reason = None
        reasons = tel.get("drop_reasons")
        if isinstance(reasons, dict) and reasons:
            try:
                top_reason = max(reasons.items(), key=lambda kv: float(kv[1]))[0]
            except Exception:
                top_reason = max(reasons.items(), key=lambda kv: str(kv[0]))[0]

        per_node[node_id] = {
            "deliveries": deliveries,
            "avg_latency_s": avg_latency_s,
            "avg_hops": avg_hops,
            "drops": drops,
            "top_reason": top_reason,
        }

    # Recompute overall from final per-node rows (CSV and telemetry fallback combined).
    overall = {"deliveries": 0, "avg_latency_s": None, "avg_hops": None, "drops": 0}
    latency_weighted_sum = 0.0
    hops_weighted_sum = 0.0
    for rec in per_node.values():
        deliveries = int(rec.get("deliveries", 0) or 0)
        drops = int(rec.get("drops", 0) or 0)
        overall["deliveries"] += deliveries
        overall["drops"] += drops
        avg_latency_s = rec.get("avg_latency_s")
        avg_hops = rec.get("avg_hops")
        if avg_latency_s is not None and deliveries > 0:
            latency_weighted_sum += float(avg_latency_s) * deliveries
        if avg_hops is not None and deliveries > 0:
            hops_weighted_sum += float(avg_hops) * deliveries
    if overall["deliveries"] > 0:
        overall["avg_latency_s"] = latency_weighted_sum / overall["deliveries"]
        overall["avg_hops"] = hops_weighted_sum / overall["deliveries"]

    flow_rows = []
    by_src = {}
    for v in flow.values():
        total = v["deliveries"] + v["drops"]
        rate = (v["deliveries"] / total) if total else None
        avg_lat = (v["latency_sum"] / v["latency_count"]) if v["latency_count"] else None
        avg_hops = (v["hops_sum"] / v["hops_count"]) if v["hops_count"] else None
        cur_dist = None
        if v["src"] in pos_by_id and v["dst"] in pos_by_id:
            pa = pos_by_id[v["src"]]
            pb = pos_by_id[v["dst"]]
            cur_dist = math.sqrt(
                (pa[0] - pb[0]) ** 2 +
                (pa[1] - pb[1]) ** 2 +
                (pa[2] - pb[2]) ** 2
            )
        flow_rows.append({
            "src": v["src"],
            "dst": v["dst"],
            "deliveries": v["deliveries"],
            "drops": v["drops"],
            "total": total,
            "delivery_rate": rate,
            "avg_latency_s": avg_lat,
            "avg_hops": avg_hops,
            "current_distance_km": cur_dist,
        })
        src_obj = by_src.setdefault(v["src"], {"sent_total": 0, "dst_counts": {}})
        src_obj["sent_total"] += total
        src_obj["dst_counts"][v["dst"]] = src_obj["dst_counts"].get(v["dst"], 0) + total
    flow_rows.sort(key=lambda x: x["total"], reverse=True)

    source_skew = []
    for src, obj in by_src.items():
        sent_total = obj["sent_total"]
        top_dst = None
        top_count = 0
        if obj["dst_counts"]:
            top_dst, top_count = max(obj["dst_counts"].items(), key=lambda kv: kv[1])
        top_share = (top_count / sent_total) if sent_total else None
        source_skew.append({
            "src": src,
            "sent_total": sent_total,
            "top_dst": top_dst,
            "top_dst_count": top_count,
            "top_dst_share": top_share,
        })
    source_skew.sort(key=lambda x: x["top_dst_share"] if x["top_dst_share"] is not None else -1, reverse=True)

    return web.json_response({
        "overall": overall,
        "per_node": per_node,
        "flow_matrix": flow_rows,
        "source_skew": source_skew,
    })

@routes.post('/slm/jobs')
async def create_slm_job(request):
    data = await request.json()
    res = await slm_job_service.create_job(
        src_node=data.get("src_node"),
        dst_node=data.get("dst_node"),
        filename=data.get("filename", "input.bin"),
        mime_type=data.get("mime_type", "application/octet-stream"),
        content_b64=data.get("content_b64"),
    )
    if not res["ok"]:
        return web.json_response({"status": "error", "reason": res["reason"]}, status=res["status"])
    return web.json_response({"status": "ok", "job_id": res["job_id"], "chunks_total": res["chunks_total"]})

@routes.get('/slm/jobs')
async def list_slm_jobs(request):
    return web.json_response(slm_job_service.list_jobs())

@routes.get('/slm/jobs/{job_id}')
async def get_slm_job(request):
    job = slm_job_service.get_job(request.match_info["job_id"])
    if job is None:
        return web.json_response({"status": "error", "reason": "job not found"}, status=404)
    return web.json_response(job)

@routes.post('/slm/jobs/{job_id}/result')
async def post_slm_job_result(request):
    data = await request.json()
    res = slm_job_service.post_result(
        job_id=request.match_info["job_id"],
        node_id=data.get("node_id"),
        status=data.get("status", "done"),
        result=data.get("result"),
        error=data.get("error"),
    )
    if not res["ok"]:
        return web.json_response({"status": "error", "reason": res["reason"]}, status=res["status"])
    return web.json_response({"status": "ok"})


@routes.get('/ws_truth')
async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    node_id = None
    session_kind = "software"
    registered_ws = False
    try:
        # Expect first message from node to identify itself
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                data = json.loads(msg.data)
                # first message should be {"node_id": "..."} or it may be truth-only clients
                if node_id is None and 'node_id' in data:
                    node_id = data['node_id']
                    # Session kind is software by default; hardware takes ownership priority.
                    session_kind = str(
                        data.get("endpoint_kind")
                        or state.nodes.get(node_id, {}).get("endpoint_kind")
                        or "software"
                    ).strip().lower()
                    if session_kind not in {"software", "hardware"}:
                        session_kind = "software"

                    sessions = state.node_ws_sessions.setdefault(node_id, [])
                    sessions.append({
                        "ws": ws,
                        "kind": session_kind,
                        "connected_at": time.time(),
                    })
                    await _recompute_node_owner(node_id)
                    await _ensure_valid_leader()
                    registered_ws = True
                    state.subscribers.add(ws)
                    active_ws = state.node_ws.get(node_id)
                    owner = "active" if active_ws is ws else "standby"
                    print(
                        f"[CEN] Registered WS for {node_id} ({session_kind}, {owner}). "
                        f"subscribers={len(state.subscribers)}"
                    )
                    if state.current_seed is not None:
                        await ws.send_str(json.dumps({"type": "seed_update", "seed": state.current_seed}))
                    if state.current_routing_mode is not None:
                        await ws.send_str(json.dumps({
                            "type": "routing_mode_update",
                            "routing_mode": state.current_routing_mode,
                        }))
                    continue
                msg_type = data.get("type")


                # ignore other messages or handle custom messages
                if msg_type  == "telemetry":
                    node_id = data["node_id"]
                    # Store telemetry inside state for leader access
                    state.latest_telemetry[node_id] = data
                elif msg_type  == "routing_table_update":
                    # leader sent routing table, broadcast to all
                    for other_ws in list(state.subscribers):
                        await other_ws.send_str(json.dumps(data))
                elif msg_type  == "leader_announcement":
                    state.current_leader = data["leader_id"]
                    # broadcast to all
                    msg2 = json.dumps({"type": "role_update", "leader_id": state.current_leader})
                    for ws2 in list(state.subscribers):
                        await ws2.send_str(msg2)
            elif msg.type == WSMsgType.ERROR:
                print(f"[CEN] WS error for {node_id}")
                break
    finally:
        # cleanup
        if node_id and registered_ws:
            sessions = state.node_ws_sessions.get(node_id, [])
            state.node_ws_sessions[node_id] = [s for s in sessions if s.get("ws") is not ws]
            if not state.node_ws_sessions[node_id]:
                state.node_ws_sessions.pop(node_id, None)
            # Recompute owner (hardware > software) and fallback if needed.
            await _recompute_node_owner(node_id)
            if node_id not in state.node_ws:
                print(f"[CEN] Removed WS for {node_id} (no remaining sessions)")
            else:
                new_owner = _pick_active_session(node_id)
                kind = new_owner.get("kind", "software") if new_owner else "software"
                print(f"[CEN] WS closed for {node_id}; active owner now {kind}")
            await _ensure_valid_leader()
        state.subscribers.discard(ws)
        await ws.close()
    return ws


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
    app.add_routes(routes)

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


@routes.post('/send_packet')
async def send_packet_handler(request):
    body = await request.json()
    src = body.get('from')
    dst = body.get('to')
    pkt = body.get('packet')
    if not (src and dst and pkt):
        return web.json_response({"status":"error","reason":"missing fields"}, status=400)
    
    #if isinstance(pkt, str):
        #pkt = json.loads(pkt)

    contact = find_contact_for_pair(src, dst)
    if not contact or not contact.get('up', False):
        # choose behavior: reject, or schedule with very large delay (here we reject)
        return web.json_response({"status":"no_direct_link"}, status=400)


    # simulate loss probability if present
    #loss_pct = contact.get('loss_pct', 0.0)

    base_delay, jitter, loss_prob = contact_to_netparams(contact)
    loss_prob = max(0.0, min(1.0, float(loss_prob) * float(loss_burst_multiplier)))
    delay = max(0.0, base_delay + random.uniform(-jitter, jitter))
    will_drop = (random.random() < loss_prob)

    # schedule
    if will_drop:
        asyncio.create_task(_drop_later(src, dst, pkt, delay))
        packet_logger.log_drop(pkt, reason="loss_model", ts=time.time(), used_ml=pkt.get("used_ml", False))
        return web.json_response({"status":"scheduled_drop", "delay_s": delay})
    else:
        asyncio.create_task(_deliver_later(dst, pkt, delay))
        return web.json_response({"status":"scheduled", "delay_s": delay})
    
    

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
