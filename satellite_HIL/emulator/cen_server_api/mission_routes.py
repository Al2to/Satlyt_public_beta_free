import json
import random
import time
import os
import glob
import math
from aiohttp import web

def setup_mission_routes(app, state, managed_soft_port, managed_soft_leader, managed_soft_routing_mode, traffic_prob_global, loss_burst_multiplier, ROOT, generate_oef, _handoff_snapshot, _reconcile_scale_soft_nodes):
    routes = web.RouteTableDef()
    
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
        nonlocal traffic_prob_global, loss_burst_multiplier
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
        
    app.add_routes(routes)
    return routes
