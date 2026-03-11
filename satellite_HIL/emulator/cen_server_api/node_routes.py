import json
import time
import os
import glob
import statistics
import math
import csv
from pathlib import Path
from aiohttp import web
from logger import PacketLogger
import asyncio
import random

packet_logger = PacketLogger(filename="packet_log.csv")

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

async def _deliver_later(state, dst, packet, delay):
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

def setup_node_routes(app, state, ROOT, _handoff_snapshot, slm_job_service, _broadcast_role_update, contact_to_netparams, loss_burst_multiplier, find_contact_for_pair):
    routes = web.RouteTableDef()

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

    @routes.get('/nodes')
    async def nodes(request):
        return web.json_response(state.get_nodes_snapshot())

    @routes.get('/telemetry')
    async def telemetry(request):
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
        from pathlib import Path
        ui_path = Path(ROOT) / "mission_ui.html"
        if not ui_path.exists():
            return web.Response(text="mission_ui.html not found", status=404)
        return web.Response(text=ui_path.read_text(encoding="utf-8"), content_type="text/html")
        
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
        file_bytes = None
        filename = data.get("filename", "input.bin")
        mime_type = data.get("mime_type", "application/octet-stream")
        file_path_raw = data.get("file_path")
        if file_path_raw:
            req_path = Path(str(file_path_raw).strip())
            if not req_path.is_absolute():
                req_path = (ROOT / req_path).resolve()
            if not req_path.exists() or not req_path.is_file():
                return web.json_response(
                    {"status": "error", "reason": f"file_path not found: {req_path}"},
                    status=400,
                )
            try:
                file_bytes = req_path.read_bytes()
            except Exception as exc:
                return web.json_response(
                    {"status": "error", "reason": f"failed to read file_path: {exc}"},
                    status=400,
                )
            if not data.get("filename"):
                filename = req_path.name
            if not data.get("mime_type"):
                suffix = req_path.suffix.lower()
                if suffix in {".txt", ".md", ".log"}:
                    mime_type = "text/plain"
                elif suffix == ".json":
                    mime_type = "application/json"
                elif suffix == ".csv":
                    mime_type = "text/csv"

        res = await slm_job_service.create_job(
            src_node=data.get("src_node"),
            dst_node=data.get("dst_node"),
            filename=filename,
            mime_type=mime_type,
            content_b64=data.get("content_b64"),
            content_text=data.get("content_text"),
            content_bytes=file_bytes,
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

    @routes.post('/send_packet')
    async def send_packet_handler(request):
        body = await request.json()
        src = body.get('from')
        dst = body.get('to')
        pkt = body.get('packet')
        if not (src and dst and pkt):
            return web.json_response({"status":"error","reason":"missing fields"}, status=400)
    
        contact = find_contact_for_pair(src, dst)
        if not contact or not contact.get('up', False):
            return web.json_response({"status":"no_direct_link"}, status=400)

        base_delay, jitter, loss_prob = contact_to_netparams(contact)
        loss_prob = max(0.0, min(1.0, float(loss_prob) * float(loss_burst_multiplier)))
        delay = max(0.0, base_delay + random.uniform(-jitter, jitter))
        will_drop = (random.random() < loss_prob)

        if will_drop:
            asyncio.create_task(_drop_later(src, dst, pkt, delay))
            packet_logger.log_drop(pkt, reason="loss_model", ts=time.time(), used_ml=pkt.get("used_ml", False))
            return web.json_response({"status":"scheduled_drop", "delay_s": delay})
        else:
            asyncio.create_task(_deliver_later(state, dst, pkt, delay))
            return web.json_response({"status":"scheduled", "delay_s": delay})

    app.add_routes(routes)
    return routes
