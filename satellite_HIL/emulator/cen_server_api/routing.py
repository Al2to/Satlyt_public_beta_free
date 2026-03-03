import json
import time
from aiohttp import web, WSMsgType

async def websocket_handler_impl(request, state, _recompute_node_owner, _ensure_valid_leader):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    node_id = None
    session_kind = "software"
    registered_ws = False
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                data = json.loads(msg.data)
                if node_id is None and 'node_id' in data:
                    node_id = data['node_id']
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

                if msg_type  == "telemetry":
                    node_id = data["node_id"]
                    state.latest_telemetry[node_id] = data
                elif msg_type  == "routing_table_update":
                    for other_ws in list(state.subscribers):
                        await other_ws.send_str(json.dumps(data))
                elif msg_type  == "leader_announcement":
                    state.current_leader = data["leader_id"]
                    msg2 = json.dumps({"type": "role_update", "leader_id": state.current_leader})
                    for ws2 in list(state.subscribers):
                        await ws2.send_str(msg2)
            elif msg.type == WSMsgType.ERROR:
                print(f"[CEN] WS error for {node_id}")
                break
    finally:
        if node_id and registered_ws:
            sessions = state.node_ws_sessions.get(node_id, [])
            state.node_ws_sessions[node_id] = [s for s in sessions if s.get("ws") is not ws]
            if not state.node_ws_sessions[node_id]:
                state.node_ws_sessions.pop(node_id, None)
            
            await _recompute_node_owner(node_id)
            if node_id not in state.node_ws:
                print(f"[CEN] Removed WS for {node_id} (no remaining sessions)")
            else:
                from satellite_HIL.emulator.cen_server import _pick_active_session
                new_owner = _pick_active_session(node_id)
                kind = new_owner.get("kind", "software") if new_owner else "software"
                print(f"[CEN] WS closed for {node_id}; active owner now {kind}")
            await _ensure_valid_leader()
        state.subscribers.discard(ws)
        await ws.close()
    return ws
