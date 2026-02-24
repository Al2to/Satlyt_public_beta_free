# cen/state_manager.py
# Minimal in-memory state manager used by CEN.

import asyncio
import json
from datetime import datetime, timezone

class StateManager:
    def __init__(self):
        self.nodes = {}  # node_id -> metadata (ip, last_heartbeat)
        self.subscribers = set()  # websockets
        self.oef = []  # list of per-tick truth dicts
        self.tick_index = 0
        self.tick_interval_s = 1.0
        self.running = True
        self.stats_epoch = 0.0
        self.lock = asyncio.Lock()
        self.node_ws = {}
        self.node_ws_sessions = {}
        self.last_tick = None
        self.latest_telemetry = {}
        self.current_leader = None
        self.current_seed = None
        self.current_routing_mode = None
        self.slm_jobs = {}
        self.orbit_history = {}
        self.orbit_history_limit = 120

    def load_oef(self, path):
        with open(path, 'r') as f:
            self.oef = json.load(f)
        self.tick_index = 0
        self.orbit_history = {}

    async def register_node(self, node_id, meta):
        async with self.lock:
            self.nodes[node_id] = meta
            self.nodes[node_id]['last_heartbeat'] = datetime.now(timezone.utc).isoformat()

    async def heartbeat(self, node_id):
        async with self.lock:
            if node_id in self.nodes:
                self.nodes[node_id]['last_heartbeat'] = datetime.now(timezone.utc).isoformat()

    def next_tick(self):
        # returns current truth dict and advances the tick pointer
        if not self.oef:
            return None
        if self.tick_index >= len(self.oef):
            # loop for demo
            self.tick_index = 0
        entry = self.oef[self.tick_index]
        entry['server_time'] = datetime.now(timezone.utc).isoformat()
        self.tick_index += 1
        return entry

    def get_nodes_snapshot(self):
        return {k: v for k, v in self.nodes.items()}
