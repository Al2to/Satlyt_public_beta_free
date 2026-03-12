import asyncio
import aiohttp
import json
import random
import os
import csv
from buffer import PacketBuffer
from routing import RoutingService
from logger import PacketLogger
import time
import numpy as np
from datetime import datetime

try:
    import psutil
except Exception:
    psutil = None

from services.slm_chunk_processor import SlmChunkProcessor
from model_inference import MLP13

try:
    from freenove_hal import FreenoveHardwareAdapter
except Exception:
    FreenoveHardwareAdapter = None


CEN_BASE = os.getenv("CEN_BASE", "http://127.0.0.1:8000")
CEN_WS = os.getenv("CEN_WS", CEN_BASE.replace("http://", "ws://").replace("https://", "wss://") + "/ws_truth")
_last_next_hop = {}   # (node, dst) → chosen_neighbor

class MockHardwareAdapter:
    """
    Placeholder for a future Raspberry Pi/robotic platform interface.
    Safe default: no-op unless explicitly enabled via CLI flag.
    """
    def __init__(self, node_id, mode="stop"):
        self.node_id = node_id
        self.enabled = False
        self.mode = mode

    def on_tick(self, tick):
        return

    def check_timeout(self):
        return

    def shutdown(self):
        return

class NodeAgent:
    def __init__(
        self,
        node_id,
        start_as_leader=False,
        use_hal=False,
        routing_mode="heuristic",
        model_path="model/model.pt",
        hal_mode="line_follow",
        resource_mode="hybrid",
        endpoint_kind="software",
    ):
        self.node_id = node_id
        self.start_as_leader = start_as_leader
        self.safe_fallback_active = False
        self.safe_fallback_reason = ""
        self.safe_fallback_events: list[dict] = []
        self.model_state = "disabled"
        self.model_reason = ""
        self.buffer = PacketBuffer()
        self.routing = RoutingService()
        self.contacts = {}  # latest contacts info
        self.vehicles = {}  # all known satellite states
        self.logger = PacketLogger(filename=f"{node_id}_packet_log.csv")
        self.use_hal = use_hal
        self.hal_mode = hal_mode
        self.hw = self._build_hw_adapter(use_hal, hal_mode)
        self.resource_mode = resource_mode if resource_mode in ("simulated", "real", "hybrid") else "hybrid"
        try:
            self.traffic_gen_prob = float(os.getenv("SAT_HIL_NODE_TRAFFIC_PROB", "0.1"))
        except Exception:
            self.traffic_gen_prob = 0.1
        self.traffic_gen_prob = max(0.0, min(1.0, self.traffic_gen_prob))
        self.heartbeat_interval_s = 5.0
        self.endpoint_kind = endpoint_kind if endpoint_kind in ("software", "hardware") else "software"
        self.endpoint_active = True
        self.pi_temp_c = None
        self.real_metrics_available = psutil is not None
        if self.resource_mode in ("real", "hybrid") and not self.real_metrics_available:
            print(f"[{self.node_id}] psutil unavailable; resource_mode={self.resource_mode} falling back to simulated metrics.")
        self.slm_processor = SlmChunkProcessor(node_id=self.node_id)
        self.current_seed = None
        self.routing_mode = routing_mode
        self.model_path = model_path
        self.ml_model = MLP13()
        if routing_mode in ("ml_shadow", "ml_live"):
            ok = self.ml_model.load(model_path)
            if not ok:
                print(f"[{self.node_id}] ML model disabled: {self.ml_model.reason}")
                if routing_mode == "ml_live":
                    print(f"[{self.node_id}] Falling back to heuristic routing.")
                    self._activate_safe_fallback(
                        reason=f"ml_load_failed:{self.ml_model.reason}",
                        force_heuristic=True,
                    )
                self.model_state = "load_failed"
                self.model_reason = str(self.ml_model.reason or "unknown")
            else:
                self.model_state = "enabled"
                self.model_reason = ""
        else:
            self.model_state = "disabled"
            self.model_reason = "heuristic_mode"
        # --- Resource simulation fields ---
        self.cpu_capacity = 1.0   # normalized (1.0 = baseline)
        self.ram_capacity = 8.0   # GB
        self.gpu_capacity = 0.0   # satellites usually none

        self.cpu_load = 0.0
        self.ram_used = 0.5       # GB initial
        self.gpu_load = 0.0
        self.health = "OK"
        self.last_telemetry_timestamp = 0
        self.is_leader = False
        self.routing_table = {}   # filled when leader pushes updates

        self.queue_limit = 100      # max buffered packets
        self.proc_cost_per_pkt = 0.01   # abstract CPU cost units
        self.max_pkts_per_tick = 3       # emulate finite processing throughput
        self.packets_processed_last_tick = 0
        self.overload_counter = 0        # for slow health degradation
        self.uptime_start = time.time()
        self.sw_version = "v0.1"

        # --- Resource simulation (replace/extend what you have) ---
        self.tick_s = 1.0  # assume 1 second per tick unless you have a better value

        # Heterogeneous compute capacity per node (optional but makes it believable)
        # sat-01 slightly stronger, sat-05 slightly weaker, etc.
        rank = int(self.node_id.split("-")[-1]) if "-" in self.node_id else 1
        self.cpu_capacity = max(0.6, min(1.4, 1.2 - 0.1 * (rank - 1)))  # 1.2,1.1,1.0,0.9,0.8...

        # Compute service model
        self.base_pkts_per_tick = 6         # baseline throughput at cpu_capacity=1.0
        self.max_pkts_per_tick = int(self.base_pkts_per_tick * self.cpu_capacity)

        # A separate compute queue (don’t reuse buffer.queue directly)
        # buffer.queue is “network buffer”; compute_queue is “CPU backlog”.
        self.compute_queue = 0
        self.compute_queue_limit = 200

        # Background load + bursty tasks (e.g., periodic ML inference / housekeeping)
        self.background_cpu = 0.10  # 10% baseline
        self.burst_cpu = 0.0        # decays each tick
        self.burst_decay = 0.85     # 0.85^t decay

        # Health / thermal-like behavior
        self.overload_counter = 0
        self.health = "OK"

        # Bookkeeping
        self.packets_processed_last_tick = 0
        self.uptime_start = time.time()
        self.uptime_s = 0.0
        self.delivered_count = 0
        self.drop_count = 0
        self.delivery_latency_sum_s = 0.0
        self.delivery_latency_count = 0
        self.delivery_hops_sum = 0.0
        self.delivery_hops_count = 0
        self.drop_reasons = {}
        # Tick/loop timing instrumentation for HIL stability validation.
        try:
            self.tick_expected_s = float(os.getenv("SAT_HIL_EXPECTED_TICK_S", "1.0"))
        except Exception:
            self.tick_expected_s = 1.0
        if self.tick_expected_s <= 0:
            self.tick_expected_s = 1.0
        self.last_tick_mono = None
        self.last_tick_dt_s = None
        self.last_tick_jitter_s = None
        self.tick_missed_count = 0
        self.tick_overrun_count = 0
        self.control_loop_latency_ms = None
        self.control_loop_samples_ms: list[float] = []
        self.tick_timing_log_path = f"{self.node_id}_tick_timing_log.csv"
        self._tick_timing_header_written = False

    def _build_hw_adapter(self, use_hal, hal_mode):
        if not use_hal:
            return None
        if FreenoveHardwareAdapter is not None:
            try:
                return FreenoveHardwareAdapter(self.node_id, mode=hal_mode)
            except Exception as e:
                print(f"[{self.node_id}] Freenove HAL init failed, using mock HAL: {e}")
                self._activate_safe_fallback(
                    reason=f"hal_init_failed:{e}",
                    force_hal_stop=True,
                )
                return MockHardwareAdapter(self.node_id, mode="stop")
        self._activate_safe_fallback(
            reason="hal_unavailable:missing_freenove_adapter",
            force_hal_stop=True,
        )
        return MockHardwareAdapter(self.node_id, mode="stop")

    def _activate_safe_fallback(self, reason, force_heuristic=False, force_hal_stop=False):
        reason_text = str(reason or "unknown")
        self.safe_fallback_active = True
        self.safe_fallback_reason = reason_text
        self.safe_fallback_events.append({"ts": time.time(), "reason": reason_text})
        if len(self.safe_fallback_events) > 20:
            self.safe_fallback_events = self.safe_fallback_events[-20:]
        if force_heuristic and self.routing_mode != "heuristic":
            self.routing_mode = "heuristic"
        if force_hal_stop:
            self.hal_mode = "stop"
        print(f"[{self.node_id}] SAFE FALLBACK activated: {reason_text}")

    def _parse_tick_timestamp(self, raw_ts):
        if raw_ts is None:
            return None
        try:
            return datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
        except Exception:
            return None

    def _update_tick_timing(self):
        now_mono = time.monotonic()
        if self.last_tick_mono is not None:
            dt_s = float(now_mono - self.last_tick_mono)
            self.last_tick_dt_s = dt_s
            self.last_tick_jitter_s = abs(dt_s - self.tick_expected_s)
            if dt_s > (1.5 * self.tick_expected_s):
                missed = int(dt_s // self.tick_expected_s) - 1
                if missed > 0:
                    self.tick_missed_count += missed
        self.last_tick_mono = now_mono

    def _append_tick_timing_log(self, tick_timestamp):
        try:
            write_header = (not self._tick_timing_header_written) and (not os.path.exists(self.tick_timing_log_path))
            with open(self.tick_timing_log_path, "a", newline="", encoding="utf-8") as f:
                fieldnames = [
                    "ts_wall",
                    "node_id",
                    "tick_timestamp",
                    "tick_expected_s",
                    "tick_dt_s",
                    "tick_jitter_s",
                    "tick_missed_count",
                    "tick_overrun_count",
                    "control_loop_latency_ms",
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if write_header:
                    writer.writeheader()
                writer.writerow(
                    {
                        "ts_wall": time.time(),
                        "node_id": self.node_id,
                        "tick_timestamp": tick_timestamp,
                        "tick_expected_s": self.tick_expected_s,
                        "tick_dt_s": self.last_tick_dt_s,
                        "tick_jitter_s": self.last_tick_jitter_s,
                        "tick_missed_count": self.tick_missed_count,
                        "tick_overrun_count": self.tick_overrun_count,
                        "control_loop_latency_ms": self.control_loop_latency_ms,
                    }
                )
            self._tick_timing_header_written = True
        except Exception:
            pass

    def set_routing_mode(self, mode):
        mode = str(mode).strip()
        if mode not in ("heuristic", "ml_shadow", "ml_live"):
            return
        if mode in ("ml_shadow", "ml_live") and not self.ml_model.enabled:
            ok = self.ml_model.load(self.model_path)
            if not ok:
                print(f"[{self.node_id}] ML load failed for mode={mode}: {self.ml_model.reason}")
                self._activate_safe_fallback(
                    reason=f"ml_runtime_load_failed:{self.ml_model.reason}",
                    force_heuristic=True,
                )
                self.model_state = "load_failed"
                self.model_reason = str(self.ml_model.reason or "unknown")
                return
            self.model_state = "enabled"
            self.model_reason = ""
        self.routing_mode = mode
        print(f"[{self.node_id}] Routing mode set to {self.routing_mode}")

    def apply_seed(self, seed):
        self.current_seed = seed
        if seed is None:
            return
        try:
            base = int(seed)
            # Keep run deterministic but avoid identical RNG streams across nodes.
            node_offset = sum(ord(ch) for ch in self.node_id)
            node_seed = base + node_offset
            random.seed(node_seed)
            np.random.seed(node_seed % (2**32 - 1))
            print(f"[{self.node_id}] Applied seed: {seed} (node_seed={node_seed})")
        except Exception as e:
            print(f"[{self.node_id}] Failed to apply seed {seed}: {e}")

    def _record_drop(self, reason):
        reason_key = str(reason or "unknown")
        self.drop_count += 1
        self.drop_reasons[reason_key] = self.drop_reasons.get(reason_key, 0) + 1

    def _record_delivery(self, packet, latency_s=None):
        self.delivered_count += 1
        if latency_s is not None:
            try:
                self.delivery_latency_sum_s += float(latency_s)
                self.delivery_latency_count += 1
            except Exception:
                pass

        hops = packet.get("hops")
        if hops is None:
            path = packet.get("path")
            if isinstance(path, list) and len(path) >= 2:
                hops = len(path) - 1
        if hops is not None:
            try:
                self.delivery_hops_sum += float(hops)
                self.delivery_hops_count += 1
            except Exception:
                pass


    async def register(self, session):
        payload = {
            "node_id": self.node_id,
            "meta": {
                "endpoint_kind": self.endpoint_kind,
                "hal_enabled": bool(self.hw and getattr(self.hw, "enabled", False)),
                "resource_mode": self.resource_mode,
            },
        }
        async with session.post(f"{CEN_BASE}/register", json=payload) as resp:
            print(f"[{self.node_id}] Registered:", await resp.json())

    async def heartbeat(self, session):
        while True:
            await session.post(f"{CEN_BASE}/heartbeat", json={"node_id": self.node_id})
            if self.hw:
                try:
                    self.hw.check_timeout()
                except Exception as exc:
                    self._activate_safe_fallback(
                        reason=f"hal_check_timeout_failed:{exc}",
                        force_hal_stop=True,
                    )
            await asyncio.sleep(max(0.2, float(self.heartbeat_interval_s)))

    async def handle_tick(self, tick):
        loop_start = time.perf_counter()
        self._update_tick_timing()
        timestamp = tick.get('timestamp', '?')
        print(f"[{self.node_id}] tick t={timestamp}, contacts={len(self.contacts)}, vehicles={len(self.vehicles)}")
        """Process truth tick from CEN and send packets to contact partners."""
        if not self.endpoint_active:
            # Standby endpoint for this satellite ID (e.g., software while Pi is active).
            return
        if self.hw:
            try:
                self.hw.on_tick(tick)
            except Exception as exc:
                self._activate_safe_fallback(
                    reason=f"hal_tick_failed:{exc}",
                    force_hal_stop=True,
                )
        self.vehicles = {v['id']: v for v in tick.get('vehicles', [])}
        self.contacts = tick.get('contacts', [])

        self.routing.update_contacts(self.contacts)
        if self.is_leader:
            # Leader pulls telemetry from CEN
            await self.pull_telemetry(self.http_session)

            # Provide telemetry to routing service
            self.routing.resource_info = self.all_telemetry

            self.compute_global_routes()
            await self.send_routing_table()
        await self.forward_buffered()

        # --- Resource Telemetry to CEN ---
        self.update_resource_state()   # You already added this earlier
        loop_ms = (time.perf_counter() - loop_start) * 1000.0
        self.control_loop_latency_ms = loop_ms
        self.control_loop_samples_ms.append(loop_ms)
        if len(self.control_loop_samples_ms) > 500:
            self.control_loop_samples_ms = self.control_loop_samples_ms[-500:]
        if loop_ms > (self.tick_expected_s * 1000.0):
            self.tick_overrun_count += 1

        telemetry = {
            "type": "telemetry",
            "node_id": self.node_id,
            "cpu_load": self.cpu_load,
            "cpu_capacity": self.cpu_capacity,
            "ram_used": self.ram_used,
            "ram_capacity": self.ram_capacity,
            "gpu_load": self.gpu_load,
            "gpu_capacity": self.gpu_capacity,
            "queue_len": len(self.buffer.queue),
            "queue_limit": self.queue_limit,
            "health": self.health,
            "sw_version": self.sw_version,
            "uptime_s": self.uptime_s,
            "compute_queue": self.compute_queue,
            "compute_queue_limit": self.compute_queue_limit,
            "service_rate_pkts_per_tick": self.max_pkts_per_tick,
            "hal_enabled": bool(self.hw and getattr(self.hw, "enabled", False)),
            "hal_mode": self.hal_mode if self.use_hal else "none",
            "resource_mode": self.resource_mode,
            "pi_temp_c": self.pi_temp_c,
            "model_state": self.model_state,
            "model_reason": self.model_reason,
            "effective_routing_mode": self.routing_mode,
            "safe_fallback_active": self.safe_fallback_active,
            "safe_fallback_reason": self.safe_fallback_reason,
            "heartbeat_interval_s": self.heartbeat_interval_s,
            "tick_expected_s": self.tick_expected_s,
            "tick_dt_s": self.last_tick_dt_s,
            "tick_jitter_s": self.last_tick_jitter_s,
            "tick_missed_count": self.tick_missed_count,
            "tick_overrun_count": self.tick_overrun_count,
            "control_loop_latency_ms": self.control_loop_latency_ms,
            "control_loop_p95_ms": (
                float(np.percentile(np.array(self.control_loop_samples_ms, dtype=float), 95))
                if self.control_loop_samples_ms else None
            ),
            "control_loop_p99_ms": (
                float(np.percentile(np.array(self.control_loop_samples_ms, dtype=float), 99))
                if self.control_loop_samples_ms else None
            ),
            "delivered_count": self.delivered_count,
            "drop_count": self.drop_count,
            "avg_delivery_latency_s": (
                self.delivery_latency_sum_s / self.delivery_latency_count
                if self.delivery_latency_count > 0 else None
            ),
            "avg_delivery_hops": (
                self.delivery_hops_sum / self.delivery_hops_count
                if self.delivery_hops_count > 0 else None
            ),
            "drop_reasons": self.drop_reasons,
        }

        self._append_tick_timing_log(timestamp)

        await self.ws.send_str(json.dumps(telemetry))

        # (Optional) generate traffic occasionally
        if random.random() < self.traffic_gen_prob:
            keys = list(self.vehicles.keys())
            if len(keys) >= 2 and self.node_id in keys:
                possible = [k for k in keys if k != self.node_id]
                if possible:
                    dest = random.choice(possible)
                    pkt = self.make_packet(dest, f"ping at {timestamp}")
                    # queue overflow drop
                    if len(self.buffer.queue) >= self.queue_limit:
                        self.logger.log_drop(pkt, reason="queue_overflow", ts=time.time(), used_ml=bool(pkt.get("used_ml", False)))
                        self._record_drop("queue_overflow")
                    else:
                        self.buffer.store(pkt)
        
                

    async def forward_buffered(self):
        pending = list(self.buffer.pending())

        processing_budget = max(1, int(self.max_pkts_per_tick))
        if len(pending) > processing_budget:
            # Work that misses this tick contributes to compute backlog.
            deferred = len(pending) - processing_budget
            self.compute_queue = min(self.compute_queue_limit, self.compute_queue + deferred)
            pending = pending[:processing_budget]

        # reset per-tick processing load
        self.packets_processed_last_tick = 0

        for pkt in pending:

            # Forwarding attempt costs CPU work too (routing decision, serialization, etc.)
            self.compute_queue = min(self.compute_queue_limit, self.compute_queue + 1)

            # TTL handling
            if "ttl" in pkt:
                pkt["ttl"] -= 1
                if pkt["ttl"] <= 0:
                    self.logger.log_drop(pkt, reason="ttl_expired", ts=time.time(), used_ml=bool(pkt.get("used_ml", False)))
                    self._record_drop("ttl_expired")
                    self.buffer.remove(pkt["id"])
                    self.packets_processed_last_tick += 1
                    continue
            if pkt['dst'] == self.node_id:
                print(f"[{self.node_id}] delivered {pkt['id']} from {pkt['src']}")
                self.buffer.remove(pkt['id'])
                self.packets_processed_last_tick += 1
                continue
            dst = pkt["dst"]
            if not self.is_leader and self.routing_table and self.routing_mode != "ml_live":
                next_hop = self.routing_table[self.node_id][dst]
                src_kind = "leader_table"
                if next_hop is None:
                    # no route from leader's table
                    self.logger.log_drop(pkt, reason="no_route", ts=time.time(), used_ml=bool(pkt.get("used_ml", False)))
                    self._record_drop("no_route")
                    self.buffer.remove(pkt["id"])
                    self.packets_processed_last_tick += 1
                    continue
            else:
                next_hop = self.routing.compute_next_hop(self.node_id, dst)
                src_kind = "local_routing"
            if not next_hop and self.routing_mode != "ml_live":
                # No route right now — keep in buffer
                self.packets_processed_last_tick += 1
                continue
            # --- NEW: collect candidate features for logging/ML ---
            # Build features for the chosen next hop and its neighbors (as available)
            # We'll log a small vector; ML can expand this later.
            candidate_features = {}

            # Need the destination position to compute progress
            dst = pkt['dst']
            if dst in self.vehicles and self.node_id in self.vehicles:
                dst_pos = self.vehicles[dst]['pos_km']
                self_pos = self.vehicles[self.node_id]['pos_km']
                self_dist_to_dst = float(np.linalg.norm(np.array(self_pos) - np.array(dst_pos)))
            else:
                dst_pos = None
                self_dist_to_dst = None

            for c in self.contacts:
                if self.node_id not in (c.get('a'), c.get('b')):
                    continue
                # ML candidates must be currently usable links.
                if not c.get("up", False):
                    continue

                neighbor = c['b'] if c['a'] == self.node_id else c['a']

                feats = {
                    "distance_km": c.get("distance_km"),
                    "snr_dB": c.get("snr_dB"),
                    "delay_s": c.get("delay_s"),
                    "range_rate_km_s": c.get("range_rate_km_s"),
                    "time_to_next_down_s": c.get("time_to_next_down_s"),
                    "elevation_deg": (
                        c.get("elevation_a_deg") if c.get("a") == self.node_id
                        else c.get("elevation_b_deg")
                    ),
                }

                feats["self_to_dst"] = self_dist_to_dst


                # Add progress_to_dst only if positions available
                if dst_pos is not None and neighbor in self.vehicles:
                    neighbor_pos = self.vehicles[neighbor]['pos_km']
                    neighbor_dist_to_dst = float(np.linalg.norm(np.array(neighbor_pos) - np.array(dst_pos)))
                    feats["neighbor_to_dst"] = neighbor_dist_to_dst
                    
                else:
                    feats["neighbor_to_dst"] = None  # gracefully handle early ticks

                # --- Add resource features for logging ---
                feats["self_cpu_load"] = self.cpu_load
                feats["self_queue_len"] = len(self.buffer.queue)
                feats["self_health"] = 1 if self.health == "OK" else 0
                feats["self_compute_queue"] = self.compute_queue
                feats["self_service_rate"] = self.max_pkts_per_tick
                # neighbor resource fields can be added later once you propagate telemetry back

                 # --- Add neighbor resource features (from leader telemetry) ---
                if hasattr(self, "all_telemetry") and neighbor in self.all_telemetry:
                    t = self.all_telemetry[neighbor]
                    feats["neighbor_cpu_load"] = float(t.get("cpu_load", 0.0))
                    feats["neighbor_queue_len"] = float(t.get("queue_len", 0.0))
                    feats["neighbor_compute_queue"] = float(t.get("compute_queue", 0.0))
                    feats["neighbor_service_rate"] = float(t.get("service_rate_pkts_per_tick", 0.0))
                    feats["neighbor_health"] = 1 if t.get("health") == "OK" else 0
                else:
                    feats["neighbor_cpu_load"] = None
                    feats["neighbor_queue_len"] = None
                    feats["neighbor_compute_queue"] = None
                    feats["neighbor_service_rate"] = None
                    feats["neighbor_health"] = None

                # --- Model-compatible feature aliases/mapping ---
                # Keep existing fields for debugging, and add normalized fields for ML input.
                self_to_dst = feats.get("self_to_dst")
                cand_to_dst = feats.get("neighbor_to_dst")
                feats["self_to_dst_km"] = self_to_dst
                feats["cand_to_dst_km"] = cand_to_dst
                feats["src_to_cand_km"] = feats.get("distance_km")
                if self_to_dst is not None and cand_to_dst is not None:
                    feats["delta_dst_km"] = float(self_to_dst) - float(cand_to_dst)
                else:
                    feats["delta_dst_km"] = None

                feats["cand_cpu_load"] = feats.get("neighbor_cpu_load")
                feats["cand_compute_queue"] = feats.get("neighbor_compute_queue")
                feats["cand_service_rate"] = feats.get("neighbor_service_rate")
                # Compatibility alias in case upstream training artifact used misspelled key.
                feats["cnad_service_rate"] = feats.get("neighbor_service_rate")

                # Online logs use health as "OK=1". Convert to "health_bad" for model input.
                self_h = feats.get("self_health")
                cand_h = feats.get("neighbor_health")
                feats["self_health_bad"] = (1.0 - float(self_h)) if self_h is not None else None
                feats["cand_health_bad"] = (1.0 - float(cand_h)) if cand_h is not None else None

                candidate_features[neighbor] = feats


            ml_scores = {}
            used_ml_choice = False
            if self.routing_mode == "ml_live":
                picked = self.ml_model.pick_best(candidate_features)
                if picked is not None:
                    next_hop, ml_scores = picked
                    used_ml_choice = True
                    src_kind = "ml_live"
            elif self.routing_mode == "ml_shadow":
                picked = self.ml_model.pick_best(candidate_features)
                if picked is not None:
                    _, ml_scores = picked
                    src_kind = f"{src_kind}+ml_shadow"

            if not next_hop:
                self.packets_processed_last_tick += 1
                continue

            has_link = any(
                ((c["a"] == self.node_id and c["b"] == next_hop) or
                 (c["b"] == self.node_id and c["a"] == next_hop))
                and c.get("up", True)
                for c in self.contacts
            )
            if not has_link:
                self.logger.log_drop(pkt, reason="link_down", ts=time.time(), used_ml=bool(pkt.get("used_ml", False)))
                self._record_drop("link_down")
                self.buffer.remove(pkt["id"])
                self.packets_processed_last_tick += 1
                continue

            print(f"[{self.node_id}] forward {pkt['id']} -> {next_hop} (via {src_kind})")

            key = (self.node_id, pkt['dst'])
            prev = _last_next_hop.get(key)
            handoff = int(prev is not None and prev != next_hop)
            _last_next_hop[key] = next_hop

            # --- Log each candidate (including the chosen one) ---
            for cand, feats in candidate_features.items():
                if cand in ml_scores:
                    feats["ml_score"] = float(ml_scores[cand])
                self.logger.log_routing_decision(
                    pkt_id=pkt['id'],
                    node_id=self.node_id,
                    dst=pkt['dst'],
                    candidate_neighbor=cand,
                    features=feats,
                    chosen=(cand == next_hop),
                    handoff=handoff,             # NEW
                    used_ml=used_ml_choice
                )
            # --- END NEW ---
            

            pkt["used_ml"] = bool(pkt.get("used_ml", False) or used_ml_choice)
            pkt['path'].append(next_hop)
            pkt['hops'] += 1

            result = await self.send_via_cen(next_hop, pkt)
            if result.get('status') == 'scheduled':
                print(f"[{self.node_id}] Forwarded {pkt['id']} -> {next_hop}")
                self.buffer.remove(pkt['id'])
                self.packets_processed_last_tick += 1

    def make_packet(self, dst, data):
        return {
            "id": f"{self.node_id}-{int(time.time()*1000)}",
            "src": self.node_id,
            "dst": dst,
            "path": [self.node_id],
            "hops": 0,
            "ttl": 10,
            "payload": data,
            "created_at": time.time()
    }

    def _read_pi_temp_c(self):
        try:
            with open("/sys/class/thermal/thermal_zone0/temp", "r", encoding="utf-8") as f:
                raw = f.read().strip()
            return float(raw) / 1000.0
        except Exception:
            return None

    def _read_real_resource_snapshot(self):
        if psutil is None:
            return None
        try:
            cpu = float(psutil.cpu_percent(interval=None)) / 100.0
            vm = psutil.virtual_memory()
            ram_used_gb = float(vm.used) / (1024 ** 3)
            ram_total_gb = float(vm.total) / (1024 ** 3)
            temp_c = self._read_pi_temp_c()
            return {
                "cpu_load": max(0.0, min(1.0, cpu)),
                "ram_used": max(0.0, ram_used_gb),
                "ram_capacity": max(0.1, ram_total_gb),
                "temp_c": temp_c,
            }
        except Exception:
            return None

    def update_resource_state(self):
        """
        Resource model modes:
        - simulated: existing synthetic CPU/RAM model
        - real: use Pi metrics when available
        - hybrid: blend real CPU with simulated queue/throughput context
        """
        # Health affects compute ability in the simulated service model.
        health_mult = 1.0
        if self.health == "DEGRADED":
            health_mult = 0.6
        elif self.health == "FAIL":
            health_mult = 0.2

        # Simulated service/queue dynamics stay active in all modes.
        service_rate = max(1, int(self.base_pkts_per_tick * self.cpu_capacity * health_mult))
        processed = min(self.compute_queue, service_rate)
        self.compute_queue -= processed
        self.packets_processed_last_tick = processed
        self.max_pkts_per_tick = service_rate

        q_norm = min(1.0, self.compute_queue / max(1, self.compute_queue_limit))
        util = processed / max(1, service_rate)

        if random.random() < 0.05:
            self.burst_cpu = min(0.8, self.burst_cpu + 0.3)
        self.burst_cpu *= self.burst_decay

        noise = random.uniform(0.0, 0.03)
        sim_cpu = min(1.0, self.background_cpu + 0.55 * util + 0.35 * q_norm + self.burst_cpu + noise)
        net_q = len(self.buffer.queue)
        sim_ram_used = min(self.ram_capacity, 0.5 + 0.01 * net_q + 0.005 * self.compute_queue)

        real = None
        if self.resource_mode in ("real", "hybrid"):
            real = self._read_real_resource_snapshot()

        if self.resource_mode == "simulated" or real is None:
            self.cpu_load = sim_cpu
            self.ram_used = sim_ram_used
            if real is None and self.resource_mode in ("real", "hybrid"):
                self.pi_temp_c = None
        elif self.resource_mode == "real":
            self.cpu_load = real["cpu_load"]
            self.ram_used = real["ram_used"]
            self.ram_capacity = real["ram_capacity"]
            self.pi_temp_c = real["temp_c"]
        else:
            # hybrid
            self.cpu_load = min(1.0, 0.7 * real["cpu_load"] + 0.3 * sim_cpu)
            self.ram_used = real["ram_used"]
            self.ram_capacity = real["ram_capacity"]
            self.pi_temp_c = real["temp_c"]

        self.uptime_s = time.time() - self.uptime_start

        temp_over = (self.pi_temp_c is not None and self.pi_temp_c >= 78.0)
        overloaded = (
            (self.cpu_load > 0.90)
            or (self.compute_queue > 0.85 * self.compute_queue_limit)
            or temp_over
        )
        if overloaded:
            self.overload_counter += 1
        else:
            self.overload_counter = max(0, self.overload_counter - 1)

        if self.overload_counter > 60:
            self.health = "FAIL"
        elif self.overload_counter > 25:
            self.health = "DEGRADED"
        else:
            self.health = "OK"


    def compute_global_routes(self):
        """Leader builds routing table for all nodes."""
        table = {}
        nodes = list(self.vehicles.keys())
        for src in nodes:
            table[src] = {}
            for dst in nodes:
                if src == dst:
                    continue
                nh = self.routing.compute_next_hop(src, dst)
                table[src][dst] = nh
        self.routing_table = table

    async def send_routing_table(self):
        msg = {
            "type": "routing_table_update",
            "leader_id": self.node_id,
            "table": self.routing_table
        }
        await self.ws.send_str(json.dumps(msg))

    async def post_slm_result(self, job_id, status, result=None, error=None):
        payload = {
            "node_id": self.node_id,
            "status": status,
            "result": result,
            "error": error,
        }
        try:
            async with aiohttp.ClientSession() as session:
                await session.post(f"{CEN_BASE}/slm/jobs/{job_id}/result", json=payload)
        except Exception as e:
            print(f"[{self.node_id}] failed to post SLM result for {job_id}: {e}")

    async def handle_slm_chunk(self, packet):
        await self.slm_processor.handle_chunk_packet(packet, self.post_slm_result)


    async def handle_incoming_packet(self, packet):
        """Handle a packet received from CEN (possibly forwarded by another satellite)."""
        dst = packet.get('dst')
        src = packet.get('src')
        pkt_id = packet.get('id', '?')

        # Each received packet creates some CPU work (parsing, routing lookup, queue mgmt)
        self.compute_queue = min(self.compute_queue_limit, self.compute_queue + 1)

        # If I am the final destination
        if dst == self.node_id:
            payload = packet.get("payload")
            if isinstance(payload, dict) and payload.get("type") == "slm_chunk":
                await self.handle_slm_chunk(packet)

            now = time.time()
            created_at = packet.get('created_at', now)
            rtt = now - created_at
            delivered_at = time.time()
            self.logger.log_delivery(packet, delivered_at, used_ml=bool(packet.get("used_ml", False)))
            self._record_delivery(packet, latency_s=rtt)
            print(f"[{self.node_id}] DELIVERED pkt {pkt_id} from {src}, RTT={rtt:.3f}s")

        else:
            # Not final dest — buffer for forwarding
            if packet['ttl'] > 0:
                packet['ttl'] -= 1
                self.buffer.store(packet)  # queue for forwarding
            else: 
                print(f"[{self.node_id}] dropped {packet['id']} TTL expired")



    async def send_via_cen(self, next_hop, packet):
        async with aiohttp.ClientSession() as session:
            try:
                resp = await session.post(f"{CEN_BASE}/send_packet", json={
                    "from": self.node_id, "to": next_hop, "packet": packet
                })
                j = await resp.json()
                return j
            except Exception as e:
                print(f"[{self.node_id}] send_via_cen error: {e}")
                return {"status": "error"}
            
    async def pull_telemetry(self, session):
        """Leader fetches global telemetry snapshot from CEN."""
        try:
            async with session.get(f"{CEN_BASE}/telemetry") as resp:
                self.all_telemetry = await resp.json()
        except Exception as e:
            print(f"[{self.node_id}] Failed to fetch telemetry: {e}")
            self.all_telemetry = {}





    async def run(self):
        try:
            async with aiohttp.ClientSession() as session:
                self.http_session = session
                await self.register(session)
                asyncio.create_task(self.heartbeat(session))
                async with session.ws_connect(CEN_WS) as ws:
                    self.ws = ws
                    await ws.send_str(json.dumps({
                        "node_id": self.node_id,
                        "endpoint_kind": self.endpoint_kind,
                    }))
                    # If this node should start as leader, tell CEN
                    if self.start_as_leader:
                        msg = {"type": "leader_announcement", "leader_id": self.node_id}
                        await ws.send_str(json.dumps(msg))

                    print(f"[{self.node_id}] Connected to CEN feed.")
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            data = json.loads(msg.data)
                            if data.get("type") == "truth":
                                await self.handle_tick(data["payload"])

                            elif data.get("type") == "packet":
                                await self.handle_incoming_packet(data["payload"])

                            elif data.get("type") == "role_update":
                                self.is_leader = (data["leader_id"] == self.node_id)
                                print(f"[{self.node_id}] Leader status now: {self.is_leader}")
                            elif data.get("type") == "endpoint_active":
                                self.endpoint_active = bool(data.get("active", True))
                                if not self.endpoint_active:
                                    self.is_leader = False
                                print(
                                    f"[{self.node_id}] Endpoint state: "
                                    f"{'ACTIVE' if self.endpoint_active else 'STANDBY'} "
                                    f"(active kind={data.get('active_kind')})"
                                )

                            elif data.get("type") == "routing_table_update":
                                self.routing_table = data.get("table", {})

                            elif data.get("type") == "seed_update":
                                self.apply_seed(data.get("seed"))
                            elif data.get("type") == "routing_mode_update":
                                self.set_routing_mode(data.get("routing_mode"))
                            elif data.get("type") == "traffic_prob_update":
                                target = data.get("target_node")
                                if target is None or str(target) == self.node_id:
                                    try:
                                        self.traffic_gen_prob = max(
                                            0.0, min(1.0, float(data.get("traffic_prob", self.traffic_gen_prob)))
                                        )
                                    except Exception:
                                        pass
                            elif data.get("type") == "heartbeat_interval_update":
                                target = data.get("target_node")
                                if target is None or str(target) == self.node_id:
                                    try:
                                        self.heartbeat_interval_s = max(
                                            0.2, float(data.get("heartbeat_interval_s", self.heartbeat_interval_s))
                                        )
                                    except Exception:
                                        pass

                            else:
                                if isinstance(data, dict) and ("vehicles" in data or "contacts" in data):
                                    await self.handle_tick(data)
                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            break
        finally:
            if self.hw:
                self.hw.shutdown()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", default="sat-01")
    parser.add_argument("--leader", action="store_true",
                    help="Start this node as leader.")
    parser.add_argument("--use-hal", action="store_true",
                    help="Enable hardware adapter (Freenove on Pi, mock fallback).")
    parser.add_argument(
        "--hal-mode",
        choices=["line_follow", "forward", "patrol", "stop"],
        default="line_follow",
        help="HAL behavior mode when --use-hal is enabled.",
    )
    parser.add_argument(
        "--routing-mode",
        choices=["heuristic", "ml_shadow", "ml_live"],
        default="heuristic",
        help="Routing policy mode.",
    )
    parser.add_argument(
        "--resource-mode",
        choices=["simulated", "real", "hybrid"],
        default="hybrid",
        help="Resource metrics source for routing/telemetry.",
    )
    parser.add_argument(
        "--model-path",
        default="model/model.pt",
        help="Path to PyTorch .pt model used by ml_shadow/ml_live modes.",
    )
    parser.add_argument(
        "--endpoint-kind",
        choices=["software", "hardware"],
        default="software",
        help="Endpoint class for ownership priority at CEN (hardware overrides software on same node ID).",
    )
    args = parser.parse_args()

    endpoint_kind = args.endpoint_kind
    if args.use_hal and endpoint_kind == "software":
        endpoint_kind = "hardware"

    agent = NodeAgent(
        args.id,
        start_as_leader=args.leader,
        use_hal=args.use_hal,
        routing_mode=args.routing_mode,
        model_path=args.model_path,
        hal_mode=args.hal_mode,
        resource_mode=args.resource_mode,
        endpoint_kind=endpoint_kind,
    )
    asyncio.run(agent.run())
