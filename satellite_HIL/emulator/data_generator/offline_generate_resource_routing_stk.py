# offline_generate_resource_routing_stk.py
#
# Offline dataset generator for resource-aware next-hop routing
# using STK flat per-link traces (e.g., stk_all_pairs_trace.json).
#
# Input format: list of per-link records (directed) with fields like:
#   timestamp, a, b, up, time_to_next_down_s, distance_km, delay_s, range_rate_km_s,
#   azimuth_deg, elevation_deg, cno_db, cn_db, ebno_db, etc.
#
# Output format (same as lean offline generator):
#   One row per (decision point, candidate neighbor).
#
# Usage example:
#   python offline_generate_resource_routing_stk.py --stk stk_all_pairs_trace.json \
#       --out offline_resource_routing_stk.csv.gz --episodes 80 --packets-per-tick 50 --k-neg 1
#
import os
import json
import csv
import math
import random
import gzip
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any

import networkx as nx


# ----------------------------
# Helpers
# ----------------------------
def euclid_km(a, b) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def _as_float(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)
        return float(x)
    except Exception:
        return float(default)


def _as_bool(x, default=False) -> bool:
    if isinstance(x, bool):
        return x
    if x is None:
        return default
    s = str(x).strip().lower()
    if s in ("true", "1", "yes", "y", "t"):
        return True
    if s in ("false", "0", "no", "n", "f"):
        return False
    return default


def health_badness(h: str) -> float:
    if h == "DEGRADED":
        return 0.5
    if h == "FAIL":
        return 1.0
    return 0.0


C_KM_S = 299792.458


def _merge_contact(dst: dict, src: dict) -> None:
    dst["up"] = bool(dst.get("up", False) or src.get("up", False))
    if src.get("time_to_next_down_s") is not None:
        cur = _as_float(dst.get("time_to_next_down_s"), 0.0)
        nxt = _as_float(src.get("time_to_next_down_s"), 0.0)
        if cur <= 0.0 or (nxt > 0.0 and nxt < cur):
            dst["time_to_next_down_s"] = nxt

    for k in (
        "distance_km", "range_rate_km_s", "delay_s", "doppler_hz", "snr_dB",
        "elevation_a_deg", "elevation_b_deg", "azimuth_a_deg", "azimuth_b_deg",
    ):
        if dst.get(k) in (None, 0.0) and src.get(k) not in (None, 0.0):
            dst[k] = src.get(k)


def stk_flat_to_ticks(records: List[dict]) -> List[Dict[str, Any]]:
    by_ts: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    for r in records:
        ts = r.get("timestamp") or r.get("time") or r.get("Time")
        if ts is None:
            continue
        if ts not in by_ts:
            by_ts[ts] = {"timestamp": ts, "vehicles": [], "_pairs": {}}
            order.append(ts)

        a = r.get("a") or r.get("from") or r.get("src")
        b = r.get("b") or r.get("to") or r.get("dst")
        if a is None or b is None:
            continue

        a = str(a)
        b = str(b)
        key = tuple(sorted((a, b)))

        snr = r.get("snr_dB")
        if snr is None:
            snr = r.get("cno_db")
        if snr is None:
            snr = r.get("cn_db")
        if snr is None:
            snr = r.get("ebno_db")

        contact = {
            "a": a,
            "b": b,
            "distance_km": _as_float(r.get("distance_km"), 0.0),
            "range_rate_km_s": _as_float(r.get("range_rate_km_s"), 0.0),
            "delay_s": _as_float(r.get("delay_s"), 0.0),
            "doppler_hz": _as_float(r.get("doppler_hz"), 0.0),
            "snr_dB": _as_float(snr, 0.0),
            "elevation_a_deg": _as_float(r.get("elevation_a_deg", r.get("elevation_deg")), 0.0),
            "elevation_b_deg": _as_float(r.get("elevation_b_deg", r.get("elevation_deg")), 0.0),
            "azimuth_a_deg": _as_float(r.get("azimuth_a_deg", r.get("azimuth_deg")), 0.0),
            "azimuth_b_deg": _as_float(r.get("azimuth_b_deg", r.get("azimuth_deg")), 0.0),
            "los": _as_bool(r.get("los"), True),
            "up": _as_bool(r.get("up"), True),
            "traffic_load_a": _as_float(r.get("traffic_load_a"), 0.0),
            "traffic_load_b": _as_float(r.get("traffic_load_b"), 0.0),
            "time_to_next_down_s": _as_float(r.get("time_to_next_down_s"), 0.0),
        }

        bucket = by_ts[ts]["_pairs"]
        if key in bucket:
            _merge_contact(bucket[key], contact)
        else:
            bucket[key] = contact

    ticks: List[Dict[str, Any]] = []
    for ts in order:
        entry = by_ts[ts]
        ticks.append({
            "timestamp": entry["timestamp"],
            "vehicles": entry["vehicles"],
            "contacts": list(entry["_pairs"].values()),
        })
    return ticks


def load_stk_flat(path: str) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("STK input must be a non-empty list of per-link records")
    return stk_flat_to_ticks(data)


def build_graph_dists(contacts: List[dict]) -> Dict[str, Dict[str, float]]:
    G = nx.Graph()
    for c in contacts:
        a = c.get("a")
        b = c.get("b")
        if a is None or b is None:
            continue
        dist = _as_float(c.get("distance_km"), 0.0)
        if dist <= 0.0:
            delay = _as_float(c.get("delay_s"), 0.0)
            if delay > 0.0:
                dist = delay * C_KM_S
        if dist <= 0.0:
            dist = 1.0
        G.add_edge(a, b, weight=dist)

    dists: Dict[str, Dict[str, float]] = {}
    for n in G.nodes:
        dists[n] = nx.single_source_dijkstra_path_length(G, n, weight="weight")
    return dists


def distance_to_dst(
    src: str,
    dst: str,
    pos: Dict[str, Optional[List[float]]],
    link_by_pair: Dict[Tuple[str, str], dict],
    graph_dists: Optional[Dict[str, Dict[str, float]]],
) -> Optional[float]:
    src_pos = pos.get(src)
    dst_pos = pos.get(dst)
    if src_pos is not None and dst_pos is not None:
        return euclid_km(src_pos, dst_pos)

    link = link_by_pair.get(tuple(sorted((src, dst))))
    if link is not None:
        dist = _as_float(link.get("distance_km"), 0.0)
        if dist <= 0.0:
            delay = _as_float(link.get("delay_s"), 0.0)
            if delay > 0.0:
                dist = delay * C_KM_S
        if dist > 0.0:
            return dist

    if graph_dists is None:
        return None
    return graph_dists.get(src, {}).get(dst)


# ----------------------------
# Resource simulation (offline, tick-driven, seeded)
# ----------------------------
@dataclass
class NodeRes:
    cpu_capacity: float
    background_cpu: float = 0.10
    burst_cpu: float = 0.0
    burst_decay: float = 0.85

    compute_queue: int = 0
    compute_queue_limit: int = 200

    base_pkts_per_tick: int = 6
    service_rate_pkts_per_tick: int = 6

    cpu_load: float = 0.0
    overload_counter: int = 0
    health: str = "OK"


class ResourceSim:
    """
    Reproducible resource dynamics:
    - work units arrive from traffic (rx + forwarding)
    - compute_queue drained by service_rate each tick
    - cpu_load depends on utilization + queue pressure + seeded bursts
    - sustained overload degrades health (DEGRADED -> FAIL)
    """

    def __init__(
        self,
        node_ids: List[str],
        seed: int,
        base_pkts_per_tick: int = 6,
        compute_queue_limit: int = 200,
        burst_prob: float = 0.05,
        burst_add: float = 0.3,
        burst_cap: float = 0.8,
        burst_decay: float = 0.85,
        background_cpu: float = 0.10,
    ):
        self.node_ids = node_ids
        self.seed = seed

        self.base_pkts_per_tick = base_pkts_per_tick
        self.compute_queue_limit = compute_queue_limit

        self.burst_prob = burst_prob
        self.burst_add = burst_add
        self.burst_cap = burst_cap
        self.burst_decay = burst_decay
        self.background_cpu = background_cpu

        # Per-node RNGs (stable across runs)
        self.node_rng: Dict[str, random.Random] = {}
        self.nodes: Dict[str, NodeRes] = {}

        for nid in node_ids:
            node_num = int(nid.split("-")[-1]) if nid.split("-")[-1].isdigit() else 1
            self.node_rng[nid] = random.Random(seed + 1000 * node_num)

            # Heterogeneous capacity (sat-01 strongest, sat-05 weakest)
            cpu_cap = max(0.6, min(1.4, 1.2 - 0.1 * (node_num - 1)))
            sr = max(1, int(base_pkts_per_tick * cpu_cap))

            self.nodes[nid] = NodeRes(
                cpu_capacity=cpu_cap,
                background_cpu=background_cpu,
                burst_decay=burst_decay,
                compute_queue_limit=compute_queue_limit,
                base_pkts_per_tick=base_pkts_per_tick,
                service_rate_pkts_per_tick=sr,
            )

    def snapshot(self) -> Dict[str, Dict]:
        out = {}
        for nid, s in self.nodes.items():
            out[nid] = {
                "cpu_load": float(s.cpu_load),
                "cpu_capacity": float(s.cpu_capacity),
                "compute_queue": float(s.compute_queue),
                "compute_queue_limit": float(s.compute_queue_limit),
                "service_rate_pkts_per_tick": float(s.service_rate_pkts_per_tick),
                "health": s.health,
            }
        return out

    def step(self, work_by_node: Dict[str, int]) -> None:
        for nid, s in self.nodes.items():
            rng = self.node_rng[nid]

            # Add traffic work to compute backlog
            w = int(work_by_node.get(nid, 0))
            s.compute_queue = min(s.compute_queue_limit, s.compute_queue + w)

            # Seeded burst events (optional realism)
            if rng.random() < self.burst_prob:
                s.burst_cpu = min(self.burst_cap, s.burst_cpu + self.burst_add)
            s.burst_cpu *= s.burst_decay

            # Health affects service ability
            health_mult = 1.0
            if s.health == "DEGRADED":
                health_mult = 0.6
            elif s.health == "FAIL":
                health_mult = 0.2

            s.service_rate_pkts_per_tick = max(
                1, int(s.base_pkts_per_tick * s.cpu_capacity * health_mult)
            )
            service_rate = s.service_rate_pkts_per_tick

            # Drain backlog
            processed = min(s.compute_queue, service_rate)
            s.compute_queue -= processed

            # Compute cpu_load
            q_norm = min(1.0, s.compute_queue / max(1, s.compute_queue_limit))
            util = processed / max(1, service_rate)
            noise = rng.uniform(0.0, 0.03)

            s.cpu_load = min(
                1.0,
                s.background_cpu + 0.55 * util + 0.35 * q_norm + s.burst_cpu + noise,
            )

            # Health degradation from sustained overload
            overloaded = (s.cpu_load > 0.90) or (s.compute_queue > 0.85 * s.compute_queue_limit)
            if overloaded:
                s.overload_counter += 1
            else:
                s.overload_counter = max(0, s.overload_counter - 1)

            if s.overload_counter > 60:
                s.health = "FAIL"
            elif s.overload_counter > 25:
                s.health = "DEGRADED"
            else:
                s.health = "OK"


# ----------------------------
# Teacher routing (resource-aware, directed)
# ----------------------------
class TeacherRouter:
    """
    Resource-aware shortest-path router on a directed graph:
    edge a->b is penalized by resource state of node b (the next hop).
    """

    def __init__(self):
        # Link weights
        self.alpha_delay = 1.0
        self.beta_snr = 0.5
        self.gamma_traffic = 0.3
        self.delta_handoff = 0.2

        # Resource weights
        self.w_cpu = 1.2
        self.w_compq = 2.0
        self.w_health = 5.0

        self.G = nx.DiGraph()
        self.telemetry: Dict[str, Dict] = {}

    def set_telemetry(self, tel: Dict[str, Dict]) -> None:
        self.telemetry = tel

    def _resource_penalty(self, node_id: str) -> float:
        t = self.telemetry.get(node_id)
        if not t:
            return 0.0

        cpu_load = float(t.get("cpu_load", 0.0))
        cpu_cap = float(t.get("cpu_capacity", 1.0))
        cpu_norm = cpu_load / max(1e-6, cpu_cap)

        cq = float(t.get("compute_queue", 0.0))
        cq_lim = float(t.get("compute_queue_limit", 200.0))
        cq_norm = min(1.0, cq / max(1.0, cq_lim))

        h_bad = health_badness(str(t.get("health", "OK")))

        return self.w_cpu * cpu_norm + self.w_compq * cq_norm + self.w_health * h_bad

    def update_contacts(self, contacts: List[dict]) -> None:
        G = nx.DiGraph()

        for c in contacts:
            if not c.get("up", True):
                continue

            a = c["a"]
            b = c["b"]

            delay = float(c.get("delay_s", 0.05))
            snr = float(c.get("snr_dB", 0.0))
            traffic = float((c.get("traffic_load_a", 0.0) + c.get("traffic_load_b", 0.0)) / 2.0)
            ttdown = float(c.get("time_to_next_down_s", 30.0))

            snr_cost = 1.0 / (10 ** (snr / 20.0) + 1e-6)
            handoff_cost = 1.0 / (ttdown + 1e-6)

            base = (
                self.alpha_delay * delay
                + self.beta_snr * snr_cost
                + self.gamma_traffic * traffic
                + self.delta_handoff * handoff_cost
            )

            # Penalize the receiver / next hop directionally
            G.add_edge(a, b, weight=base + self._resource_penalty(b))
            G.add_edge(b, a, weight=base + self._resource_penalty(a))

        self.G = G

    def next_hop(self, src: str, dst: str) -> Optional[str]:
        if src not in self.G or dst not in self.G:
            return None
        try:
            path = nx.shortest_path(self.G, src, dst, weight="weight")
            return path[1] if len(path) > 1 else None
        except nx.NetworkXNoPath:
            return None


# ----------------------------
# Offline generator
# ----------------------------
def run_generator(
    stk_path: str,
    out_csv: str,
    episodes: int = 50,
    base_seed: int = 123,
    packets_per_tick: int = 40,
    max_hops: int = 10,
    k_neg: int = 1,  # keep up to k_neg negatives per decision (keep all positives)
    tick_step: int = 1,
    max_ticks: int = 0,
    log_every: int = 0,
    # Resource sim knobs (optional tuning)
    base_pkts_per_tick: int = 6,
    compute_queue_limit: int = 200,
    burst_prob: float = 0.05,
    burst_add: float = 0.3,
    burst_cap: float = 0.8,
    burst_decay: float = 0.85,
    background_cpu: float = 0.10,
):
    if not os.path.exists(stk_path):
        raise FileNotFoundError(f"STK trace not found: {stk_path}")

    ticks = load_stk_flat(stk_path)

    if not (isinstance(ticks, list) and ticks):
        raise ValueError("STK trace must normalize to a non-empty list of ticks")

    if tick_step < 1:
        raise ValueError("tick_step must be >= 1")
    ticks = ticks[::tick_step]
    if max_ticks > 0:
        ticks = ticks[:max_ticks]

    node_ids = sorted({n for t in ticks for c in t.get("contacts", []) for n in (c.get("a"), c.get("b")) if n})
    if not node_ids:
        raise RuntimeError("No nodes found in STK trace")

    # Lean columns (no timestamp strings, no elevations, no traffic, no caps/limits)
    cols = [
        "episode", "tick_idx",
        "src", "dst", "candidate",
        "label",
        "self_to_dst_km", "cand_to_dst_km",
        "delay_s", "snr_dB", "time_to_next_down_s",
        "self_cpu_load", "self_compute_queue", "self_service_rate", "self_health_bad",
        "cand_cpu_load", "cand_compute_queue", "cand_service_rate", "cand_health_bad",
    ]

    # Output: gzip CSV if filename ends with .gz
    if out_csv.endswith(".gz"):
        fobj = gzip.open(out_csv, "wt", newline="")
    else:
        fobj = open(out_csv, "w", newline="")

    precomputed = []
    for t in ticks:
        contacts = [c for c in t.get("contacts", []) if c.get("up", True)]
        link_by_pair: Dict[Tuple[str, str], dict] = {}
        nbrs: Dict[str, List[str]] = {nid: [] for nid in node_ids}
        for c in contacts:
            a, b = c["a"], c["b"]
            link_by_pair[tuple(sorted((a, b)))] = c
            nbrs[a].append(b)
            nbrs[b].append(a)
        graph_dists = build_graph_dists(contacts) if contacts else None
        precomputed.append({
            "contacts": contacts,
            "link_by_pair": link_by_pair,
            "nbrs": nbrs,
            "graph_dists": graph_dists,
        })

    with fobj as f:
        w = csv.writer(f)
        w.writerow(cols)

        for ep in range(episodes):
            ep_seed = base_seed + ep
            rng = random.Random(ep_seed)

            res = ResourceSim(
                node_ids=node_ids,
                seed=ep_seed,
                base_pkts_per_tick=base_pkts_per_tick,
                compute_queue_limit=compute_queue_limit,
                burst_prob=burst_prob,
                burst_add=burst_add,
                burst_cap=burst_cap,
                burst_decay=burst_decay,
                background_cpu=background_cpu,
            )
            router = TeacherRouter()

            for ti, pdata in enumerate(precomputed):
                contacts = pdata["contacts"]
                link_by_pair = pdata["link_by_pair"]
                nbrs = pdata["nbrs"]
                graph_dists = pdata["graph_dists"]

                pos: Dict[str, Optional[List[float]]] = {}

                # Tick routing state
                tel = res.snapshot()
                router.set_telemetry(tel)
                router.update_contacts(contacts)

                # Generate traffic demands for this tick (seeded)
                flows: List[Tuple[str, str]] = []
                for _ in range(packets_per_tick):
                    src = rng.choice(node_ids)
                    dst = rng.choice(node_ids)
                    while dst == src:
                        dst = rng.choice(node_ids)
                    flows.append((src, dst))

                # Work accumulation for resource update
                work = {nid: 0 for nid in node_ids}

                # Route each flow; log decision features (candidate rows)
                for (src0, dst0) in flows:
                    cur = src0
                    hops = 0
                    visited = {cur}

                    while cur != dst0 and hops < max_hops:
                        nh = router.next_hop(cur, dst0)
                        if nh is None:
                            break

                        candidates = nbrs.get(cur, [])
                        if not candidates:
                            break

                        self_to_dst = distance_to_dst(cur, dst0, pos, link_by_pair, graph_dists)
                        if self_to_dst is None:
                            break

                        # self telemetry
                        tself = tel.get(cur, {})
                        self_health_bad = health_badness(str(tself.get("health", "OK")))

                        chosen = nh
                        neg_pool = [c for c in candidates if c != chosen]
                        rng.shuffle(neg_pool)
                        keep_negs = set(neg_pool[: max(0, k_neg)])

                        for cand in candidates:
                            # Negative sampling: always keep chosen; keep only selected negatives
                            if cand != chosen and cand not in keep_negs:
                                continue

                            cand_to_dst = distance_to_dst(cand, dst0, pos, link_by_pair, graph_dists)
                            if cand_to_dst is None:
                                continue

                            link = link_by_pair.get(tuple(sorted((cur, cand))), {})
                            delay_s = float(link.get("delay_s", 0.0))
                            snr_dB = float(link.get("snr_dB", 0.0))
                            tdown_s = float(link.get("time_to_next_down_s", 0.0))

                            tcand = tel.get(cand, {})
                            cand_health_bad = health_badness(str(tcand.get("health", "OK")))

                            w.writerow([
                                ep, ti,
                                cur, dst0, cand,
                                1 if cand == chosen else 0,
                                self_to_dst, cand_to_dst,
                                delay_s, snr_dB, tdown_s,
                                float(tself.get("cpu_load", 0.0)),
                                float(tself.get("compute_queue", 0.0)),
                                float(tself.get("service_rate_pkts_per_tick", 1.0)),
                                self_health_bad,
                                float(tcand.get("cpu_load", 0.0)),
                                float(tcand.get("compute_queue", 0.0)),
                                float(tcand.get("service_rate_pkts_per_tick", 1.0)),
                                cand_health_bad,
                            ])

                        # Work model:
                        # current does forwarding/decision work; next hop does receive work
                        work[cur] += 1
                        work[nh] += 1

                        cur = nh
                        hops += 1
                        if cur in visited:
                            break
                        visited.add(cur)

                # Advance resources to next tick
                res.step(work)

                if log_every and (ti % log_every == 0):
                    print(f"[ep {ep+1}/{episodes}] tick {ti+1}/{len(precomputed)}")

    print(f"[DONE] wrote dataset to: {out_csv}")


def main():
    import argparse

    p = argparse.ArgumentParser(description="Offline resource-aware routing dataset generator (STK flat traces).")
    p.add_argument("--stk", type=str, required=True, help="Path to STK flat trace JSON (list of records).")
    p.add_argument("--out", type=str, default="offline_resource_routing_stk.csv.gz", help="Output CSV (use .gz for gzip).")
    p.add_argument("--episodes", type=int, default=80)
    p.add_argument("--base-seed", type=int, default=123)
    p.add_argument("--packets-per-tick", type=int, default=50)
    p.add_argument("--max-hops", type=int, default=10)
    p.add_argument("--k-neg", type=int, default=1, help="Negatives to keep per decision (keep all positives).")
    p.add_argument("--tick-step", type=int, default=1, help="Use every Nth tick to reduce runtime.")
    p.add_argument("--max-ticks", type=int, default=0, help="Cap number of ticks used (0 = all).")
    p.add_argument("--log-every", type=int, default=0, help="Print progress every N ticks (0 = off).")

    # Resource sim tuning (optional)
    p.add_argument("--base-pkts-per-tick", type=int, default=6)
    p.add_argument("--compute-queue-limit", type=int, default=200)
    p.add_argument("--burst-prob", type=float, default=0.05)
    p.add_argument("--burst-add", type=float, default=0.3)
    p.add_argument("--burst-cap", type=float, default=0.8)
    p.add_argument("--burst-decay", type=float, default=0.85)
    p.add_argument("--background-cpu", type=float, default=0.10)

    args = p.parse_args()

    run_generator(
        stk_path=args.stk,
        out_csv=args.out,
        episodes=args.episodes,
        base_seed=args.base_seed,
        packets_per_tick=args.packets_per_tick,
        max_hops=args.max_hops,
        k_neg=args.k_neg,
        tick_step=args.tick_step,
        max_ticks=args.max_ticks,
        log_every=args.log_every,
        base_pkts_per_tick=args.base_pkts_per_tick,
        compute_queue_limit=args.compute_queue_limit,
        burst_prob=args.burst_prob,
        burst_add=args.burst_add,
        burst_cap=args.burst_cap,
        burst_decay=args.burst_decay,
        background_cpu=args.background_cpu,
    )


if __name__ == "__main__":
    main()
