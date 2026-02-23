# offline_generate_resource_routing_oracle.py
#
# Offline dataset generator for resource-aware next-hop routing
# using OEF JSON ticks with a more complex (lookahead) teacher.
#
# Differences vs. the standard OEF generator:
#   - Teacher adds nonlinear resource penalties (squared terms)
#   - Teacher uses next-tick connectivity (degree) as a lookahead penalty
#   - Output includes next-tick degree features (self/candidate)
#
# Usage example:
#   python offline_generate_resource_routing_oracle.py --oef contacts_5sat_sameplane_1500km.json \
#       --out offline_resource_routing_oracle.csv.gz --episodes 40 --packets-per-tick 30 --k-neg 1
#
import os
import json
import csv
import math
import random
import gzip
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import networkx as nx


# ----------------------------
# Helpers
# ----------------------------
def euclid_km(a, b) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def health_badness(h: str) -> float:
    if h == "DEGRADED":
        return 0.5
    if h == "FAIL":
        return 1.0
    return 0.0


def next_tick_degree(contacts: List[dict]) -> Dict[str, int]:
    deg: Dict[str, int] = {}
    for c in contacts:
        if not c.get("up", True):
            continue
        a = c.get("a")
        b = c.get("b")
        if a is None or b is None:
            continue
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    return deg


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
# Teacher routing (resource-aware, directed, lookahead)
# ----------------------------
class TeacherRouterLookahead:
    def __init__(self):
        # Link weights
        self.alpha_delay = 1.0
        self.beta_snr = 0.5
        self.gamma_traffic = 0.3
        self.delta_handoff = 0.2

        # Resource weights (linear + nonlinear)
        self.w_cpu = 1.2
        self.w_compq = 2.0
        self.w_health = 5.0
        self.w_cpu2 = 0.8
        self.w_compq2 = 1.2

        # Lookahead penalty (next-tick degree)
        self.w_future_deg = 1.0

        self.G = nx.DiGraph()
        self.telemetry: Dict[str, Dict] = {}
        self.next_deg: Dict[str, int] = {}

    def set_telemetry(self, tel: Dict[str, Dict]) -> None:
        self.telemetry = tel

    def set_next_deg(self, deg: Dict[str, int]) -> None:
        self.next_deg = deg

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

        return (
            self.w_cpu * cpu_norm
            + self.w_compq * cq_norm
            + self.w_health * h_bad
            + self.w_cpu2 * (cpu_norm ** 2)
            + self.w_compq2 * (cq_norm ** 2)
        )

    def _future_penalty(self, node_id: str) -> float:
        deg = self.next_deg.get(node_id, 0)
        return self.w_future_deg / (1.0 + float(deg))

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

            G.add_edge(
                a,
                b,
                weight=base + self._resource_penalty(b) + self._future_penalty(b),
            )
            G.add_edge(
                b,
                a,
                weight=base + self._resource_penalty(a) + self._future_penalty(a),
            )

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
    oef_path: str,
    out_csv: str,
    episodes: int = 50,
    base_seed: int = 123,
    packets_per_tick: int = 40,
    max_hops: int = 10,
    k_neg: int = 1,
    base_pkts_per_tick: int = 6,
    compute_queue_limit: int = 200,
    burst_prob: float = 0.05,
    burst_add: float = 0.3,
    burst_cap: float = 0.8,
    burst_decay: float = 0.85,
    background_cpu: float = 0.10,
):
    if not os.path.exists(oef_path):
        raise FileNotFoundError(f"OEF not found: {oef_path}")

    with open(oef_path, "r") as f:
        ticks = json.load(f)

    if not (isinstance(ticks, list) and ticks):
        raise ValueError("OEF must be a non-empty list of ticks")

    node_ids = sorted({v["id"] for t in ticks for v in t.get("vehicles", [])})
    if not node_ids:
        raise RuntimeError("No vehicles found in OEF")

    cols = [
        "episode", "tick_idx",
        "src", "dst", "candidate",
        "label",
        "self_to_dst_km", "cand_to_dst_km",
        "delay_s", "snr_dB", "time_to_next_down_s",
        "self_cpu_load", "self_compute_queue", "self_service_rate", "self_health_bad",
        "cand_cpu_load", "cand_compute_queue", "cand_service_rate", "cand_health_bad",
        "self_next_deg", "cand_next_deg",
    ]

    if out_csv.endswith(".gz"):
        fobj = gzip.open(out_csv, "wt", newline="")
    else:
        fobj = open(out_csv, "w", newline="")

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
            router = TeacherRouterLookahead()

            for ti, t in enumerate(ticks):
                vehicles = t.get("vehicles", [])
                contacts = [c for c in t.get("contacts", []) if c.get("up", True)]

                next_contacts = []
                if ti + 1 < len(ticks):
                    next_contacts = ticks[ti + 1].get("contacts", [])
                next_deg = next_tick_degree(next_contacts)

                pos = {v["id"]: v.get("pos_km") for v in vehicles}

                # Build undirected lookup for link metrics and neighbor lists
                link_by_pair: Dict[Tuple[str, str], dict] = {}
                nbrs: Dict[str, List[str]] = {nid: [] for nid in node_ids}
                for c in contacts:
                    a, b = c["a"], c["b"]
                    link_by_pair[tuple(sorted((a, b)))] = c
                    nbrs[a].append(b)
                    nbrs[b].append(a)

                # Tick routing state
                tel = res.snapshot()
                router.set_telemetry(tel)
                router.set_next_deg(next_deg)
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

                        cur_pos = pos.get(cur)
                        dst_pos = pos.get(dst0)
                        if cur_pos is None or dst_pos is None:
                            break

                        self_to_dst = euclid_km(cur_pos, dst_pos)

                        tself = tel.get(cur, {})
                        self_health_bad = health_badness(str(tself.get("health", "OK")))
                        self_next_deg = int(next_deg.get(cur, 0))

                        chosen = nh
                        neg_pool = [c for c in candidates if c != chosen]
                        rng.shuffle(neg_pool)
                        keep_negs = set(neg_pool[: max(0, k_neg)])

                        for cand in candidates:
                            if cand != chosen and cand not in keep_negs:
                                continue

                            cand_pos = pos.get(cand)
                            if cand_pos is None:
                                continue

                            cand_to_dst = euclid_km(cand_pos, dst_pos)

                            link = link_by_pair.get(tuple(sorted((cur, cand))), {})
                            delay_s = float(link.get("delay_s", 0.0))
                            snr_dB = float(link.get("snr_dB", 0.0))
                            tdown_s = float(link.get("time_to_next_down_s", 0.0))

                            tcand = tel.get(cand, {})
                            cand_health_bad = health_badness(str(tcand.get("health", "OK")))
                            cand_next_deg = int(next_deg.get(cand, 0))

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
                                self_next_deg, cand_next_deg,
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

    print(f"[DONE] wrote dataset to: {out_csv}")


def main():
    import argparse

    p = argparse.ArgumentParser(description="Offline resource-aware routing dataset generator (OEF oracle).")
    p.add_argument("--oef", type=str, required=True, help="Path to OEF JSON (list of ticks).")
    p.add_argument("--out", type=str, default="offline_resource_routing_oracle.csv.gz", help="Output CSV (use .gz for gzip).")
    p.add_argument("--episodes", type=int, default=80)
    p.add_argument("--base-seed", type=int, default=123)
    p.add_argument("--packets-per-tick", type=int, default=50)
    p.add_argument("--max-hops", type=int, default=10)
    p.add_argument("--k-neg", type=int, default=1, help="Negatives to keep per decision (keep all positives).")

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
        oef_path=args.oef,
        out_csv=args.out,
        episodes=args.episodes,
        base_seed=args.base_seed,
        packets_per_tick=args.packets_per_tick,
        max_hops=args.max_hops,
        k_neg=args.k_neg,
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
