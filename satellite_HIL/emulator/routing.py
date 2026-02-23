import networkx as nx

class RoutingService:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.resource_info = {}

        # base weights
        self.alpha_delay = 1.0
        self.beta_snr = 0.5
        self.gamma_traffic = 0.3
        self.delta_handoff = 0.2

        # resource weights (tune these)
        self.w_cpu = 1.2
        self.w_compq = 2.0
        self.w_health = 5.0

    def _resource_penalty(self, node_id: str) -> float:
        t = self.resource_info.get(node_id)
        if not t:
            return 0.0

        cpu_load = float(t.get("cpu_load", 0.0))
        cpu_cap  = float(t.get("cpu_capacity", 1.0))
        cpu = cpu_load / max(1e-6, cpu_cap)  # normalized

        compq = float(t.get("compute_queue", 0.0))
        compq_lim = float(t.get("compute_queue_limit", 200.0))
        compq_norm = min(1.0, compq / max(1.0, compq_lim))

        health = t.get("health", "OK")
        health_bad = 0.0
        if health == "DEGRADED":
            health_bad = 0.5
        elif health == "FAIL":
            health_bad = 1.0

        return (
            self.w_cpu   * cpu +
            self.w_compq * compq_norm +
            self.w_health * health_bad
        )

    def update_contacts(self, contacts):
        G = nx.DiGraph()

        for c in contacts:
            if not c.get("up", True):
                continue

            a = c["a"]
            b = c["b"]

            delay = float(c.get("delay_s", 0.05))
            snr = float(c.get("snr_dB", 0.0))
            traffic = float((c.get("traffic_load_a", 0) + c.get("traffic_load_b", 0)) / 2)
            time_to_next_down = float(c.get("time_to_next_down_s", 30.0))

            snr_cost = 1.0 / (10 ** (snr / 20) + 1e-6)
            handoff_cost = 1.0 / (time_to_next_down + 1e-6)

            base = (
                self.alpha_delay * delay +
                self.beta_snr * snr_cost +
                self.gamma_traffic * traffic +
                self.delta_handoff * handoff_cost
            )

            # Direction-aware: penalize the *receiver/next hop* resources
            G.add_edge(a, b, weight=base + self._resource_penalty(b))
            G.add_edge(b, a, weight=base + self._resource_penalty(a))

        self.graph = G

    def compute_next_hop(self, src, dst):
        if src not in self.graph or dst not in self.graph:
            return None
        try:
            path = nx.shortest_path(self.graph, src, dst, weight="weight")
            return path[1] if len(path) > 1 else None
        except nx.NetworkXNoPath:
            return None
