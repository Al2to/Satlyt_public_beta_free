# ml_model_stub.py
# Minimal ML model stub. Replace with your real model loading and inference.
# The predict_routing_table(global_state) call must return a dict keyed "src|dst" -> next_hop

import random
from typing import Dict, Any

class MLModel:
    def __init__(self):
        # load your real model here
        # example: self.model = pickle.load(open("model.pkl", "rb"))
        pass

    def predict_routing_table(self, global_state: Dict[str, Any]) -> Dict[str, str]:
        """
        Very simple example: for each src/dst choose a random neighbor of src (if available).
        Replace with real per-neighbor scoring/predictive model.
        """
        routing = {}
        nodes = list(global_state.get("nodes", {}).keys())
        for src in nodes:
            for dst in nodes:
                if src == dst:
                    continue
                src_info = global_state["nodes"].get(src, {})
                links = src_info.get("links", {})
                # pick neighbor with best snr if present
                best = None
                best_snr = -1e9
                for n, l in links.items():
                    snr = l.get("snr_dB", random.uniform(5, 30))
                    if snr > best_snr:
                        best_snr = snr
                        best = n
                if best is None:
                    # fallback: random pick from nodes (not ideal)
                    neighbors = list(links.keys())
                    best = neighbors[0] if neighbors else None
                if best is not None:
                    routing[f"{src}|{dst}"] = best
        return routing
