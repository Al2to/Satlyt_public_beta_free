# routing_logger.py
import csv, json, time, os

# (node, dst) → last chosen next-hop
_last_next_hop = {}

class RoutingDecisionLogger:
    def __init__(self, filename="routing_decisions.csv"):
        self.filename = filename
        if not os.path.exists(filename):
            with open(filename, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "pkt_id", "node", "dst", "chosen_next_hop",
                    "handoff_flag", "features_json", "timestamp", "was_ml"
                ])

    def log(self, pkt_id, node, dst, chosen, features, used_ml=False):
        global _last_next_hop
        key = (node, dst)
        prev = _last_next_hop.get(key)
        handoff = int(prev is not None and prev != chosen)
        _last_next_hop[key] = chosen

        with open(self.filename, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                pkt_id, node, dst, chosen,
                handoff,
                json.dumps(features),
                time.time(),
                int(used_ml)
            ])