import csv
import os
import json, time


class PacketLogger:
    def __init__(self, filename="packet_log.csv"):
        self.filename = filename

        self.filename = filename

        # 1) Clear main delivery log for this run
        if os.path.exists(self.filename):
            os.remove(self.filename)
        # Optionally write a header once
        with open(self.filename, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "pkt_id", "src", "dst",
                "path", "hops",
                "created_at", "delivered_at",
                "latency_s", "was_ml_routing",
            ])

        # 2) Routing decisions log
        self.routing_decisions_file = self.filename.replace(".csv", "_routing_decisions.csv")
        if os.path.exists(self.routing_decisions_file):
            os.remove(self.routing_decisions_file)

        with open(self.routing_decisions_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "pkt_id",
                "node",
                "dst",
                "candidate_neighbor",
                "chosen_flag",
                "handoff_flag",
                "features_json",
                "timestamp",
                "was_ml_routing",
            ])

        # 3) Drop log
        self.drop_file = self.filename.replace(".csv", "_dropped_packet.csv")
        if os.path.exists(self.drop_file):
            os.remove(self.drop_file)
        with open(self.drop_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "pkt_id", "src", "dst", "path", "hops",
                "created_at", "drop_time", "reason", "was_ml_routing"
            ])

    def log_delivery(self, pkt, delivered_at, used_ml=False):
        with open(self.filename, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                pkt["id"], pkt["src"], pkt["dst"],
                "-".join(pkt["path"]), pkt["hops"],
                pkt["created_at"], delivered_at,
                delivered_at - pkt["created_at"],
                int(used_ml)
            ])

    def log_routing_decision(self, pkt_id, node_id, dst, candidate_neighbor, features, chosen, handoff=0, used_ml=False):
            with open(self.routing_decisions_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    pkt_id,
                    node_id,
                    dst,
                    candidate_neighbor,
                    int(chosen),
                    handoff,
                    json.dumps(features),
                    time.time(),
                    int(used_ml),
                ])
    def log_drop(self, pkt, reason, ts, used_ml=False):
        """
        Log a dropped packet event.
        reason: string indicating why the packet was dropped
        ts: timestamp when drop occurred
        """
        fname = getattr(self, "drop_file", self.filename.replace(".csv", "_dropped_packet.csv"))
        write_header = not os.path.exists(fname)

        with open(fname, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "pkt_id", "src", "dst", "path", "hops",
                    "created_at", "drop_time", "reason", "was_ml_routing"
                ])
            writer.writerow([
                pkt.get("id"),
                pkt.get("src"),
                pkt.get("dst"),
                "-".join(pkt.get("path", [])),
                pkt.get("hops", 0),
                pkt.get("created_at", ts),
                ts,
                reason,
                int(used_ml),
            ])