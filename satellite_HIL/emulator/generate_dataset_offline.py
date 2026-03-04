import json
import csv
import math
import random
from routing import RoutingService


def euclid(a, b):
    """Euclidean distance between two 3D points (lists/tuples of length 3)."""
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def generate_dataset(oef_path, output_csv="offline_routing_inter_dataset.csv"):
    """
    Generate an offline routing dataset from an OEF contacts JSON file.

    For each tick, for each (src, dst) pair of satellites, we:
      - Use RoutingService on the full contact graph to compute the best next-hop.
      - Build candidate neighbors as all 1-hop neighbors of src in the contact list.
      - For each candidate neighbor, we compute features:
          * self_to_dst
          * neighbor_to_dst
          * snr_dB
          * delay_s
          * time_to_next_down_s
          * range_rate_km_s
          * distance_km
          * synthetic resource features:
              - self_cpu_load
              - self_queue_len
              - self_health
              - neighbor_cpu_load
              - neighbor_queue_len
              - neighbor_health
      - Label chosen_flag = 1 if candidate neighbor == best next-hop, else 0

    The output CSV has one row per (tick, src, dst, candidate_neighbor).
    """

    # Load ticks from OEF JSON
    with open(oef_path, "r") as f:
        data = json.load(f)

    # Handle both list-of-ticks and single-tick dict formats
    if isinstance(data, dict):
        ticks = [data]
    else:
        ticks = data

    routing = RoutingService()

    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)

        # Header: tick index and identifiers, then features, then label
        writer.writerow([
            "tick_idx",
            "src",
            "dst",
            "neighbor",
            "chosen_flag",
            # geometry
            "self_to_dst",
            "neighbor_to_dst",
            # link features
            "snr_dB",
            "delay_s",
            "time_to_next_down_s",
            "range_rate_km_s",
            "distance_km",
            # synthetic resource features
            "self_cpu_load",
            "self_queue_len",
            "self_health",
            "neighbor_cpu_load",
            "neighbor_queue_len",
            "neighbor_health",
        ])

        for ti, tick in enumerate(ticks):
            vehicles = tick.get("vehicles", [])
            contacts = tick.get("contacts", [])

            # Build id -> position dict for geometry
            pos_by_id = {
                v["id"]: v["pos_km"]
                for v in vehicles
                if "id" in v and "pos_km" in v
            }

            # Update routing graph for this tick
            routing.update_contacts(contacts)

            # Build a quick lookup for contacts by unordered (a,b) pair
            contact_index = {}
            for c in contacts:
                a = c.get("a")
                b = c.get("b")
                if a is None or b is None:
                    continue
                key = tuple(sorted([a, b]))
                contact_index[key] = c

            # List of node IDs present in this tick
            node_ids = list(pos_by_id.keys())

            # For each src, dst pair
            for src in node_ids:
                for dst in node_ids:
                    if src == dst:
                        continue

                    # Ask RoutingService for the best next-hop
                    next_hop = routing.compute_next_hop(src, dst)
                    if next_hop is None:
                        # No path from src to dst in this tick; skip
                        continue

                    # Precompute self_to_dst
                    src_pos = pos_by_id.get(src)
                    dst_pos = pos_by_id.get(dst)
                    if src_pos is None or dst_pos is None:
                        continue

                    self_to_dst = euclid(src_pos, dst_pos)

                    # Candidate neighbors = all neighbors of src in contact graph
                    # (we use the contacts list directly)
                    candidate_neighbors = set()
                    for c in contacts:
                        a = c.get("a")
                        b = c.get("b")
                        if a == src:
                            candidate_neighbors.add(b)
                        elif b == src:
                            candidate_neighbors.add(a)

                    # For each candidate neighbor, build features
                    for neighbor in candidate_neighbors:
                        # Get contact record between src and neighbor
                        key = tuple(sorted([src, neighbor]))
                        c = contact_index.get(key)
                        if c is None:
                            continue

                        # Only consider links that are currently "up" if field exists
                        if "up" in c and not c["up"]:
                            continue

                        # Geometry: neighbor_to_dst
                        neighbor_pos = pos_by_id.get(neighbor)
                        if neighbor_pos is not None:
                            neighbor_to_dst = euclid(neighbor_pos, dst_pos)
                        else:
                            neighbor_to_dst = None

                        # Link features from contact
                        snr = c.get("snr_dB", 0.0)
                        delay = c.get("delay_s", 0.0)
                        ttd = c.get("time_to_next_down_s", 0.0)
                        rr = c.get("range_rate_km_s", 0.0)
                        distance_km = c.get("distance_km", 0.0)

                        # Synthetic resource features (offline only)
                        self_cpu_load = random.uniform(0.0, 0.7)
                        self_queue_len = random.randint(0, 20)
                        self_health = 1  # assume healthy in offline data

                        neighbor_cpu_load = random.uniform(0.0, 0.7)
                        neighbor_queue_len = random.randint(0, 20)
                        neighbor_health = 1

                        chosen_flag = int(neighbor == next_hop)

                        writer.writerow([
                            ti,
                            src,
                            dst,
                            neighbor,
                            chosen_flag,
                            self_to_dst,
                            neighbor_to_dst,
                            snr,
                            delay,
                            ttd,
                            rr,
                            distance_km,
                            self_cpu_load,
                            self_queue_len,
                            self_health,
                            neighbor_cpu_load,
                            neighbor_queue_len,
                            neighbor_health,
                        ])

    print(f"[DONE] Offline dataset written to {output_csv}")


if __name__ == "__main__":
    # You can change this default path to whichever OEF file you want
    generate_dataset("contacts_5sat_intermittent_1500km.json")