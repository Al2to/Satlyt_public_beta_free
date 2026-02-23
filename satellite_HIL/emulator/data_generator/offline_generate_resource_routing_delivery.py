# offline_generate_resource_routing_delivery.py
#
# Offline generator with a delivery-first teacher profile
# (prioritizes SNR and time-to-next-down).
#
import offline_generate_resource_routing as base


def _patch_teacher():
    orig_init = base.TeacherRouter.__init__

    def _init(self):
        orig_init(self)
        # Emphasize SNR and link stability (handoff), moderate delay
        self.alpha_delay = 0.7
        self.beta_snr = 2.0
        self.gamma_traffic = 0.2
        self.delta_handoff = 2.0
        self.w_cpu = 0.5
        self.w_compq = 0.8
        self.w_health = 1.5

    base.TeacherRouter.__init__ = _init


def main():
    import argparse

    _patch_teacher()

    p = argparse.ArgumentParser(description="Offline routing dataset (delivery-first teacher).")
    p.add_argument("--oef", type=str, required=True, help="Path to OEF JSON (list of ticks).")
    p.add_argument("--out", type=str, default="offline_resource_routing_delivery.csv.gz", help="Output CSV (use .gz for gzip).")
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

    base.run_generator(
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
