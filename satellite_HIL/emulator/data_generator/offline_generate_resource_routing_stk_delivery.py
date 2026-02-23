# offline_generate_resource_routing_stk_delivery.py
#
# STK offline generator with a delivery-first teacher profile.
#
import offline_generate_resource_routing_stk as base


def _patch_teacher():
    orig_init = base.TeacherRouter.__init__

    def _init(self):
        orig_init(self)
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

    p = argparse.ArgumentParser(description="STK offline routing dataset (delivery-first teacher).")
    p.add_argument("--stk", type=str, required=True, help="Path to STK flat trace JSON.")
    p.add_argument("--out", type=str, default="offline_resource_routing_stk_delivery.csv.gz", help="Output CSV (use .gz for gzip).")
    p.add_argument("--episodes", type=int, default=80)
    p.add_argument("--base-seed", type=int, default=123)
    p.add_argument("--packets-per-tick", type=int, default=50)
    p.add_argument("--max-hops", type=int, default=10)
    p.add_argument("--k-neg", type=int, default=1, help="Negatives to keep per decision (keep all positives).")
    p.add_argument("--tick-step", type=int, default=1)
    p.add_argument("--max-ticks", type=int, default=0)
    p.add_argument("--log-every", type=int, default=0)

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
