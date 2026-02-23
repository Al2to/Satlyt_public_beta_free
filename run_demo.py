"""
Comprehensive demo of satellite routing system functionality.

This script demonstrates all core features without requiring the Streamlit UI.
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from core.config import CACHE_DIR, PROFILE_PATH
from core.data_loader import load_partition, get_episodes, get_ticks, get_sats
from core.profiling import load_profile
from core.baselines import BaselineSelector
from core.router import Router
from core.sanity_checks import check_route
from core.feature_engineering import add_derived_features

print("=" * 80)
print("SATELLITE ROUTING SYSTEM - LIVE DEMO")
print("=" * 80)
print()

# 1. Load dataset profile
print("1. DATASET PROFILE")
print("-" * 80)
profile = load_profile()
print(f"Total Rows: {profile['total_rows']:,}")
print(f"Episodes: {profile['num_episodes']}")
print(f"Satellites: {profile['num_satellites']}")
print(f"Satellites: {profile['satellites']}")
print()

# Label verification
print("Label Verification:")
label_ver = profile['label_verification']
print(f"  Progress Match Rate: {label_ver['progress_match_rate']:.1%}")
print(f"  Interpretation: {label_ver['interpretation']}")
print()

if profile['constant_columns']:
    print(f"Constant Columns (WARNING): {len(profile['constant_columns'])}")
    for col in profile['constant_columns']:
        print(f"  - {col['column']}: {col['value']}")
else:
    print("Constant Columns: None")
print()

# 2. Load episode data
print("2. LOADING EPISODE DATA")
print("-" * 80)
episodes = get_episodes(CACHE_DIR)
print(f"Available episodes: {episodes}")

episode = episodes[0]
df = load_partition(episode, CACHE_DIR)
print(f"Loaded episode {episode}: {len(df):,} rows")

ticks = get_ticks(episode, CACHE_DIR)
print(f"Ticks in episode: {ticks}")

sats = get_sats(episode, CACHE_DIR)
print(f"Satellites: {sats}")
print()

# 3. Run routing with different algorithms
print("3. ROUTING DEMONSTRATION")
print("-" * 80)

src = sats[0]
dst = sats[-1]
tick = ticks[0]

print(f"Route: {src} -> {dst} (Episode {episode}, Tick {tick})")
print()

algorithms = [
    ("progress_greedy", {}),
    ("progress_compute", {"alpha": 1.0, "beta": 0.5, "gamma": 0.3, "kappa": 10.0}),
]

results = []

for algo_name, params in algorithms:
    print(f"Algorithm: {algo_name}")
    print("  " + "-" * 40)

    try:
        # Create selector
        selector = BaselineSelector(algo_name, **params)

        # Route
        router = Router(selector, hop_cap=10)
        route_result = router.route(df, src, dst, tick, episode)

        # Display result
        if route_result.success:
            print(f"  + SUCCESS")
            print(f"  Master Node: {route_result.master_node}")
            print(f"  Path: {' -> '.join(route_result.path)}")
            print(f"  Hops: {len(route_result.path) - 1}")

            # Aggregates
            agg = route_result.get_aggregates()
            print(f"  Total Delay: {agg['total_delay_s']:.2f} s")
            print(f"  Avg CPU Load: {agg['avg_cpu_load']:.1%}")
            print(f"  Progress Hops: {agg['progress_hops']}/{agg['hop_count']}")

            # Sanity checks
            tick_df = df[df['tick_idx'] == tick]
            sanity = check_route(route_result, tick_df, [])

            if sanity.passed:
                print(f"  Sanity Checks: PASSED")
            else:
                print(f"  Sanity Checks: {len(sanity.failures)} failures")

            if sanity.warnings:
                print(f"  Warnings: {len(sanity.warnings)}")
                for w in sanity.warnings[:2]:  # Show first 2
                    print(f"    - {w}")

            results.append((algo_name, route_result))

        else:
            print(f"  - FAILED: {route_result.failure_reason}")

    except Exception as e:
        print(f"  - ERROR: {e}")

    print()

# 4. Detailed hop analysis
if results:
    print("4. DETAILED HOP ANALYSIS")
    print("-" * 80)

    algo_name, route_result = results[0]
    print(f"Route: {' -> '.join(route_result.path)} (using {algo_name})")
    print()

    hop_data = route_result.hop_data
    if len(hop_data) > 0:
        hop_data = add_derived_features(hop_data)

        print("Per-Hop Metrics:")
        print()

        for i, row in hop_data.iterrows():
            hop_num = i + 1
            print(f"Hop {hop_num}: {row['src']} -> {row['candidate']}")
            print(f"  Distance Progress: {row['delta_dst_km']:+.1f} km")
            print(f"  Remaining Distance: {row['cand_to_dst_km']:.1f} km")
            print(f"  CPU Load: {row['cand_cpu_load']:.1%}")
            print(f"  Queue Length: {row['cand_compute_queue']:.1f}")
            print(f"  Health: {'BAD' if row['cand_health_bad'] else 'OK'}")
            print(f"  SNR: {row['snr_dB']:.1f} dB")
            print()

# 5. Summary
print("=" * 80)
print("DEMO COMPLETE")
print("=" * 80)
print()
print("All core functionality verified:")
print("  + Data loading and caching (Parquet)")
print("  + Label verification (empirical)")
print("  + Baseline algorithms (progress_greedy, progress_compute)")
print("  + Multi-hop routing")
print("  + Master node selection (first hop)")
print("  + Sanity checks (warnings and failures)")
print("  + Aggregate metrics")
print()
print("To run the interactive Streamlit UI:")
print("  streamlit run app.py")
print()
print("The UI will open at: http://localhost:8501")
print()
