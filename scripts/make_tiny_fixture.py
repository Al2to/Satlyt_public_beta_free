"""
Create tiny fixture dataset for testing.

Usage:
    python scripts/make_tiny_fixture.py
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from core.config import REQUIRED_COLUMNS

np.random.seed(42)


def create_tiny_fixture():
    """
    Create a minimal synthetic dataset for testing.

    Structure:
    - 2 episodes
    - 3 ticks per episode
    - 3 satellites (sat-01, sat-02, sat-03)
    - Simple topology for testing routing
    """

    records = []

    satellites = ['sat-01', 'sat-02', 'sat-03']

    # Episode 0: Simple linear topology
    # sat-01 -> sat-02 -> sat-03
    for tick in range(3):
        # From sat-01 to sat-03 (2 hops)
        # Option 1: sat-01 -> sat-02 (progress)
        records.append({
            'episode': 0,
            'tick_idx': tick,
            'src': 'sat-01',
            'dst': 'sat-03',
            'candidate': 'sat-02',
            'label': 1,  # Best choice
            'self_to_dst_km': 1000.0,
            'cand_to_dst_km': 500.0,
            'delay_s': 0.1,
            'snr_dB': 15.0,
            'time_to_next_down_s': 100.0,
            'self_cpu_load': 0.3,
            'self_compute_queue': 5.0,
            'self_service_rate': 0.9,
            'self_health_bad': 0,
            'cand_cpu_load': 0.2,
            'cand_compute_queue': 3.0,
            'cand_service_rate': 0.95,
            'cand_health_bad': 0,
        })

        # Option 2: sat-01 -> sat-03 (direct, worse)
        records.append({
            'episode': 0,
            'tick_idx': tick,
            'src': 'sat-01',
            'dst': 'sat-03',
            'candidate': 'sat-03',
            'label': 0,  # Worse due to high load
            'self_to_dst_km': 1000.0,
            'cand_to_dst_km': 0.0,
            'delay_s': 0.2,
            'snr_dB': 10.0,
            'time_to_next_down_s': 100.0,
            'self_cpu_load': 0.3,
            'self_compute_queue': 5.0,
            'self_service_rate': 0.9,
            'self_health_bad': 0,
            'cand_cpu_load': 0.9,  # High load
            'cand_compute_queue': 20.0,
            'cand_service_rate': 0.5,
            'cand_health_bad': 0,
        })

        # From sat-02 to sat-03
        records.append({
            'episode': 0,
            'tick_idx': tick,
            'src': 'sat-02',
            'dst': 'sat-03',
            'candidate': 'sat-03',
            'label': 1,
            'self_to_dst_km': 500.0,
            'cand_to_dst_km': 0.0,
            'delay_s': 0.1,
            'snr_dB': 18.0,
            'time_to_next_down_s': 100.0,
            'self_cpu_load': 0.2,
            'self_compute_queue': 3.0,
            'self_service_rate': 0.95,
            'self_health_bad': 0,
            'cand_cpu_load': 0.1,
            'cand_compute_queue': 2.0,
            'cand_service_rate': 0.98,
            'cand_health_bad': 0,
        })

    # Episode 1: Triangle topology with choices
    # More complex routing scenarios
    for tick in range(3):
        # From sat-01 to sat-03, two paths available
        # Path A: sat-01 -> sat-02 -> sat-03 (better)
        # Path B: sat-01 -> sat-03 (direct but unhealthy)

        # sat-01 -> sat-02 (good choice)
        records.append({
            'episode': 1,
            'tick_idx': tick,
            'src': 'sat-01',
            'dst': 'sat-03',
            'candidate': 'sat-02',
            'label': 1,
            'self_to_dst_km': 1200.0,
            'cand_to_dst_km': 600.0,
            'delay_s': 0.1,
            'snr_dB': 16.0,
            'time_to_next_down_s': 100.0,
            'self_cpu_load': 0.4,
            'self_compute_queue': 6.0,
            'self_service_rate': 0.85,
            'self_health_bad': 0,
            'cand_cpu_load': 0.3,
            'cand_compute_queue': 4.0,
            'cand_service_rate': 0.9,
            'cand_health_bad': 0,
        })

        # sat-01 -> sat-03 (direct but unhealthy)
        records.append({
            'episode': 1,
            'tick_idx': tick,
            'src': 'sat-01',
            'dst': 'sat-03',
            'candidate': 'sat-03',
            'label': 0,
            'self_to_dst_km': 1200.0,
            'cand_to_dst_km': 0.0,
            'delay_s': 0.15,
            'snr_dB': 12.0,
            'time_to_next_down_s': 100.0,
            'self_cpu_load': 0.4,
            'self_compute_queue': 6.0,
            'self_service_rate': 0.85,
            'self_health_bad': 0,
            'cand_cpu_load': 0.2,
            'cand_compute_queue': 3.0,
            'cand_service_rate': 0.7,
            'cand_health_bad': 1,  # Unhealthy!
        })

        # sat-02 -> sat-03
        records.append({
            'episode': 1,
            'tick_idx': tick,
            'src': 'sat-02',
            'dst': 'sat-03',
            'candidate': 'sat-03',
            'label': 1,
            'self_to_dst_km': 600.0,
            'cand_to_dst_km': 0.0,
            'delay_s': 0.08,
            'snr_dB': 20.0,
            'time_to_next_down_s': 100.0,
            'self_cpu_load': 0.3,
            'self_compute_queue': 4.0,
            'self_service_rate': 0.9,
            'self_health_bad': 0,
            'cand_cpu_load': 0.15,
            'cand_compute_queue': 2.5,
            'cand_service_rate': 0.92,
            'cand_health_bad': 0,
        })

    df = pd.DataFrame(records)

    # Ensure correct dtypes
    df['episode'] = df['episode'].astype('int32')
    df['tick_idx'] = df['tick_idx'].astype('int32')
    df['label'] = df['label'].astype('int8')
    df['self_health_bad'] = df['self_health_bad'].astype('int8')
    df['cand_health_bad'] = df['cand_health_bad'].astype('int8')

    return df


def main():
    fixture_path = Path(__file__).parent.parent / 'tests' / 'fixtures' / 'tiny_dataset.csv'
    fixture_path.parent.mkdir(parents=True, exist_ok=True)

    df = create_tiny_fixture()

    df.to_csv(fixture_path, index=False)
    print(f"Created tiny fixture with {len(df)} rows at: {fixture_path}")
    print(f"\nSample:")
    print(df.head(10))

    print(f"\nEpisodes: {sorted(df['episode'].unique())}")
    print(f"Ticks: {sorted(df['tick_idx'].unique())}")
    print(f"Satellites: {sorted(df['src'].unique())}")


if __name__ == '__main__':
    main()
