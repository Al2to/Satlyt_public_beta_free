"""
Tests for baseline algorithms.
"""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.baselines import progress_greedy, progress_compute, BaselineSelector
from core.feature_engineering import add_derived_features


@pytest.fixture
def simple_group():
    """Simple decision group with clear best choice."""
    data = {
        'episode': [0, 0, 0],
        'tick_idx': [0, 0, 0],
        'src': ['sat-01', 'sat-01', 'sat-01'],
        'dst': ['sat-03', 'sat-03', 'sat-03'],
        'candidate': ['sat-02', 'sat-03', 'sat-04'],
        'label': [1, 0, 0],
        'self_to_dst_km': [1000.0, 1000.0, 1000.0],
        'cand_to_dst_km': [500.0, 800.0, 200.0],  # sat-04 is closest
        'cand_cpu_load': [0.2, 0.9, 0.3],
        'cand_compute_queue': [3.0, 20.0, 5.0],
        'cand_health_bad': [0, 0, 0],
        'delay_s': [0.1, 0.2, 0.1],
        'snr_dB': [15.0, 10.0, 14.0],
        'time_to_next_down_s': [100.0, 100.0, 100.0],
        'self_cpu_load': [0.3, 0.3, 0.3],
        'self_compute_queue': [5.0, 5.0, 5.0],
        'self_service_rate': [0.9, 0.9, 0.9],
        'self_health_bad': [0, 0, 0],
        'cand_service_rate': [0.95, 0.5, 0.9],
    }
    df = pd.DataFrame(data)
    df = add_derived_features(df)
    return df


def test_progress_greedy_selects_min_delay(simple_group):
    """Test that comms-optimized baseline selects minimal delay candidate."""
    group = simple_group.copy()
    group.loc[group['candidate'] == 'sat-04', 'delay_s'] = 0.05
    selected = progress_greedy(group)
    assert selected['candidate'] == 'sat-04'


def test_progress_greedy_tiebreaker_min_distance():
    """When delays tie, fallback to shortest distance."""
    data = {
        'episode': [0, 0],
        'tick_idx': [0, 0],
        'src': ['sat-01', 'sat-01'],
        'dst': ['sat-03', 'sat-03'],
        'candidate': ['sat-02', 'sat-04'],
        'label': [0, 1],
        'self_to_dst_km': [500.0, 500.0],
        'cand_to_dst_km': [600.0, 550.0],
        'cand_cpu_load': [0.2, 0.3],
        'cand_compute_queue': [3.0, 5.0],
        'cand_health_bad': [0, 0],
        'delay_s': [0.1, 0.1],
        'snr_dB': [15.0, 14.0],
        'time_to_next_down_s': [100.0, 100.0],
        'self_cpu_load': [0.3, 0.3],
        'self_compute_queue': [5.0, 5.0],
        'self_service_rate': [0.9, 0.9],
        'self_health_bad': [0, 0],
        'cand_service_rate': [0.95, 0.9],
    }
    df = pd.DataFrame(data)
    selected = progress_greedy(df)
    assert selected['candidate'] == 'sat-04'


def test_progress_compute_prioritizes_cpu(simple_group):
    """CPU-optimized baseline should pick lowest CPU load."""
    group = simple_group.copy()
    group.loc[group['candidate'] == 'sat-02', 'cand_cpu_load'] = 0.05
    group.loc[group['candidate'] == 'sat-02', 'cand_compute_queue'] = 2.0
    selected = progress_compute(group)
    assert selected['candidate'] == 'sat-02'


def test_progress_compute_health_penalty():
    """Test that progress_compute penalizes unhealthy candidates."""
    data = {
        'episode': [0, 0],
        'tick_idx': [0, 0],
        'src': ['sat-01', 'sat-01'],
        'dst': ['sat-03', 'sat-03'],
        'candidate': ['sat-02', 'sat-04'],
        'label': [1, 0],
        'self_to_dst_km': [1000.0, 1000.0],
        'cand_to_dst_km': [500.0, 400.0],  # sat-04 closer but unhealthy
        'cand_cpu_load': [0.2, 0.2],
        'cand_compute_queue': [3.0, 3.0],
        'cand_health_bad': [0, 1],  # sat-04 unhealthy
        'delay_s': [0.1, 0.1],
        'snr_dB': [15.0, 15.0],
        'time_to_next_down_s': [100.0, 100.0],
        'self_cpu_load': [0.3, 0.3],
        'self_compute_queue': [5.0, 5.0],
        'self_service_rate': [0.9, 0.9],
        'self_health_bad': [0, 0],
        'cand_service_rate': [0.95, 0.95],
    }
    df = pd.DataFrame(data)
    df = add_derived_features(df)

    # With high health penalty, should avoid unhealthy candidate
    selected = progress_compute(df, kappa=100.0)

    assert selected['candidate'] == 'sat-02'
    assert selected['cand_health_bad'] == 0


def test_baseline_selector():
    """Test BaselineSelector wrapper."""
    data = {
        'episode': [0, 0],
        'tick_idx': [0, 0],
        'src': ['sat-01', 'sat-01'],
        'dst': ['sat-03', 'sat-03'],
        'candidate': ['sat-02', 'sat-04'],
        'label': [1, 0],
        'self_to_dst_km': [1000.0, 1000.0],
        'cand_to_dst_km': [500.0, 600.0],
        'cand_cpu_load': [0.2, 0.3],
        'cand_compute_queue': [3.0, 5.0],
        'cand_health_bad': [0, 0],
        'delay_s': [0.1, 0.1],
        'snr_dB': [15.0, 14.0],
        'time_to_next_down_s': [100.0, 100.0],
        'self_cpu_load': [0.3, 0.3],
        'self_compute_queue': [5.0, 5.0],
        'self_service_rate': [0.9, 0.9],
        'self_health_bad': [0, 0],
        'cand_service_rate': [0.95, 0.9],
    }
    df = pd.DataFrame(data)

    selector = BaselineSelector('comms_optimized')
    selected = selector.select_candidate(df)

    assert selected['candidate'] in df['candidate'].values


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
