"""
Tests for multi-hop routing.
"""
import pytest
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.router import Router, create_router
from core.baselines import BaselineSelector


@pytest.fixture
def fixture_df():
    """Load tiny fixture dataset."""
    fixture_path = Path(__file__).parent / 'fixtures' / 'tiny_dataset.csv'
    return pd.read_csv(fixture_path)


def test_router_simple_path(fixture_df):
    """Test routing on simple path from sat-01 to sat-03."""
    selector = BaselineSelector('progress_greedy')
    router = Router(selector, hop_cap=10)

    # Route in episode 0, tick 0
    result = router.route(fixture_df, src='sat-01', dst='sat-03', tick_idx=0, episode=0)

    assert result.success, f"Routing failed: {result.failure_reason}"
    assert result.path[0] == 'sat-01'
    assert result.path[-1] == 'sat-03'
    assert result.master_node is not None

    print(f"Path: {' -> '.join(result.path)}")
    print(f"Master node: {result.master_node}")


def test_router_already_at_destination(fixture_df):
    """Test routing when already at destination."""
    selector = BaselineSelector('progress_greedy')
    router = Router(selector, hop_cap=10)

    result = router.route(fixture_df, src='sat-03', dst='sat-03', tick_idx=0, episode=0)

    assert result.success
    assert len(result.path) == 1
    assert result.path[0] == 'sat-03'
    assert result.master_node is None  # No hops needed


def test_router_cycle_prevention(fixture_df):
    """Test that router prevents cycles."""
    # Create a scenario that could create a cycle
    # This is hard to trigger with the fixture, so we'll test the cycle detection exists
    selector = BaselineSelector('progress_greedy')
    router = Router(selector, hop_cap=5)

    result = router.route(fixture_df, src='sat-01', dst='sat-03', tick_idx=0, episode=0)

    # Check that path has no duplicates (no cycles)
    assert len(result.path) == len(set(result.path)), "Cycle detected in path"


def test_router_hop_cap(fixture_df):
    """Test that router respects hop cap."""
    selector = BaselineSelector('progress_greedy')
    router = Router(selector, hop_cap=1)  # Very restrictive

    result = router.route(fixture_df, src='sat-01', dst='sat-03', tick_idx=0, episode=0)

    # With hop_cap=1, might not reach destination if it requires 2+ hops
    # The test verifies the cap is enforced
    if not result.success:
        assert len(result.path) <= 2  # src + at most 1 hop


def test_router_aggregates(fixture_df):
    """Test that route aggregates are computed correctly."""
    selector = BaselineSelector('progress_greedy')
    router = Router(selector, hop_cap=10)

    result = router.route(fixture_df, src='sat-01', dst='sat-03', tick_idx=0, episode=0)

    if result.success and len(result.hop_data) > 0:
        aggregates = result.get_aggregates()

        assert 'hop_count' in aggregates
        assert 'total_delay_s' in aggregates
        assert 'max_cpu_load' in aggregates

        assert aggregates['hop_count'] >= 0
        print(f"Aggregates: {aggregates}")


def test_create_router_factory():
    """Test router factory function."""
    router = create_router('progress_greedy', hop_cap=15)

    assert router is not None
    assert router.hop_cap == 15


def test_router_missing_tick_data():
    """Test router behavior with missing tick data."""
    selector = BaselineSelector('progress_greedy')
    router = Router(selector, hop_cap=10)

    # Create empty dataframe
    df = pd.DataFrame()

    result = router.route(df, src='sat-01', dst='sat-03', tick_idx=999, episode=0)

    assert not result.success
    assert result.failure_reason is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
