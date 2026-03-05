"""
Full-stack smoke test for all routing algorithms.

Tests that every algorithm path (baselines, MLP, GNN, GNN+RL)
produces a valid RouteResult without crashing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
from core.router import Router, create_router, RouteResult
from core.baselines import BaselineSelector


@pytest.fixture
def fixture_df():
    """Load tiny fixture dataset."""
    fixture_path = Path(__file__).parent / 'fixtures' / 'tiny_dataset.csv'
    return pd.read_csv(fixture_path)


def _run_route_test(fixture_df, algorithm, **kwargs):
    """Helper: create router and route, assert valid result structure."""
    try:
        router = create_router(algorithm, hop_cap=10, **kwargs)
    except ImportError as e:
        pytest.skip(f"{algorithm} unavailable: {e}")
        return

    result = router.route(fixture_df, src='sat-01', dst='sat-03', tick_idx=0, episode=0)

    # Must return a RouteResult (not crash)
    assert isinstance(result, RouteResult), f"{algorithm} did not return RouteResult"

    # Path must start with src
    assert result.path[0] == 'sat-01', f"{algorithm} path doesn't start with src"

    # If success, path must end with dst
    if result.success:
        assert result.path[-1] == 'sat-03', f"{algorithm} path doesn't end with dst"
        assert result.master_node is not None or len(result.path) == 1

    # If failure, must have a reason
    if not result.success:
        assert result.failure_reason is not None, f"{algorithm} failed without reason"

    return result


class TestBaselineAlgorithms:
    """Test baseline routing algorithms."""

    def test_progress_greedy(self, fixture_df):
        result = _run_route_test(fixture_df, 'progress_greedy')
        assert result.success, f"progress_greedy failed: {result.failure_reason}"

    def test_progress_compute(self, fixture_df):
        result = _run_route_test(fixture_df, 'progress_compute')
        assert result.success, f"progress_compute failed: {result.failure_reason}"


class TestMLAlgorithms:
    """Test ML-based routing algorithms."""

    def test_gnn_ranker(self, fixture_df):
        """GNN ranker should produce valid RouteResult (success or graceful failure)."""
        _run_route_test(fixture_df, 'gnn_ranker')

    def test_gnn_rl_agent(self, fixture_df):
        """GNN+RL agent should produce valid RouteResult (success or graceful failure)."""
        _run_route_test(fixture_df, 'gnn_rl_agent')


class TestRouterFactory:
    """Test create_router factory handles all algorithm strings."""

    def test_unknown_algorithm_raises(self):
        with pytest.raises(ValueError, match="Unknown algorithm"):
            create_router('nonexistent_algorithm')

    @pytest.mark.parametrize("algorithm", [
        'progress_greedy',
        'progress_compute',
    ])
    def test_factory_creates_router(self, algorithm):
        router = create_router(algorithm, hop_cap=5)
        assert isinstance(router, Router)
        assert router.hop_cap == 5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
