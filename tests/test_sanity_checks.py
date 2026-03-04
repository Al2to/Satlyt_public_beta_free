"""
Tests for sanity checks.
"""
import pytest
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.sanity_checks import check_route, SanityCheckResult
from core.router import RouteResult


def test_sanity_check_successful_route():
    """Test sanity checks on a successful route."""
    # Create a simple successful route
    path = ['sat-01', 'sat-02', 'sat-03']
    hop_data = pd.DataFrame([
        {
            'src': 'sat-01',
            'candidate': 'sat-02',
            'delta_dst_km': 500.0,
            'cand_to_dst_km': 500.0,
            'cand_cpu_load': 0.2,
            'cand_compute_queue': 3.0,
            'cand_health_bad': 0,
            'delay_s': 0.1,
            'snr_dB': 15.0,
        },
        {
            'src': 'sat-02',
            'candidate': 'sat-03',
            'delta_dst_km': 500.0,
            'cand_to_dst_km': 0.0,
            'cand_cpu_load': 0.1,
            'cand_compute_queue': 2.0,
            'cand_health_bad': 0,
            'delay_s': 0.1,
            'snr_dB': 18.0,
        }
    ])

    route_result = RouteResult(
        success=True,
        path=path,
        hop_data=hop_data,
        master_node='sat-02',
        failure_reason=None
    )

    result = check_route(route_result)

    assert result.passed
    assert len(result.failures) == 0


def test_sanity_check_failed_route():
    """Test sanity checks on a failed route."""
    route_result = RouteResult(
        success=False,
        path=['sat-01'],
        hop_data=pd.DataFrame(),
        master_node=None,
        failure_reason="No path found"
    )

    result = check_route(route_result)

    assert not result.passed
    assert len(result.failures) > 0
    assert any("failed" in f.lower() for f in result.failures)


def test_sanity_check_unhealthy_hops():
    """Test warning for unhealthy hops."""
    path = ['sat-01', 'sat-02', 'sat-03']
    hop_data = pd.DataFrame([
        {
            'src': 'sat-01',
            'candidate': 'sat-02',
            'delta_dst_km': 500.0,
            'cand_to_dst_km': 500.0,
            'cand_cpu_load': 0.2,
            'cand_compute_queue': 3.0,
            'cand_health_bad': 1,  # Unhealthy
            'delay_s': 0.1,
            'snr_dB': 15.0,
        },
        {
            'src': 'sat-02',
            'candidate': 'sat-03',
            'delta_dst_km': 500.0,
            'cand_to_dst_km': 0.0,
            'cand_cpu_load': 0.1,
            'cand_compute_queue': 2.0,
            'cand_health_bad': 0,
            'delay_s': 0.1,
            'snr_dB': 18.0,
        }
    ])

    route_result = RouteResult(
        success=True,
        path=path,
        hop_data=hop_data,
        master_node='sat-02',
        failure_reason=None
    )

    result = check_route(route_result)

    # Should pass but have warning
    assert result.passed
    assert len(result.warnings) > 0
    assert any("unhealthy" in w.lower() for w in result.warnings)


def test_sanity_check_nonprogress_hops():
    """Test warning for non-progress hops."""
    path = ['sat-01', 'sat-02', 'sat-03']
    hop_data = pd.DataFrame([
        {
            'src': 'sat-01',
            'candidate': 'sat-02',
            'delta_dst_km': -100.0,  # Moving away!
            'cand_to_dst_km': 1100.0,
            'cand_cpu_load': 0.2,
            'cand_compute_queue': 3.0,
            'cand_health_bad': 0,
            'delay_s': 0.1,
            'snr_dB': 15.0,
        },
        {
            'src': 'sat-02',
            'candidate': 'sat-03',
            'delta_dst_km': 1100.0,  # Big progress
            'cand_to_dst_km': 0.0,
            'cand_cpu_load': 0.1,
            'cand_compute_queue': 2.0,
            'cand_health_bad': 0,
            'delay_s': 0.1,
            'snr_dB': 18.0,
        }
    ])

    route_result = RouteResult(
        success=True,
        path=path,
        hop_data=hop_data,
        master_node='sat-02',
        failure_reason=None
    )

    result = check_route(route_result)

    # Should pass but have warning
    assert result.passed
    assert len(result.warnings) > 0
    assert any("progress" in w.lower() for w in result.warnings)


def test_sanity_check_result_to_dict():
    """Test conversion of SanityCheckResult to dict."""
    result = SanityCheckResult()
    result.add_warning("Test warning")
    result.add_failure("Test failure")

    d = result.to_dict()

    assert not d['passed']
    assert d['num_warnings'] == 1
    assert d['num_failures'] == 1
    assert 'Test warning' in d['warnings']
    assert 'Test failure' in d['failures']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
