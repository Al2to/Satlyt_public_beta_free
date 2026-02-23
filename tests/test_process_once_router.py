"""
Unit tests for ProcessOnceRouter with expanded-state routing.

Tests verify:
1. Processing happens exactly once
2. Processing cannot occur at src
3. Algorithm chooses correct tradeoff between comm and proc delays
4. Failure cases (no path, dst unreachable, etc.)
"""
import pytest
import pandas as pd
import numpy as np
from core.process_once_router import (
    ProcessOnceRouter,
    ProcessingDelayModel,
    ProcessingDelayConfig,
    TimeSliceGraph,
    RouteResult
)


def create_synthetic_dataset():
    """
    Create a synthetic dataset with known structure for testing.

    Network topology:
           A (src)
          / \\
         B   C
          \\ /
           D (dst)

    Path options:
    1. A -> B -> D: B has low proc delay, longer comm path
    2. A -> C -> D: C has high proc delay, shorter comm path

    Expected: Algorithm should choose path minimizing total time
    """
    rows = []

    # Episode 0, tick 0
    episode = 0
    tick = 0

    # A -> B edge
    rows.append({
        'episode': episode, 'tick_idx': tick, 'src': 'sat-A', 'dst': 'sat-D', 'candidate': 'sat-B',
        'label': 0,
        'self_to_dst_km': 2000.0, 'cand_to_dst_km': 1200.0, 'src_to_cand_km': 1000.0,
        'delay_s': 0.010,  # 10ms comm delay
        'snr_dB': 20.0, 'time_to_next_down_s': 100.0,
        'self_cpu_load': 0.3, 'self_compute_queue': 5.0, 'self_service_rate': 0.8, 'self_health_bad': 0,
        'cand_cpu_load': 0.2, 'cand_compute_queue': 2.0, 'cand_service_rate': 0.9, 'cand_health_bad': 0
    })

    # A -> C edge
    rows.append({
        'episode': episode, 'tick_idx': tick, 'src': 'sat-A', 'dst': 'sat-D', 'candidate': 'sat-C',
        'label': 0,
        'self_to_dst_km': 2000.0, 'cand_to_dst_km': 800.0, 'src_to_cand_km': 500.0,
        'delay_s': 0.005,  # 5ms comm delay (shorter)
        'snr_dB': 22.0, 'time_to_next_down_s': 100.0,
        'self_cpu_load': 0.3, 'self_compute_queue': 5.0, 'self_service_rate': 0.8, 'self_health_bad': 0,
        'cand_cpu_load': 0.8, 'cand_compute_queue': 20.0, 'cand_service_rate': 0.5, 'cand_health_bad': 0
    })

    # B -> D edge
    rows.append({
        'episode': episode, 'tick_idx': tick, 'src': 'sat-B', 'dst': 'sat-D', 'candidate': 'sat-D',
        'label': 1,
        'self_to_dst_km': 1200.0, 'cand_to_dst_km': 0.0, 'src_to_cand_km': 1200.0,
        'delay_s': 0.012,  # 12ms comm delay
        'snr_dB': 18.0, 'time_to_next_down_s': 100.0,
        'self_cpu_load': 0.2, 'self_compute_queue': 2.0, 'self_service_rate': 0.9, 'self_health_bad': 0,
        'cand_cpu_load': 0.4, 'cand_compute_queue': 8.0, 'cand_service_rate': 0.7, 'cand_health_bad': 0
    })

    # C -> D edge
    rows.append({
        'episode': episode, 'tick_idx': tick, 'src': 'sat-C', 'dst': 'sat-D', 'candidate': 'sat-D',
        'label': 1,
        'self_to_dst_km': 800.0, 'cand_to_dst_km': 0.0, 'src_to_cand_km': 800.0,
        'delay_s': 0.008,  # 8ms comm delay (shorter)
        'snr_dB': 21.0, 'time_to_next_down_s': 100.0,
        'self_cpu_load': 0.8, 'self_compute_queue': 20.0, 'self_service_rate': 0.5, 'self_health_bad': 0,
        'cand_cpu_load': 0.4, 'cand_compute_queue': 8.0, 'cand_service_rate': 0.7, 'cand_health_bad': 0
    })

    df = pd.DataFrame(rows)
    return df


def test_processing_delay_model():
    """Test processing delay computation."""
    model = ProcessingDelayModel(ProcessingDelayConfig(lambda_util=2.0, health_penalty=1000.0))

    # Low load, healthy node
    delay1 = model.compute_delay(cpu_load=0.2, compute_queue=2.0, service_rate=0.9, health_bad=0)
    assert delay1 > 0
    assert delay1 < 10.0  # Should be reasonable

    # High load, healthy node
    delay2 = model.compute_delay(cpu_load=0.8, compute_queue=20.0, service_rate=0.5, health_bad=0)
    assert delay2 > delay1  # Higher load should increase delay

    # Unhealthy node
    delay3 = model.compute_delay(cpu_load=0.2, compute_queue=2.0, service_rate=0.9, health_bad=1)
    assert delay3 > 100.0  # Should have huge penalty


def test_time_slice_graph_construction():
    """Test time-slice graph construction."""
    df = create_synthetic_dataset()
    graph = TimeSliceGraph(df, tick_idx=0, episode=0)

    # Check nodes
    assert 'sat-A' in graph.node_features
    assert 'sat-B' in graph.node_features
    assert 'sat-C' in graph.node_features
    assert 'sat-D' in graph.node_features

    # Check edges
    assert ('sat-A', 'sat-B') in graph.edges
    assert ('sat-A', 'sat-C') in graph.edges
    assert ('sat-B', 'sat-D') in graph.edges
    assert ('sat-C', 'sat-D') in graph.edges

    # Check edge delays
    assert graph.get_edge_delay('sat-A', 'sat-B') == 0.010
    assert graph.get_edge_delay('sat-A', 'sat-C') == 0.005

    # Check neighbors
    neighbors_a = graph.get_neighbors('sat-A')
    assert 'sat-B' in neighbors_a
    assert 'sat-C' in neighbors_a


def test_basic_routing():
    """Test basic routing from A to D."""
    df = create_synthetic_dataset()
    router = ProcessOnceRouter(hop_cap=10)

    result = router.route(df, src='sat-A', dst='sat-D', tick_idx=0, episode=0)

    # Should succeed
    assert result.success is True
    assert result.path[0] == 'sat-A'
    assert result.path[-1] == 'sat-D'

    # Should have exactly one processing node
    assert result.proc_node is not None
    assert result.proc_node in result.path
    assert result.proc_node != 'sat-A'  # Cannot be source

    # Should have valid time breakdown
    assert result.total_comm_delay > 0
    assert result.total_proc_delay > 0
    assert result.total_time == result.total_comm_delay + result.total_proc_delay

    # Master node should be first hop
    assert result.master_node == result.path[1]

    print(f"\nBasic routing result:")
    print(f"  Path: {' -> '.join(result.path)}")
    print(f"  Processing node: {result.proc_node}")
    print(f"  Comm delay: {result.total_comm_delay:.4f}s")
    print(f"  Proc delay: {result.total_proc_delay:.4f}s")
    print(f"  Total time: {result.total_time:.4f}s")


def test_processing_exactly_once():
    """Verify processing happens exactly once."""
    df = create_synthetic_dataset()
    router = ProcessOnceRouter(hop_cap=10)

    result = router.route(df, src='sat-A', dst='sat-D', tick_idx=0, episode=0)

    assert result.success is True

    # Count processing nodes in hop data
    proc_count = result.hop_data['is_proc_node'].sum()
    assert proc_count == 1, f"Expected exactly 1 processing node, got {proc_count}"


def test_processing_not_at_source():
    """Verify processing cannot occur at source."""
    df = create_synthetic_dataset()
    router = ProcessOnceRouter(hop_cap=10)

    result = router.route(df, src='sat-A', dst='sat-D', tick_idx=0, episode=0)

    assert result.success is True
    assert result.proc_node != 'sat-A', "Processing should not occur at source"


def test_force_processing_node():
    """Test forcing processing on a specific node."""
    df = create_synthetic_dataset()
    router = ProcessOnceRouter(hop_cap=10)

    # Force processing on sat-B
    result = router.route(df, src='sat-A', dst='sat-D', tick_idx=0, episode=0,
                         force_proc_node='sat-B')

    assert result.success is True
    assert result.proc_node == 'sat-B', "Processing should be forced on sat-B"


def test_no_path_failure():
    """Test failure when destination is unreachable."""
    df = create_synthetic_dataset()

    # Remove all edges to D
    df_no_dst = df[df['candidate'] != 'sat-D'].copy()

    router = ProcessOnceRouter(hop_cap=10)
    result = router.route(df_no_dst, src='sat-A', dst='sat-D', tick_idx=0, episode=0)

    assert result.success is False
    # Should fail with either "No path found" or "Destination not in graph"
    assert ("No path found" in result.failure_reason or
            "Destination" in result.failure_reason)


def test_hop_limit():
    """Test hop limit enforcement."""
    df = create_synthetic_dataset()

    # Very low hop cap
    router = ProcessOnceRouter(hop_cap=1)
    result = router.route(df, src='sat-A', dst='sat-D', tick_idx=0, episode=0)

    # Should fail because 2 hops needed but cap is 1
    assert result.success is False


def test_processing_delay_tradeoff():
    """
    Test that algorithm chooses correct tradeoff between paths.

    Path A->B->D: Longer comm (10ms + 12ms = 22ms), lower proc delay at B
    Path A->C->D: Shorter comm (5ms + 8ms = 13ms), higher proc delay at C

    We need to compute expected delays and verify the algorithm picks the optimal path.
    """
    df = create_synthetic_dataset()

    # Use default processing delay model
    proc_model = ProcessingDelayModel(ProcessingDelayConfig(lambda_util=2.0, health_penalty=1000.0))
    router = ProcessOnceRouter(proc_delay_model=proc_model, hop_cap=10)

    # Compute expected processing delays
    # sat-B: cpu=0.2, queue=2.0, service=0.9, health=0
    proc_delay_B = proc_model.compute_delay(0.2, 2.0, 0.9, 0)

    # sat-C: cpu=0.8, queue=20.0, service=0.5, health=0
    proc_delay_C = proc_model.compute_delay(0.8, 20.0, 0.5, 0)

    # sat-D: cpu=0.4, queue=8.0, service=0.7, health=0
    proc_delay_D = proc_model.compute_delay(0.4, 8.0, 0.7, 0)

    print(f"\nProcessing delays:")
    print(f"  B: {proc_delay_B:.4f}s")
    print(f"  C: {proc_delay_C:.4f}s")
    print(f"  D: {proc_delay_D:.4f}s")

    # Compute total times for each option
    # Path A->B->D with proc at B: comm=0.010+0.012, proc=proc_delay_B
    time_path1_proc_B = 0.010 + 0.012 + proc_delay_B

    # Path A->B->D with proc at D: comm=0.010+0.012, proc=proc_delay_D
    time_path1_proc_D = 0.010 + 0.012 + proc_delay_D

    # Path A->C->D with proc at C: comm=0.005+0.008, proc=proc_delay_C
    time_path2_proc_C = 0.005 + 0.008 + proc_delay_C

    # Path A->C->D with proc at D: comm=0.005+0.008, proc=proc_delay_D
    time_path2_proc_D = 0.005 + 0.008 + proc_delay_D

    print(f"\nExpected total times:")
    print(f"  A->B->D (proc at B): {time_path1_proc_B:.4f}s")
    print(f"  A->B->D (proc at D): {time_path1_proc_D:.4f}s")
    print(f"  A->C->D (proc at C): {time_path2_proc_C:.4f}s")
    print(f"  A->C->D (proc at D): {time_path2_proc_D:.4f}s")

    # Find optimal
    optimal_time = min(time_path1_proc_B, time_path1_proc_D, time_path2_proc_C, time_path2_proc_D)
    print(f"  Optimal: {optimal_time:.4f}s")

    # Route
    result = router.route(df, src='sat-A', dst='sat-D', tick_idx=0, episode=0)

    assert result.success is True

    print(f"\nActual routing result:")
    print(f"  Path: {' -> '.join(result.path)}")
    print(f"  Processing node: {result.proc_node}")
    print(f"  Total time: {result.total_time:.4f}s")

    # Verify algorithm found optimal or near-optimal
    assert abs(result.total_time - optimal_time) < 0.001, \
        f"Expected optimal time {optimal_time:.4f}s, got {result.total_time:.4f}s"


def test_hop_data_structure():
    """Test that hop_data DataFrame has correct structure."""
    df = create_synthetic_dataset()
    router = ProcessOnceRouter(hop_cap=10)

    result = router.route(df, src='sat-A', dst='sat-D', tick_idx=0, episode=0)

    assert result.success is True
    assert len(result.hop_data) > 0

    # Check required columns
    required_cols = ['hop', 'from', 'to', 'delay_s', 'snr_dB', 'distance_km',
                    'next_cpu_load', 'next_compute_queue', 'next_service_rate',
                    'next_health_bad', 'is_proc_node']

    for col in required_cols:
        assert col in result.hop_data.columns, f"Missing column: {col}"


def test_aggregates():
    """Test aggregate metrics calculation."""
    df = create_synthetic_dataset()
    router = ProcessOnceRouter(hop_cap=10)

    result = router.route(df, src='sat-A', dst='sat-D', tick_idx=0, episode=0)

    agg = result.get_aggregates()

    assert 'hop_count' in agg
    assert 'total_comm_delay' in agg
    assert 'total_proc_delay' in agg
    assert 'total_time' in agg
    assert 'proc_node' in agg
    assert 'master_node' in agg

    assert agg['hop_count'] == len(result.path) - 1
    assert agg['total_time'] == result.total_time
    assert agg['proc_node'] == result.proc_node


if __name__ == '__main__':
    # Run tests
    test_processing_delay_model()
    print("✓ Processing delay model test passed")

    test_time_slice_graph_construction()
    print("✓ Time-slice graph construction test passed")

    test_basic_routing()
    print("✓ Basic routing test passed")

    test_processing_exactly_once()
    print("✓ Processing exactly once test passed")

    test_processing_not_at_source()
    print("✓ Processing not at source test passed")

    test_force_processing_node()
    print("✓ Force processing node test passed")

    test_no_path_failure()
    print("✓ No path failure test passed")

    test_hop_limit()
    print("✓ Hop limit test passed")

    test_processing_delay_tradeoff()
    print("✓ Processing delay tradeoff test passed")

    test_hop_data_structure()
    print("✓ Hop data structure test passed")

    test_aggregates()
    print("✓ Aggregates test passed")

    print("\n✓ All tests passed!")
