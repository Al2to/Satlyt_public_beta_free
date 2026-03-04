"""
Sanity checks for routing results with processing constraint.

Validates:
1. Path edges exist in graph
2. Processing happened exactly once
3. Processing node is not source
4. Processing node is on path
5. No cycles
6. Hop cap respected
7. Time breakdown is consistent
"""
import pandas as pd
from typing import Dict, List, Any
import logging

from .process_once_router import RouteResult, TimeSliceGraph

logger = logging.getLogger(__name__)


class SanityCheckResult:
    """Result of sanity checks."""

    def __init__(self):
        self.passed: List[str] = []
        self.warnings: List[str] = []
        self.errors: List[str] = []

    def add_pass(self, check: str):
        """Add passed check."""
        self.passed.append(check)

    def add_warning(self, message: str):
        """Add warning."""
        self.warnings.append(message)
        logger.warning(f"Sanity check warning: {message}")

    def add_error(self, message: str):
        """Add error."""
        self.errors.append(message)
        logger.error(f"Sanity check error: {message}")

    def is_valid(self) -> bool:
        """Check if no errors."""
        return len(self.errors) == 0

    def summary(self) -> str:
        """Get summary string."""
        return (f"Passed: {len(self.passed)}, "
                f"Warnings: {len(self.warnings)}, "
                f"Errors: {len(self.errors)}")

    def __repr__(self):
        lines = [self.summary()]
        if self.errors:
            lines.append("Errors:")
            for err in self.errors:
                lines.append(f"  - {err}")
        if self.warnings:
            lines.append("Warnings:")
            for warn in self.warnings:
                lines.append(f"  - {warn}")
        return "\n".join(lines)


def check_route(route_result: RouteResult, graph: TimeSliceGraph,
                src: str, dst: str, hop_cap: int) -> SanityCheckResult:
    """
    Run sanity checks on a route result.

    Args:
        route_result: Route result to validate
        graph: Time-slice graph used for routing
        src: Expected source
        dst: Expected destination
        hop_cap: Maximum allowed hops

    Returns:
        SanityCheckResult with validation details
    """
    result = SanityCheckResult()

    # If routing failed, only check failure reason
    if not route_result.success:
        if route_result.failure_reason:
            result.add_pass("Failure reason provided")
        else:
            result.add_warning("Routing failed but no failure reason given")
        return result

    # Check 1: Path starts at src and ends at dst
    if route_result.path[0] != src:
        result.add_error(f"Path does not start at source: expected {src}, got {route_result.path[0]}")
    else:
        result.add_pass("Path starts at source")

    if route_result.path[-1] != dst:
        result.add_error(f"Path does not end at destination: expected {dst}, got {route_result.path[-1]}")
    else:
        result.add_pass("Path ends at destination")

    # Check 2: All edges exist in graph
    for i in range(len(route_result.path) - 1):
        u = route_result.path[i]
        v = route_result.path[i + 1]
        if (u, v) not in graph.edges:
            result.add_error(f"Edge ({u}, {v}) does not exist in graph")
        else:
            result.add_pass(f"Edge ({u}, {v}) exists")

    # Check 3: Processing happened exactly once
    if route_result.proc_node is None:
        result.add_error("No processing node specified (processing must happen exactly once)")
    else:
        result.add_pass("Processing node specified")

        # Count processing events in hop data
        if len(route_result.hop_data) > 0 and 'is_proc_node' in route_result.hop_data.columns:
            proc_count = route_result.hop_data['is_proc_node'].sum()
            if proc_count != 1:
                result.add_error(f"Processing occurred {proc_count} times (expected exactly 1)")
            else:
                result.add_pass("Processing occurred exactly once")

    # Check 4: Processing node is on path
    if route_result.proc_node is not None:
        if route_result.proc_node not in route_result.path:
            result.add_error(f"Processing node {route_result.proc_node} is not on path")
        else:
            result.add_pass("Processing node is on path")

    # Check 5: Processing node is not source
    if route_result.proc_node == src:
        result.add_error(f"Processing occurred at source {src} (not allowed)")
    else:
        result.add_pass("Processing did not occur at source")

    # Check 6: No cycles in path
    if len(route_result.path) != len(set(route_result.path)):
        result.add_error("Path contains cycles (duplicate nodes)")
    else:
        result.add_pass("No cycles in path")

    # Check 7: Hop cap respected
    hop_count = len(route_result.path) - 1
    if hop_count > hop_cap:
        result.add_error(f"Hop count {hop_count} exceeds cap {hop_cap}")
    else:
        result.add_pass(f"Hop count {hop_count} within cap {hop_cap}")

    # Check 8: Time breakdown consistency
    time_sum = route_result.total_comm_delay + route_result.total_proc_delay
    if abs(time_sum - route_result.total_time) > 1e-6:
        result.add_error(f"Time breakdown inconsistent: comm({route_result.total_comm_delay:.6f}) + "
                        f"proc({route_result.total_proc_delay:.6f}) != "
                        f"total({route_result.total_time:.6f})")
    else:
        result.add_pass("Time breakdown consistent")

    # Check 9: All delays are non-negative
    if route_result.total_comm_delay < 0:
        result.add_error(f"Negative comm delay: {route_result.total_comm_delay}")
    else:
        result.add_pass("Communication delay non-negative")

    if route_result.total_proc_delay < 0:
        result.add_error(f"Negative proc delay: {route_result.total_proc_delay}")
    else:
        result.add_pass("Processing delay non-negative")

    # Check 10: Master node is first hop (if path has multiple hops)
    if len(route_result.path) > 1:
        expected_master = route_result.path[1]
        if route_result.master_node != expected_master:
            result.add_warning(f"Master node mismatch: expected {expected_master}, got {route_result.master_node}")
        else:
            result.add_pass("Master node is first hop")

    # Check 11: Processing node health warning
    if route_result.proc_node is not None:
        proc_node_feat = graph.get_node_features(route_result.proc_node)
        if proc_node_feat and proc_node_feat.health_bad == 1:
            # Check if there's an alternative with better health
            result.add_warning(f"Processing node {route_result.proc_node} has health_bad=1 "
                             f"(may want to verify no healthier alternative exists)")

    return result


def check_route_batch(route_results: List[RouteResult], graphs: List[TimeSliceGraph],
                     sources: List[str], destinations: List[str],
                     hop_cap: int) -> Dict[str, Any]:
    """
    Run sanity checks on multiple routes.

    Args:
        route_results: List of route results
        graphs: List of corresponding graphs
        sources: List of source nodes
        destinations: List of destination nodes
        hop_cap: Maximum allowed hops

    Returns:
        Dictionary with aggregate statistics
    """
    total = len(route_results)
    valid_count = 0
    warning_count = 0
    error_count = 0

    all_errors = []
    all_warnings = []

    for i, (route, graph, src, dst) in enumerate(zip(route_results, graphs, sources, destinations)):
        check_result = check_route(route, graph, src, dst, hop_cap)

        if check_result.is_valid():
            valid_count += 1

        if check_result.warnings:
            warning_count += 1
            all_warnings.extend(check_result.warnings)

        if check_result.errors:
            error_count += 1
            all_errors.extend(check_result.errors)

    return {
        'total_routes': total,
        'valid_routes': valid_count,
        'routes_with_warnings': warning_count,
        'routes_with_errors': error_count,
        'validation_rate': valid_count / total if total > 0 else 0,
        'all_errors': all_errors,
        'all_warnings': all_warnings
    }


def validate_and_report(route_result: RouteResult, graph: TimeSliceGraph,
                       src: str, dst: str, hop_cap: int) -> bool:
    """
    Validate route and log results.

    Args:
        route_result: Route result to validate
        graph: Time-slice graph
        src: Source
        dst: Destination
        hop_cap: Hop cap

    Returns:
        True if valid (no errors)
    """
    check_result = check_route(route_result, graph, src, dst, hop_cap)

    logger.info(f"Route validation: {check_result.summary()}")

    if check_result.errors:
        logger.error("Validation errors:")
        for err in check_result.errors:
            logger.error(f"  - {err}")

    if check_result.warnings:
        logger.warning("Validation warnings:")
        for warn in check_result.warnings:
            logger.warning(f"  - {warn}")

    return check_result.is_valid()
