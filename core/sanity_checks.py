"""
Sanity checks for route validation.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any
import logging

from .router import RouteResult

logger = logging.getLogger(__name__)


class SanityCheckResult:
    """
    Result of sanity checks on a route.
    """

    def __init__(self):
        self.passed = True
        self.failures = []
        self.warnings = []

    def add_failure(self, message: str):
        """Add a failure (route is invalid)."""
        self.failures.append(message)
        self.passed = False

    def add_warning(self, message: str):
        """Add a warning (route works but suboptimal)."""
        self.warnings.append(message)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'passed': self.passed,
            'failures': self.failures,
            'warnings': self.warnings,
            'num_failures': len(self.failures),
            'num_warnings': len(self.warnings)
        }

    def __repr__(self):
        status = "PASS" if self.passed else "FAIL"
        return f"SanityCheck({status}, {len(self.failures)} failures, {len(self.warnings)} warnings)"


def check_route(route_result: RouteResult, tick_df: pd.DataFrame = None,
                constant_columns: List[str] = None) -> SanityCheckResult:
    """
    Run comprehensive sanity checks on a route.

    Args:
        route_result: Route result to check
        tick_df: Optional full tick DataFrame for alternative analysis
        constant_columns: List of columns that are constant (for warnings)

    Returns:
        SanityCheckResult
    """
    result = SanityCheckResult()

    # Check 1: Route success
    if not route_result.success:
        result.add_failure(f"Routing failed: {route_result.failure_reason}")
        return result  # No point checking further if route failed

    # Check 2: Cycle detection (redundant with router, but double-check)
    if len(route_result.path) != len(set(route_result.path)):
        result.add_failure("Cycle detected in path")

    # Check 3: Hop count
    hop_count = len(route_result.path) - 1
    if hop_count > 20:  # Reasonable upper bound
        result.add_warning(f"Very high hop count: {hop_count}")

    # Check 4: Hop data consistency
    if route_result.hop_data is None or len(route_result.hop_data) == 0:
        result.add_failure("No hop data available")
        return result

    # Check 5: Health warnings
    check_health_choices(route_result, result)

    # Check 6: Progress warnings
    check_progress_choices(route_result, result)

    # Check 7: Dominated choices
    check_dominated_choices(route_result, result, tick_df)

    # Check 8: Constant columns notification
    if constant_columns:
        result.add_warning(
            f"Note: {len(constant_columns)} constant columns detected: {constant_columns}. "
            "These do not provide learning signal."
        )

    # Check 9: Data quality
    check_data_quality(route_result, result)

    return result


def check_health_choices(route_result: RouteResult, result: SanityCheckResult):
    """
    Check if unhealthy hops were chosen when healthy alternatives existed.
    """
    hop_data = route_result.hop_data

    unhealthy_hops = hop_data[hop_data['cand_health_bad'] == 1]

    if len(unhealthy_hops) > 0:
        result.add_warning(
            f"{len(unhealthy_hops)} hops used unhealthy candidates (health_bad=1). "
            "Consider checking if healthy-progress alternatives existed."
        )


def check_progress_choices(route_result: RouteResult, result: SanityCheckResult):
    """
    Check if non-progress hops were chosen.
    """
    hop_data = route_result.hop_data

    # Ensure delta_dst_km exists
    if 'delta_dst_km' not in hop_data.columns:
        return

    nonprogress_hops = hop_data[hop_data['delta_dst_km'] <= 0]

    if len(nonprogress_hops) > 0:
        result.add_warning(
            f"{len(nonprogress_hops)} hops made no progress or moved away from destination. "
            "This may indicate limited connectivity or fallback routing."
        )

    # Check total progress
    total_progress = hop_data['delta_dst_km'].sum()
    if total_progress < 0:
        result.add_warning(
            f"Net negative progress: {total_progress:.1f} km. "
            "Route moved farther from destination overall."
        )


def check_dominated_choices(route_result: RouteResult, result: SanityCheckResult,
                           tick_df: pd.DataFrame = None):
    """
    Check if any hop choice was dominated by an alternative.
    A choice is dominated if another candidate exists with:
    - Better (or equal) distance to destination
    - Better (or equal) CPU load
    - Better (or equal) compute queue
    - Better (or equal) health status
    """
    if tick_df is None:
        return  # Cannot check without full context

    hop_data = route_result.hop_data

    dominated_count = 0

    for idx, hop in hop_data.iterrows():
        # Find all candidates for this decision
        alternatives = tick_df[
            (tick_df['src'] == hop['src']) &
            (tick_df['dst'] == hop['dst']) &
            (tick_df['candidate'] != hop['candidate'])
        ]

        if len(alternatives) == 0:
            continue

        # Check if any alternative dominates this choice
        for _, alt in alternatives.iterrows():
            is_dominated = (
                alt['cand_to_dst_km'] <= hop['cand_to_dst_km'] and
                alt['cand_cpu_load'] <= hop['cand_cpu_load'] and
                alt['cand_compute_queue'] <= hop['cand_compute_queue'] and
                alt['cand_health_bad'] <= hop['cand_health_bad'] and
                (
                    alt['cand_to_dst_km'] < hop['cand_to_dst_km'] or
                    alt['cand_cpu_load'] < hop['cand_cpu_load'] or
                    alt['cand_compute_queue'] < hop['cand_compute_queue'] or
                    alt['cand_health_bad'] < hop['cand_health_bad']
                )
            )

            if is_dominated:
                dominated_count += 1
                result.add_warning(
                    f"Hop {idx}: Choice {hop['candidate']} dominated by {alt['candidate']} "
                    f"(dist: {alt['cand_to_dst_km']:.1f} vs {hop['cand_to_dst_km']:.1f}, "
                    f"cpu: {alt['cand_cpu_load']:.2f} vs {hop['cand_cpu_load']:.2f})"
                )
                break  # One dominating alternative is enough


def check_data_quality(route_result: RouteResult, result: SanityCheckResult):
    """
    Check for data quality issues in hop data.
    """
    hop_data = route_result.hop_data

    # Check for NaN values
    nan_cols = hop_data.columns[hop_data.isna().any()].tolist()
    if nan_cols:
        result.add_warning(f"NaN values found in columns: {nan_cols}")

    # Check for inf values
    numeric_cols = hop_data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if np.isinf(hop_data[col]).any():
            result.add_warning(f"Inf values found in column: {col}")

    # Check for negative distances (should not happen)
    if 'cand_to_dst_km' in hop_data.columns:
        if (hop_data['cand_to_dst_km'] < 0).any():
            result.add_failure("Negative distance to destination found")


def batch_check_routes(route_results: List[RouteResult], **kwargs) -> pd.DataFrame:
    """
    Run sanity checks on multiple routes and return summary.

    Args:
        route_results: List of RouteResult objects
        **kwargs: Additional arguments for check_route

    Returns:
        DataFrame with check results
    """
    records = []

    for i, route_result in enumerate(route_results):
        check_result = check_route(route_result, **kwargs)

        record = {
            'route_idx': i,
            'success': route_result.success,
            'passed_checks': check_result.passed,
            'num_failures': len(check_result.failures),
            'num_warnings': len(check_result.warnings),
            'failures': '; '.join(check_result.failures) if check_result.failures else '',
            'warnings': '; '.join(check_result.warnings) if check_result.warnings else '',
        }
        records.append(record)

    return pd.DataFrame(records)
