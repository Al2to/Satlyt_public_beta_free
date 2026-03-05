"""
Baseline algorithms for next-hop candidate selection.
"""
import pandas as pd
import numpy as np
from typing import Optional
import logging

from .config import (
    DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, DEFAULT_KAPPA,
    DEFAULT_NONPROGRESS_PENALTY
)
from .feature_engineering import add_derived_features

logger = logging.getLogger(__name__)


def progress_greedy(group: pd.DataFrame) -> pd.Series:
    """
    Communication-optimized selector: minimize communication delay.
    """
    if len(group) == 0:
        raise ValueError("Empty candidate group")

    if 'delay_s' not in group.columns:
        raise ValueError("delay_s column required for comms-optimized routing")

    min_delay = group['delay_s'].min()
    delay_candidates = group[group['delay_s'] == min_delay]

    if len(delay_candidates) > 1:
        best_idx = delay_candidates['cand_to_dst_km'].idxmin()
    else:
        best_idx = delay_candidates.index[0]

    return group.loc[best_idx]


def progress_compute(
    group: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    gamma: float = DEFAULT_GAMMA,
    kappa: float = DEFAULT_KAPPA,
    nonprogress_penalty: float = DEFAULT_NONPROGRESS_PENALTY
) -> pd.Series:
    """
    Select candidate by minimizing weighted cost function:
        cost = α*cand_to_dst_km + β*cand_cpu_load + γ*cand_compute_queue + κ*cand_health_bad
               + nonprogress_penalty (if no progress)

    Args:
        group: DataFrame of candidates for a single (src, dst) pair
        alpha: Weight for distance to destination
        beta: Weight for CPU load
        gamma: Weight for compute queue
        kappa: Weight for health penalty
        nonprogress_penalty: Penalty for non-progress candidates

    Returns:
        Selected candidate row
    """
    if len(group) == 0:
        raise ValueError("Empty candidate group")

    # Ensure derived features exist
    if 'delta_dst_km' not in group.columns:
        group = add_derived_features(group)

    dist_min = group['cand_to_dst_km'].min()
    dist_range = max(group['cand_to_dst_km'].max() - dist_min, 1e-6)
    queue_min = group['cand_compute_queue'].min()
    queue_range = max(group['cand_compute_queue'].max() - queue_min, 1e-6)

    distance_norm = (group['cand_to_dst_km'] - dist_min) / dist_range
    cpu_norm = group['cand_cpu_load'].clip(0.0, 1.0)
    queue_norm = (group['cand_compute_queue'] - queue_min) / queue_range
    health_norm = group['cand_health_bad'].clip(0, 1)

    cost = (
        beta * cpu_norm +
        gamma * queue_norm +
        kappa * health_norm
    ) + 0.1 * alpha * distance_norm

    # Add penalty for non-progress
    non_progress_mask = group['delta_dst_km'] <= 0
    cost = cost + non_progress_mask * nonprogress_penalty

    # Select minimum cost
    best_idx = cost.idxmin()

    return group.loc[best_idx]


class BaselineSelector:
    """
    Wrapper class for baseline selection algorithms.
    """

    def __init__(self, algorithm: str = "progress_greedy", **kwargs):
        """
        Initialize baseline selector.

        Args:
            algorithm: Algorithm name ('progress_greedy' or 'progress_compute')
            **kwargs: Algorithm-specific parameters
        """
        self.algorithm = algorithm
        self.params = kwargs

        if algorithm in ("progress_greedy", "comms_optimized"):
            self.select_fn = progress_greedy
        elif algorithm in ("progress_compute", "cpu_optimized"):
            self.select_fn = lambda group: progress_compute(group, **self.params)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        logger.info(f"Initialized {algorithm} baseline with params: {self.params}")

    def select_candidate(self, group: pd.DataFrame, **kwargs) -> pd.Series:
        """
        Select best candidate from group.

        Args:
            group: DataFrame of candidates

        Returns:
            Selected candidate row
        """
        return self.select_fn(group)

    def predict_batch(self, df: pd.DataFrame, group_cols: list = None) -> pd.DataFrame:
        """
        Apply selection to all groups in DataFrame.

        Args:
            df: DataFrame with multiple decision groups
            group_cols: Columns defining groups (default: ['episode', 'tick_idx', 'src', 'dst'])

        Returns:
            DataFrame of selected candidates
        """
        if group_cols is None:
            group_cols = ['episode', 'tick_idx', 'src', 'dst']

        # Ensure derived features
        df = add_derived_features(df)

        # Apply selection to each group
        selected = df.groupby(group_cols, group_keys=False).apply(
            lambda g: self.select_fn(g)
        )

        return selected.reset_index(drop=True)


def evaluate_baseline(df: pd.DataFrame, algorithm: str = "progress_greedy", **kwargs) -> dict:
    """
    Evaluate baseline algorithm on labeled data.

    Args:
        df: Labeled DataFrame
        algorithm: Algorithm name
        **kwargs: Algorithm parameters

    Returns:
        Dictionary with evaluation metrics
    """
    logger.info(f"Evaluating {algorithm}")

    selector = BaselineSelector(algorithm, **kwargs)

    # Ensure derived features
    df = add_derived_features(df)

    # Group by decision context
    groups = df.groupby(['episode', 'tick_idx', 'src', 'dst'])

    total_groups = len(groups)
    correct = 0
    progress_count = 0
    total_decisions = 0

    for _, group in groups:
        if len(group) == 0:
            continue

        total_decisions += 1

        # Select candidate
        selected = selector.select_candidate(group)

        # Check if matches ground truth label
        if selected['label'] == 1:
            correct += 1

        # Check if makes progress
        if selected['delta_dst_km'] > 0:
            progress_count += 1

    metrics = {
        "algorithm": algorithm,
        "total_decisions": total_decisions,
        "accuracy": correct / total_decisions if total_decisions > 0 else 0,
        "progress_rate": progress_count / total_decisions if total_decisions > 0 else 0,
    }

    logger.info(f"Results: accuracy={metrics['accuracy']:.2%}, "
                f"progress_rate={metrics['progress_rate']:.2%}")

    return metrics
