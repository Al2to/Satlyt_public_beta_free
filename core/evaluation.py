"""
Evaluation metrics and reporting for routing algorithms.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List
import json
from pathlib import Path
import logging

from .config import EVAL_REPORT_PATH

logger = logging.getLogger(__name__)


def evaluate_ranking_accuracy(df: pd.DataFrame, predictions: np.ndarray) -> Dict[str, float]:
    """
    Evaluate ranking/selection accuracy.

    Args:
        df: DataFrame with 'label' column
        predictions: Predicted scores or labels

    Returns:
        Dictionary of metrics
    """
    # Group-wise top-1 accuracy
    df = df.copy()
    df['prediction'] = predictions

    groups = df.groupby(['episode', 'tick_idx', 'src', 'dst'])

    correct = 0
    total = 0

    for _, group in groups:
        if len(group) == 0:
            continue

        total += 1

        # Select top-scored candidate
        best_idx = group['prediction'].idxmax()
        if group.loc[best_idx, 'label'] == 1:
            correct += 1

    accuracy = correct / total if total > 0 else 0

    # Overall metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    binary_preds = (predictions > 0.5).astype(int) if predictions.max() <= 1 else (predictions > predictions.mean()).astype(int)

    metrics = {
        'top1_accuracy': accuracy,
        'binary_accuracy': float(accuracy_score(df['label'], binary_preds)),
        'precision': float(precision_score(df['label'], binary_preds, zero_division=0)),
        'recall': float(recall_score(df['label'], binary_preds, zero_division=0)),
        'f1': float(f1_score(df['label'], binary_preds, zero_division=0)),
    }

    return metrics


def evaluate_routes(route_results: List, ground_truth: pd.DataFrame = None) -> Dict[str, Any]:
    """
    Evaluate multiple route results.

    Args:
        route_results: List of RouteResult objects
        ground_truth: Optional ground truth data

    Returns:
        Dictionary of evaluation metrics
    """
    total_routes = len(route_results)
    successful_routes = sum(1 for r in route_results if r.success)

    metrics = {
        'total_routes': total_routes,
        'successful_routes': successful_routes,
        'success_rate': successful_routes / total_routes if total_routes > 0 else 0,
    }

    # Aggregate metrics from successful routes
    if successful_routes > 0:
        successful = [r for r in route_results if r.success]

        hop_counts = [len(r.path) - 1 for r in successful]
        metrics['avg_hop_count'] = float(np.mean(hop_counts))
        metrics['median_hop_count'] = float(np.median(hop_counts))
        metrics['max_hop_count'] = int(np.max(hop_counts))

        # Compute aggregates for each route
        aggregates_list = [r.get_aggregates() for r in successful]

        if aggregates_list:
            metrics['avg_total_delay_s'] = float(np.mean([a['total_delay_s'] for a in aggregates_list]))
            metrics['avg_min_snr_dB'] = float(np.mean([a['min_snr_dB'] for a in aggregates_list]))
            metrics['avg_max_cpu_load'] = float(np.mean([a['max_cpu_load'] for a in aggregates_list]))
            metrics['routes_with_health_bad'] = sum(1 for a in aggregates_list if a['any_health_bad'])
            metrics['avg_progress_hops'] = float(np.mean([a['progress_hops'] for a in aggregates_list]))

    return metrics


def save_eval_report(report: Dict[str, Any], output_path: Path = EVAL_REPORT_PATH) -> None:
    """
    Save evaluation report to JSON.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    logger.info(f"Evaluation report saved to {output_path}")


def load_eval_report(input_path: Path = EVAL_REPORT_PATH) -> Dict[str, Any]:
    """
    Load evaluation report from JSON.
    """
    with open(input_path, 'r') as f:
        report = json.load(f)

    return report


def compare_algorithms(results_dict: Dict[str, List]) -> pd.DataFrame:
    """
    Compare multiple algorithms side-by-side.

    Args:
        results_dict: Dictionary mapping algorithm name to list of RouteResults

    Returns:
        DataFrame with comparison metrics
    """
    comparison = []

    for algo_name, route_results in results_dict.items():
        metrics = evaluate_routes(route_results)
        metrics['algorithm'] = algo_name
        comparison.append(metrics)

    df = pd.DataFrame(comparison)

    # Reorder columns
    cols = ['algorithm', 'success_rate', 'avg_hop_count', 'avg_total_delay_s',
            'avg_max_cpu_load', 'avg_progress_hops']
    cols = [c for c in cols if c in df.columns]
    other_cols = [c for c in df.columns if c not in cols]

    return df[cols + other_cols]
