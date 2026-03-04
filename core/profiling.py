"""
Dataset profiling and label verification.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any
import logging

from .config import PROFILE_PATH, REQUIRED_COLUMNS

logger = logging.getLogger(__name__)


def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate comprehensive dataset profile.

    Args:
        df: Full dataset or representative sample

    Returns:
        Dictionary with profile statistics
    """
    logger.info("Profiling dataset")

    profile = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "memory_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
    }

    # Episode statistics
    profile["num_episodes"] = df['episode'].nunique()
    profile["episodes"] = sorted(df['episode'].unique().tolist())

    # Tick statistics
    profile["num_ticks_total"] = df['tick_idx'].nunique()
    profile["tick_range"] = {
        "min": int(df['tick_idx'].min()),
        "max": int(df['tick_idx'].max())
    }

    # Satellite statistics
    sats = set()
    sats.update(df['src'].unique())
    sats.update(df['dst'].unique())
    sats.update(df['candidate'].unique())
    profile["num_satellites"] = len(sats)
    profile["satellites"] = sorted(sats)

    # Detect constant columns
    constant_cols = []
    for col in REQUIRED_COLUMNS:
        if col in df.columns:
            if df[col].nunique() == 1:
                constant_cols.append({
                    "column": col,
                    "value": df[col].iloc[0]
                })

    profile["constant_columns"] = constant_cols

    # Label statistics
    label_stats = {
        "total": len(df),
        "positive": int((df['label'] == 1).sum()),
        "negative": int((df['label'] == 0).sum()),
        "positive_rate": float((df['label'] == 1).mean())
    }
    profile["label_stats"] = label_stats

    # Verify label rule
    label_verification = verify_label_rule(df)
    profile["label_verification"] = label_verification

    logger.info(f"Profile complete: {profile['total_rows']:,} rows, "
                f"{profile['num_episodes']} episodes, "
                f"{profile['num_satellites']} satellites")

    return profile


def verify_label_rule(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Empirically verify what the 'label' column means.

    Tests several hypotheses:
    1. label == 1 iff candidate makes progress (cand_to_dst_km < self_to_dst_km)
    2. label == 1 iff candidate has best distance
    3. Correlation with health flags
    4. Correlation with resource metrics

    Args:
        df: Dataset with label column

    Returns:
        Dictionary with verification results
    """
    logger.info("Verifying label rule")

    results = {}

    # Add derived feature
    df = df.copy()
    df['delta_dst_km'] = df['self_to_dst_km'] - df['cand_to_dst_km']
    df['makes_progress'] = (df['delta_dst_km'] > 0).astype(int)

    # Hypothesis 1: Progress rule
    progress_match = (df['label'] == df['makes_progress']).mean()
    results["progress_match_rate"] = float(progress_match)

    # Check correlation with progress amount
    progress_corr = df[['label', 'delta_dst_km']].corr().iloc[0, 1]
    results["progress_correlation"] = float(progress_corr)

    # Hypothesis 2: Best candidate rule (within each decision group)
    # Group by (episode, tick_idx, src, dst) and check if label==1 for min cand_to_dst_km
    df['group_id'] = df['episode'].astype(str) + '_' + df['tick_idx'].astype(str) + '_' + df['src'] + '_' + df['dst']

    best_matches = []
    for _, group in df.groupby('group_id'):
        if len(group) > 1:
            best_idx = group['cand_to_dst_km'].idxmin()
            is_best = (group.index == best_idx).astype(int)
            match_rate = (group['label'] == is_best).mean()
            best_matches.append(match_rate)

    if best_matches:
        results["best_candidate_match_rate"] = float(np.mean(best_matches))
    else:
        results["best_candidate_match_rate"] = None

    # Hypothesis 3: Health-based rule
    health_corr = df[['label', 'cand_health_bad']].corr().iloc[0, 1]
    results["health_correlation"] = float(health_corr)

    # Hypothesis 4: Resource-based correlations
    results["resource_correlations"] = {
        "cpu_load": float(df[['label', 'cand_cpu_load']].corr().iloc[0, 1]),
        "compute_queue": float(df[['label', 'cand_compute_queue']].corr().iloc[0, 1]),
        "service_rate": float(df[['label', 'cand_service_rate']].corr().iloc[0, 1]),
    }

    # Summary interpretation
    if progress_match > 0.95:
        results["interpretation"] = "Label indicates PROGRESS: candidate is closer to destination than current node"
    elif progress_match < 0.05:
        results["interpretation"] = "Label indicates NON-PROGRESS: candidate is farther from destination"
    elif results.get("best_candidate_match_rate", 0) > 0.9:
        results["interpretation"] = "Label indicates BEST CANDIDATE: optimal choice within each decision group"
    else:
        results["interpretation"] = (
            f"Label rule unclear. Progress match: {progress_match:.2%}, "
            f"Health correlation: {health_corr:.3f}"
        )

    logger.info(f"Label verification: {results['interpretation']}")

    return results


def _convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy_types(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def save_profile(profile: Dict[str, Any], output_path: Path = PROFILE_PATH) -> None:
    """
    Save profile to JSON file.

    Args:
        profile: Profile dictionary
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert numpy types to native Python types
    profile_clean = _convert_numpy_types(profile)

    with open(output_path, 'w') as f:
        json.dump(profile_clean, f, indent=2)

    logger.info(f"Profile saved to {output_path}")


def load_profile(input_path: Path = PROFILE_PATH) -> Dict[str, Any]:
    """
    Load profile from JSON file.

    Args:
        input_path: Input file path

    Returns:
        Profile dictionary
    """
    with open(input_path, 'r') as f:
        profile = json.load(f)

    return profile
