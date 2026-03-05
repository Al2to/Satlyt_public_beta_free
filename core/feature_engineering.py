"""
Feature engineering and normalization for candidate ranking.
"""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import Optional, List
from sklearn.preprocessing import StandardScaler
import logging

from .config import NUMERIC_FEATURES, NUMERIC_FEATURES_EXTENDED, SCALER_PATH

logger = logging.getLogger(__name__)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features to the dataset.

    Args:
        df: Input DataFrame

    Returns:
        DataFrame with additional derived features
    """
    df = df.copy()

    # --- Original derived features ---
    # Progress metric: positive means candidate is closer to destination
    df['delta_dst_km'] = df['self_to_dst_km'] - df['cand_to_dst_km']

    # Progress flag
    df['progress_flag'] = (df['delta_dst_km'] > 0).astype(np.int8)

    # Relative resource metrics
    df['cpu_load_diff'] = df['cand_cpu_load'] - df['self_cpu_load']
    df['queue_diff'] = df['cand_compute_queue'] - df['self_compute_queue']

    # --- Phase 1: Advanced derived features ---

    # 1. SNR-weighted distance: combines link quality with proximity
    snr_linear = 10.0 ** (df['snr_dB'].clip(lower=-20, upper=60) / 10.0)
    df['snr_weighted_dist'] = df['cand_to_dst_km'] / snr_linear.clip(lower=1e-6)

    # 2. Resource efficiency score: composite health indicator
    df['resource_efficiency'] = (
        (1.0 - df['cand_cpu_load'].clip(0, 1))
        * (1.0 - df['cand_health_bad'].clip(0, 1))
        * (1.0 / (1.0 + df['cand_compute_queue'].clip(lower=0)))
    )

    # 3. Link urgency: ratio of time-to-next-downlink to delay
    df['link_urgency'] = df['delay_s'] / df['time_to_next_down_s'].clip(lower=1e-3)

    # 4. Hop distance ratio: how far this hop covers relative to remaining distance
    if 'src_to_cand_km' in df.columns:
        df['hop_distance_ratio'] = df['src_to_cand_km'] / df['cand_to_dst_km'].clip(lower=1e-3)
    else:
        df['hop_distance_ratio'] = 0.0

    return df


def add_temporal_features(df: pd.DataFrame, ema_alpha: float = 0.3) -> pd.DataFrame:
    """
    Add temporal features that require multi-tick context.
    This function should be called on an episode-level DataFrame
    (i.e., containing multiple tick_idx values) for meaningful results.

    Args:
        df: Episode-level DataFrame sorted by tick_idx
        ema_alpha: Smoothing factor for EMA (higher = more weight on recent)

    Returns:
        DataFrame with temporal features added
    """
    df = df.copy()

    if 'tick_idx' not in df.columns:
        logger.warning("No tick_idx column found; skipping temporal features.")
        return df

    # Sort to ensure temporal ordering
    df = df.sort_values(['episode', 'candidate', 'tick_idx']).reset_index(drop=True)

    group_cols = ['episode', 'candidate']

    # 1. Distance velocity: d(cand_to_dst_km) / d(tick_idx)
    df['dst_velocity'] = df.groupby(group_cols)['cand_to_dst_km'].diff().fillna(0.0)

    # 2. EMA of candidate CPU load (smoothed trend)
    df['cand_cpu_ema'] = (
        df.groupby(group_cols)['cand_cpu_load']
        .transform(lambda s: s.ewm(alpha=ema_alpha, adjust=False).mean())
    )

    # 3. EMA of candidate compute queue
    df['cand_queue_ema'] = (
        df.groupby(group_cols)['cand_compute_queue']
        .transform(lambda s: s.ewm(alpha=ema_alpha, adjust=False).mean())
    )

    # 4. Queue acceleration: how fast the queue is changing
    df['queue_accel'] = df.groupby(group_cols)['cand_compute_queue'].diff().fillna(0.0)

    return df


def add_neighborhood_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add neighborhood-aggregate features per tick.
    Computes average load and queue across all candidates reachable
    from the same source node at the same tick.

    Args:
        df: DataFrame with tick_idx, episode, src columns

    Returns:
        DataFrame with neighborhood features
    """
    df = df.copy()

    if 'tick_idx' not in df.columns or 'src' not in df.columns:
        logger.warning("Missing tick_idx or src column; skipping neighborhood features.")
        return df

    group_cols = ['episode', 'tick_idx', 'src']

    # Neighborhood mean CPU load (all candidates visible from src at this tick)
    df['nbr_avg_cpu'] = df.groupby(group_cols)['cand_cpu_load'].transform('mean')
    df['nbr_avg_queue'] = df.groupby(group_cols)['cand_compute_queue'].transform('mean')
    df['nbr_count'] = df.groupby(group_cols)['candidate'].transform('count')

    # How candidate compares to its neighborhood
    df['cpu_vs_nbr'] = df['cand_cpu_load'] - df['nbr_avg_cpu']
    df['queue_vs_nbr'] = df['cand_compute_queue'] - df['nbr_avg_queue']

    return df


def extract_features(df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Extract feature matrix for model training/inference.

    Args:
        df: Input DataFrame with all columns
        feature_cols: List of feature columns to use (default: NUMERIC_FEATURES)

    Returns:
        DataFrame with only feature columns
    """
    if feature_cols is None:
        feature_cols = NUMERIC_FEATURES

    # Ensure derived features exist
    if 'delta_dst_km' not in df.columns:
        df = add_derived_features(df)

    # Select feature columns
    X = df[feature_cols].copy()

    return X


class FeatureScaler:
    """
    Wrapper around StandardScaler with save/load functionality.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_cols = None
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> 'FeatureScaler':
        """
        Fit scaler on training data.

        Args:
            df: Training DataFrame
            feature_cols: Feature columns to normalize

        Returns:
            Self for chaining
        """
        if feature_cols is None:
            feature_cols = NUMERIC_FEATURES

        self.feature_cols = feature_cols

        # Extract features
        X = extract_features(df, feature_cols)

        # Fit scaler
        self.scaler.fit(X)
        self.is_fitted = True

        logger.info(f"Fitted scaler on {len(X):,} samples with {len(feature_cols)} features")
        logger.info(f"Feature means: {self.scaler.mean_[:5]}")
        logger.info(f"Feature stds: {self.scaler.scale_[:5]}")

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform features using fitted scaler.

        Args:
            df: Input DataFrame

        Returns:
            Normalized feature array
        """
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted. Call fit() first.")

        # Extract features
        X = extract_features(df, self.feature_cols)

        # Transform
        X_scaled = self.scaler.transform(X)

        return X_scaled

    def fit_transform(self, df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> np.ndarray:
        """
        Fit scaler and transform in one step.

        Args:
            df: Training DataFrame
            feature_cols: Feature columns to normalize

        Returns:
            Normalized feature array
        """
        self.fit(df, feature_cols)
        return self.transform(df)

    def save(self, output_path: Path = SCALER_PATH) -> None:
        """
        Save scaler to pickle file.

        Args:
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'feature_cols': self.feature_cols,
                'is_fitted': self.is_fitted
            }, f)

        logger.info(f"Scaler saved to {output_path}")

    @classmethod
    def load(cls, input_path: Path = SCALER_PATH) -> 'FeatureScaler':
        """
        Load scaler from pickle file.

        Args:
            input_path: Input file path

        Returns:
            Loaded FeatureScaler instance
        """
        with open(input_path, 'rb') as f:
            data = pickle.load(f)

        instance = cls()
        instance.scaler = data['scaler']
        instance.feature_cols = data['feature_cols']
        instance.is_fitted = data['is_fitted']

        logger.info(f"Scaler loaded from {input_path}")

        return instance


def prepare_training_data(df: pd.DataFrame, scaler: Optional[FeatureScaler] = None,
                         fit_scaler: bool = False) -> tuple:
    """
    Prepare features and labels for training.

    Args:
        df: Input DataFrame
        scaler: Optional pre-fitted scaler
        fit_scaler: Whether to fit the scaler (only for training set)

    Returns:
        Tuple of (X_scaled, y, scaler)
    """
    # Add derived features
    df = add_derived_features(df)

    # Extract labels
    y = df['label'].values

    # Initialize scaler if needed
    if scaler is None:
        scaler = FeatureScaler()

    # Fit and transform or just transform
    if fit_scaler:
        X_scaled = scaler.fit_transform(df)
    else:
        X_scaled = scaler.transform(df)

    return X_scaled, y, scaler
