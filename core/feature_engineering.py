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

from .config import NUMERIC_FEATURES, SCALER_PATH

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

    # Progress metric: positive means candidate is closer to destination
    df['delta_dst_km'] = df['self_to_dst_km'] - df['cand_to_dst_km']

    # Progress flag
    df['progress_flag'] = (df['delta_dst_km'] > 0).astype(np.int8)

    # Relative resource metrics
    df['cpu_load_diff'] = df['cand_cpu_load'] - df['self_cpu_load']
    df['queue_diff'] = df['cand_compute_queue'] - df['self_compute_queue']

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
