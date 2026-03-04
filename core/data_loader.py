"""
Data loading with Parquet caching for efficient access.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional
import logging

from .config import REQUIRED_COLUMNS, CACHE_DIR

logger = logging.getLogger(__name__)


def load_raw_gz(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """
    Load raw gzipped CSV with optimized dtypes.

    Args:
        path: Path to .csv.gz file
        nrows: Optional row limit for testing

    Returns:
        DataFrame with correct dtypes
    """
    logger.info(f"Loading raw data from {path}")

    # Define dtype hints for efficient loading
    # Note: Using float32 for potentially nullable columns, will convert to int8 after loading
    dtype_hints = {
        "episode": "int32",
        "tick_idx": "int32",
        "src": "str",
        "dst": "str",
        "candidate": "str",
        "label": "float32",  # May have NaN
        "self_to_dst_km": "float32",
        "cand_to_dst_km": "float32",
        "delay_s": "float32",
        "snr_dB": "float32",
        "time_to_next_down_s": "float32",
        "self_cpu_load": "float32",
        "self_compute_queue": "float32",
        "self_service_rate": "float32",
        "self_health_bad": "float32",  # May have NaN
        "cand_cpu_load": "float32",
        "cand_compute_queue": "float32",
        "cand_service_rate": "float32",
        "cand_health_bad": "float32",  # May have NaN
    }

    # Auto-detect compression based on file extension
    compression = "gzip" if str(path).endswith('.gz') else None

    df = pd.read_csv(
        path,
        compression=compression,
        dtype=dtype_hints,
        nrows=nrows
    )

    # Convert int-like columns after loading (handle NaN)
    for col in ['label', 'self_health_bad', 'cand_health_bad']:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype('int8')

    # Validate required columns
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info(f"Loaded {len(df):,} rows with {len(df.columns)} columns")
    return df


def build_parquet_cache(path_gz: Path, out_dir: Path = CACHE_DIR, force: bool = False) -> None:
    """
    Convert CSV.gz to Parquet partitioned by episode.
    Never overwrites the original .csv.gz file.

    Args:
        path_gz: Path to source .csv.gz file
        out_dir: Output directory for Parquet files
        force: Force rebuild even if cache exists
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path_gz = Path(path_gz)

    # Check if cache already exists
    metadata_file = out_dir / "_metadata.txt"
    rebuild_required = force
    if metadata_file.exists() and not force:
        cache_source = None
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("source:"):
                        cache_source = line.split(":", 1)[1].strip()
                        break
        except OSError:
            cache_source = None

        if cache_source:
            try:
                same_source = Path(cache_source).resolve() == path_gz.resolve()
            except OSError:
                same_source = cache_source == str(path_gz)
            if same_source:
                logger.info(f"Parquet cache already exists at {out_dir}")
                return
        logger.info("Existing cache source differs from requested dataset; rebuilding cache.")
        rebuild_required = True

    if rebuild_required:
        for episode_file in out_dir.glob("episode_*.parquet"):
            episode_file.unlink(missing_ok=True)
        metadata_file.unlink(missing_ok=True)

    logger.info(f"Building Parquet cache from {path_gz}")
    df = load_raw_gz(path_gz)

    # Partition by episode
    episodes = sorted(df['episode'].unique())
    logger.info(f"Partitioning into {len(episodes)} episodes")

    for episode in episodes:
        episode_df = df[df['episode'] == episode]
        episode_file = out_dir / f"episode_{episode:04d}.parquet"
        episode_df.to_parquet(episode_file, index=False, compression="snappy")
        logger.info(f"  Wrote {len(episode_df):,} rows to {episode_file.name}")

    # Write metadata
    with open(metadata_file, 'w') as f:
        f.write(f"source: {path_gz}\n")
        f.write(f"episodes: {len(episodes)}\n")
        f.write(f"total_rows: {len(df)}\n")

    logger.info("Parquet cache build complete")


def load_partition(episode: int, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """
    Load a single episode partition from Parquet cache.

    Args:
        episode: Episode number to load
        cache_dir: Directory containing Parquet files

    Returns:
        DataFrame for the specified episode
    """
    cache_dir = Path(cache_dir)
    episode_file = cache_dir / f"episode_{episode:04d}.parquet"

    if not episode_file.exists():
        raise FileNotFoundError(f"Episode {episode} not found in cache: {episode_file}")

    df = pd.read_parquet(episode_file)
    logger.info(f"Loaded episode {episode}: {len(df):,} rows")
    return df


def load_partition_enriched(episode: int, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """
    Load a single episode and apply all Phase 1 feature engineering.
    
    This adds derived, temporal, and neighborhood features on top of
    the raw partition data. Use this when training with
    NUMERIC_FEATURES_EXTENDED.

    Args:
        episode: Episode number to load
        cache_dir: Directory containing Parquet files

    Returns:
        DataFrame with all Phase 1 features computed
    """
    from .feature_engineering import (
        add_derived_features, add_temporal_features, add_neighborhood_features,
    )

    df = load_partition(episode, cache_dir)
    df = add_derived_features(df)
    df = add_temporal_features(df)
    df = add_neighborhood_features(df)
    logger.info(f"Enriched episode {episode}: {len(df.columns)} columns")
    return df


def get_episodes(cache_dir: Path = CACHE_DIR) -> List[int]:
    """
    Get list of available episodes from cache.

    Returns:
        Sorted list of episode numbers
    """
    cache_dir = Path(cache_dir)

    if not cache_dir.exists():
        return []

    episodes = []
    for file in cache_dir.glob("episode_*.parquet"):
        try:
            episode_num = int(file.stem.split("_")[1])
            episodes.append(episode_num)
        except (IndexError, ValueError):
            continue

    return sorted(episodes)


def get_ticks(episode: int, cache_dir: Path = CACHE_DIR) -> List[int]:
    """
    Get list of tick indices for a given episode.

    Args:
        episode: Episode number

    Returns:
        Sorted list of tick indices
    """
    df = load_partition(episode, cache_dir)
    return sorted(df['tick_idx'].unique().tolist())


def get_sats(episode: int, cache_dir: Path = CACHE_DIR) -> List[str]:
    """
    Get list of unique satellite IDs in an episode.

    Args:
        episode: Episode number

    Returns:
        Sorted list of satellite IDs
    """
    df = load_partition(episode, cache_dir)
    sats = set()
    sats.update(df['src'].unique())
    sats.update(df['dst'].unique())
    sats.update(df['candidate'].unique())
    return sorted(sats)


def validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate data and handle missing values.

    Args:
        df: Input DataFrame

    Returns:
        Cleaned DataFrame with imputed values and missingness indicators
    """
    df = df.copy()

    # Check for inf values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if np.isinf(df[col]).any():
            logger.warning(f"Found inf values in {col}, replacing with NaN")
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)

    # Handle NaN values with median imputation + missingness indicator
    for col in numeric_cols:
        if df[col].isna().any():
            missing_count = df[col].isna().sum()
            logger.warning(f"Found {missing_count} NaN values in {col}, imputing with median")

            # Add missingness indicator
            df[f"{col}_was_missing"] = df[col].isna().astype(np.int8)

            # Impute with median
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    return df


def sample_decision_groups(
    df: pd.DataFrame,
    frac: float = 1.0,
    group_cols: Optional[List[str]] = None,
    random_state: Optional[int] = None
) -> pd.DataFrame:
    """Sample entire decision groups so positives remain intact."""
    if frac >= 1.0:
        return df

    if frac <= 0.0:
        raise ValueError("frac must be > 0")

    if group_cols is None:
        group_cols = ['episode', 'tick_idx', 'src', 'dst']

    group_index = df[group_cols].drop_duplicates()
    if len(group_index) == 0:
        return df

    sample_size = max(1, int(len(group_index) * frac))
    sampled_groups = group_index.sample(n=sample_size, random_state=random_state)

    merged = df.merge(sampled_groups, on=group_cols, how='inner')
    return merged.reset_index(drop=True)
