import streamlit as st
import pandas as pd
from pathlib import Path
from core.config import CACHE_DIR, PROFILE_PATH
from core.data_loader import get_episodes, load_partition, build_parquet_cache, load_raw_gz
from core.profiling import load_profile, profile_dataset, save_profile

@st.cache_data
def load_cached_episodes():
    """Load list of available episodes."""
    return get_episodes(CACHE_DIR)

@st.cache_data
def load_cached_profile():
    """Load dataset profile if available."""
    if PROFILE_PATH.exists():
        return load_profile(PROFILE_PATH)
    return None

@st.cache_data
def load_episode_partition(episode: int):
    """Load a cached Parquet partition (with caching)."""
    return load_partition(episode, CACHE_DIR)

@st.cache_data
def compute_dataset_overview(episodes_tuple):
    """Aggregate dataset metrics directly from cached Parquet."""
    episodes = list(episodes_tuple)
    if not episodes:
        return None

    total_rows = 0
    total_groups = 0
    total_positive = 0
    tick_ids = set()
    satellites = set()

    for episode in episodes:
        df = load_episode_partition(episode)
        total_rows += len(df)
        total_positive += int((df['label'] == 1).sum())
        tick_ids.update(df['tick_idx'].unique().tolist())
        satellites.update(df['src'].unique().tolist())
        satellites.update(df['dst'].unique().tolist())
        satellites.update(df['candidate'].unique().tolist())
        total_groups += df.groupby(['episode', 'tick_idx', 'src', 'dst']).ngroups

    avg_candidates = (total_rows / total_groups) if total_groups else 0

    return {
        'total_rows': total_rows,
        'episodes': len(episodes),
        'ticks': len(tick_ids),
        'satellites': len(satellites),
        'decision_groups': total_groups,
        'avg_candidates': avg_candidates,
        'positive_rate': (total_positive / total_rows) if total_rows else 0,
        'positive_total': total_positive,
    }

def _cache_and_profile_dataset(data_path: Path, force: bool = False) -> None:
    build_parquet_cache(data_path, CACHE_DIR, force=force)
    sample_df = load_raw_gz(data_path, nrows=100000)
    profile = profile_dataset(sample_df)
    save_profile(profile)
    st.cache_data.clear()
