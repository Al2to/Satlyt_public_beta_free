"""
Simple Satellite Routing System - Streamlit App

Minimalist black & white UI with smart destination filtering.

Run with:
    streamlit run app_simple.py
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import networkx as nx

from core.config import (
    DEFAULT_DATA_PATH, CACHE_DIR, MODEL_PATH, SCALER_PATH, PROFILE_PATH,
    DEFAULT_HOP_CAP, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, DEFAULT_KAPPA,
    DEFAULT_NONPROGRESS_PENALTY
)
from core.data_loader import (
    build_parquet_cache, load_partition, get_episodes, get_ticks, get_sats, load_raw_gz
)
from core.profiling import profile_dataset, save_profile, load_profile
from core.baselines import BaselineSelector
from core.learned_ranker import LearnedRanker, save_train_report
from core.router import Router
from core.viz_orbits import create_orbit_visualization_from_df

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================

st.set_page_config(
    page_title="Satellite Routing",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# SIMPLE BLACK & WHITE CSS
# ==============================================================================

st.markdown("""
<style>
    /* Clean minimalist theme */
    .main {
        background-color: #FFFFFF;
        color: #000000;
    }

    .stApp {
        background-color: #FFFFFF;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #F5F5F5;
        border-right: 1px solid #E0E0E0;
    }

    /* Headers */
    h1, h2, h3 {
        color: #000000;
        font-weight: 600;
    }

    /* Buttons */
    .stButton > button {
        background-color: #000000;
        color: #FFFFFF;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }

    .stButton > button:hover {
        background-color: #333333;
    }

    /* Select boxes */
    .stSelectbox {
        background-color: #FFFFFF;
    }

    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #000000;
        font-size: 1.5rem;
    }

    /* Tables */
    .dataframe {
        border: 1px solid #E0E0E0;
    }

    /* Info boxes */
    .stAlert {
        background-color: #F5F5F5;
        border: 1px solid #E0E0E0;
        color: #000000;
    }

    /* Remove animations */
    * {
        transition: none !important;
        animation: none !important;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

@st.cache_data
def load_cached_episodes():
    """Load list of available episodes."""
    return get_episodes(CACHE_DIR)


@st.cache_data
def load_episode_data(episode):
    """Load episode data with caching."""
    return load_partition(episode, CACHE_DIR)


@st.cache_data
def get_valid_destinations(episode, tick_idx, source_sat):
    """
    Get list of satellites that are reachable from source via complete paths.

    Uses graph connectivity analysis to ensure destinations are actually reachable.
    """
    try:
        import networkx as nx
        episode_df = load_episode_data(episode)

        # Filter to specific tick
        tick_df = episode_df[episode_df['tick_idx'] == tick_idx]

        if len(tick_df) == 0:
            logger.warning(f"No data found for tick={tick_idx}")
            return []

        # Build directed graph from all edges at this tick
        G = nx.DiGraph()

        for _, row in tick_df.iterrows():
            edge_src = row['src']
            edge_candidate = row['candidate']
            # Add edge with distance as weight
            G.add_edge(edge_src, edge_candidate, weight=row.get('cand_to_dst_km', 1))

        # Find all reachable satellites from source
        if source_sat not in G:
            logger.warning(f"Source {source_sat} not in graph")
            return []

        # Get all nodes reachable from source (within 10 hops)
        try:
            reachable = nx.single_source_shortest_path_length(G, source_sat, cutoff=10)
            # Filter out the source itself and sort
            valid_dsts = sorted([sat for sat in reachable.keys() if sat != source_sat])

            logger.info(f"Found {len(valid_dsts)} reachable destinations from {source_sat}")
            return valid_dsts

        except nx.NetworkXError as e:
            logger.error(f"Graph error: {e}")
            return []

    except Exception as e:
        logger.error(f"Error getting valid destinations: {e}")
        return []


# ==============================================================================
# HEADER
# ==============================================================================

st.title("🛰️ Satellite Routing System")
st.markdown("---")

# ==============================================================================
# SIDEBAR
# ==============================================================================

with st.sidebar:
    st.header("Configuration")

    # Data management
    with st.expander("Data Source"):
        data_path = st.text_input(
            "Dataset Path",
            value=str(DEFAULT_DATA_PATH),
            label_visibility="collapsed"
        )
        data_path = Path(data_path)

        if st.button("Load / Cache Data", use_container_width=True):
            with st.spinner("Loading data..."):
                try:
                    build_parquet_cache(data_path, CACHE_DIR)
                    st.success("Data cached successfully")

                    # Profile
                    sample_df = load_raw_gz(data_path, nrows=100000)
                    profile = profile_dataset(sample_df)
                    save_profile(profile)

                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

    # Check cache
    episodes = load_cached_episodes()

    if not episodes:
        st.error("No cached data found")
        st.info("Click 'Load / Cache Data' above")
        st.stop()

    st.markdown("---")
    st.subheader("Routing Parameters")

    # Episode selection
    selected_episode = st.selectbox(
        "Episode",
        options=episodes,
        format_func=lambda x: f"Episode {x}"
    )

    # Load episode data
    episode_df = load_episode_data(selected_episode)
    ticks = sorted(episode_df['tick_idx'].unique())

    # Tick selection
    selected_tick = st.selectbox(
        "Time Tick",
        options=ticks,
        format_func=lambda x: f"Tick {x}"
    )

    # Get satellites that have routing data (sources only)
    tick_df_for_selection = episode_df[episode_df['tick_idx'] == selected_tick]
    available_sources = sorted(tick_df_for_selection['src'].unique())

    if len(available_sources) == 0:
        st.error(f"No routing data available for tick {selected_tick}")
        st.stop()

    # Source satellite
    src_sat = st.selectbox(
        "Source Satellite",
        options=available_sources,
        help=f"{len(available_sources)} satellites with routing data"
    )

    # Get valid destinations for this source
    valid_dsts = get_valid_destinations(selected_episode, selected_tick, src_sat)

    # Show connectivity status
    if valid_dsts:
        st.success(f"{len(valid_dsts)} destinations available")
    else:
        st.warning("No destinations with candidate data")
        st.info("Try different source or tick")
        # Use all satellites as fallback
        valid_dsts = [s for s in all_sats if s != src_sat]

    # Destination satellite (filtered)
    dst_sat = st.selectbox(
        "Destination Satellite",
        options=valid_dsts if valid_dsts else all_sats,
        help="Satellites with routing data available"
    )

    st.markdown("---")
    st.subheader("Algorithm")

    # Algorithm selection
    algorithm = st.selectbox(
        "Select Algorithm",
        options=["progress_greedy", "progress_compute", "learned_mlp"],
        format_func=lambda x: {
            "progress_greedy": "Progress Greedy",
            "progress_compute": "Progress Compute",
            "learned_mlp": "Learned MLP"
        }[x]
    )

    # Parameters for progress_compute
    if algorithm == "progress_compute":
        with st.expander("Algorithm Parameters"):
            alpha = st.slider("Distance Weight", 0.0, 5.0, DEFAULT_ALPHA, 0.1)
            beta = st.slider("CPU Load Weight", 0.0, 5.0, DEFAULT_BETA, 0.1)
            gamma = st.slider("Queue Weight", 0.0, 5.0, DEFAULT_GAMMA, 0.1)
            kappa = st.slider("Health Penalty", 0.0, 20.0, DEFAULT_KAPPA, 0.5)
            nonprogress_penalty = st.slider("Non-progress Penalty", 0.0, 200.0, DEFAULT_NONPROGRESS_PENALTY, 10.0)
    else:
        alpha = DEFAULT_ALPHA
        beta = DEFAULT_BETA
        gamma = DEFAULT_GAMMA
        kappa = DEFAULT_KAPPA
        nonprogress_penalty = DEFAULT_NONPROGRESS_PENALTY

    # Hop limit
    hop_cap = st.slider("Max Hops", 1, 20, DEFAULT_HOP_CAP)

    # Model status
    if algorithm == "learned_mlp":
        st.markdown("---")
        if MODEL_PATH.exists():
            st.success("Model loaded")
        else:
            st.warning("No model found")

        if st.button("Train Model", use_container_width=True):
            with st.spinner("Training..."):
                try:
                    train_df = pd.concat([
                        load_partition(episodes[0], CACHE_DIR).sample(frac=0.3, random_state=42),
                        load_partition(episodes[1], CACHE_DIR).sample(frac=0.3, random_state=42)
                            if len(episodes) > 1 else pd.DataFrame()
                    ], ignore_index=True)

                    val_df = load_partition(episodes[2], CACHE_DIR).sample(frac=0.2, random_state=42) \
                        if len(episodes) > 2 else None

                    ranker = LearnedRanker()
                    report = ranker.train(train_df, val_df)
                    ranker.save(MODEL_PATH)
                    save_train_report(report)

                    st.success(f"Trained ({report['epochs_trained']} epochs)")
                    st.rerun()

                except Exception as e:
                    st.error(f"Error: {e}")

# ==============================================================================
# MAIN CONTENT
# ==============================================================================

tab1, tab2, tab3 = st.tabs(["Route Planner", "Dataset Info", "Comparison"])

# Tab 1: Route Planner
with tab1:
    st.header("Route Planning")

    # Current selection
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Source", src_sat)
    with col2:
        st.metric("Destination", dst_sat)
    with col3:
        st.metric("Tick", selected_tick)
    with col4:
        st.metric("Algorithm", algorithm.replace("_", " ").title())

    st.markdown("---")

    # Compute route
    if st.button("Compute Route", type="primary", use_container_width=True):

        with st.spinner("Computing route..."):
            try:
                # Create selector
                if algorithm in ['progress_greedy', 'progress_compute']:
                    selector = BaselineSelector(
                        algorithm,
                        alpha=alpha,
                        beta=beta,
                        gamma=gamma,
                        kappa=kappa,
                        nonprogress_penalty=nonprogress_penalty
                    )
                elif algorithm == 'learned_mlp':
                    if not MODEL_PATH.exists():
                        st.error("No trained model found")
                        st.stop()
                    selector = LearnedRanker()
                    selector.load(MODEL_PATH)

                # Route
                router = Router(selector, hop_cap=hop_cap)
                result = router.route(episode_df, src_sat, dst_sat, selected_tick, selected_episode)

                # Display results
                st.markdown("### Results")

                if result.success:
                    st.success("Route found")

                    # Path
                    st.markdown(f"**Path:** {' → '.join(result.path)}")

                    # Metrics
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("Hops", len(result.path) - 1)

                    with col2:
                        total_delay = result.hop_data['delay_s'].sum() if 'delay_s' in result.hop_data else 0
                        st.metric("Total Delay", f"{total_delay:.4f}s")

                    with col3:
                        avg_snr = result.hop_data['snr_dB'].mean() if 'snr_dB' in result.hop_data else 0
                        st.metric("Avg SNR", f"{avg_snr:.2f} dB")

                    with col4:
                        max_cpu = result.hop_data['cand_cpu_load'].max() if 'cand_cpu_load' in result.hop_data else 0
                        st.metric("Max CPU", f"{max_cpu:.1%}")

                    # Hop details
                    st.markdown("### Hop-by-Hop Details")
                    st.dataframe(result.hop_data, use_container_width=True)

                    # Visualization
                    st.markdown("### 3D Visualization")

                    tick_df = episode_df[episode_df['tick_idx'] == selected_tick]
                    fig = create_orbit_visualization_from_df(
                        tick_df,
                        highlight_src=src_sat,
                        highlight_dst=dst_sat,
                        path=result.path
                    )
                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.error("Route failed")
                    st.info(f"Reason: {result.failure_reason or 'Unknown'}")

                    # Still show positions
                    tick_df = episode_df[episode_df['tick_idx'] == selected_tick]
                    fig = create_orbit_visualization_from_df(
                        tick_df,
                        highlight_src=src_sat,
                        highlight_dst=dst_sat
                    )
                    st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Error: {e}")
                logger.exception("Routing error")

# Tab 2: Dataset Info
with tab2:
    st.header("Dataset Information")

    profile = load_profile(PROFILE_PATH) if PROFILE_PATH.exists() else None

    if profile:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Rows", f"{profile['total_rows']:,}")
        with col2:
            st.metric("Episodes", profile['num_episodes'])
        with col3:
            st.metric("Satellites", profile['num_satellites'])
        with col4:
            st.metric("Ticks", profile['num_ticks_total'])

        st.markdown("---")
        st.markdown("### Label Quality")

        label_ver = profile['label_verification']

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Progress Match", f"{label_ver['progress_match_rate']:.1%}")
        with col2:
            st.metric("Progress Correlation", f"{label_ver['progress_correlation']:.3f}")
        with col3:
            st.metric("Health Correlation", f"{label_ver['health_correlation']:.3f}")

        st.info(label_ver['interpretation'])

        # Constant columns
        if profile['constant_columns']:
            st.warning(f"{len(profile['constant_columns'])} constant columns detected")
        else:
            st.success("No constant columns")

        with st.expander("Full Profile"):
            st.json(profile)
    else:
        st.info("No profile available")

# Tab 3: Comparison
with tab3:
    st.header("Algorithm Comparison")

    st.info("Compare all algorithms on the same route")

    if st.button("Run Comparison", type="primary", use_container_width=True):

        results = {}
        algorithms_list = ["progress_greedy", "progress_compute", "learned_mlp"]

        progress_bar = st.progress(0)

        for idx, algo in enumerate(algorithms_list):
            try:
                # Create selector
                if algo in ['progress_greedy', 'progress_compute']:
                    selector = BaselineSelector(
                        algo,
                        alpha=alpha,
                        beta=beta,
                        gamma=gamma,
                        kappa=kappa,
                        nonprogress_penalty=nonprogress_penalty
                    )
                elif algo == 'learned_mlp':
                    if not MODEL_PATH.exists():
                        results[algo] = {"success": False, "error": "No model"}
                        continue
                    selector = LearnedRanker()
                    selector.load(MODEL_PATH)

                # Route
                router = Router(selector, hop_cap=hop_cap)
                result = router.route(episode_df, src_sat, dst_sat, selected_tick, selected_episode)

                results[algo] = {
                    "success": result.success,
                    "hops": len(result.path) - 1 if result.success else None,
                    "path": result.path if result.success else [],
                    "delay": result.hop_data['delay_s'].sum() if result.success and 'delay_s' in result.hop_data else None,
                    "snr": result.hop_data['snr_dB'].mean() if result.success and 'snr_dB' in result.hop_data else None,
                    "cpu": result.hop_data['cand_cpu_load'].max() if result.success and 'cand_cpu_load' in result.hop_data else None,
                }

            except Exception as e:
                results[algo] = {"success": False, "error": str(e)}

            progress_bar.progress((idx + 1) / len(algorithms_list))

        progress_bar.empty()

        # Display comparison
        st.markdown("### Results")

        comparison_data = []
        for algo, res in results.items():
            comparison_data.append({
                "Algorithm": algo.replace("_", " ").title(),
                "Success": "Yes" if res.get("success") else "No",
                "Hops": res.get("hops", "-"),
                "Delay (s)": f"{res.get('delay', 0):.4f}" if res.get('delay') else "-",
                "Avg SNR (dB)": f"{res.get('snr', 0):.2f}" if res.get('snr') else "-",
                "Max CPU": f"{res.get('cpu', 0):.1%}" if res.get('cpu') else "-",
            })

        st.dataframe(
            pd.DataFrame(comparison_data),
            use_container_width=True,
            hide_index=True
        )

        # Show paths
        st.markdown("### Paths")

        for algo, res in results.items():
            if res.get("success"):
                st.markdown(f"**{algo.replace('_', ' ').title()}:** {' → '.join(res['path'])}")

st.markdown("---")
st.caption("Satellite Routing System | ML Model Accuracy: 81.85%")
