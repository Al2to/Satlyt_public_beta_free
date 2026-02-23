"""
Modern Satellite Routing System - Streamlit App

Features:
- Smart destination filtering based on satellite connectivity
- Modern, sleek UI with custom CSS
- Enhanced user experience

Run with:
    streamlit run app_modern.py
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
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
from core.sanity_checks import check_route
from core.viz_orbits import create_orbit_visualization_from_df
from core.feature_engineering import add_derived_features

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================

st.set_page_config(
    page_title="Satellite Routing System",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# MODERN CUSTOM CSS
# ==============================================================================

st.markdown("""
<style>
    /* Main theme colors */
    :root {
        --primary-color: #00D9FF;
        --secondary-color: #7B2CBF;
        --background-dark: #0E1117;
        --card-background: #1E2530;
        --text-primary: #FAFAFA;
        --text-secondary: #B0B8C5;
        --success-color: #00F5A0;
        --warning-color: #FFC857;
        --error-color: #FF6B6B;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 3rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }

    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }

    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }

    /* Card styling */
    .modern-card {
        background: var(--card-background);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }

    .modern-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 12px rgba(0,0,0,0.2);
        border-color: rgba(0, 217, 255, 0.3);
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid rgba(102, 126, 234, 0.3);
    }

    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00D9FF 0%, #7B2CBF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    .metric-label {
        color: var(--text-secondary);
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.5rem;
    }

    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #1E2530 0%, #0E1117 100%);
    }

    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(102, 126, 234, 0.3);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(102, 126, 234, 0.4);
    }

    /* Select boxes */
    .stSelectbox > div > div {
        background-color: var(--card-background);
        border-radius: 8px;
        border: 1px solid rgba(255,255,255,0.1);
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        margin: 0.25rem;
    }

    .status-success {
        background: rgba(0, 245, 160, 0.2);
        color: var(--success-color);
        border: 1px solid var(--success-color);
    }

    .status-warning {
        background: rgba(255, 200, 87, 0.2);
        color: var(--warning-color);
        border: 1px solid var(--warning-color);
    }

    .status-error {
        background: rgba(255, 107, 107, 0.2);
        color: var(--error-color);
        border: 1px solid var(--error-color);
    }

    /* Info boxes */
    .info-box {
        background: rgba(0, 217, 255, 0.1);
        border-left: 4px solid #00D9FF;
        padding: 1rem 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
    }

    .info-box-title {
        color: #00D9FF;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    /* Section headers */
    .section-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.75rem;
        border-bottom: 2px solid rgba(102, 126, 234, 0.3);
    }

    .section-header h2 {
        background: linear-gradient(135deg, #00D9FF 0%, #7B2CBF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background-color: rgba(30, 37, 48, 0.5);
        padding: 0.5rem;
        border-radius: 10px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: var(--text-secondary);
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }

    /* Loading spinner */
    .stSpinner > div {
        border-top-color: #00D9FF !important;
    }

    /* Table styling */
    .dataframe {
        background: var(--card-background) !important;
        border-radius: 8px;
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
def load_cached_profile():
    """Load dataset profile if available."""
    if PROFILE_PATH.exists():
        return load_profile(PROFILE_PATH)
    return None


@st.cache_data
def load_episode_data(episode):
    """Load episode data with caching."""
    return load_partition(episode, CACHE_DIR)


@st.cache_data
def build_connectivity_graph(episode_df, tick_idx, max_distance_km=5000):
    """
    Build a connectivity graph showing which satellites can reach which others.

    Args:
        episode_df: Episode dataframe
        tick_idx: Time tick
        max_distance_km: Maximum link distance

    Returns:
        NetworkX Graph with satellite connectivity
    """
    # Filter to specific tick
    tick_df = episode_df[episode_df['tick_idx'] == tick_idx].copy()

    # Build graph from candidate relationships
    G = nx.Graph()

    for _, row in tick_df.iterrows():
        src = row['src']
        cand = row['candidate']
        distance = row['cand_to_dst_km']

        # Add edge if within range
        if distance <= max_distance_km:
            G.add_edge(src, cand, weight=distance)

    return G


@st.cache_data
def get_reachable_satellites(episode, tick_idx, source_sat, max_hops=10):
    """
    Get list of satellites reachable from source within max_hops.

    Uses graph connectivity to ensure complete paths exist.

    Args:
        episode: Episode number
        tick_idx: Time tick
        source_sat: Source satellite ID
        max_hops: Maximum number of hops to consider

    Returns:
        List of reachable satellite IDs
    """
    try:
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

        # Find all satellites reachable from source
        if source_sat not in G:
            logger.warning(f"Source {source_sat} not in graph")
            return []

        # Get all nodes reachable from source within max_hops
        try:
            reachable = nx.single_source_shortest_path_length(G, source_sat, cutoff=max_hops)
            # Filter out the source itself and sort
            reachable_sats = sorted([sat for sat in reachable.keys() if sat != source_sat])

            logger.info(f"Found {len(reachable_sats)} reachable satellites from {source_sat}")
            return reachable_sats

        except nx.NetworkXError as e:
            logger.error(f"Graph error: {e}")
            return []

    except Exception as e:
        logger.error(f"Error computing reachable satellites: {e}")
        return []


# ==============================================================================
# HEADER
# ==============================================================================

st.markdown("""
<div class="main-header">
    <h1>🛰️ Satellite Routing Intelligence Platform</h1>
    <p>Advanced ML-powered routing for large-scale satellite constellations</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# SIDEBAR
# ==============================================================================

with st.sidebar:
    st.markdown("### ⚙️ System Configuration")
    st.markdown("---")

    # Data path
    with st.expander("📂 Data Source", expanded=False):
        data_path = st.text_input(
            "Dataset Path",
            value=str(DEFAULT_DATA_PATH),
            help="Path to .csv.gz or cached data",
            label_visibility="collapsed"
        )
        data_path = Path(data_path)

        if st.button("🔄 Load / Cache Data", use_container_width=True):
            with st.spinner("Building Parquet cache..."):
                try:
                    build_parquet_cache(data_path, CACHE_DIR)
                    st.success("✅ Data cached!")

                    # Profile the data
                    with st.spinner("Profiling dataset..."):
                        sample_df = load_raw_gz(data_path, nrows=100000)
                        profile = profile_dataset(sample_df)
                        save_profile(profile)
                        st.success("✅ Profile generated!")

                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    # Check if cache exists
    episodes = load_cached_episodes()

    if not episodes:
        st.error("⚠️ No cached data found")
        st.info("Click 'Load / Cache Data' to begin")
        st.stop()

    st.markdown("### 🎯 Routing Parameters")
    st.markdown("---")

    # Episode selection
    selected_episode = st.selectbox(
        "📅 Episode",
        options=episodes,
        help="Select simulation episode",
        format_func=lambda x: f"Episode {x}"
    )

    # Load episode data for connectivity analysis
    episode_df = load_episode_data(selected_episode)
    ticks = sorted(episode_df['tick_idx'].unique())

    # Tick selection
    selected_tick = st.selectbox(
        "⏱️ Time Tick",
        options=ticks,
        help="Select time step",
        format_func=lambda x: f"Tick {x}"
    )

    # Get satellites that have routing data (sources only)
    tick_df_for_selection = episode_df[episode_df['tick_idx'] == selected_tick]
    available_sources = sorted(tick_df_for_selection['src'].unique())

    if len(available_sources) == 0:
        st.error(f"⚠️ No routing data available for tick {selected_tick}")
        st.stop()

    # Source satellite selection
    src_sat = st.selectbox(
        "🚀 Source Satellite",
        options=available_sources,
        help=f"Starting point for routing ({len(available_sources)} satellites available)"
    )

    # Smart destination filtering
    st.markdown("---")

    # Compute reachable satellites
    with st.spinner("Computing reachable satellites..."):
        reachable_sats = get_reachable_satellites(
            selected_episode,
            selected_tick,
            src_sat,
            max_hops=10
        )

    # Display connectivity info
    if reachable_sats:
        st.info(f"✅ {len(reachable_sats)} satellites reachable from {src_sat}")

        # Destination selection (filtered)
        dst_sat = st.selectbox(
            "🎯 Destination Satellite",
            options=reachable_sats,
            help=f"Satellites reachable from {src_sat}"
        )
    else:
        st.warning(f"⚠️ No satellites reachable from {src_sat}")
        st.info("Try selecting a different source or tick")
        dst_sat = st.selectbox(
            "🎯 Destination Satellite",
            options=all_sats,
            help="Warning: May not be reachable"
        )

    st.markdown("---")
    st.markdown("### 🤖 Algorithm Selection")

    # Algorithm selection with descriptions
    algorithm = st.radio(
        "Choose routing algorithm:",
        options=["progress_greedy", "progress_compute", "learned_mlp"],
        format_func=lambda x: {
            "progress_greedy": "🎯 Progress Greedy (Fast)",
            "progress_compute": "⚖️ Progress Compute (Balanced)",
            "learned_mlp": "🧠 Learned MLP (ML-Powered)"
        }[x],
        help="Select routing strategy",
        label_visibility="collapsed"
    )

    # Algorithm-specific parameters
    if algorithm == "progress_compute":
        with st.expander("⚙️ Fine-tune Parameters", expanded=True):
            alpha = st.slider("Distance Weight (α)", 0.0, 5.0, DEFAULT_ALPHA, 0.1)
            beta = st.slider("CPU Load Weight (β)", 0.0, 5.0, DEFAULT_BETA, 0.1)
            gamma = st.slider("Queue Weight (γ)", 0.0, 5.0, DEFAULT_GAMMA, 0.1)
            kappa = st.slider("Health Penalty (κ)", 0.0, 20.0, DEFAULT_KAPPA, 0.5)
            nonprogress_penalty = st.slider(
                "Non-progress Penalty",
                0.0, 200.0,
                DEFAULT_NONPROGRESS_PENALTY,
                10.0
            )
    else:
        alpha = DEFAULT_ALPHA
        beta = DEFAULT_BETA
        gamma = DEFAULT_GAMMA
        kappa = DEFAULT_KAPPA
        nonprogress_penalty = DEFAULT_NONPROGRESS_PENALTY

    st.markdown("---")

    # Hop limit
    hop_cap = st.slider(
        "🔢 Maximum Hops",
        min_value=1,
        max_value=20,
        value=DEFAULT_HOP_CAP,
        help="Maximum number of satellite hops allowed"
    )

    # Model training section
    if algorithm == "learned_mlp":
        st.markdown("---")
        st.markdown("### 🎓 Model Management")

        if MODEL_PATH.exists():
            st.success("✅ Trained model available")
        else:
            st.warning("⚠️ No model found")

        if st.button("🔧 Train New Model", use_container_width=True):
            with st.spinner("Training model..."):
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

                    st.success(f"✅ Model trained! ({report['epochs_trained']} epochs)")
                    st.rerun()

                except Exception as e:
                    st.error(f"❌ Training error: {e}")

# ==============================================================================
# MAIN CONTENT TABS
# ==============================================================================

tab1, tab2, tab3 = st.tabs([
    "🚀 Route Planner",
    "📊 Dataset Analytics",
    "⚖️ Algorithm Comparison"
])

# Tab 1: Route Planner
with tab1:
    st.markdown('<div class="section-header"><h2>🚀 Intelligent Route Planning</h2></div>',
                unsafe_allow_html=True)

    # Route info display
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{src_sat}</div>
            <div class="metric-label">Source</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">→</div>
            <div class="metric-label">Route</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{dst_sat}</div>
            <div class="metric-label">Destination</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{selected_tick}</div>
            <div class="metric-label">Time Tick</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Compute route button
    if st.button("🚀 Compute Optimal Route", type="primary", use_container_width=True):

        with st.spinner(f"Computing route with {algorithm}..."):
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
                        st.error("❌ No trained model found. Please train a model first.")
                        st.stop()

                    selector = LearnedRanker()
                    selector.load(MODEL_PATH)

                # Create router
                router = Router(selector, hop_cap=hop_cap)

                # Route
                result = router.route(episode_df, src_sat, dst_sat, selected_tick)

                # Display results
                st.markdown("---")

                if result.success:
                    st.markdown(f"""
                    <div class="modern-card">
                        <span class="status-badge status-success">✅ ROUTE FOUND</span>
                        <h3 style="margin-top: 1rem;">Path: {' → '.join(result.path)}</h3>
                    </div>
                    """, unsafe_allow_html=True)

                    # Metrics
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("🔢 Hops", result.hop_data.attrs.get('hop_count', len(result.path)-1))

                    with col2:
                        total_delay = result.hop_data['delay_s'].sum() if 'delay_s' in result.hop_data else 0
                        st.metric("⏱️ Total Delay", f"{total_delay:.4f}s")

                    with col3:
                        avg_snr = result.hop_data['snr_dB'].mean() if 'snr_dB' in result.hop_data else 0
                        st.metric("📡 Avg SNR", f"{avg_snr:.2f} dB")

                    with col4:
                        max_cpu = result.hop_data['cand_cpu_load'].max() if 'cand_cpu_load' in result.hop_data else 0
                        st.metric("💻 Max CPU", f"{max_cpu:.1%}")

                    # Hop-by-hop details
                    st.markdown("### 📋 Hop-by-Hop Analysis")
                    st.dataframe(result.hop_data, use_container_width=True)

                    # 3D Visualization
                    st.markdown("### 🌍 3D Orbit Visualization")

                    tick_df = episode_df[episode_df['tick_idx'] == selected_tick]

                    fig = create_orbit_visualization_from_df(
                        tick_df,
                        highlight_src=src_sat,
                        highlight_dst=dst_sat,
                        path=result.path
                    )

                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.markdown(f"""
                    <div class="modern-card">
                        <span class="status-badge status-error">❌ ROUTE FAILED</span>
                        <p style="margin-top: 1rem; color: var(--text-secondary);">
                            Reason: {result.failure_reason or "Unknown"}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Still show visualization
                    st.markdown("### 🌍 Satellite Positions")

                    tick_df = episode_df[episode_df['tick_idx'] == selected_tick]

                    fig = create_orbit_visualization_from_df(
                        tick_df,
                        highlight_src=src_sat,
                        highlight_dst=dst_sat
                    )

                    st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"❌ Error during routing: {e}")
                logger.exception("Routing error")

# Tab 2: Dataset Analytics
with tab2:
    st.markdown('<div class="section-header"><h2>📊 Dataset Analytics</h2></div>',
                unsafe_allow_html=True)

    profile = load_cached_profile()

    if profile:
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{profile['total_rows']:,}</div>
                <div class="metric-label">Total Rows</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{profile['num_episodes']}</div>
                <div class="metric-label">Episodes</div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{profile['num_satellites']}</div>
                <div class="metric-label">Satellites</div>
            </div>
            """, unsafe_allow_html=True)

        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{profile['num_ticks_total']}</div>
                <div class="metric-label">Time Ticks</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Label verification
        st.markdown("### 🎯 Label Quality Verification")

        label_ver = profile['label_verification']

        col1, col2, col3 = st.columns(3)

        with col1:
            progress_rate = label_ver['progress_match_rate']
            status = "success" if progress_rate > 0.7 else "warning" if progress_rate > 0.5 else "error"
            st.markdown(f"""
            <div class="modern-card">
                <span class="status-badge status-{status}">{progress_rate:.1%}</span>
                <p style="margin-top: 0.5rem; color: var(--text-secondary);">Progress Match Rate</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            prog_corr = label_ver['progress_correlation']
            status = "success" if prog_corr > 0.5 else "warning" if prog_corr > 0.3 else "error"
            st.markdown(f"""
            <div class="modern-card">
                <span class="status-badge status-{status}">{prog_corr:.3f}</span>
                <p style="margin-top: 0.5rem; color: var(--text-secondary);">Progress Correlation</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            health_corr = label_ver['health_correlation']
            status = "success" if abs(health_corr) > 0.1 else "warning"
            st.markdown(f"""
            <div class="modern-card">
                <span class="status-badge status-{status}">{health_corr:.3f}</span>
                <p style="margin-top: 0.5rem; color: var(--text-secondary);">Health Correlation</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-box">
            <div class="info-box-title">Interpretation</div>
            <p>{label_ver['interpretation']}</p>
        </div>
        """, unsafe_allow_html=True)

        # Constant columns check
        if profile['constant_columns']:
            st.warning(f"⚠️ **{len(profile['constant_columns'])} constant columns detected**")
            with st.expander("View Details"):
                for col_info in profile['constant_columns']:
                    st.text(f"  • {col_info['column']}: {col_info['value']}")
        else:
            st.success("✅ No constant columns detected - data quality is good!")

        # Full profile
        with st.expander("📄 View Full Profile JSON"):
            st.json(profile)

    else:
        st.info("No profile available. Load data to generate analytics.")

# Tab 3: Algorithm Comparison
with tab3:
    st.markdown('<div class="section-header"><h2>⚖️ Algorithm Performance Comparison</h2></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <div class="info-box-title">Compare All Algorithms</div>
        <p>Run all routing algorithms on the same source-destination pair to compare performance,
        resource usage, and path selection strategies.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("▶️ Run Comparison", type="primary", use_container_width=True):

        results = {}
        algorithms = ["progress_greedy", "progress_compute", "learned_mlp"]

        progress_bar = st.progress(0)
        status_text = st.empty()

        for idx, algo in enumerate(algorithms):
            status_text.text(f"Running {algo}...")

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
                        results[algo] = {"success": False, "error": "No model found"}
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
                    "total_delay": result.hop_data['delay_s'].sum() if result.success and 'delay_s' in result.hop_data else None,
                    "avg_snr": result.hop_data['snr_dB'].mean() if result.success and 'snr_dB' in result.hop_data else None,
                    "max_cpu": result.hop_data['cand_cpu_load'].max() if result.success and 'cand_cpu_load' in result.hop_data else None,
                }

            except Exception as e:
                results[algo] = {"success": False, "error": str(e)}

            progress_bar.progress((idx + 1) / len(algorithms))

        status_text.text("Comparison complete!")
        progress_bar.empty()
        status_text.empty()

        # Display comparison
        st.markdown("### 📊 Results")

        comparison_data = []
        for algo, res in results.items():
            comparison_data.append({
                "Algorithm": {
                    "progress_greedy": "🎯 Progress Greedy",
                    "progress_compute": "⚖️ Progress Compute",
                    "learned_mlp": "🧠 Learned MLP"
                }[algo],
                "Success": "✅" if res.get("success") else "❌",
                "Hops": res.get("hops", "N/A"),
                "Delay (s)": f"{res.get('total_delay', 0):.4f}" if res.get('total_delay') else "N/A",
                "Avg SNR (dB)": f"{res.get('avg_snr', 0):.2f}" if res.get('avg_snr') else "N/A",
                "Max CPU": f"{res.get('max_cpu', 0):.1%}" if res.get('max_cpu') else "N/A",
            })

        st.dataframe(
            pd.DataFrame(comparison_data),
            use_container_width=True,
            hide_index=True
        )

        # Show paths
        st.markdown("### 🛤️ Selected Paths")

        for algo, res in results.items():
            if res.get("success"):
                algo_name = {
                    "progress_greedy": "🎯 Progress Greedy",
                    "progress_compute": "⚖️ Progress Compute",
                    "learned_mlp": "🧠 Learned MLP"
                }[algo]

                st.markdown(f"""
                <div class="modern-card">
                    <strong>{algo_name}</strong><br>
                    <span style="color: var(--text-secondary);">{' → '.join(res['path'])}</span>
                </div>
                """, unsafe_allow_html=True)

# ==============================================================================
# FOOTER
# ==============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: var(--text-secondary); padding: 2rem;">
    <p>🛰️ Satellite Routing Intelligence Platform | Powered by Poliastro & PyTorch</p>
    <p style="font-size: 0.85rem;">Built with Streamlit • ML Model Accuracy: 81.85%</p>
</div>
""", unsafe_allow_html=True)
