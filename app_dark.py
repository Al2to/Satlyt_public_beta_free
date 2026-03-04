"""
Dark Theme Satellite Routing System - Streamlit App

Sleek dark UI with smart destination filtering.

Run with:
    streamlit run app_dark.py
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import logging

from core.config import (
    DEFAULT_DATA_PATH, CACHE_DIR, MODEL_PATH, SCALER_PATH, PROFILE_PATH,
    DEFAULT_HOP_CAP, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, DEFAULT_KAPPA,
    DEFAULT_NONPROGRESS_PENALTY, COMM_RANGE_KM
)
from core.data_loader import (
    build_parquet_cache, load_partition, get_episodes, get_ticks, get_sats, load_raw_gz
)
from core.profiling import profile_dataset, save_profile, load_profile
from core.baselines import BaselineSelector
from core.learned_ranker import LearnedRanker, save_train_report, load_train_report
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
# DARK THEME CSS
# ==============================================================================

st.markdown("""
<style>
    /* Dark theme colors */
    .main {
        background-color: #0E1117;
        color: #FAFAFA;
    }

    .stApp {
        background-color: #0E1117;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1A1D24;
        border-right: 1px solid #2D3139;
    }

    [data-testid="stSidebar"] * {
        color: #FAFAFA !important;
    }

    /* Headers */
    h1 {
        color: #4A9EFF;
        font-weight: 600;
        font-size: 2.5rem;
    }

    h2 {
        color: #63B3ED;
        font-weight: 600;
    }

    h3 {
        color: #90CDF4;
        font-weight: 500;
    }

    /* Buttons */
    .stButton > button {
        background-color: #2563EB;
        color: #FFFFFF;
        border: none;
        border-radius: 6px;
        padding: 0.6rem 1.2rem;
        font-weight: 500;
        transition: background-color 0.2s;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
    }

    .stButton > button[kind="primary"] {
        background-color: #3B82F6;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #2563EB;
    }

    /* Select boxes and inputs */
    .stSelectbox > div > div {
        background-color: #262B36;
        border: 1px solid #3D4451;
        color: #FAFAFA;
    }

    .stTextInput > div > div {
        background-color: #262B36;
        border: 1px solid #3D4451;
        color: #FAFAFA;
    }

    /* Slider */
    .stSlider > div > div > div {
        background-color: #262B36;
    }

    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #3B82F6;
        font-size: 1.8rem;
        font-weight: 600;
    }

    [data-testid="stMetricLabel"] {
        color: #9CA3AF;
        font-size: 0.9rem;
    }

    /* Tables */
    .dataframe {
        background-color: #1A1D24;
        border: 1px solid #2D3139;
        color: #FAFAFA;
    }

    .dataframe thead tr th {
        background-color: #262B36;
        color: #FAFAFA;
    }

    /* Info/Success/Warning/Error boxes */
    .stAlert {
        border-radius: 6px;
    }

    .stSuccess {
        background-color: #064E3B;
        border: 1px solid #10B981;
        color: #D1FAE5;
    }

    .stInfo {
        background-color: #1E3A8A;
        border: 1px solid #3B82F6;
        color: #DBEAFE;
    }

    .stWarning {
        background-color: #78350F;
        border: 1px solid #F59E0B;
        color: #FEF3C7;
    }

    .stError {
        background-color: #7F1D1D;
        border: 1px solid #EF4444;
        color: #FEE2E2;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #1A1D24;
        padding: 0.5rem;
        border-radius: 6px;
    }

    .stTabs [data-baseweb="tab"] {
        color: #9CA3AF;
        border-radius: 4px;
        padding: 0.5rem 1rem;
    }

    .stTabs [aria-selected="true"] {
        background-color: #2563EB;
        color: #FFFFFF;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: #1A1D24;
        border: 1px solid #2D3139;
        color: #FAFAFA;
        border-radius: 6px;
    }

    /* Divider */
    hr {
        border-color: #2D3139;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Plotly dark theme */
    .js-plotly-plot {
        background-color: #0E1117 !important;
    }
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


@st.cache_data
def find_n_hop_routes(episode, tick_idx, source_sat, dest_sat, n_hops, max_routes=20):
    """
    Find all valid routes with exactly N hops between source and destination.

    Args:
        episode: Episode number
        tick_idx: Tick index
        source_sat: Source satellite
        dest_sat: Destination satellite
        n_hops: Number of hops
        max_routes: Maximum number of routes to return

    Returns:
        List of route paths (each path is a list of satellite IDs)
    """
    try:
        import networkx as nx
        episode_df = load_episode_data(episode)
        tick_df = episode_df[episode_df['tick_idx'] == tick_idx]

        if len(tick_df) == 0:
            return []

        # Build directed graph with communication range enforcement
        G = nx.DiGraph()
        invalid_edges = 0
        for _, row in tick_df.iterrows():
            # Validate communication range if distance is available
            if 'src_to_cand_km' in row.index:
                src_to_cand_dist = row['src_to_cand_km']
                if src_to_cand_dist > COMM_RANGE_KM:
                    invalid_edges += 1
                    continue  # Skip edges exceeding communication range

            G.add_edge(row['src'], row['candidate'],
                      weight=row.get('cand_to_dst_km', 1),
                      data=row.to_dict())

        if invalid_edges > 0:
            logger.warning(f"Filtered {invalid_edges} edges exceeding {COMM_RANGE_KM}km communication range in route finder")

        if source_sat not in G or dest_sat not in G:
            return []

        # Find all simple paths with exactly n_hops
        all_paths = []
        try:
            # cutoff is number of edges, which equals n_hops
            for path in nx.all_simple_paths(G, source_sat, dest_sat, cutoff=n_hops):
                # Check if path has exactly n_hops (path length = n_hops + 1 nodes)
                if len(path) == n_hops + 1:
                    all_paths.append(path)
                    if len(all_paths) >= max_routes:
                        break
        except nx.NetworkXNoPath:
            pass

        return all_paths

    except Exception as e:
        logger.error(f"Error finding N-hop routes: {e}")
        return []


@st.cache_data
def find_best_n_hop_route(episode, tick_idx, source_sat, dest_sat, n_hops):
    """
    Find the best route with exactly N hops based on total delay.

    Args:
        episode: Episode number
        tick_idx: Tick index
        source_sat: Source satellite
        dest_sat: Destination satellite
        n_hops: Desired number of hops

    Returns:
        Best route path (list of satellite IDs) or None if no route found
    """
    try:
        # Find all N-hop routes
        routes = find_n_hop_routes(episode, tick_idx, source_sat, dest_sat, n_hops, max_routes=50)

        if not routes:
            return None

        # Load episode data for delay calculation
        episode_df = load_episode_data(episode)
        tick_df = episode_df[episode_df['tick_idx'] == tick_idx]

        # Evaluate each route by total delay
        best_route = None
        best_delay = float('inf')

        for route in routes:
            total_delay = 0
            valid_route = True

            # Calculate total delay for this route
            for i in range(len(route) - 1):
                hop_src = route[i]
                hop_dst = route[i + 1]

                # Find edge data
                edge_data = tick_df[
                    (tick_df['src'] == hop_src) &
                    (tick_df['candidate'] == hop_dst)
                ]

                if len(edge_data) > 0:
                    total_delay += edge_data.iloc[0].get('delay_s', 0)
                else:
                    valid_route = False
                    break

            # Track best route
            if valid_route and total_delay < best_delay:
                best_delay = total_delay
                best_route = route

        return best_route

    except Exception as e:
        logger.error(f"Error finding best N-hop route: {e}")
        return None


# ==============================================================================
# HEADER
# ==============================================================================

st.title("🛰️ Satellite Routing System")
st.markdown("Advanced ML-powered routing for satellite constellations")
st.markdown("---")

# ==============================================================================
# SIDEBAR
# ==============================================================================

with st.sidebar:
    st.header("⚙️ Configuration")

    # Data management
    with st.expander("📂 Data Source"):
        data_path = st.text_input(
            "Dataset Path",
            value=str(DEFAULT_DATA_PATH)
        )
        data_path = Path(data_path)

        if st.button("🔄 Load / Cache Data", use_container_width=True):
            with st.spinner("Loading data..."):
                try:
                    build_parquet_cache(data_path, CACHE_DIR)
                    st.success("✅ Data cached successfully")

                    # Profile
                    sample_df = load_raw_gz(data_path, nrows=100000)
                    profile = profile_dataset(sample_df)
                    save_profile(profile)

                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    # Check cache
    episodes = load_cached_episodes()

    if not episodes:
        st.error("⚠️ No cached data found")
        st.info("Click 'Load / Cache Data' above")
        st.stop()

    st.markdown("---")
    st.subheader("🎯 Routing Parameters")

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
    # Filter to current tick to get available sources
    tick_df_for_selection = episode_df[episode_df['tick_idx'] == selected_tick]
    available_sources = sorted(tick_df_for_selection['src'].unique())

    if len(available_sources) == 0:
        st.error(f"No routing data available for tick {selected_tick}")
        st.stop()

    # Source satellite (only show satellites with actual routing data)
    src_sat = st.selectbox(
        "🚀 Source Satellite",
        options=available_sources,
        help=f"{len(available_sources)} satellites with routing data"
    )

    # Get valid destinations for this source
    valid_dsts = get_valid_destinations(selected_episode, selected_tick, src_sat)

    # Show connectivity status
    if valid_dsts:
        st.success(f"✅ {len(valid_dsts)} destinations available")
    else:
        st.warning("⚠️ No destinations with candidate data")
        st.info("Try different source or tick")
        # Use all satellites as fallback
        valid_dsts = [s for s in all_sats if s != src_sat]

    # Destination satellite (filtered)
    dst_sat = st.selectbox(
        "🎯 Destination Satellite",
        options=valid_dsts if valid_dsts else all_sats,
        help="Satellites with routing data available"
    )

    st.markdown("---")
    st.subheader("🤖 Algorithm")

    # Algorithm selection
    algorithm = st.selectbox(
        "Select Algorithm",
        options=["progress_greedy", "progress_compute", "learned_mlp"],
        format_func=lambda x: {
            "progress_greedy": "🎯 Progress Greedy",
            "progress_compute": "⚖️ Progress Compute",
            "learned_mlp": "🧠 Learned MLP"
        }[x]
    )

    # Parameters for progress_compute
    if algorithm == "progress_compute":
        with st.expander("⚙️ Algorithm Parameters"):
            alpha = st.slider("Distance Weight (α)", 0.0, 5.0, DEFAULT_ALPHA, 0.1)
            beta = st.slider("CPU Load Weight (β)", 0.0, 5.0, DEFAULT_BETA, 0.1)
            gamma = st.slider("Queue Weight (γ)", 0.0, 5.0, DEFAULT_GAMMA, 0.1)
            kappa = st.slider("Health Penalty (κ)", 0.0, 20.0, DEFAULT_KAPPA, 0.5)
            nonprogress_penalty = st.slider("Non-progress Penalty", 0.0, 200.0, DEFAULT_NONPROGRESS_PENALTY, 10.0)
    else:
        alpha = DEFAULT_ALPHA
        beta = DEFAULT_BETA
        gamma = DEFAULT_GAMMA
        kappa = DEFAULT_KAPPA
        nonprogress_penalty = DEFAULT_NONPROGRESS_PENALTY

    # Hop limit
    hop_cap = st.slider("🔢 Max Hops", 1, 20, DEFAULT_HOP_CAP)

    # N-Hop Mode
    st.markdown("---")
    st.subheader("🎯 N-Hop Mode")
    use_n_hop_mode = st.checkbox(
        "Enable N-Hop Route Finding",
        value=False,
        help="Automatically find the best route with exactly N hops"
    )

    if use_n_hop_mode:
        desired_n_hops = st.slider(
            "Desired Hop Count",
            min_value=1,
            max_value=10,
            value=2,
            help="Find the best route with exactly this many hops"
        )
        st.info("Will find the lowest-delay route with exactly {} hop(s)".format(desired_n_hops))
    else:
        desired_n_hops = None

    # Model status
    if algorithm == "learned_mlp":
        st.markdown("---")
        st.subheader("🎓 Model Status")

        if MODEL_PATH.exists():
            st.success("✅ Model loaded")

            # Load and display training metrics
            train_report = load_train_report()
            if train_report:
                col1, col2 = st.columns(2)
                with col1:
                    val_acc = train_report.get('val_accuracy', 0)
                    st.metric("Validation Accuracy", f"{val_acc:.2%}")
                with col2:
                    train_acc = train_report.get('train_accuracy', 0)
                    st.metric("Train Accuracy", f"{train_acc:.2%}")

                with st.expander("📊 Training Details"):
                    st.json({
                        "Epochs": train_report.get('epochs_trained', 'N/A'),
                        "Training Samples": f"{train_report.get('train_samples', 0):,}",
                        "Validation Samples": f"{train_report.get('val_samples', 0):,}",
                        "Final Train Loss": f"{train_report.get('final_train_loss', 0):.4f}",
                        "Final Val Loss": f"{train_report.get('final_val_loss', 0):.4f}",
                    })
        else:
            st.warning("⚠️ No model found")

        if st.button("🔧 Train Model", use_container_width=True):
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

                    st.success(f"✅ Trained ({report['epochs_trained']} epochs)")
                    st.rerun()

                except Exception as e:
                    st.error(f"❌ Error: {e}")

# ==============================================================================
# MAIN CONTENT
# ==============================================================================

tab1, tab2, tab3, tab4 = st.tabs(["🚀 Route Planner", "🔍 Hop Explorer", "📊 Dataset Info", "⚖️ Comparison"])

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
    if st.button("🚀 Compute Route", type="primary", use_container_width=True):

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
                        st.error("❌ No trained model found")
                        st.stop()
                    selector = LearnedRanker()
                    selector.load(MODEL_PATH)

                # Route - either N-hop mode or standard routing
                if use_n_hop_mode and desired_n_hops:
                    # N-Hop Mode: Find best route with exactly N hops
                    st.info(f"🎯 N-Hop Mode: Finding best {desired_n_hops}-hop route...")

                    best_path = find_best_n_hop_route(
                        selected_episode,
                        selected_tick,
                        src_sat,
                        dst_sat,
                        desired_n_hops
                    )

                    if best_path:
                        # Build hop data from path
                        tick_df = episode_df[episode_df['tick_idx'] == selected_tick]
                        hop_records = []

                        for i in range(len(best_path) - 1):
                            hop_src = best_path[i]
                            hop_dst = best_path[i + 1]
                            edge_data = tick_df[
                                (tick_df['src'] == hop_src) &
                                (tick_df['candidate'] == hop_dst)
                            ]
                            if len(edge_data) > 0:
                                hop_records.append(edge_data.iloc[0].to_dict())

                        from core.router import RouteResult
                        result = RouteResult(
                            success=True,
                            path=best_path,
                            hop_data=pd.DataFrame(hop_records),
                            master_node=best_path[1] if len(best_path) > 1 else None,
                            failure_reason=None
                        )
                    else:
                        from core.router import RouteResult
                        result = RouteResult(
                            success=False,
                            path=[],
                            hop_data=pd.DataFrame(),
                            master_node=None,
                            failure_reason=f"No {desired_n_hops}-hop route found"
                        )
                else:
                    # Standard routing mode
                    router = Router(selector, hop_cap=hop_cap)
                    result = router.route(episode_df, src_sat, dst_sat, selected_tick, selected_episode)

                # Display results
                st.markdown("### Results")

                if result.success:
                    st.success("✅ Route found successfully")

                    # Path
                    st.markdown(f"**Path:** `{' → '.join(result.path)}`")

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
                    st.error("❌ Route failed")
                    st.info(f"Reason: {result.failure_reason or 'Unknown'}")

                    # Still show positions
                    st.markdown("### 🌍 Satellite Positions")

                    tick_df = episode_df[episode_df['tick_idx'] == selected_tick]
                    fig = create_orbit_visualization_from_df(
                        tick_df,
                        highlight_src=src_sat,
                        highlight_dst=dst_sat
                    )
                    st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"❌ Error: {e}")
                logger.exception("Routing error")

# Tab 2: Hop Explorer
with tab2:
    st.header("🔍 Multi-Hop Route Explorer")
    st.markdown("Explore all possible routes with a specific number of hops")

    # Current selection
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Source", src_sat)
    with col2:
        st.metric("Destination", dst_sat)
    with col3:
        st.metric("Tick", selected_tick)

    st.markdown("---")

    # Hop count selector
    desired_hops = st.slider(
        "🔢 Number of Hops",
        min_value=1,
        max_value=10,
        value=2,
        help="Find all routes with exactly this many hops"
    )

    max_routes_to_show = st.slider(
        "📊 Maximum Routes to Display",
        min_value=5,
        max_value=50,
        value=20,
        help="Limit the number of routes shown (for performance)"
    )

    if st.button("🔍 Find Routes", type="primary", use_container_width=True):
        with st.spinner(f"Searching for {desired_hops}-hop routes..."):
            routes = find_n_hop_routes(
                selected_episode,
                selected_tick,
                src_sat,
                dst_sat,
                desired_hops,
                max_routes=max_routes_to_show
            )

            st.markdown("### Results")

            if routes:
                st.success(f"✅ Found {len(routes)} route(s) with {desired_hops} hop(s)")

                # Display routes in expandable sections
                for idx, route in enumerate(routes, 1):
                    with st.expander(f"📍 Route {idx}: {' → '.join(route)}", expanded=(idx == 1)):
                        # Show path
                        st.markdown(f"**Path:** `{' → '.join(route)}`")

                        # Calculate metrics for this route
                        try:
                            tick_df = episode_df[episode_df['tick_idx'] == selected_tick]

                            # Get hop data
                            hop_metrics = []
                            for i in range(len(route) - 1):
                                hop_src = route[i]
                                hop_dst = route[i + 1]

                                # Find the edge data
                                edge_data = tick_df[
                                    (tick_df['src'] == hop_src) &
                                    (tick_df['candidate'] == hop_dst)
                                ]

                                if len(edge_data) > 0:
                                    edge = edge_data.iloc[0]
                                    hop_metrics.append({
                                        "Hop": i + 1,
                                        "From": hop_src,
                                        "To": hop_dst,
                                        "Delay (s)": f"{edge.get('delay_s', 0):.4f}",
                                        "SNR (dB)": f"{edge.get('snr_dB', 0):.2f}",
                                        "CPU Load": f"{edge.get('cand_cpu_load', 0):.1%}",
                                    })

                            if hop_metrics:
                                # Metrics summary
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    total_delay = sum(float(m["Delay (s)"]) for m in hop_metrics)
                                    st.metric("Total Delay", f"{total_delay:.4f}s")
                                with col2:
                                    avg_snr = sum(float(m["SNR (dB)"]) for m in hop_metrics) / len(hop_metrics)
                                    st.metric("Avg SNR", f"{avg_snr:.2f} dB")
                                with col3:
                                    max_cpu = max(float(m["CPU Load"].rstrip('%')) for m in hop_metrics)
                                    st.metric("Max CPU", f"{max_cpu:.1f}%")

                                # Hop details table
                                st.dataframe(
                                    pd.DataFrame(hop_metrics),
                                    use_container_width=True,
                                    hide_index=True
                                )

                                # Visualization button
                                if st.button(f"🌍 Visualize Route {idx}", key=f"viz_{idx}"):
                                    fig = create_orbit_visualization_from_df(
                                        tick_df,
                                        highlight_src=src_sat,
                                        highlight_dst=dst_sat,
                                        path=route
                                    )
                                    st.plotly_chart(fig, use_container_width=True)

                        except Exception as e:
                            st.warning(f"Could not compute metrics: {e}")

            else:
                st.warning(f"⚠️ No routes found with exactly {desired_hops} hop(s)")
                st.info("Try a different hop count or source/destination pair")

                # Show what hop counts might be available
                st.markdown("### 💡 Suggestion")
                with st.spinner("Checking available hop counts..."):
                    import networkx as nx
                    tick_df = episode_df[episode_df['tick_idx'] == selected_tick]

                    G = nx.DiGraph()
                    for _, row in tick_df.iterrows():
                        G.add_edge(row['src'], row['candidate'])

                    try:
                        if src_sat in G and dst_sat in G:
                            shortest_path = nx.shortest_path(G, src_sat, dst_sat)
                            shortest_hops = len(shortest_path) - 1
                            st.info(f"Shortest path has {shortest_hops} hop(s)")
                    except nx.NetworkXNoPath:
                        st.error("No path exists between source and destination")

# Tab 3: Dataset Info
with tab3:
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
        st.markdown("### Label Quality Metrics")

        label_ver = profile['label_verification']

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Progress Match Rate", f"{label_ver['progress_match_rate']:.1%}")
        with col2:
            st.metric("Progress Correlation", f"{label_ver['progress_correlation']:.3f}")
        with col3:
            st.metric("Health Correlation", f"{label_ver['health_correlation']:.3f}")

        st.info(f"**Interpretation:** {label_ver['interpretation']}")

        # Constant columns
        if profile['constant_columns']:
            st.warning(f"⚠️ {len(profile['constant_columns'])} constant columns detected")
            with st.expander("View Details"):
                for col_info in profile['constant_columns']:
                    st.text(f"  • {col_info['column']}: {col_info['value']}")
        else:
            st.success("✅ No constant columns - good data quality")

        with st.expander("📄 View Full Profile"):
            st.json(profile)
    else:
        st.info("No profile available. Load data to generate profile.")

# Tab 4: Comparison
with tab4:
    st.header("Algorithm Comparison")

    st.info("Compare all routing algorithms on the same source-destination pair")

    if st.button("▶️ Run Comparison", type="primary", use_container_width=True):

        results = {}
        algorithms_list = ["progress_greedy", "progress_compute", "learned_mlp"]

        progress_bar = st.progress(0)
        status_text = st.empty()

        for idx, algo in enumerate(algorithms_list):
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

        status_text.text("✅ Comparison complete")
        progress_bar.empty()
        status_text.empty()

        # Display comparison
        st.markdown("### 📊 Comparison Results")

        comparison_data = []
        for algo, res in results.items():
            algo_name = {
                "progress_greedy": "🎯 Progress Greedy",
                "progress_compute": "⚖️ Progress Compute",
                "learned_mlp": "🧠 Learned MLP"
            }[algo]

            comparison_data.append({
                "Algorithm": algo_name,
                "Success": "✅ Yes" if res.get("success") else "❌ No",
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
        st.markdown("### 🛤️ Selected Paths")

        for algo, res in results.items():
            if res.get("success"):
                algo_name = {
                    "progress_greedy": "🎯 Progress Greedy",
                    "progress_compute": "⚖️ Progress Compute",
                    "learned_mlp": "🧠 Learned MLP"
                }[algo]
                st.markdown(f"**{algo_name}:** `{' → '.join(res['path'])}`")

st.markdown("---")
st.caption("🛰️ Satellite Routing System | Powered by Poliastro & PyTorch | ML Accuracy: 81.85%")
