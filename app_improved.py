"""
Satellite Routing with Master-Node Selection - Streamlit App (Improved UX)

Run with:
    streamlit run app_improved.py
"""
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import json
from datetime import datetime

from core.config import (
    DEFAULT_DATA_PATH, CACHE_DIR, MODEL_PATH, SCALER_PATH, PROFILE_PATH,
    DEFAULT_HOP_CAP, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, DEFAULT_KAPPA,
    DEFAULT_NONPROGRESS_PENALTY, DEFAULT_CEN_BASE_URL
)
from core.data_loader import (
    build_parquet_cache, load_partition, get_episodes, get_ticks, get_sats, load_raw_gz,
    sample_decision_groups
)
from core.profiling import profile_dataset, save_profile, load_profile
from core.baselines import BaselineSelector
from core.learned_ranker import LearnedRanker, save_train_report
from core.router import Router
from core.sim_router import SimulationRouter
from core.process_once_router import ProcessOnceRouter, ProcessingDelayModel, ProcessingDelayConfig, TimeSliceGraph
from core.learned_path_router import LearnedPathRouter
from core.route_sanity_checks import check_route as check_route_expanded, validate_and_report
from core.sanity_checks import check_route
from core.viz_orbits import create_orbit_visualization
from core.feature_engineering import add_derived_features
from core.mission_ui import render_mission_operations_tab

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ALGO_LABELS = {
    "comms_optimized": "Comms Optimized (min delay)",
    "cpu_optimized": "CPU Optimized (low load)",
    "learned_mlp": "Learned MLP (global path)"
}


def _safe_dataframe(df: pd.DataFrame, use_container_width: bool = True, height: int | None = None) -> None:
    """Render dataframes across Streamlit versions with graceful fallback."""
    kwargs = {"use_container_width": use_container_width}
    if height is not None:
        kwargs["height"] = height
    try:
        st.dataframe(df, hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(df, **kwargs)


def format_algorithm_label(name: str) -> str:
    return ALGO_LABELS.get(name, name)

# Page config
st.set_page_config(
    page_title="Satellite Routing System",
    page_icon="SAT",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("Satellite Routing with Master-Node Selection")
st.markdown(
    """
    <style>
    .css-1v0mbdj, .css-1nbs7pr, .stButton>button, .stDownloadButton>button {
        border-radius: 12px !important;
    }
    .tag-chip {
        display:inline-flex;
        align-items:center;
        padding:2px 10px;
        border-radius:12px;
        font-size:0.75rem;
        margin-right:6px;
    }
    .tag-chip.success {background:#1B4332;color:#D8F3DC;}
    .tag-chip.info {background:#1D3557;color:#A8DADC;}
    .metric-card {
        border-radius:12px;
        padding:12px 16px;
        background:rgba(255,255,255,0.05);
        border:1px solid rgba(255,255,255,0.08);
    }
    .panel-card {
        padding:20px;
        border-radius:16px;
        background:#111827;
        border:1px solid rgba(255,255,255,0.06);
    }
    .route-summary-table thead tr th {
        background:#0f172a !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
st.markdown("---")


# Cached helpers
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


episodes = load_cached_episodes()
profile = load_cached_profile()
dataset_overview = compute_dataset_overview(tuple(episodes))

if 'data_path' not in st.session_state:
    st.session_state['data_path'] = str(DEFAULT_DATA_PATH)

control_col, main_col = st.columns([1, 3], gap="large")

with control_col:
    st.subheader("Data Path")
    data_path_str = st.text_input(
        "Dataset location",
        value=st.session_state['data_path'],
        label_visibility="collapsed"
    )
    if data_path_str != st.session_state['data_path']:
        st.session_state['data_path'] = data_path_str
    data_path = Path(st.session_state['data_path'])

    if st.button("Load / Cache Data", use_container_width=True, key="load_cache_btn"):
        with st.spinner("Building Parquet cache..."):
            try:
                build_parquet_cache(data_path, CACHE_DIR)
                st.success("Data cached successfully!")

                with st.spinner("Profiling dataset..."):
                    sample_df = load_raw_gz(data_path, nrows=100000)
                    profile = profile_dataset(sample_df)
                    save_profile(profile)
                    st.success("Profile generated!")

                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")

    status_html = ""
    if episodes:
        status_html += "<span class='tag-chip success'>cached</span>"
    else:
        status_html += "<span class='tag-chip info'>no cache</span>"
    if profile:
        status_html += "<span class='tag-chip success'>profiled</span>"
    else:
        status_html += "<span class='tag-chip info'>profiling needed</span>"
    st.markdown(status_html, unsafe_allow_html=True)

    if dataset_overview:
        st.markdown("#### Cache Snapshot")
        stat_cols = st.columns(2)
        stat_cols[0].metric("Rows Cached", f"{dataset_overview['total_rows']:,}")
        stat_cols[1].metric("Decision Groups", f"{dataset_overview['decision_groups']:,}")
        stat_cols = st.columns(2)
        stat_cols[0].metric("Positive Rate", f"{dataset_overview['positive_rate']:.1%}")
        stat_cols[1].metric("Satellites", dataset_overview['satellites'])
    else:
        st.info("Cache metrics will appear after data is loaded.")

    st.markdown("---")

    if not episodes:
        st.warning("No cached episodes detected yet. Load or cache data to continue.")
    else:
        def _default_episode():
            episode_candidates = list(episodes)
            if not episode_candidates:
                return 0
            return 0 if 0 in episode_candidates else episode_candidates[0]

        def _default_tick(ep: int) -> int:
            tick_values = get_ticks(ep, CACHE_DIR)
            if not tick_values:
                return 0
            return 0 if 0 in tick_values else tick_values[0]

        if 'selected_episode' not in st.session_state:
            st.session_state['selected_episode'] = _default_episode()
        if 'selected_tick' not in st.session_state:
            st.session_state['selected_tick'] = _default_tick(st.session_state['selected_episode'])

        st.subheader("Scenario Controls")
        st.caption("Optimized single-shell defaults to Episode 0 / Tick 0")
        active_episode = st.session_state['selected_episode']
        active_tick = st.session_state['selected_tick']
        st.markdown(f"**Active Scenario:** `ep_{active_episode:04d}`, tick `{active_tick}`")

        with st.expander("Override Scenario", expanded=False):
            manual_episode = st.selectbox(
                "Episode",
                options=episodes,
                index=list(episodes).index(active_episode) if active_episode in episodes else 0,
                key="episode_override_select"
            )
            tick_options = get_ticks(manual_episode, CACHE_DIR)
            if not tick_options:
                tick_options = [0]
            manual_tick = st.selectbox(
                "Tick Index",
                options=tick_options,
                index=tick_options.index(active_tick) if manual_episode == active_episode and active_tick in tick_options else 0,
                key="tick_override_select"
            )
            if st.button("Override Scenario", use_container_width=True, key="apply_override_btn"):
                st.session_state['selected_episode'] = manual_episode
                st.session_state['selected_tick'] = manual_tick
                active_episode = manual_episode
                active_tick = manual_tick
                st.success(f"Scenario pinned to Episode {manual_episode}, Tick {manual_tick}")

        st.subheader("Algorithm Selector")
        algo_options = ["comms_optimized", "cpu_optimized", "learned_mlp"]
        default_algo = st.session_state.get('selected_algorithm', "comms_optimized")
        algorithm = st.radio(
            "Routing Strategy",
            options=algo_options,
            index=algo_options.index(default_algo) if default_algo in algo_options else 0,
            format_func=format_algorithm_label,
            key="algo_radio"
        )
        st.session_state['selected_algorithm'] = algorithm

        if algorithm == "cpu_optimized":
            st.markdown("**CPU Optimization Weights**")
            alpha = st.slider("Alpha (Distance)", 0.0, 5.0, DEFAULT_ALPHA, 0.1)
            beta = st.slider("Beta (CPU Load)", 0.0, 5.0, DEFAULT_BETA, 0.1)
            gamma = st.slider("Gamma (Queue)", 0.0, 5.0, DEFAULT_GAMMA, 0.1)
            kappa = st.slider("Kappa (Health)", 0.0, 20.0, DEFAULT_KAPPA, 0.5)
            nonprogress_penalty = st.slider("Non-progress Penalty", 0.0, 200.0, DEFAULT_NONPROGRESS_PENALTY, 10.0)
        else:
            alpha = DEFAULT_ALPHA
            beta = DEFAULT_BETA
            gamma = DEFAULT_GAMMA
            kappa = DEFAULT_KAPPA
            nonprogress_penalty = DEFAULT_NONPROGRESS_PENALTY

        hop_cap = st.slider("Hop Limit", 1, 20, DEFAULT_HOP_CAP, help="Maximum hops allowed for all algorithms")

        if algorithm == "learned_mlp":
            st.subheader("Model Training")
            if st.button("Train Model", use_container_width=True, key="train_model_btn"):
                with st.spinner("Training model..."):
                    try:
                        def sample_episode(episode: int, frac: float) -> pd.DataFrame:
                            df_episode = load_partition(episode, CACHE_DIR)
                            return sample_decision_groups(df_episode, frac=frac, random_state=42)

                        train_parts = []
                        if len(episodes) > 0:
                            train_parts.append(sample_episode(episodes[0], 0.3))
                        if len(episodes) > 1:
                            train_parts.append(sample_episode(episodes[1], 0.3))

                        if not train_parts:
                            st.error("Need at least one episode to train.")
                            st.stop()

                        train_df = pd.concat(train_parts, ignore_index=True)
                        val_df = sample_episode(episodes[2], 0.2) if len(episodes) > 2 else None

                        ranker = LearnedRanker()
                        report = ranker.train(train_df, val_df)
                        ranker.save(MODEL_PATH)
                        save_train_report(report)
                        st.success(f"Model trained! ({report['epochs_trained']} epochs)")
                    except Exception as e:
                        st.error(f"Training error: {e}")

            if MODEL_PATH.exists():
                st.info(f"Model available at {MODEL_PATH}")
            else:
                st.warning("No trained model found. Train one above.")

selected_episode = st.session_state.get('selected_episode', 0)
selected_tick = st.session_state.get('selected_tick', 0)
algorithm = st.session_state.get('selected_algorithm', "comms_optimized")

if not episodes:
    with main_col:
        st.warning("Load the constellation dataset to unlock the Route Explorer.")
        st.stop()

with main_col:
    st.header("Route Explorer")

    controls_col1, controls_col2, controls_col3 = st.columns([3, 3, 1])
    with controls_col1:
        num_routes = st.number_input("Routes to find", min_value=5, max_value=100, value=20, step=5)
    with controls_col2:
        max_attempts = st.number_input("Max Attempts", min_value=100, max_value=5000, value=2000, step=100)
    with controls_col3:
        compute_btn = st.button("Generate Routes", use_container_width=True)

    hop_filter = st.multiselect(
        "Filter by Hop Count",
        options=list(range(2, hop_cap + 1)),
        default=[],
        help="Show only routes with specific hop counts (empty = show all)"
    )

    if compute_btn:
        with st.spinner("Loading episode data..."):
            episode_df = load_episode_partition(selected_episode)

        with st.spinner(f"Computing {num_routes} routes with {format_algorithm_label(algorithm)}..."):
            try:
                tick_df = episode_df[episode_df['tick_idx'] == selected_tick]
                unique_scenarios = tick_df[['src', 'dst']].drop_duplicates()

                if len(unique_scenarios) == 0:
                    st.error(f"No routing scenarios found for tick {selected_tick}")
                    st.stop()

                if algorithm in ['comms_optimized', 'cpu_optimized']:
                    selector = BaselineSelector(
                        'progress_greedy' if algorithm == 'comms_optimized' else 'progress_compute',
                        alpha=alpha,
                        beta=beta,
                        gamma=gamma,
                        kappa=kappa,
                        nonprogress_penalty=nonprogress_penalty
                    )
                    router = Router(selector, hop_cap=hop_cap)
                elif algorithm == 'learned_mlp':
                    if not MODEL_PATH.exists():
                        st.error("No trained model found. Please train a model first.")
                        st.stop()
                    selector = LearnedRanker()
                    selector.load(MODEL_PATH)
                    router = LearnedPathRouter(selector, hop_cap=hop_cap)
                else:
                    st.error(f"Unknown algorithm: {algorithm}")
                    st.stop()

                routes = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                attempts = 0
                scenario_pool = unique_scenarios.copy()

                while len(routes) < num_routes and attempts < max_attempts:
                    if len(scenario_pool) == 0:
                        scenario_pool = unique_scenarios.copy()

                    scenario = scenario_pool.sample(n=1, random_state=attempts).iloc[0]
                    scenario_pool = scenario_pool.drop(scenario.name)

                    src_sat = scenario['src']
                    dst_sat = scenario['dst']
                    attempts += 1

                    status_text.text(f"Searching... Found {len(routes)}/{num_routes} (attempt {attempts})")

                    route_result = router.route(
                        episode_df,
                        src=src_sat,
                        dst=dst_sat,
                        tick_idx=selected_tick,
                        episode=selected_episode
                    )

                    if route_result.success:
                        hops = len(route_result.path) - 1 if route_result.path else 0
                        proc_node = getattr(route_result, 'proc_node', getattr(route_result, 'master_node', 'N/A'))

                        if hasattr(route_result, 'get_aggregates'):
                            agg = route_result.get_aggregates()
                            total_time = agg.get('total_time', agg.get('total_delay_s', agg.get('total_edge_cost', 0.0)))
                            comm_delay = agg.get('total_comm_delay', agg.get('total_delay_s', 0.0))
                            proc_delay = agg.get('total_proc_delay', 0.0)
                            avg_cpu = agg.get('avg_cpu_load', 0.0)
                            avg_snr = agg.get('avg_snr_dB', 0.0)
                        else:
                            total_time = 0.0
                            comm_delay = 0.0
                            proc_delay = 0.0
                            avg_cpu = 0.0
                            avg_snr = 0.0

                        routes.append({
                            'id': len(routes),
                            'src': src_sat,
                            'dst': dst_sat,
                            'algorithm': format_algorithm_label(algorithm),
                            'algorithm_key': algorithm,
                            'master_node': getattr(route_result, 'master_node', 'N/A'),
                            'proc_node': proc_node,
                            'hops': hops,
                            'path': '  '.join(route_result.path),
                            'total_time': total_time,
                            'comm_delay': comm_delay,
                            'proc_delay': proc_delay,
                            'avg_cpu': avg_cpu,
                            'avg_snr': avg_snr,
                            'route_result': route_result
                        })

                    progress_bar.progress(min(attempts / max_attempts, len(routes) / num_routes))

                progress_bar.empty()
                status_text.empty()

                st.session_state['routes'] = routes
                st.session_state['episode_df'] = episode_df
                st.session_state['attempts'] = attempts

                if len(routes) == num_routes:
                    success_rate = 100 * len(routes) / attempts if attempts > 0 else 0
                    st.success(f"Found {len(routes)} successful routes (success {success_rate:.1f}%).")
                else:
                    st.warning(f"Found {len(routes)}/{num_routes} routes after {attempts} attempts.")

            except Exception as e:
                st.error(f"Error: {e}")
                import traceback
                st.code(traceback.format_exc())

    results_tab, analytics_inner_tab, orbit_inner_tab, mission_inner_tab = st.tabs(
        ["Results", "Analytics", "Orbit Viz", "Mission Operations"]
    )

    with results_tab:
        if 'routes' in st.session_state and len(st.session_state['routes']) > 0:
            routes = st.session_state['routes']

            if hop_filter:
                filtered_routes = [r for r in routes if r['hops'] in hop_filter]
            else:
                filtered_routes = routes

            st.markdown("### Available Routes")
            st.caption(f"Showing {len(filtered_routes)}/{len(routes)} routes")

            if len(filtered_routes) == 0:
                st.warning("No routes match the selected hop count filter.")
            else:
                summary_data = []
                for route in filtered_routes:
                    summary_data.append({
                        'ID': route['id'],
                        'Algorithm': route['algorithm'],
                        'Source': route['src'],
                        'Destination': route['dst'],
                        'Hops': route['hops'],
                        'Master Node': route['master_node'],
                        'Proc Node': route['proc_node'],
                        'Total Time (s)': f"{route['total_time']:.4f}",
                        'Comm (s)': f"{route['comm_delay']:.4f}",
                        'Proc (s)': f"{route['proc_delay']:.4f}",
                        'Avg SNR (dB)': f"{route['avg_snr']:.1f}"
                    })

                summary_df = pd.DataFrame(summary_data)
                _safe_dataframe(summary_df, use_container_width=True, height=400)

                st.markdown("### Route Details")
                route_map = {r['id']: r for r in filtered_routes}
                selected_route_id = st.selectbox(
                    "Select a route to view details:",
                    options=[r['id'] for r in filtered_routes],
                    format_func=lambda x: f"Route {x}: {route_map[x]['src']} -> {route_map[x]['dst']} ({route_map[x]['hops']} hops)"
                )

                if selected_route_id is not None:
                    route = route_map[selected_route_id]
                    route_result = route['route_result']

                    path_nodes = route_result.path
                    proc_node = route['proc_node']
                    highlighted_path = ' -> '.join([
                        f"**{node}** (PROC)" if node == proc_node else node
                        for node in path_nodes
                    ])

                    st.markdown(f"**Path:** {highlighted_path}")

                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.metric("Algorithm", route['algorithm'])
                        st.metric("Master Node", route['master_node'])
                        st.metric("Processing Node", route['proc_node'])

                    with col2:
                        st.metric("Hops", route['hops'])
                        st.metric("Total Time", f"{route['total_time']:.4f} s")

                    with col3:
                        st.metric("Comm Delay", f"{route['comm_delay']:.4f} s")
                        st.metric("Proc Delay", f"{route['proc_delay']:.4f} s")

                    with col4:
                        st.metric("Avg CPU Load", f"{route['avg_cpu']:.1%}")
                        st.metric("Avg SNR", f"{route['avg_snr']:.1f} dB")

                    if len(route_result.hop_data) > 0:
                        st.markdown("#### Hop-by-Hop Details")
                        _safe_dataframe(route_result.hop_data, use_container_width=True)

                        csv = route_result.hop_data.to_csv(index=False)
                        st.download_button(
                            label="Download Hop Data CSV",
                            data=csv,
                            file_name=f"route_{route['id']}_{route['src']}_to_{route['dst']}.csv",
                            mime="text/csv"
                        )
                    else:
                        st.info("No hop data available for this route.")
        else:
            st.info("Click 'Generate Routes' to explore multiple routing scenarios")


# Analytics Tab (Hop analysis + algorithm comparison)
with analytics_inner_tab:
    hop_tab, compare_tab = st.tabs(
        ["Hop Analysis", "Algorithm Comparison"]
    )

    with hop_tab:
        st.subheader("Per-Hop Analysis")

        if 'routes' in st.session_state and len(st.session_state['routes']) > 0:
            routes = st.session_state['routes']
            route_map = {r['id']: r for r in routes}

            route_id = st.selectbox(
                "Select route for hop analysis:",
                options=[r['id'] for r in routes],
                format_func=lambda x: f"Route {x} - {route_map[x]['algorithm']}: {route_map[x]['src']} -> {route_map[x]['dst']} ({route_map[x]['hops']} hops)"
            )

            if route_id is not None:
                route = route_map[route_id]
                route_result = route['route_result']

                if route_result.success and len(route_result.hop_data) > 0:
                    st.dataframe(
                        route_result.hop_data,
                        use_container_width=True,
                        height=400
                    )

                    csv = route_result.hop_data.to_csv(index=False)
                    st.download_button(
                        label="Download Hop Data CSV",
                        data=csv,
                        file_name=f"route_{route['src']}_to_{route['dst']}_ep{selected_episode}_tick{selected_tick}.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No hop data available for this route.")
        else:
            st.info("No routes generated yet. Go to the Route Explorer tab and generate routes first.")


# Algorithm comparison tab content
    with compare_tab:
        st.subheader("Algorithm Comparison")
        st.markdown("Randomly sample a scenario and compare all routing strategies automatically.")

        shuffle_button = st.button("Shuffle Scenario & Compare", type="primary", key="compare_shuffle")
        compare_state = st.session_state.get('compare_results')

        if shuffle_button:
            episode_df = load_episode_partition(selected_episode)
            tick_df = episode_df[episode_df['tick_idx'] == selected_tick]
            unique_pairs = tick_df[['src', 'dst']].drop_duplicates()

            if len(unique_pairs) == 0:
                st.error(f"No scenarios available for Episode {selected_episode}, Tick {selected_tick}.")
            else:
                rand_state = int(np.random.randint(0, 1_000_000))
                scenario = unique_pairs.sample(n=1, random_state=rand_state).iloc[0]
                src_sat = scenario['src']
                dst_sat = scenario['dst']

                st.markdown("---")
                st.subheader(f"Comparing: {src_sat} -> {dst_sat} (Episode {selected_episode}, Tick {selected_tick})")

                algorithms = {}
                selector_greedy = BaselineSelector('progress_greedy')
                algorithms['Comms Optimized'] = Router(selector_greedy, hop_cap=hop_cap)

                selector_compute = BaselineSelector(
                    'progress_compute',
                    alpha=DEFAULT_ALPHA, beta=DEFAULT_BETA, gamma=DEFAULT_GAMMA,
                    kappa=DEFAULT_KAPPA, nonprogress_penalty=DEFAULT_NONPROGRESS_PENALTY
                )
                algorithms['CPU Optimized'] = Router(selector_compute, hop_cap=hop_cap)

                if MODEL_PATH.exists():
                    learned = LearnedRanker()
                    learned.load(MODEL_PATH)
                    algorithms['Learned MLP (Path)'] = LearnedPathRouter(learned, hop_cap=hop_cap)
                else:
                    st.warning("Learned MLP model not found. Only comparing baseline algorithms.")

                proc_delay_config = ProcessingDelayConfig(lambda_util=2.0, health_penalty=1000.0)
                proc_delay_model = ProcessingDelayModel(proc_delay_config)
                algorithms['ProcessOnce (Dijkstra)'] = ProcessOnceRouter(proc_delay_model=proc_delay_model, hop_cap=hop_cap)

                results = {}

                with st.spinner("Running comparison..."):
                    for algo_name, router in algorithms.items():
                        try:
                            route_result = router.route(
                                episode_df,
                                src=src_sat,
                                dst=dst_sat,
                                tick_idx=selected_tick,
                                episode=selected_episode
                            )
                            results[algo_name] = route_result
                        except Exception as e:
                            st.error(f"Error running {algo_name}: {e}")
                            results[algo_name] = None

                st.session_state['compare_results'] = {
                    'src': src_sat,
                    'dst': dst_sat,
                    'episode': selected_episode,
                    'tick': selected_tick,
                    'results': results
                }
                compare_state = st.session_state['compare_results']

        if compare_state:
            src_sat = compare_state['src']
            dst_sat = compare_state['dst']
            st.markdown("---")
            st.subheader(f"Latest Comparison: {src_sat} -> {dst_sat} (Episode {compare_state['episode']}, Tick {compare_state['tick']})")

            results = compare_state['results']

            st.markdown("### Results Comparison")
            comparison_data = []
            for algo_name, result in results.items():
                if result is None:
                    comparison_data.append({
                        'Algorithm': algo_name,
                        'Success': 'No',
                        'Hops': '-',
                        'Path Length': '-',
                        'Processing Node': '-',
                        'Timing': '-',
                        'Failure Reason': 'Error'
                    })
                elif result.success:
                    hops = len(result.path) - 1 if result.path else 0
                    proc_node = getattr(result, 'proc_node', getattr(result, 'master_node', 'N/A'))

                    if hasattr(result, 'get_aggregates'):
                        agg = result.get_aggregates()
                        if 'total_time' in agg:
                            timing = f"{agg['total_time']:.4f}s (comm: {agg.get('total_comm_delay', 0):.4f}s, proc: {agg.get('total_proc_delay', 0):.4f}s)"
                        elif 'total_delay_s' in agg:
                            timing = f"{agg['total_delay_s']:.4f}s"
                        else:
                            timing = 'N/A'
                    else:
                        timing = 'N/A (legacy router)'

                    comparison_data.append({
                        'Algorithm': algo_name,
                        'Success': 'Yes',
                        'Hops': hops,
                        'Path Length': len(result.path),
                        'Processing Node': proc_node,
                        'Timing': timing,
                        'Failure Reason': '-'
                    })
                else:
                    comparison_data.append({
                        'Algorithm': algo_name,
                        'Success': 'No',
                        'Hops': '-',
                        'Path Length': '-',
                        'Processing Node': '-',
                        'Timing': '-',
                        'Failure Reason': result.failure_reason
                    })

            comparison_df = pd.DataFrame(comparison_data)
            _safe_dataframe(comparison_df, use_container_width=True)

            st.markdown("### Path Details")
            for algo_name, result in results.items():
                if result and result.success:
                    with st.expander(f"{algo_name} - Path"):
                        proc_node = getattr(result, 'proc_node', None)
                        master_node = getattr(result, 'master_node', None)

                        if proc_node:
                            path_str = ' -> '.join([
                                f"**{node}** (PROC)" if node == proc_node else node
                                for node in result.path
                            ])
                        elif master_node:
                            path_str = ' -> '.join([
                                f"**{node}** (MASTER)" if node == master_node else node
                                for node in result.path
                            ])
                        else:
                            path_str = ' -> '.join(result.path)

                        st.markdown(f"**Path ({len(result.path)} nodes, {len(result.path)-1} hops):** {path_str}")

                        if len(result.hop_data) > 0:
                            _safe_dataframe(result.hop_data, use_container_width=True)
                        else:
                            st.info("No hop data available for this algorithm.")
        else:
            st.info("Click 'Shuffle Scenario & Compare' to run a randomized comparison.")


# Orbit Visualization Tab
with orbit_inner_tab:
    st.header("Satellite Constellation & Route")

    if 'routes' in st.session_state and len(st.session_state['routes']) > 0:
        routes = st.session_state['routes']
        route_map = {r['id']: r for r in routes}

        route_id = st.selectbox(
            "Select route to visualize:",
            options=[r['id'] for r in routes],
            format_func=lambda x: f"Route {x} - {route_map[x]['algorithm']}: {route_map[x]['src']} -> {route_map[x]['dst']} ({route_map[x]['hops']} hops)",
            key="viz_route_select"
        )

        if route_id is not None:
            route = route_map[route_id]
            route_result = route['route_result']

            @st.cache_data
            def load_sats_for_episode(episode):
                return get_sats(episode, CACHE_DIR)

            sats = load_sats_for_episode(selected_episode)

            time_phase = st.slider(
                "Orbital Phase",
                min_value=0.0,
                max_value=1.0,
                value=float(selected_tick % 100) / 100.0,
                step=0.01,
                help="Advances satellite positions along their orbits"
            )

            fig = create_orbit_visualization(
                satellites=route_result.path if route_result.success else sats,
                src=route['src'],
                dst=route['dst'],
                path=route_result.path if route_result.success else None,
                time_phase=time_phase,
                show_earth=True
            )

            st.plotly_chart(fig, use_container_width=True)

            st.caption("**Note:** Orbits are synthetic and deterministic based on satellite IDs. No STK integration.")
    else:
        st.info("Generate routes first in the Route Explorer tab to visualize them.")

with mission_inner_tab:
    st.subheader("Mission Operations")
    st.caption("Unified surface: stable embedded mission page by default.")
    mission_mode_labels = [
        "Integrated Controls (Lite, Recommended)",
        "Embedded (Stable)",
        "Integrated Controls (Experimental)",
    ]
    mission_mode_label = st.radio(
        "Mission UI Mode",
        options=mission_mode_labels,
        horizontal=True,
        key="mission_ui_mode",
    )
    mission_mode_map = {
        "Integrated Controls (Lite, Recommended)": "integrated_lite",
        "Embedded (Stable)": "embedded",
        "Integrated Controls (Experimental)": "integrated_experimental",
    }
    mission_mode = mission_mode_map.get(mission_mode_label, "integrated_lite")

    if mission_mode == "embedded":
        mission_base_url = st.text_input(
            "Mission UI Base URL",
            value=DEFAULT_CEN_BASE_URL,
            help="Use 127.0.0.1 for local control, or LAN IP when needed.",
            key="mission_base_url_embedded",
        )
        mission_url = f"{mission_base_url.rstrip('/')}/mission/ui"
        st.markdown(f"Embedded source: {mission_url}")
        st.code(
            "python satellite_HIL/emulator/cen_server.py --oef contacts_5sat_intermittent_1500km.json --host 0.0.0.0 --port 8000"
        )
        components.iframe(mission_url, height=980, scrolling=True)
    elif mission_mode == "integrated_lite":
        try:
            render_mission_operations_tab(show_snapshots=False)
        except Exception as exc:
            st.error(f"Mission Operations crashed: {exc}")
            import traceback
            st.code(traceback.format_exc())
    else:
        try:
            render_mission_operations_tab(show_snapshots=True)
        except Exception as exc:
            st.error(f"Mission Operations crashed: {exc}")
            import traceback
            st.code(traceback.format_exc())


# Footer
st.markdown("---")
st.caption(f"Built with Streamlit  Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
