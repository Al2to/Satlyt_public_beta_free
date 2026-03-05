import streamlit as st
import pandas as pd
import numpy as np
from core.config import DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, DEFAULT_KAPPA, DEFAULT_NONPROGRESS_PENALTY, MODEL_PATH
from core.baselines import BaselineSelector
from core.router import Router
from core.learned_ranker import LearnedRanker
from core.learned_path_router import LearnedPathRouter
from core.process_once_router import ProcessOnceRouter, ProcessingDelayModel, ProcessingDelayConfig

def _safe_dataframe(df: pd.DataFrame, use_container_width: bool = True, height: int | None = None) -> None:
    """Render dataframes across Streamlit versions with graceful fallback."""
    kwargs = {"use_container_width": use_container_width}
    if height is not None:
        kwargs["height"] = height
    try:
        st.dataframe(df, hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(df, **kwargs)

def render_algorithm_comparison(selected_episode: int, selected_tick: int, hop_cap: int, episode_df: pd.DataFrame):
    st.subheader("Algorithm Comparison")
    st.markdown("Randomly sample a scenario and compare all routing strategies automatically.")

    shuffle_button = st.button("Shuffle Scenario & Compare", type="primary", key="compare_shuffle")
    compare_state = st.session_state.get('compare_results')

    if shuffle_button:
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

            # GNN Ranker (Phase 2)
            try:
                from core.router import create_router as _create_router
                gnn_router = _create_router('gnn_ranker', hop_cap=hop_cap)
                algorithms['GNN Ranker'] = gnn_router
            except Exception as e:
                st.warning(f"GNN Ranker unavailable: {e}")

            # GNN+RL Agent (Phase 3)
            try:
                from core.router import create_router as _create_router
                rl_router = _create_router('gnn_rl_agent', hop_cap=hop_cap)
                algorithms['GNN+RL Agent'] = rl_router
            except Exception as e:
                st.warning(f"GNN+RL Agent unavailable: {e}")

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
