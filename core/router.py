"""
Multi-hop routing with fallback to graph search.
"""
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
import logging
import networkx as nx

from .config import DEFAULT_HOP_CAP, COMM_RANGE_KM
from .baselines import BaselineSelector
from .learned_ranker import LearnedRanker
from .feature_engineering import add_derived_features

logger = logging.getLogger(__name__)


class RouteResult:
    """
    Container for routing results.
    """

    def __init__(self, success: bool, path: List[str], hop_data: pd.DataFrame,
                 master_node: Optional[str] = None, failure_reason: Optional[str] = None):
        """
        Args:
            success: Whether routing succeeded
            path: List of satellite IDs in route
            hop_data: DataFrame with per-hop metrics
            master_node: First hop selected (master node)
            failure_reason: Reason for failure if not successful
        """
        self.success = success
        self.path = path
        self.hop_data = hop_data
        self.master_node = master_node
        self.failure_reason = failure_reason

    def get_aggregates(self) -> Dict[str, Any]:
        """
        Compute aggregate metrics across all hops.
        """
        if self.hop_data is None or len(self.hop_data) == 0:
            return {}

        aggregates = {
            'hop_count': len(self.hop_data),
            'total_delay_s': self.hop_data['delay_s'].sum(),
            'min_snr_dB': self.hop_data['snr_dB'].min(),
            'max_snr_dB': self.hop_data['snr_dB'].max(),
            'avg_snr_dB': self.hop_data['snr_dB'].mean(),
            'max_cpu_load': self.hop_data['cand_cpu_load'].max(),
            'avg_cpu_load': self.hop_data['cand_cpu_load'].mean(),
            'total_queue': self.hop_data['cand_compute_queue'].sum(),
            'any_health_bad': bool(self.hop_data['cand_health_bad'].max() > 0),
            'progress_hops': int((self.hop_data['delta_dst_km'] > 0).sum()),
            'total_distance_progress_km': self.hop_data['delta_dst_km'].sum(),
        }

        return aggregates

    def __repr__(self):
        if self.success:
            return f"RouteResult(success=True, path={' -> '.join(self.path)}, hops={len(self.path)-1})"
        else:
            return f"RouteResult(success=False, reason={self.failure_reason})"


class Router:
    """
    Multi-hop router with multiple selection strategies.
    """

    def __init__(self, selector, hop_cap: int = DEFAULT_HOP_CAP):
        """
        Args:
            selector: Candidate selector (BaselineSelector or LearnedRanker)
            hop_cap: Maximum number of hops allowed
        """
        self.selector = selector
        self.hop_cap = hop_cap
        self._cached_graph = None
        self._cached_tick = None
        self._current_tick_df = None  # Full tick data for GNN/RL selectors

    def route(self, df: pd.DataFrame, src: str, dst: str,
              tick_idx: int, episode: int) -> RouteResult:
        """
        Compute multi-hop route from src to dst.

        Args:
            df: Episode DataFrame (already filtered to correct episode)
            src: Source satellite
            dst: Destination satellite
            tick_idx: Tick index
            episode: Episode number

        Returns:
            RouteResult object
        """
        logger.info(f"Routing from {src} to {dst} at tick {tick_idx}")

        # Check if dataframe is empty or missing required columns
        if len(df) == 0 or 'tick_idx' not in df.columns:
            return RouteResult(
                success=False,
                path=[src],
                hop_data=pd.DataFrame(),
                master_node=None,
                failure_reason=f"No data available (empty dataframe or missing columns)"
            )

        # Filter to specific tick
        tick_df = df[df['tick_idx'] == tick_idx].copy()

        if len(tick_df) == 0:
            return RouteResult(
                success=False,
                path=[src],
                hop_data=pd.DataFrame(),
                master_node=None,
                failure_reason=f"No data available for tick {tick_idx}"
            )

        # Clear or keep cache depending on tick
        if self._cached_tick != tick_idx:
            self._cached_graph = None
            self._cached_tick = tick_idx

        # Ensure derived features
        tick_df = add_derived_features(tick_df)

        # Store full tick data for GNN/RL selectors
        self._current_tick_df = tick_df

        # Initialize routing state
        current = src
        path = [src]
        hop_records = []
        visited = {src}

        for hop_num in range(self.hop_cap):
            # Check if reached destination
            if current == dst:
                logger.info(f"Reached destination in {hop_num} hops")
                break

            # Try to find exact decision group for (current, dst)
            group = tick_df[
                (tick_df['src'] == current) &
                (tick_df['dst'] == dst) &
                (~tick_df['candidate'].isin(visited))
            ]

            if len(group) == 0:
                # No exact (current, dst) group — use ANY group with same src
                # Recalculate dst-relative columns using graph distances
                any_src_group = tick_df[
                    (tick_df['src'] == current) &
                    (~tick_df['candidate'].isin(visited))
                ]
                if len(any_src_group) > 0:
                    group = any_src_group.drop_duplicates(subset=['candidate']).copy()
                    group['dst'] = dst

                    # Recalculate distance-to-dst using graph shortest path weights
                    # Build graph if not cached
                    if self._cached_graph is None:
                        self._build_graph_cache(tick_df)
                    G = self._cached_graph

                    # Compute graph distance from each candidate to dst
                    for idx in group.index:
                        cand = group.loc[idx, 'candidate']
                        try:
                            cand_path = nx.shortest_path(G, cand, dst, weight='weight')
                            group.loc[idx, 'cand_to_dst_km'] = sum(
                                G[cand_path[i]][cand_path[i+1]].get('weight', 1000)
                                for i in range(len(cand_path) - 1)
                            )
                        except (nx.NetworkXNoPath, nx.NodeNotFound):
                            group.loc[idx, 'cand_to_dst_km'] = 99999.0

                    # Recompute self_to_dst_km
                    try:
                        self_path = nx.shortest_path(G, current, dst, weight='weight')
                        self_dist = sum(
                            G[self_path[i]][self_path[i+1]].get('weight', 1000)
                            for i in range(len(self_path) - 1)
                        )
                        group['self_to_dst_km'] = self_dist
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        group['self_to_dst_km'] = 99999.0

                    # Recompute derived features
                    group['delta_dst_km'] = group['self_to_dst_km'] - group['cand_to_dst_km']
                    group['progress_flag'] = (group['delta_dst_km'] > 0).astype(int)
                    logger.debug(f"Using src-only fallback for ({current}, {dst}) with {len(group)} candidates")

            if len(group) > 0:
                # Direct decision group exists (or src-only fallback)
                try:
                    selected = self.selector.select_candidate(
                        group, tick_df=tick_df, hop_num=hop_num, hop_cap=self.hop_cap
                    )
                    next_hop = selected['candidate']
                    hop_record = selected.to_dict()
                except Exception as e:
                    logger.error(f"Error selecting candidate: {e}")
                    return RouteResult(
                        success=False,
                        path=path,
                        hop_data=pd.DataFrame(hop_records),
                        master_node=path[1] if len(path) > 1 else None,
                        failure_reason=f"Selector error at hop {hop_num}: {e}"
                    )
            else:
                # No candidates at all from this node, use graph fallback
                logger.warning(f"No direct group for ({current}, {dst}), using graph fallback")
                next_hop, hop_record = self._graph_fallback(tick_df, current, dst, visited)

                if next_hop is None:
                    return RouteResult(
                        success=False,
                        path=path,
                        hop_data=pd.DataFrame(hop_records),
                        master_node=path[1] if len(path) > 1 else None,
                        failure_reason=f"No path found at hop {hop_num} from {current}"
                    )

            # Check for cycles
            if next_hop in visited:
                return RouteResult(
                    success=False,
                    path=path,
                    hop_data=pd.DataFrame(hop_records),
                    master_node=path[1] if len(path) > 1 else None,
                    failure_reason=f"Cycle detected: {next_hop} already visited"
                )

            # Add hop
            path.append(next_hop)
            visited.add(next_hop)
            hop_records.append(hop_record)

            # Update current
            current = next_hop

        # Check if reached destination
        if current == dst:
            master_node = path[1] if len(path) > 1 else None
            return RouteResult(
                success=True,
                path=path,
                hop_data=pd.DataFrame(hop_records),
                master_node=master_node,
                failure_reason=None
            )
        else:
            return RouteResult(
                success=False,
                path=path,
                hop_data=pd.DataFrame(hop_records),
                master_node=path[1] if len(path) > 1 else None,
                failure_reason=f"Hop limit reached ({self.hop_cap}), destination not reached"
            )

    def _build_graph_cache(self, tick_df: pd.DataFrame) -> None:
        """Build directed graph from all edges at this tick. Uses dst-independent weights."""
        G = nx.DiGraph()
        invalid_edges = 0

        for _, row in tick_df.iterrows():
            edge_src = row['src']
            edge_candidate = row['candidate']

            # Validate communication range if distance is available
            if 'src_to_cand_km' in row.index:
                src_to_cand_dist = row['src_to_cand_km']
                if src_to_cand_dist > COMM_RANGE_KM:
                    invalid_edges += 1
                    continue
                weight = src_to_cand_dist  # Destination-independent weight
            else:
                weight = 1.0  # Unit weight fallback

            G.add_edge(edge_src, edge_candidate, weight=weight, data=row)

        if invalid_edges > 0:
            logger.warning(f"Filtered {invalid_edges} edges exceeding {COMM_RANGE_KM}km communication range")

        self._cached_graph = G

    def _graph_fallback(self, tick_df: pd.DataFrame, src: str, dst: str,
                       visited: set) -> Tuple[Optional[str], Optional[Dict]]:
        """
        Use graph search to find next hop when no direct decision group exists.

        Args:
            tick_df: DataFrame for current tick
            src: Current node
            dst: Destination
            visited: Set of already visited nodes

        Returns:
            (next_hop, hop_record) or (None, None) if no path found
        """
        if self._cached_graph is None:
            self._build_graph_cache(tick_df)
            
        G = self._cached_graph.copy()
        
        # Remove visited nodes from the graph to prevent cycles during shortest_path computation
        nodes_to_remove = [node for node in visited if node in G and node != src]
        G.remove_nodes_from(nodes_to_remove)

        # Find shortest path from src to dst
        try:
            path = nx.shortest_path(G, src, dst, weight='weight')

            if len(path) >= 2:
                next_hop = path[1]

                # Get edge data
                edge_data = G[src][next_hop]['data']
                hop_record = edge_data.to_dict() if hasattr(edge_data, 'to_dict') else edge_data

                logger.info(f"Graph fallback: {src} -> {next_hop}")
                return next_hop, hop_record
            else:
                return None, None

        except (nx.NetworkXNoPath, nx.NodeNotFound):
            logger.warning(f"No path found in graph from {src} to {dst}")
            return None, None


class GNNSelector:
    """
    Adapter that wraps GNNEnhancedRanker to conform to select_candidate(group) interface.
    Builds a tick-level graph, runs the GAT forward pass, and scores each candidate.
    """

    def __init__(self, model, build_graph_fn, scaler):
        self.model = model
        self.build_graph_fn = build_graph_fn
        self.scaler = scaler
        self._tick_cache = {}

    def select_candidate(self, group: pd.DataFrame, **kwargs) -> pd.Series:
        import torch
        from .feature_engineering import add_derived_features, add_temporal_features, add_neighborhood_features

        # Use full tick data for graph building (Fix #2)
        tick_df = kwargs.get('tick_df', group)

        # Apply temporal/neighborhood features if missing (Fix #5)
        if 'cand_cpu_ema' not in tick_df.columns:
            try:
                tick_df = add_temporal_features(tick_df)
                tick_df = add_neighborhood_features(tick_df)
            except Exception:
                pass

        group = add_derived_features(group)

        # Build graph from FULL TICK data (not just the group)
        try:
            node_map, x_graph, edge_index = self.build_graph_fn(tick_df)
        except Exception:
            # Fall back to distance-based selection
            return group.loc[group['cand_to_dst_km'].idxmin()]

        # Prepare edge features
        X_edge = self.scaler.transform(group)

        src_indices = group['src'].map(node_map).values
        cand_indices = group['candidate'].map(node_map).values

        if np.any(pd.isna(src_indices)) or np.any(pd.isna(cand_indices)):
            return group.loc[group['cand_to_dst_km'].idxmin()]

        src_t = torch.tensor(src_indices, dtype=torch.long)
        cand_t = torch.tensor(cand_indices, dtype=torch.long)
        edge_t = torch.tensor(X_edge, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            scores = self.model(x_graph, edge_index, src_t, cand_t, edge_t)
            scores = scores.squeeze(-1).numpy()

        best_idx = group.index[scores.argmax()]
        return group.loc[best_idx]


class GNNRLSelector:
    """
    Adapter that wraps the combined GNN+RL agent.
    Uses GNN embeddings concatenated with state features for the RL actor.
    """

    def __init__(self, agent, gnn=None, build_graph_fn=None):
        self.agent = agent
        self.gnn = gnn
        self.build_graph_fn = build_graph_fn
        self._node_map_cache = {}
        self._embedding_cache = {}

    def _get_gnn_embedding(self, tick_df, sat_name):
        """Get GNN embedding for a satellite."""
        import torch

        if self.gnn is None or self.build_graph_fn is None:
            return np.zeros(16, dtype=np.float32)

        cache_key = id(tick_df)
        if cache_key not in self._embedding_cache:
            try:
                node_map, x_graph, edge_index = self.build_graph_fn(tick_df)
                self.gnn.eval()
                with torch.no_grad():
                    embeddings = self.gnn(x_graph, edge_index).numpy()
                self._node_map_cache[cache_key] = node_map
                self._embedding_cache[cache_key] = embeddings
            except Exception:
                return np.zeros(16, dtype=np.float32)

        node_map = self._node_map_cache.get(cache_key, {})
        embeddings = self._embedding_cache.get(cache_key)

        if sat_name in node_map and embeddings is not None:
            return embeddings[node_map[sat_name]]
        return np.zeros(16, dtype=np.float32)

    def select_candidate(self, group: pd.DataFrame, **kwargs) -> pd.Series:
        """Select best candidate using GNN+RL agent."""
        from .feature_engineering import add_derived_features

        group = add_derived_features(group)

        if len(group) == 0:
            raise ValueError("Empty candidate group")

        # Get hop info (Fix #3)
        hop_num = kwargs.get('hop_num', 0)
        hop_cap = kwargs.get('hop_cap', 10)
        tick_df = kwargs.get('tick_df', group)

        # Build state observation from first row
        row0 = group.iloc[0]
        cand_feat_cols = [
            "cand_to_dst_km", "delta_dst_km",
            "cand_cpu_load", "cand_compute_queue",
            "snr_dB", "delay_s",
        ]

        obs_parts = [float(row0.get(col, 0.0)) for col in cand_feat_cols]
        obs_parts.append(hop_num / max(hop_cap, 1))  # Normalized hop count (Fix #3)
        obs_parts.append(float(row0.get("self_to_dst_km", 0.0)) / 10000.0)
        obs = np.array(obs_parts, dtype=np.float32)

        # Get GNN embedding from full tick data (Fix #2) — only if GNN is available
        if self.gnn is not None:
            gnn_emb = self._get_gnn_embedding(tick_df, row0.get('src', ''))
            augmented_obs = np.concatenate([obs, gnn_emb])
        else:
            augmented_obs = obs

        # Build candidate features
        max_cands = self.agent.max_candidates
        feat_dim = len(cand_feat_cols)
        cand_feats = np.zeros((max_cands, feat_dim), dtype=np.float32)
        n_valid = min(len(group), max_cands)

        for i in range(n_valid):
            row = group.iloc[i]
            for j, col in enumerate(cand_feat_cols):
                cand_feats[i, j] = float(row.get(col, 0.0))

        # Select action via argmax (eval mode)
        import torch
        state_t = torch.tensor(augmented_obs, dtype=torch.float32)
        cand_t = torch.tensor(cand_feats, dtype=torch.float32)

        self.agent.network.eval()
        with torch.no_grad():
            action_probs, _ = self.agent.network(state_t, cand_t, n_valid)
            action = action_probs[:n_valid].argmax().item()

        return group.iloc[action]


def create_router(algorithm: str, hop_cap: int = DEFAULT_HOP_CAP, use_onnx: bool = True, **kwargs) -> Router:
    """
    Factory function to create router with specified algorithm.

    Args:
        algorithm: Algorithm name ('progress_greedy', 'progress_compute',
                   'learned_mlp', 'gnn_ranker', 'gnn_rl_agent')
        hop_cap: Maximum hops
        use_onnx: Attempt to load an ONNX-optimized model if possible. Default True.
        **kwargs: Algorithm-specific parameters

    Returns:
        Router instance
    """
    if algorithm in ['progress_greedy', 'progress_compute']:
        selector = BaselineSelector(algorithm, **kwargs)
    elif algorithm == 'learned_mlp':
        from .learned_ranker import MODEL_PATH
        
        # Check if we should try to load ONNX
        if use_onnx:
            onnx_path = MODEL_PATH.with_suffix('.onnx')
            if onnx_path.exists():
                try:
                    from .inference import RankerInference
                    
                    logger.info(f"Loading optimized ONNX model from {onnx_path}")
                    inference_engine = RankerInference(onnx_path)
                    
                    # Create standard ranker, load weights/scaler, then swap model
                    selector = LearnedRanker()
                    selector.load()
                    selector.model = inference_engine # This duck types .predict correctly
                    selector.model.eval = lambda: None # Mock eval()
                    selector.model.to = lambda x: None # Mock to()
                    
                    # Wrap predict to match PyTorch model signature expected by select_candidate
                    def predict_wrapper(features):
                        features_np = features.cpu().numpy() if hasattr(features, 'cpu') else features
                        scores = inference_engine.predict(features_np)
                        import torch
                        return torch.tensor(scores)
                        
                    selector.model.forward = predict_wrapper
                    selector.model.__call__ = predict_wrapper
                    return Router(selector, hop_cap)

                except Exception as e:
                    logger.warning(f"Failed to load ONNX model. Falling back to PyTorch. Error: {e}")

        # PyTorch fallback
        logger.info("Loading PyTorch LearnedRanker")
        selector = LearnedRanker()
        selector.load()  # Load pre-trained model

    elif algorithm == 'gnn_ranker':
        from .config import GNN_MODEL_PATH
        from .feature_engineering import FeatureScaler

        try:
            from .gnn_encoder import GNNEnhancedRanker, build_graph_from_tick
        except ImportError as e:
            raise ImportError(
                f"GNN ranker requires torch-geometric: {e}. "
                "Install via: pip install torch-geometric torch-scatter"
            )

        scaler = FeatureScaler.load()
        edge_feat_dim = len(scaler.feature_cols)

        model = GNNEnhancedRanker(
            gnn_out_dim=16,
            edge_feat_dim=edge_feat_dim,
            hidden_dim=64,
            dropout=0.2,
        )

        if GNN_MODEL_PATH.exists():
            model.load_weights(GNN_MODEL_PATH)
            logger.info(f"Loaded GNN model from {GNN_MODEL_PATH}")
        else:
            logger.warning("GNN model not found; using randomly initialized weights.")

        selector = GNNSelector(model, build_graph_from_tick, scaler)

    elif algorithm == 'gnn_rl_agent':
        from .config import RL_AGENT_PATH, GNN_MODEL_PATH
        from .rl_agent import RLRoutingAgent

        gnn = None
        build_graph_fn = None
        gnn_embed_dim = 0

        try:
            from .gnn_encoder import GATEncoder, build_graph_from_tick, HAS_PYG
            if HAS_PYG:
                gnn_embed_dim = 16
                gnn = GATEncoder(out_channels=gnn_embed_dim)
                build_graph_fn = build_graph_from_tick
                if GNN_MODEL_PATH.exists():
                    try:
                        from .gnn_encoder import GNNEnhancedRanker
                        full_ranker = GNNEnhancedRanker(gnn_out_dim=gnn_embed_dim)
                        full_ranker.load_weights(GNN_MODEL_PATH)
                        gnn = full_ranker.gnn
                        logger.info("Loaded GNN encoder for RL agent")
                    except Exception:
                        logger.warning("Could not load GNN weights for RL agent.")
        except ImportError:
            logger.warning("torch-geometric not available; RL agent runs without GNN.")

        # RL agent dimensions
        cand_feat_dim = 6
        state_dim = cand_feat_dim + 2  # cand features + hop_count + dist

        agent = RLRoutingAgent(
            state_dim=state_dim,
            candidate_feat_dim=cand_feat_dim,
            max_candidates=20,
            hidden_dim=128,
            gnn_embed_dim=gnn_embed_dim,
        )

        if RL_AGENT_PATH.exists():
            agent = RLRoutingAgent.load(
                RL_AGENT_PATH,
                state_dim=state_dim,
                candidate_feat_dim=cand_feat_dim,
                max_candidates=20,
                hidden_dim=128,
                gnn_embed_dim=gnn_embed_dim,
            )
            logger.info(f"Loaded RL agent from {RL_AGENT_PATH}")
        else:
            logger.warning("RL agent not found; using randomly initialized weights.")

        selector = GNNRLSelector(agent, gnn, build_graph_fn)

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    return Router(selector, hop_cap)

