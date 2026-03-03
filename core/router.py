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

            # Try to find decision group for (current, dst)
            group = tick_df[
                (tick_df['src'] == current) &
                (tick_df['dst'] == dst)
            ]

            if len(group) > 0:
                # Direct decision group exists
                try:
                    selected = self.selector.select_candidate(group)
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
                # No direct group, use graph fallback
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
            # Build directed graph from all edges at this tick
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
                        logger.warning(f"Edge {edge_src} -> {edge_candidate} exceeds comm range: {src_to_cand_dist:.1f}km > {COMM_RANGE_KM}km")
                        continue

                # Compute edge weight using baseline cost
                # Use simple distance-based weight for graph search
                weight = row['cand_to_dst_km']
                G.add_edge(edge_src, edge_candidate, weight=weight, data=row)

            if invalid_edges > 0:
                logger.warning(f"Filtered {invalid_edges} edges exceeding {COMM_RANGE_KM}km communication range")
                
            self._cached_graph = G
            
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


def create_router(algorithm: str, hop_cap: int = DEFAULT_HOP_CAP, use_onnx: bool = True, **kwargs) -> Router:
    """
    Factory function to create router with specified algorithm.

    Args:
        algorithm: Algorithm name ('progress_greedy', 'progress_compute', 'learned_mlp')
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
                    from .learned_ranker import LearnedRanker
                    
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
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    return Router(selector, hop_cap)
