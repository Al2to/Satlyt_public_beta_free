"""
Expanded-state routing with "process exactly once" constraint.

End-to-end transmission time = Communication delay + Processing delay
Processing happens exactly once on a satellite along the route (not at source).
"""
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple, Set
import logging
import heapq
from dataclasses import dataclass

from .config import DEFAULT_HOP_CAP, COMM_RANGE_KM
from .feature_engineering import add_derived_features

logger = logging.getLogger(__name__)


@dataclass
class ProcessingDelayConfig:
    """Configuration for processing delay model."""
    lambda_util: float = 2.0  # CPU utilization penalty multiplier
    health_penalty: float = 1000.0  # Penalty for unhealthy nodes (in seconds)
    eps: float = 1e-6  # Small epsilon to avoid division by zero


class ProcessingDelayModel:
    """
    Estimates processing delay from compute metrics.

    ProcDelay(node) = BaseProc * UtilPenalty + HealthPenalty

    Where:
    - BaseProc = compute_queue / service_rate
    - UtilPenalty = 1 + λ * cpu_load
    - HealthPenalty = HUGE if health_bad==1 else 0
    """

    def __init__(self, config: Optional[ProcessingDelayConfig] = None):
        """
        Initialize processing delay model.

        Args:
            config: Configuration for delay model
        """
        self.config = config or ProcessingDelayConfig()
        logger.info(f"Initialized ProcessingDelayModel with lambda={self.config.lambda_util}, "
                   f"health_penalty={self.config.health_penalty}s")

    def compute_delay(self, cpu_load: float, compute_queue: float,
                     service_rate: float, health_bad: int) -> float:
        """
        Compute processing delay for a node.

        Args:
            cpu_load: CPU utilization [0, 1]
            compute_queue: Number of queued tasks
            service_rate: Task completion rate [0, 1]
            health_bad: 1 if unhealthy, 0 otherwise

        Returns:
            Processing delay in seconds
        """
        # Base processing delay from queue and service rate
        base_proc = compute_queue / max(service_rate, self.config.eps)

        # Utilization penalty (higher CPU load increases delay)
        cpu_load_clamped = np.clip(cpu_load, 0.0, 1.0)
        util_penalty = 1.0 + self.config.lambda_util * cpu_load_clamped

        # Health penalty
        health_penalty = self.config.health_penalty if health_bad == 1 else 0.0

        proc_delay = base_proc * util_penalty + health_penalty

        return proc_delay

    def __repr__(self):
        return f"ProcessingDelayModel(lambda={self.config.lambda_util}, health_penalty={self.config.health_penalty})"


@dataclass
class NodeFeatures:
    """Aggregated features for a node at a specific tick."""
    satellite: str
    cpu_load: float
    compute_queue: float
    service_rate: float
    health_bad: int


class TimeSliceGraph:
    """
    Directed graph representation of satellite network at a specific time tick.

    Nodes: satellites
    Edges: (src, candidate) pairs with communication delay
    Node features: aggregated compute metrics
    """

    def __init__(self, df: pd.DataFrame, tick_idx: int, episode: int):
        """
        Build time-slice graph from dataset.

        Args:
            df: Dataset DataFrame
            tick_idx: Time tick index
            episode: Episode number
        """
        self.tick_idx = tick_idx
        self.episode = episode

        # Filter to this tick
        self.tick_df = df[(df['tick_idx'] == tick_idx) & (df['episode'] == episode)].copy()

        if len(self.tick_df) == 0:
            raise ValueError(f"No data for episode={episode}, tick_idx={tick_idx}")

        # Build graph structures
        self.edges: Dict[Tuple[str, str], Dict[str, Any]] = {}  # (u, v) -> edge_data
        self.out_edges: Dict[str, List[str]] = {}  # u -> [v1, v2, ...]
        self.node_features: Dict[str, NodeFeatures] = {}

        self._build_graph()

    def _build_graph(self):
        """Build graph from tick DataFrame."""
        logger.info(f"Building time-slice graph for episode={self.episode}, tick={self.tick_idx}")

        # Build edges
        for _, row in self.tick_df.iterrows():
            u = row['src']
            v = row['candidate']

            # Store edge
            edge_key = (u, v)
            if edge_key not in self.edges:
                self.edges[edge_key] = {
                    'delay_s': row['delay_s'],
                    'snr_dB': row['snr_dB'],
                    'distance_km': row.get('src_to_cand_km', 0.0),
                    'time_to_next_down_s': row['time_to_next_down_s']
                }

                # Add to adjacency list
                if u not in self.out_edges:
                    self.out_edges[u] = []
                self.out_edges[u].append(v)

        # Aggregate node features
        self._aggregate_node_features()

        logger.info(f"Graph built: {len(self.node_features)} nodes, {len(self.edges)} edges")

    def _aggregate_node_features(self):
        """
        Aggregate node-level features from edge data.

        Strategy:
        - For node u as source: aggregate self_* features across rows where src==u
        - For node v as candidate: aggregate cand_* features across rows where candidate==v
        - Merge: prefer self_* when available, else use cand_* aggregate
        """
        # Aggregate source features
        src_features = {}
        for sat in self.tick_df['src'].unique():
            src_rows = self.tick_df[self.tick_df['src'] == sat]
            src_features[sat] = {
                'cpu_load': src_rows['self_cpu_load'].median(),
                'compute_queue': src_rows['self_compute_queue'].median(),
                'service_rate': src_rows['self_service_rate'].median(),
                'health_bad': int(src_rows['self_health_bad'].mode()[0])
            }

        # Aggregate candidate features
        cand_features = {}
        for sat in self.tick_df['candidate'].unique():
            cand_rows = self.tick_df[self.tick_df['candidate'] == sat]
            cand_features[sat] = {
                'cpu_load': cand_rows['cand_cpu_load'].median(),
                'compute_queue': cand_rows['cand_compute_queue'].median(),
                'service_rate': cand_rows['cand_service_rate'].median(),
                'health_bad': int(cand_rows['cand_health_bad'].mode()[0])
            }

        # Also include dst nodes
        for sat in self.tick_df['dst'].unique():
            if sat not in src_features and sat not in cand_features:
                # Dst may appear as candidate in other scenarios
                dst_as_cand = self.tick_df[self.tick_df['candidate'] == sat]
                if len(dst_as_cand) > 0:
                    cand_features[sat] = {
                        'cpu_load': dst_as_cand['cand_cpu_load'].median(),
                        'compute_queue': dst_as_cand['cand_compute_queue'].median(),
                        'service_rate': dst_as_cand['cand_service_rate'].median(),
                        'health_bad': int(dst_as_cand['cand_health_bad'].mode()[0])
                    }

        # Merge: prefer src_features when available
        all_satellites = set(src_features.keys()) | set(cand_features.keys())

        for sat in all_satellites:
            if sat in src_features:
                feat = src_features[sat]
            else:
                feat = cand_features[sat]

            self.node_features[sat] = NodeFeatures(
                satellite=sat,
                cpu_load=feat['cpu_load'],
                compute_queue=feat['compute_queue'],
                service_rate=feat['service_rate'],
                health_bad=feat['health_bad']
            )

    def get_edge_delay(self, u: str, v: str) -> Optional[float]:
        """Get communication delay for edge (u, v)."""
        edge_data = self.edges.get((u, v))
        return edge_data['delay_s'] if edge_data else None

    def get_neighbors(self, u: str) -> List[str]:
        """Get outgoing neighbors of node u."""
        return self.out_edges.get(u, [])

    def get_node_features(self, u: str) -> Optional[NodeFeatures]:
        """Get aggregated features for node u."""
        return self.node_features.get(u)

    def __repr__(self):
        return f"TimeSliceGraph(episode={self.episode}, tick={self.tick_idx}, nodes={len(self.node_features)}, edges={len(self.edges)})"


@dataclass
class ExpandedState:
    """
    State in expanded-state graph.

    State = (node, processed_flag)
    - processed_flag: 0 if processing not yet done, 1 if processing completed
    """
    node: str
    processed: int  # 0 or 1

    def __hash__(self):
        return hash((self.node, self.processed))

    def __eq__(self, other):
        return self.node == other.node and self.processed == other.processed

    def __repr__(self):
        return f"({self.node}, p={self.processed})"


@dataclass
class RouteResult:
    """Result of routing with processing decision."""
    success: bool
    path: List[str]
    proc_node: Optional[str]  # Node where processing occurred
    total_comm_delay: float
    total_proc_delay: float
    total_time: float
    hop_data: pd.DataFrame
    master_node: Optional[str]
    failure_reason: Optional[str]

    def get_aggregates(self) -> Dict[str, Any]:
        """Calculate aggregate metrics from hop data."""
        if len(self.hop_data) == 0:
            return {
                'hop_count': 0,
                'total_comm_delay': self.total_comm_delay,
                'total_proc_delay': self.total_proc_delay,
                'total_time': self.total_time,
                'proc_node': self.proc_node,
                'master_node': self.master_node
            }

        return {
            'hop_count': len(self.hop_data),
            'total_comm_delay': self.total_comm_delay,
            'total_proc_delay': self.total_proc_delay,
            'total_time': self.total_time,
            'proc_node': self.proc_node,
            'master_node': self.master_node,
            'min_snr_dB': self.hop_data['snr_dB'].min(),
            'avg_snr_dB': self.hop_data['snr_dB'].mean(),
            'max_cpu_load': self.hop_data['next_cpu_load'].max(),
            'avg_cpu_load': self.hop_data['next_cpu_load'].mean(),
        }

    def __repr__(self):
        if self.success:
            path_str = ' → '.join(self.path)
            return (f"RouteResult(success=True, path={path_str}, proc_node={self.proc_node}, "
                   f"time={self.total_time:.4f}s)")
        else:
            return f"RouteResult(success=False, reason={self.failure_reason})"


class ProcessOnceRouter:
    """
    Router with expanded-state shortest path for "process exactly once" constraint.

    Uses Dijkstra on expanded-state graph where:
    - State = (node, processed_flag)
    - Start: (src, 0)
    - Goal: (dst, 1)

    Ensures processing happens exactly once on a node != src.
    """

    def __init__(self,
                 proc_delay_model: Optional[ProcessingDelayModel] = None,
                 hop_cap: int = DEFAULT_HOP_CAP,
                 use_learned_costs: bool = False):
        """
        Initialize router.

        Args:
            proc_delay_model: Processing delay model
            hop_cap: Maximum hops allowed
            use_learned_costs: If True, use learned edge costs (future)
        """
        self.proc_delay_model = proc_delay_model or ProcessingDelayModel()
        self.hop_cap = hop_cap
        self.use_learned_costs = use_learned_costs

        logger.info(f"Initialized ProcessOnceRouter with hop_cap={hop_cap}, "
                   f"use_learned={use_learned_costs}")

    def route(self, df: pd.DataFrame, src: str, dst: str,
              tick_idx: int, episode: int,
              force_proc_node: Optional[str] = None) -> RouteResult:
        """
        Compute route with processing constraint.

        Args:
            df: Dataset DataFrame
            src: Source satellite
            dst: Destination satellite
            tick_idx: Time tick index
            episode: Episode number
            force_proc_node: Force processing on specific node (optional, for debugging)

        Returns:
            RouteResult with path, processing node, and time breakdown
        """
        logger.info(f"Routing from {src} to {dst} at tick {tick_idx}")

        # Build time-slice graph
        try:
            graph = TimeSliceGraph(df, tick_idx, episode)
        except ValueError as e:
            return RouteResult(
                success=False,
                path=[src],
                proc_node=None,
                total_comm_delay=0.0,
                total_proc_delay=0.0,
                total_time=0.0,
                hop_data=pd.DataFrame(),
                master_node=None,
                failure_reason=f"Failed to build graph: {e}"
            )

        # Check src and dst exist in graph
        if src not in graph.node_features:
            return RouteResult(
                success=False,
                path=[src],
                proc_node=None,
                total_comm_delay=0.0,
                total_proc_delay=0.0,
                total_time=0.0,
                hop_data=pd.DataFrame(),
                master_node=None,
                failure_reason=f"Source {src} not in graph"
            )

        if dst not in graph.node_features:
            return RouteResult(
                success=False,
                path=[src],
                proc_node=None,
                total_comm_delay=0.0,
                total_proc_delay=0.0,
                total_time=0.0,
                hop_data=pd.DataFrame(),
                master_node=None,
                failure_reason=f"Destination {dst} not in graph"
            )

        # Run expanded-state Dijkstra
        result = self._dijkstra_expanded(graph, src, dst, force_proc_node)

        return result

    def _dijkstra_expanded(self, graph: TimeSliceGraph, src: str, dst: str,
                          force_proc_node: Optional[str] = None) -> RouteResult:
        """
        Dijkstra on expanded-state graph.

        State: (node, processed)
        Start: (src, 0)
        Goal: (dst, 1)
        """
        start_state = ExpandedState(src, 0)
        goal_state = ExpandedState(dst, 1)

        # Priority queue: (cost, state)
        pq = [(0.0, start_state)]

        # Best cost to reach each state
        best_cost: Dict[ExpandedState, float] = {start_state: 0.0}

        # Parent tracking for path reconstruction
        parent: Dict[ExpandedState, Tuple[ExpandedState, bool]] = {}  # state -> (prev_state, processed_at_transition)

        # Hop count tracking
        hop_count: Dict[ExpandedState, int] = {start_state: 0}

        while pq:
            current_cost, current_state = heapq.heappop(pq)

            # Skip if we've found a better path to this state
            if current_cost > best_cost.get(current_state, float('inf')):
                continue

            # Check hop limit
            if hop_count[current_state] >= self.hop_cap:
                continue

            # Check if goal reached
            if current_state == goal_state:
                # Reconstruct path
                return self._reconstruct_path(graph, parent, goal_state, best_cost[goal_state])

            # Expand neighbors
            neighbors = graph.get_neighbors(current_state.node)

            for next_node in neighbors:
                # Get edge delay
                edge_delay = graph.get_edge_delay(current_state.node, next_node)
                if edge_delay is None:
                    continue

                # Transition 1: Move without processing
                next_state_no_proc = ExpandedState(next_node, current_state.processed)
                next_cost_no_proc = current_cost + edge_delay

                if (next_state_no_proc not in best_cost or
                    next_cost_no_proc < best_cost[next_state_no_proc]):
                    best_cost[next_state_no_proc] = next_cost_no_proc
                    hop_count[next_state_no_proc] = hop_count[current_state] + 1
                    parent[next_state_no_proc] = (current_state, False)
                    heapq.heappush(pq, (next_cost_no_proc, next_state_no_proc))

                # Transition 2: Process at next_node (only if not processed yet and next_node != src)
                if current_state.processed == 0 and next_node != src:
                    # Check if forced processing constraint
                    if force_proc_node is not None and next_node != force_proc_node:
                        continue  # Skip processing on non-forced nodes

                    # Get processing delay
                    node_feat = graph.get_node_features(next_node)
                    if node_feat is None:
                        continue

                    proc_delay = self.proc_delay_model.compute_delay(
                        node_feat.cpu_load,
                        node_feat.compute_queue,
                        node_feat.service_rate,
                        node_feat.health_bad
                    )

                    next_state_proc = ExpandedState(next_node, 1)
                    next_cost_proc = current_cost + edge_delay + proc_delay

                    if (next_state_proc not in best_cost or
                        next_cost_proc < best_cost[next_state_proc]):
                        best_cost[next_state_proc] = next_cost_proc
                        hop_count[next_state_proc] = hop_count[current_state] + 1
                        parent[next_state_proc] = (current_state, True)
                        heapq.heappush(pq, (next_cost_proc, next_state_proc))

        # No path found
        return RouteResult(
            success=False,
            path=[src],
            proc_node=None,
            total_comm_delay=0.0,
            total_proc_delay=0.0,
            total_time=0.0,
            hop_data=pd.DataFrame(),
            master_node=None,
            failure_reason=f"No path found from {src} to {dst} with processing constraint"
        )

    def _reconstruct_path(self, graph: TimeSliceGraph, parent: Dict[ExpandedState, Tuple[ExpandedState, bool]],
                         goal_state: ExpandedState, total_cost: float) -> RouteResult:
        """
        Reconstruct path from parent pointers.

        Also identifies:
        - Processing node (where processed flag flipped 0->1)
        - Communication delay (sum of edge delays)
        - Processing delay (total_cost - comm_delay)
        """
        # Reconstruct states in reverse
        states = []
        current = goal_state
        proc_node = None

        while current in parent:
            prev_state, processed_here = parent[current]
            states.append((current, processed_here))

            # Track where processing happened
            if processed_here and proc_node is None:
                proc_node = current.node

            current = prev_state

        states.append((current, False))  # Start state
        states.reverse()

        # Extract path (just node names)
        path = [state.node for state, _ in states]

        # Compute delays
        total_comm_delay = 0.0
        hop_data_rows = []

        for i in range(len(path) - 1):
            u = path[i]
            v = path[i + 1]

            edge_delay = graph.get_edge_delay(u, v)
            if edge_delay is None:
                edge_delay = 0.0

            total_comm_delay += edge_delay

            # Get edge data
            edge_data = graph.edges.get((u, v), {})
            node_feat = graph.get_node_features(v)

            hop_data_rows.append({
                'hop': i,
                'from': u,
                'to': v,
                'delay_s': edge_delay,
                'snr_dB': edge_data.get('snr_dB', 0.0),
                'distance_km': edge_data.get('distance_km', 0.0),
                'next_cpu_load': node_feat.cpu_load if node_feat else 0.0,
                'next_compute_queue': node_feat.compute_queue if node_feat else 0.0,
                'next_service_rate': node_feat.service_rate if node_feat else 0.0,
                'next_health_bad': node_feat.health_bad if node_feat else 0,
                'is_proc_node': (v == proc_node)
            })

        # Processing delay
        total_proc_delay = total_cost - total_comm_delay

        # Master node (first hop)
        master_node = path[1] if len(path) > 1 else None

        return RouteResult(
            success=True,
            path=path,
            proc_node=proc_node,
            total_comm_delay=total_comm_delay,
            total_proc_delay=total_proc_delay,
            total_time=total_cost,
            hop_data=pd.DataFrame(hop_data_rows),
            master_node=master_node,
            failure_reason=None
        )

    def __repr__(self):
        return f"ProcessOnceRouter(hop_cap={self.hop_cap}, proc_model={self.proc_delay_model})"
