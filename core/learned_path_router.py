"""
Global routing optimized with learned MLP edge scores.
"""
import heapq
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import DEFAULT_HOP_CAP
from .feature_engineering import add_derived_features
from .learned_ranker import LearnedRanker
from .router import RouteResult

logger = logging.getLogger(__name__)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class EdgeInfo:
    candidate: str
    dataframe_index: int
    cost: float


class LearnedPathRouter:
    """
    Multi-hop router that uses the learned MLP to score every edge and
    runs Dijkstra to find the minimum-cost path.
    """

    def __init__(self, ranker: LearnedRanker, hop_cap: int = DEFAULT_HOP_CAP):
        self.ranker = ranker
        self.hop_cap = hop_cap

    def route(self, df: pd.DataFrame, src: str, dst: str,
              tick_idx: int, episode: int) -> RouteResult:
        if len(df) == 0 or 'tick_idx' not in df.columns:
            return RouteResult(False, [src], pd.DataFrame(), None,
                               "No data available (empty dataframe or missing columns)")

        tick_df = df[(df['tick_idx'] == tick_idx) & (df['episode'] == episode)].copy()

        if tick_df.empty:
            return RouteResult(False, [src], pd.DataFrame(), None,
                               f"No data available for episode {episode}, tick {tick_idx}")

        tick_df = add_derived_features(tick_df)

        try:
            scores = self.ranker.predict_scores(tick_df)
        except Exception as exc:
            logger.error("Error scoring edges with LearnedRanker: %s", exc)
            return RouteResult(False, [src], pd.DataFrame(), None,
                               f"Ranker inference failed: {exc}")

        probs = np.clip(_sigmoid(scores), 1e-6, 1.0)
        edge_costs = -np.log(probs)
        tick_df = tick_df.assign(_score=scores, _edge_cost=edge_costs)

        adjacency: Dict[str, List[EdgeInfo]] = {}
        for idx, row in tick_df.iterrows():
            adjacency.setdefault(row['src'], []).append(
                EdgeInfo(candidate=row['candidate'], dataframe_index=idx, cost=row['_edge_cost'])
            )

        if src not in adjacency:
            return RouteResult(False, [src], pd.DataFrame(), None,
                               f"No outgoing edges for source {src} at tick {tick_idx}")

        result = self._dijkstra(tick_df, adjacency, src, dst)
        return result

    def _dijkstra(self, tick_df: pd.DataFrame,
                  adjacency: Dict[str, List[EdgeInfo]],
                  src: str, dst: str) -> RouteResult:
        # state: (total_cost, hops, current_node, path, edge_idx_list)
        heap: List[Tuple[float, int, str, List[str], List[int]]] = [
            (0.0, 0, src, [src], [])
        ]
        best_cost: Dict[Tuple[str, int], float] = {(src, 0): 0.0}

        while heap:
            total_cost, hops, node, path, used_edges = heapq.heappop(heap)

            if node == dst:
                hop_records = tick_df.loc[used_edges].copy() if used_edges else pd.DataFrame()
                hop_records.reset_index(drop=True, inplace=True)
                master_node = path[1] if len(path) > 1 else None
                aggregates = {} if hop_records.empty else {
                    'total_edge_cost': total_cost
                }
                if not hop_records.empty:
                    hop_records['edge_score'] = tick_df.loc[used_edges, '_score'].values
                    hop_records['edge_cost'] = tick_df.loc[used_edges, '_edge_cost'].values
                result = RouteResult(True, path, hop_records, master_node, None)
                if aggregates:
                    agg = result.get_aggregates()
                    agg['total_edge_cost'] = total_cost
                return result

            if hops >= self.hop_cap:
                continue

            for edge in adjacency.get(node, []):
                next_node = edge.candidate
                new_cost = total_cost + edge.cost
                next_path = path + [next_node]
                next_edges = used_edges + [edge.dataframe_index]
                state_key = (next_node, len(next_path) - 1)

                if new_cost < best_cost.get(state_key, float('inf')):
                    best_cost[state_key] = new_cost
                    heapq.heappush(heap, (new_cost, hops + 1, next_node, next_path, next_edges))

        return RouteResult(False, [src], pd.DataFrame(), None,
                           f"No path found within hop cap {self.hop_cap}")
