"""
Phase 2: Graph Neural Network encoder for satellite constellation topology.

Provides a GAT (Graph Attention Network) that ingests per-node features
and the constellation adjacency to produce topology-aware node embeddings.
These embeddings are concatenated with the existing edge-level features
before being fed into the candidate ranker MLP.

Requirements:
    pip install torch-geometric torch-scatter
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import logging
from pathlib import Path
from typing import Optional, Dict, Tuple, List

logger = logging.getLogger(__name__)

try:
    from torch_geometric.nn import GATConv
    from torch_geometric.data import Data
    HAS_PYG = True
except ImportError:
    HAS_PYG = False
    logger.warning(
        "torch-geometric not installed. GNN encoder will be unavailable. "
        "Install via: pip install torch-geometric torch-scatter"
    )


# ---------------------------------------------------------------------------
# Node-level feature extraction from the routing DataFrame
# ---------------------------------------------------------------------------

# Columns used to build per-node features from the flat edge table
NODE_FEATURE_COLS = [
    "cand_cpu_load", "cand_compute_queue", "cand_service_rate",
    "cand_health_bad", "cand_cpu_ema", "cand_queue_ema",
]


def build_graph_from_tick(
    tick_df: pd.DataFrame,
    node_feature_cols: Optional[List[str]] = None,
) -> Tuple[Dict[str, int], torch.Tensor, torch.Tensor]:
    """
    Build a PyG-compatible graph from one tick of the routing DataFrame.

    Args:
        tick_df: DataFrame filtered to a single (episode, tick_idx).
        node_feature_cols: Override node feature columns.

    Returns:
        node_map: {sat_name -> node_index}
        x:        (num_nodes, num_node_features) float tensor
        edge_index: (2, num_edges) long tensor
    """
    if node_feature_cols is None:
        node_feature_cols = [c for c in NODE_FEATURE_COLS if c in tick_df.columns]

    # Discover unique node names from both src and candidate columns
    nodes = sorted(set(tick_df["src"].unique()) | set(tick_df["candidate"].unique()))
    node_map: Dict[str, int] = {n: i for i, n in enumerate(nodes)}
    num_nodes = len(nodes)

    # Build adjacency (directed: src -> candidate for every row)
    src_indices = tick_df["src"].map(node_map).values
    dst_indices = tick_df["candidate"].map(node_map).values
    edge_index = torch.tensor(
        np.stack([src_indices, dst_indices], axis=0), dtype=torch.long
    )

    # Aggregate node features: for each node appearing as a candidate,
    # take the mean of its feature columns across all edges it appears in.
    feat_df = tick_df.groupby("candidate")[node_feature_cols].mean()
    x = np.zeros((num_nodes, len(node_feature_cols)), dtype=np.float32)
    for sat_name, idx in node_map.items():
        if sat_name in feat_df.index:
            x[idx] = feat_df.loc[sat_name].values
    x = torch.tensor(x, dtype=torch.float)

    return node_map, x, edge_index


# ---------------------------------------------------------------------------
# GAT Encoder
# ---------------------------------------------------------------------------

class GATEncoder(nn.Module):
    """
    Two-layer Graph Attention Network that produces per-node embeddings.

    Architecture:
        Input (node_feat_dim) -> GATConv(heads=4) -> ELU -> Dropout
                               -> GATConv(heads=1) -> embedding_dim

    The output embedding for a node encodes its local neighbourhood context
    within the satellite constellation topology.
    """

    def __init__(
        self,
        in_channels: int = len(NODE_FEATURE_COLS),
        hidden_channels: int = 32,
        out_channels: int = 16,
        heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        if not HAS_PYG:
            raise ImportError(
                "torch-geometric is required for GATEncoder. "
                "Install via: pip install torch-geometric torch-scatter"
            )

        self.conv1 = GATConv(
            in_channels, hidden_channels, heads=heads, dropout=dropout, concat=True,
        )
        self.conv2 = GATConv(
            hidden_channels * heads, out_channels, heads=1, dropout=dropout, concat=False,
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (num_nodes, in_channels)
            edge_index: (2, num_edges)

        Returns:
            (num_nodes, out_channels) node embeddings
        """
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


# ---------------------------------------------------------------------------
# Combined ranker: GNN embeddings + edge features -> MLP score
# ---------------------------------------------------------------------------

class GNNEnhancedRanker(nn.Module):
    """
    Combines GNN node embeddings with per-edge features to score candidate links.

    For each (src, candidate) pair:
        1. Look up GNN embeddings for src and candidate nodes.
        2. Concatenate: [emb_src, emb_cand, edge_features]
        3. Feed through a small MLP head to produce a scalar score.
    """

    def __init__(
        self,
        gnn_out_dim: int = 16,
        edge_feat_dim: int = 13,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        gnn_kwargs: Optional[dict] = None,
    ):
        super().__init__()
        self.gnn = GATEncoder(out_channels=gnn_out_dim, **(gnn_kwargs or {}))

        combined_dim = gnn_out_dim * 2 + edge_feat_dim

        self.head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        src_indices: torch.Tensor,
        cand_indices: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Score candidate links.

        Args:
            x: (num_nodes, node_feat_dim) node features
            edge_index: (2, num_edges) adjacency
            src_indices: (batch,) node indices for source nodes
            cand_indices: (batch,) node indices for candidate nodes
            edge_features: (batch, edge_feat_dim) per-edge features

        Returns:
            (batch, 1) score per candidate
        """
        # Get node embeddings from GNN
        node_embeddings = self.gnn(x, edge_index)  # (num_nodes, gnn_out_dim)

        # Look up embeddings for the src/candidate pairs
        emb_src = node_embeddings[src_indices]       # (batch, gnn_out_dim)
        emb_cand = node_embeddings[cand_indices]     # (batch, gnn_out_dim)

        # Combine
        combined = torch.cat([emb_src, emb_cand, edge_features], dim=-1)

        return self.head(combined)

    def save(self, path: Path) -> None:
        """Save model weights."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        logger.info(f"GNN-enhanced ranker saved to {path}")

    def load_weights(self, path: Path) -> None:
        """Load model weights."""
        state = torch.load(path, map_location="cpu")
        self.load_state_dict(state)
        logger.info(f"GNN-enhanced ranker loaded from {path}")
