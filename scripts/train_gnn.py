"""
Train GNN-Enhanced Ranker model.

Uses the GATEncoder + MLP head to score candidate links using
topology-aware node embeddings concatenated with edge features.

Usage:
    python scripts/train_gnn.py [--cache-dir DIR] [--train-episodes EPISODES]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from core.config import CACHE_DIR, GNN_MODEL_PATH, NUMERIC_FEATURES
from core.data_loader import load_partition, sample_decision_groups
from core.feature_engineering import add_derived_features, add_temporal_features, add_neighborhood_features, FeatureScaler

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def _prepare_tick_data(tick_df: pd.DataFrame, scaler: FeatureScaler):
    """Prepare features for one tick's worth of data."""
    tick_df = add_derived_features(tick_df)

    # Build edge-level feature matrix using the scaler
    X = scaler.transform(tick_df)
    y = tick_df['label'].values

    # Group info
    group_str = (
        tick_df['episode'].astype(str) + '_' +
        tick_df['tick_idx'].astype(str) + '_' +
        tick_df['src'] + '_' + tick_df['dst']
    )
    group_ids = pd.factorize(group_str)[0]

    return X, y, group_ids


def train_gnn(
    train_episodes: list,
    val_episodes: list,
    cache_dir: Path = CACHE_DIR,
    model_path: Path = GNN_MODEL_PATH,
    sample_frac: float = 1.0,
    max_epochs: int = 30,
    lr: float = 3e-4,
    patience: int = 5,
):
    """Train the GNN-Enhanced Ranker."""
    from core.gnn_encoder import GNNEnhancedRanker, build_graph_from_tick

    logger.info("=" * 80)
    logger.info("GNN-ENHANCED RANKER TRAINING")
    logger.info("=" * 80)

    # Load data
    logger.info("Loading training data...")
    train_dfs = []
    for ep in train_episodes:
        df = load_partition(ep, cache_dir)
        df = sample_decision_groups(df, frac=sample_frac, random_state=42)
        train_dfs.append(df)
        logger.info(f"  Episode {ep}: {len(df):,} rows")
    train_df = pd.concat(train_dfs, ignore_index=True)
    train_df = add_derived_features(train_df)
    train_df = add_temporal_features(train_df)
    train_df = add_neighborhood_features(train_df)

    logger.info("Loading validation data...")
    val_dfs = []
    for ep in val_episodes:
        df = load_partition(ep, cache_dir)
        df = sample_decision_groups(df, frac=sample_frac, random_state=42)
        val_dfs.append(df)
    val_df = pd.concat(val_dfs, ignore_index=True)
    val_df = add_derived_features(val_df)
    val_df = add_temporal_features(val_df)
    val_df = add_neighborhood_features(val_df)

    # Fit scaler on training data
    scaler = FeatureScaler()
    scaler.fit(train_df)

    # Determine edge feature dimension from scaler
    edge_feat_dim = len(scaler.feature_cols)

    # Initialize model
    model = GNNEnhancedRanker(
        gnn_out_dim=16,
        edge_feat_dim=edge_feat_dim,
        hidden_dim=64,
        dropout=0.2,
    )
    optimizer = optim.Adam(model.parameters(), lr=lr)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(max_epochs):
        model.train()
        train_losses = []

        # Train on each tick
        ticks = train_df.groupby(['episode', 'tick_idx'])
        for (ep, tick_idx), tick_df_group in ticks:
            tick_df_group = tick_df_group.copy()

            # Build graph for this tick
            try:
                node_map, x_graph, edge_index = build_graph_from_tick(tick_df_group)
            except Exception:
                continue

            # Prepare edge-level features
            X_edge, y_edge, group_ids = _prepare_tick_data(tick_df_group, scaler)

            # Map src/candidate to node indices
            src_indices = tick_df_group['src'].map(node_map).values
            cand_indices = tick_df_group['candidate'].map(node_map).values

            # Skip if mapping failed
            if np.any(np.isnan(src_indices)) or np.any(np.isnan(cand_indices)):
                continue

            src_indices_t = torch.tensor(src_indices, dtype=torch.long)
            cand_indices_t = torch.tensor(cand_indices, dtype=torch.long)
            edge_features_t = torch.tensor(X_edge, dtype=torch.float32)
            y_t = torch.tensor(y_edge, dtype=torch.float32)
            group_ids_t = torch.tensor(group_ids, dtype=torch.long)

            optimizer.zero_grad()

            # Forward
            scores = model(x_graph, edge_index, src_indices_t, cand_indices_t, edge_features_t)
            scores = scores.squeeze(-1)

            # Group-wise softmax cross-entropy
            unique_groups = torch.unique(group_ids_t)
            batch_loss = 0.0
            valid_groups = 0

            for gid in unique_groups:
                mask = group_ids_t == gid
                g_scores = scores[mask]
                g_labels = y_t[mask]

                if len(g_scores) > 1 and g_labels.sum() > 0:
                    log_probs = torch.log_softmax(g_scores, dim=0)
                    loss = -torch.sum(g_labels * log_probs)
                    batch_loss += loss
                    valid_groups += 1

            if valid_groups > 0:
                loss = batch_loss / valid_groups
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses) if train_losses else float('inf')

        # Validation
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            val_ticks = val_df.groupby(['episode', 'tick_idx'])
            for (ep, tick_idx), tick_df_group in val_ticks:
                tick_df_group = tick_df_group.copy()
                try:
                    node_map, x_graph, edge_index = build_graph_from_tick(tick_df_group)
                except Exception:
                    continue

                X_edge, y_edge, group_ids = _prepare_tick_data(tick_df_group, scaler)
                src_indices = tick_df_group['src'].map(node_map).values
                cand_indices = tick_df_group['candidate'].map(node_map).values

                if np.any(np.isnan(src_indices)) or np.any(np.isnan(cand_indices)):
                    continue

                src_indices_t = torch.tensor(src_indices, dtype=torch.long)
                cand_indices_t = torch.tensor(cand_indices, dtype=torch.long)
                edge_features_t = torch.tensor(X_edge, dtype=torch.float32)

                scores = model(x_graph, edge_index, src_indices_t, cand_indices_t, edge_features_t)
                scores = scores.squeeze(-1).numpy()

                # Group-wise top-1 accuracy
                eval_df = pd.DataFrame({
                    'score': scores, 'label': y_edge, 'group': group_ids
                })
                for gid, grp in eval_df.groupby('group'):
                    if len(grp) == 0:
                        continue
                    val_total += 1
                    best_idx = grp['score'].idxmax()
                    if grp.loc[best_idx, 'label'] == 1:
                        val_correct += 1

        val_acc = val_correct / val_total if val_total > 0 else 0.0
        logger.info(
            f"Epoch {epoch+1}/{max_epochs}: "
            f"train_loss={avg_train_loss:.4f}, val_acc={val_acc:.2%} ({val_correct}/{val_total})"
        )

        # Early stopping on val accuracy (higher is better, use negative as loss proxy)
        val_loss_proxy = -val_acc
        if val_loss_proxy < best_val_loss:
            best_val_loss = val_loss_proxy
            patience_counter = 0
            # Save best model
            model.save(model_path)
            scaler.save()
            logger.info(f"  → New best model saved (val_acc={val_acc:.2%})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    logger.info("=" * 80)
    logger.info("GNN TRAINING COMPLETE")
    logger.info("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='Train GNN-Enhanced Ranker')
    parser.add_argument('--cache-dir', type=Path, default=CACHE_DIR)
    parser.add_argument('--train-episodes', type=str, default='0,1,2')
    parser.add_argument('--val-episodes', type=str, default='3')
    parser.add_argument('--sample-frac', type=float, default=1.0)
    parser.add_argument('--model-path', type=Path, default=GNN_MODEL_PATH)
    parser.add_argument('--max-epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=3e-4)

    args = parser.parse_args()

    train_episodes = [int(e.strip()) for e in args.train_episodes.split(',')]
    val_episodes = [int(e.strip()) for e in args.val_episodes.split(',')]

    train_gnn(
        train_episodes=train_episodes,
        val_episodes=val_episodes,
        cache_dir=args.cache_dir,
        model_path=args.model_path,
        sample_frac=args.sample_frac,
        max_epochs=args.max_epochs,
        lr=args.lr,
    )


if __name__ == '__main__':
    main()
