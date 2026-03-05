"""
Train combined GNN+RL routing agent.

The GNN encoder produces topology-aware node embeddings which are
concatenated with the RL agent's state observation. The RL agent
learns multi-hop routing policies via REINFORCE with advantage baseline.

Usage:
    python scripts/train_rl.py [--cache-dir DIR] [--episodes 500]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
import numpy as np
import pandas as pd
import torch

from core.config import CACHE_DIR, RL_AGENT_PATH, GNN_MODEL_PATH
from core.data_loader import load_partition
from core.feature_engineering import add_derived_features, add_temporal_features, add_neighborhood_features
from core.rl_agent import RLRoutingAgent, ActorCritic
from core.rl_env import SatelliteRoutingEnv

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# GNN embedding dimension (must match GATEncoder out_channels)
GNN_EMBED_DIM = 16


def _try_load_gnn():
    """Try to load a pre-trained GNN encoder for embedding generation."""
    try:
        from core.gnn_encoder import GATEncoder, build_graph_from_tick, HAS_PYG
        if not HAS_PYG:
            logger.warning("torch-geometric not available; RL training without GNN embeddings.")
            return None, None

        if GNN_MODEL_PATH.exists():
            # Load the GNN portion from the saved GNNEnhancedRanker
            from core.gnn_encoder import GNNEnhancedRanker
            ranker = GNNEnhancedRanker(gnn_out_dim=GNN_EMBED_DIM)
            try:
                ranker.load_weights(GNN_MODEL_PATH)
                logger.info(f"Loaded pre-trained GNN from {GNN_MODEL_PATH}")
            except Exception as e:
                logger.warning(f"Could not load GNN weights ({e}); using randomly initialized GNN.")
            return ranker.gnn, build_graph_from_tick
        else:
            # Create fresh GNN encoder
            gnn = GATEncoder(out_channels=GNN_EMBED_DIM)
            logger.info("No pre-trained GNN found; using randomly initialized GATEncoder.")
            return gnn, build_graph_from_tick
    except Exception as e:
        logger.warning(f"GNN unavailable: {e}. Training RL without topology embeddings.")
        return None, None


def _get_gnn_embedding(gnn, build_fn, tick_df, sat_name, node_map_cache, embedding_cache):
    """Get GNN embedding for a satellite, using caching for efficiency."""
    cache_key = id(tick_df)

    if cache_key not in embedding_cache:
        try:
            node_map, x_graph, edge_index = build_fn(tick_df)
            gnn.eval()
            with torch.no_grad():
                embeddings = gnn(x_graph, edge_index)  # (num_nodes, embed_dim)
            node_map_cache[cache_key] = node_map
            embedding_cache[cache_key] = embeddings.numpy()
        except Exception:
            return np.zeros(GNN_EMBED_DIM, dtype=np.float32)

    node_map = node_map_cache.get(cache_key, {})
    embeddings = embedding_cache.get(cache_key)

    if sat_name in node_map and embeddings is not None:
        return embeddings[node_map[sat_name]]
    return np.zeros(GNN_EMBED_DIM, dtype=np.float32)


def train_rl_combined(
    train_episodes_list: list,
    cache_dir: Path = CACHE_DIR,
    agent_path: Path = RL_AGENT_PATH,
    num_training_episodes: int = 500,
    hop_cap: int = 6,
    max_candidates: int = 20,
    lr: float = 3e-4,
    log_interval: int = 50,
):
    """Train the combined GNN+RL agent."""
    logger.info("=" * 80)
    logger.info("COMBINED GNN+RL AGENT TRAINING")
    logger.info("=" * 80)

    # Load dataset
    logger.info("Loading training data...")
    dfs = []
    for ep in train_episodes_list:
        df = load_partition(ep, cache_dir)
        dfs.append(df)
        logger.info(f"  Episode {ep}: {len(df):,} rows")
    full_df = pd.concat(dfs, ignore_index=True)
    full_df = add_derived_features(full_df)

    # Try to load GNN encoder
    gnn, build_graph_fn = _try_load_gnn()
    use_gnn = gnn is not None

    gnn_embed_dim = GNN_EMBED_DIM if use_gnn else 0
    logger.info(f"GNN embeddings: {'enabled (dim={})'.format(gnn_embed_dim) if use_gnn else 'disabled'}")

    # Discover available scenarios
    available_episodes = sorted(full_df['episode'].unique().tolist())
    available_ticks = sorted(full_df['tick_idx'].unique().tolist())

    # Find valid (src, dst) pairs
    pairs_df = full_df[['episode', 'tick_idx', 'src', 'dst']].drop_duplicates()
    pairs = list(set(zip(pairs_df['src'], pairs_df['dst'])))
    logger.info(f"Found {len(pairs)} unique (src, dst) pairs across {len(available_episodes)} episodes")

    if len(pairs) == 0:
        logger.error("No valid routing pairs found!")
        return

    # Candidate feature columns used by the RL env
    cand_feat_cols = [
        "cand_to_dst_km", "delta_dst_km",
        "cand_cpu_load", "cand_compute_queue",
        "snr_dB", "delay_s",
    ]
    state_dim = len(cand_feat_cols) + 2  # +2 for hop_count_norm, dist_to_dst_norm

    # Initialize agent
    agent = RLRoutingAgent(
        state_dim=state_dim,
        candidate_feat_dim=len(cand_feat_cols),
        max_candidates=max_candidates,
        hidden_dim=128,
        lr=lr,
        gamma=0.99,
        entropy_coef=0.01,
        value_coef=0.5,
        gnn_embed_dim=gnn_embed_dim,
    )

    logger.info(f"Agent parameters: {sum(p.numel() for p in agent.network.parameters()):,}")
    logger.info(f"Training for {num_training_episodes} episodes...")
    logger.info("-" * 80)

    history = []
    rng = np.random.RandomState(42)

    # Caches for GNN embeddings (per tick)
    node_map_cache = {}
    embedding_cache = {}

    for ep_idx in range(num_training_episodes):
        # Sample random scenario
        episode = int(rng.choice(available_episodes))
        tick = int(rng.choice(available_ticks))
        src, dst = pairs[rng.randint(len(pairs))]

        # Create environment
        env = SatelliteRoutingEnv(
            episode_df=full_df,
            episode=episode,
            tick_idx=tick,
            src=src,
            dst=dst,
            hop_cap=hop_cap,
            max_candidates=max_candidates,
        )

        obs = env.reset()
        done = False

        # Pre-compute GNN embeddings for this tick
        if use_gnn:
            tick_df = full_df[
                (full_df['episode'] == episode) & (full_df['tick_idx'] == tick)
            ]
            # Clear caches for new tick
            node_map_cache.clear()
            embedding_cache.clear()

        while not done:
            cand_feats = env.get_candidate_features()
            n_valid = env.num_candidates

            if n_valid == 0:
                break

            # Augment state with GNN embedding
            if use_gnn:
                gnn_emb = _get_gnn_embedding(
                    gnn, build_graph_fn, tick_df, env.current_node,
                    node_map_cache, embedding_cache
                )
                augmented_obs = np.concatenate([obs, gnn_emb])
            else:
                augmented_obs = obs

            action = agent.select_action(augmented_obs, cand_feats, n_valid)
            obs, reward, done, info = env.step(action)
            agent.store_reward(reward)

        metrics = agent.update()
        metrics["hops"] = env.hop_count
        metrics["reached_dst"] = env.current_node == dst
        # Handle case where update() returns no episode_reward (empty trajectory)
        if "episode_reward" not in metrics:
            metrics["episode_reward"] = 0.0
        history.append(metrics)

        if (ep_idx + 1) % log_interval == 0:
            recent = history[-log_interval:]
            avg_rew = np.mean([h["episode_reward"] for h in recent])
            reach_rate = np.mean([h["reached_dst"] for h in recent])
            avg_hops = np.mean([h["hops"] for h in recent])
            logger.info(
                f"Episode {ep_idx+1}/{num_training_episodes} | "
                f"Avg Reward: {avg_rew:.3f} | Reach Rate: {reach_rate:.1%} | "
                f"Avg Hops: {avg_hops:.1f}"
            )

    # Save agent
    agent.save(agent_path)

    # Summary
    logger.info("=" * 80)
    logger.info("RL TRAINING COMPLETE")
    logger.info(f"  Total episodes: {num_training_episodes}")
    logger.info(f"  Final avg reward (last 100): {np.mean([h['episode_reward'] for h in history[-100:]]):.3f}")
    logger.info(f"  Final reach rate (last 100): {np.mean([h['reached_dst'] for h in history[-100:]]):.1%}")
    logger.info(f"  Agent saved to: {agent_path}")
    logger.info("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='Train combined GNN+RL routing agent')
    parser.add_argument('--cache-dir', type=Path, default=CACHE_DIR)
    parser.add_argument('--train-episodes', type=str, default='0,1,2,3')
    parser.add_argument('--num-episodes', type=int, default=10000,
                       help='Number of RL training episodes')
    parser.add_argument('--hop-cap', type=int, default=6)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--agent-path', type=Path, default=RL_AGENT_PATH)

    args = parser.parse_args()

    train_episodes = [int(e.strip()) for e in args.train_episodes.split(',')]

    train_rl_combined(
        train_episodes_list=train_episodes,
        cache_dir=args.cache_dir,
        agent_path=args.agent_path,
        num_training_episodes=args.num_episodes,
        hop_cap=args.hop_cap,
        lr=args.lr,
    )


if __name__ == '__main__':
    main()
