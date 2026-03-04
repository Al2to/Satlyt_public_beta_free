"""
Train learned ranker model.

Usage:
    python scripts/train_ranker.py [--cache-dir DIR] [--train-episodes EPISODES] [--val-episodes EPISODES]
    python scripts/train_ranker.py --use-extended-features  # Train with Phase 1 extended features
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
import pandas as pd
from core.config import CACHE_DIR, MODEL_PATH, SCALER_PATH
from core.data_loader import load_partition, load_partition_enriched, sample_decision_groups
from core.learned_ranker import LearnedRanker, save_train_report
from core.feature_engineering import FeatureScaler

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Train satellite routing ranker model')
    parser.add_argument('--cache-dir', type=Path, default=CACHE_DIR,
                       help='Parquet cache directory')
    parser.add_argument('--train-episodes', type=str, default='0,1',
                       help='Comma-separated episode numbers for training')
    parser.add_argument('--val-episodes', type=str, default='2',
                       help='Comma-separated episode numbers for validation')
    parser.add_argument('--sample-frac', type=float, default=1.0,
                       help='Fraction of data to use (for quick testing)')
    parser.add_argument('--model-path', type=Path, default=MODEL_PATH,
                       help='Output path for model')
    parser.add_argument('--scaler-path', type=Path, default=SCALER_PATH,
                       help='Output path for scaler')
    parser.add_argument('--use-extended-features', action='store_true',
                       help='Use Phase 1 extended features (temporal + neighborhood)')

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("SATELLITE ROUTING RANKER TRAINING")
    if args.use_extended_features:
        logger.info("  >> Using EXTENDED feature set (Phase 1)")
    logger.info("=" * 80)

    # Select data loader based on feature mode
    loader_fn = load_partition_enriched if args.use_extended_features else load_partition

    # Parse episode lists
    train_episodes = [int(e.strip()) for e in args.train_episodes.split(',')]
    val_episodes = [int(e.strip()) for e in args.val_episodes.split(',')]

    logger.info(f"\nTraining episodes: {train_episodes}")
    logger.info(f"Validation episodes: {val_episodes}")

    # Load training data
    logger.info(f"\nLoading training data...")
    train_dfs = []
    for episode in train_episodes:
        df = loader_fn(episode, args.cache_dir)
        df = sample_decision_groups(df, frac=args.sample_frac, random_state=42)
        train_dfs.append(df)
        logger.info(f"  Episode {episode}: {len(df):,} rows")

    train_df = pd.concat(train_dfs, ignore_index=True)
    logger.info(f"Total training samples: {len(train_df):,}")

    # Load validation data
    logger.info(f"\nLoading validation data...")
    val_dfs = []
    for episode in val_episodes:
        df = loader_fn(episode, args.cache_dir)
        df = sample_decision_groups(df, frac=args.sample_frac, random_state=42)
        val_dfs.append(df)
        logger.info(f"  Episode {episode}: {len(df):,} rows")

    val_df = pd.concat(val_dfs, ignore_index=True)
    logger.info(f"Total validation samples: {len(val_df):,}")

    # Initialize ranker
    logger.info(f"\nInitializing ranker...")
    ranker = LearnedRanker()

    # Train
    logger.info(f"\nTraining...")
    logger.info("-" * 80)

    report = ranker.train(train_df, val_df)

    logger.info("-" * 80)
    logger.info(f"\nTraining complete!")
    logger.info(f"  Epochs trained: {report['epochs_trained']}")
    logger.info(f"  Final train loss: {report['final_train_loss']:.4f}")

    if report['final_val_metrics']:
        logger.info(f"  Final val metrics:")
        for k, v in report['final_val_metrics'].items():
            if isinstance(v, float):
                logger.info(f"    {k}: {v:.4f}")
            else:
                logger.info(f"    {k}: {v}")

    # Save model and scaler
    logger.info(f"\nSaving model to: {args.model_path}")
    ranker.save(args.model_path)

    logger.info(f"Saving scaler to: {args.scaler_path}")
    # Scaler is already saved by ranker.train()

    # Save training report
    save_train_report(report)
    logger.info(f"Training report saved")

    logger.info("\n" + "=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()

