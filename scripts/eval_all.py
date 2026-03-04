"""
Evaluate all algorithms on held-out episodes.

Usage:
    python scripts/eval_all.py [--cache-dir DIR] [--test-episodes EPISODES]
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
import pandas as pd
from core.config import CACHE_DIR, MODEL_PATH
from core.data_loader import load_partition
from core.baselines import evaluate_baseline
from core.learned_ranker import LearnedRanker
from core.evaluation import evaluate_ranking_accuracy, save_eval_report

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Evaluate all routing algorithms')
    parser.add_argument('--cache-dir', type=Path, default=CACHE_DIR,
                       help='Parquet cache directory')
    parser.add_argument('--test-episodes', type=str, default='3',
                       help='Comma-separated episode numbers for testing')
    parser.add_argument('--sample-frac', type=float, default=1.0,
                       help='Fraction of data to use (for quick testing)')
    parser.add_argument('--model-path', type=Path, default=MODEL_PATH,
                       help='Path to trained model')

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("ALGORITHM EVALUATION")
    logger.info("=" * 80)

    # Parse episode list
    test_episodes = [int(e.strip()) for e in args.test_episodes.split(',')]
    logger.info(f"\nTest episodes: {test_episodes}")

    # Load test data
    logger.info(f"\nLoading test data...")
    test_dfs = []
    for episode in test_episodes:
        df = load_partition(episode, args.cache_dir)
        if args.sample_frac < 1.0:
            df = df.sample(frac=args.sample_frac, random_state=42)
        test_dfs.append(df)
        logger.info(f"  Episode {episode}: {len(df):,} rows")

    test_df = pd.concat(test_dfs, ignore_index=True)
    logger.info(f"Total test samples: {len(test_df):,}")

    # Evaluation results
    results = {}

    # Evaluate baselines
    logger.info("\n" + "=" * 80)
    logger.info("BASELINE EVALUATION")
    logger.info("=" * 80)

    logger.info("\n1. Progress Greedy")
    logger.info("-" * 40)
    metrics_pg = evaluate_baseline(test_df, 'progress_greedy')
    results['progress_greedy'] = metrics_pg
    logger.info(f"  Accuracy: {metrics_pg['accuracy']:.2%}")
    logger.info(f"  Progress rate: {metrics_pg['progress_rate']:.2%}")

    logger.info("\n2. Progress + Compute")
    logger.info("-" * 40)
    metrics_pc = evaluate_baseline(test_df, 'progress_compute')
    results['progress_compute'] = metrics_pc
    logger.info(f"  Accuracy: {metrics_pc['accuracy']:.2%}")
    logger.info(f"  Progress rate: {metrics_pc['progress_rate']:.2%}")

    # Evaluate learned model if available
    if args.model_path.exists():
        logger.info("\n3. Learned MLP Ranker")
        logger.info("-" * 40)

        try:
            ranker = LearnedRanker()
            ranker.load(args.model_path)

            predictions = ranker.predict_scores(test_df)
            metrics_mlp = evaluate_ranking_accuracy(test_df, predictions)
            results['learned_mlp'] = metrics_mlp

            logger.info(f"  Top-1 accuracy: {metrics_mlp['top1_accuracy']:.2%}")
            logger.info(f"  Binary accuracy: {metrics_mlp['binary_accuracy']:.2%}")
            logger.info(f"  Precision: {metrics_mlp['precision']:.2%}")
            logger.info(f"  Recall: {metrics_mlp['recall']:.2%}")
            logger.info(f"  F1: {metrics_mlp['f1']:.2%}")

        except Exception as e:
            logger.error(f"  Error loading/evaluating model: {e}")
            results['learned_mlp'] = {'error': str(e)}
    else:
        logger.info("\n3. Learned MLP Ranker")
        logger.info("-" * 40)
        logger.info(f"  Model not found at {args.model_path}")
        logger.info(f"  Run train_ranker.py first")

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)

    summary_df = pd.DataFrame([
        {
            'Algorithm': 'Progress Greedy',
            'Accuracy': f"{results['progress_greedy']['accuracy']:.2%}",
            'Progress Rate': f"{results['progress_greedy']['progress_rate']:.2%}"
        },
        {
            'Algorithm': 'Progress + Compute',
            'Accuracy': f"{results['progress_compute']['accuracy']:.2%}",
            'Progress Rate': f"{results['progress_compute']['progress_rate']:.2%}"
        }
    ])

    if 'learned_mlp' in results and 'error' not in results['learned_mlp']:
        summary_df = pd.concat([summary_df, pd.DataFrame([{
            'Algorithm': 'Learned MLP',
            'Accuracy': f"{results['learned_mlp']['top1_accuracy']:.2%}",
            'Progress Rate': '-'
        }])], ignore_index=True)

    print("\n" + summary_df.to_string(index=False))

    # Save report
    save_eval_report(results)
    logger.info(f"\nEvaluation report saved")

    logger.info("\n" + "=" * 80)


if __name__ == '__main__':
    main()
