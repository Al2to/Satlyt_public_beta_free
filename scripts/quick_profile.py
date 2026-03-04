"""
Quick dataset profiling script.

Usage:
    python scripts/quick_profile.py [--data-path PATH] [--nrows N]
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import logging
from core.config import DEFAULT_DATA_PATH, ARTIFACTS_DIR
from core.data_loader import load_raw_gz
from core.profiling import profile_dataset, save_profile

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Profile satellite routing dataset')
    parser.add_argument('--data-path', type=Path, default=DEFAULT_DATA_PATH,
                       help='Path to data file')
    parser.add_argument('--nrows', type=int, default=None,
                       help='Number of rows to load (for testing)')
    parser.add_argument('--output', type=Path, default=ARTIFACTS_DIR / 'profile.json',
                       help='Output path for profile JSON')

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("SATELLITE ROUTING DATASET PROFILER")
    logger.info("=" * 80)

    # Load data
    logger.info(f"\nLoading data from: {args.data_path}")
    if args.nrows:
        logger.info(f"Limiting to {args.nrows:,} rows for quick profiling")

    df = load_raw_gz(args.data_path, nrows=args.nrows)

    # Profile
    logger.info("\nProfiling dataset...")
    profile = profile_dataset(df)

    # Print results
    logger.info("\n" + "=" * 80)
    logger.info("PROFILE RESULTS")
    logger.info("=" * 80)

    logger.info(f"\nDataset Size:")
    logger.info(f"  Total rows: {profile['total_rows']:,}")
    logger.info(f"  Total columns: {profile['total_columns']}")
    logger.info(f"  Memory usage: {profile['memory_mb']:.1f} MB")

    logger.info(f"\nEpisodes:")
    logger.info(f"  Count: {profile['num_episodes']}")
    logger.info(f"  IDs: {profile['episodes']}")

    logger.info(f"\nTicks:")
    logger.info(f"  Total unique: {profile['num_ticks_total']}")
    logger.info(f"  Range: {profile['tick_range']['min']} to {profile['tick_range']['max']}")

    logger.info(f"\nSatellites:")
    logger.info(f"  Count: {profile['num_satellites']}")
    logger.info(f"  IDs: {profile['satellites']}")

    logger.info(f"\nLabels:")
    stats = profile['label_stats']
    logger.info(f"  Total: {stats['total']:,}")
    logger.info(f"  Positive: {stats['positive']:,} ({stats['positive_rate']:.1%})")
    logger.info(f"  Negative: {stats['negative']:,}")

    if profile['constant_columns']:
        logger.info(f"\nConstant Columns (WARNING - no learning signal):")
        for col_info in profile['constant_columns']:
            logger.info(f"  {col_info['column']}: {col_info['value']}")
    else:
        logger.info(f"\nConstant Columns: None")

    logger.info(f"\nLabel Verification:")
    label_ver = profile['label_verification']
    logger.info(f"  Progress match rate: {label_ver['progress_match_rate']:.1%}")
    logger.info(f"  Progress correlation: {label_ver['progress_correlation']:.3f}")
    if label_ver.get('best_candidate_match_rate'):
        logger.info(f"  Best candidate match rate: {label_ver['best_candidate_match_rate']:.1%}")
    logger.info(f"  Health correlation: {label_ver['health_correlation']:.3f}")
    logger.info(f"\n  Interpretation: {label_ver['interpretation']}")

    # Save profile
    save_profile(profile, args.output)
    logger.info(f"\nProfile saved to: {args.output}")

    logger.info("\n" + "=" * 80)


if __name__ == '__main__':
    main()
