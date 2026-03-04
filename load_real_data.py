"""
Load real .gz data file, build cache, profile, and prepare for training.

Usage:
    python load_real_data.py
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from core.config import CACHE_DIR
from core.data_loader import load_raw_gz, build_parquet_cache
from core.profiling import profile_dataset, save_profile

print("=" * 80)
print("LOADING REAL SATELLITE ROUTING DATA")
print("=" * 80)
print()

# Find the .gz file
gz_file = Path("../offline_resource_routing_lean.csv.gz")

if not gz_file.exists():
    print(f"ERROR: Data file not found at {gz_file}")
    print("Looking for .gz files...")
    import glob
    gz_files = glob.glob("../*.gz")
    if gz_files:
        print(f"Found: {gz_files}")
        gz_file = Path(gz_files[0])
    else:
        print("No .gz files found!")
        sys.exit(1)

print(f"Data file: {gz_file}")
print(f"Size: {gz_file.stat().st_size / 1024 / 1024:.1f} MB")
print()

# Quick peek at the data
print("1. QUICK PEEK (first 1000 rows)")
print("-" * 80)
sample = load_raw_gz(gz_file, nrows=1000)
print(f"Loaded {len(sample)} rows")
print(f"Columns: {list(sample.columns)}")
print(f"\nFirst few rows:")
print(sample.head())
print(f"\nData types:")
print(sample.dtypes)
print()

# Check episodes
episodes = sorted(sample['episode'].unique())
print(f"Episodes in sample: {episodes}")
print()

# Build full cache
print("2. BUILDING PARQUET CACHE")
print("-" * 80)
print("This will load the full dataset and partition it by episode...")
print("This may take 2-5 minutes for 2.6M rows...")
print()

try:
    build_parquet_cache(gz_file, CACHE_DIR, force=True)
    print("+ Cache built successfully!")
except Exception as e:
    print(f"ERROR building cache: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# Profile the data
print("3. PROFILING DATASET")
print("-" * 80)

try:
    # Load a sample for profiling (100k rows)
    print("Loading 100k row sample for profiling...")
    profile_sample = load_raw_gz(gz_file, nrows=100000)

    print("Running profiling...")
    profile = profile_dataset(profile_sample)

    print(f"\nDataset Statistics:")
    print(f"  Total rows (sample): {profile['total_rows']:,}")
    print(f"  Episodes: {profile['num_episodes']}")
    print(f"  Satellites: {profile['num_satellites']}")
    print(f"  Ticks: {profile['num_ticks_total']}")
    print(f"  Satellites: {profile['satellites']}")

    print(f"\nLabel Statistics:")
    stats = profile['label_stats']
    print(f"  Positive: {stats['positive']:,} ({stats['positive_rate']:.1%})")
    print(f"  Negative: {stats['negative']:,}")

    if profile['constant_columns']:
        print(f"\nConstant Columns: {len(profile['constant_columns'])}")
        for col in profile['constant_columns']:
            print(f"  - {col['column']}: {col['value']}")

    print(f"\nLabel Verification:")
    label_ver = profile['label_verification']
    print(f"  Progress Match Rate: {label_ver['progress_match_rate']:.1%}")
    print(f"  Progress Correlation: {label_ver['progress_correlation']:.3f}")
    print(f"  Health Correlation: {label_ver['health_correlation']:.3f}")
    print(f"\n  Interpretation: {label_ver['interpretation']}")

    save_profile(profile)
    print(f"\n+ Profile saved!")

except Exception as e:
    print(f"ERROR profiling: {e}")
    import traceback
    traceback.print_exc()

print()
print("=" * 80)
print("DATA LOADING COMPLETE!")
print("=" * 80)
print()
print("Next steps:")
print("  1. Train model:")
print("     python scripts/train_ranker.py --train-episodes 0,1 --val-episodes 2 --sample-frac 0.3")
print()
print("  2. Run Streamlit app:")
print("     streamlit run app.py")
print()
