"""
Demo setup script - creates cache from tiny fixture for demonstration.

Run this before starting the Streamlit app if you don't have the full dataset.
"""
import pandas as pd
from pathlib import Path
from core.config import CACHE_DIR
from core.profiling import profile_dataset, save_profile

print("=" * 80)
print("DEMO SETUP - Creating cache from tiny fixture")
print("=" * 80)
print()

# Load tiny fixture
fixture_path = Path("tests/fixtures/tiny_dataset.csv")
print(f"Loading fixture from: {fixture_path}")

df = pd.read_csv(fixture_path)
print(f"Loaded {len(df)} rows")
print(f"Episodes: {sorted(df['episode'].unique())}")
print(f"Ticks: {sorted(df['tick_idx'].unique())}")
print(f"Satellites: {sorted(set(df['src'].unique()) | set(df['dst'].unique()) | set(df['candidate'].unique()))}")
print()

# Create cache directory
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Partition by episode
print("Creating Parquet partitions...")
for episode in sorted(df['episode'].unique()):
    episode_df = df[df['episode'] == episode]
    episode_file = CACHE_DIR / f"episode_{episode:04d}.parquet"
    episode_df.to_parquet(episode_file, index=False, compression="snappy")
    print(f"  + Episode {episode}: {len(episode_df)} rows -> {episode_file.name}")

# Write metadata
metadata_file = CACHE_DIR / "_metadata.txt"
with open(metadata_file, 'w') as f:
    f.write(f"source: tiny_fixture\n")
    f.write(f"episodes: {len(df['episode'].unique())}\n")
    f.write(f"total_rows: {len(df)}\n")

print()
print("Generating profile...")
profile = profile_dataset(df)
save_profile(profile)

print()
print("=" * 80)
print("DEMO SETUP COMPLETE!")
print("=" * 80)
print()
print("You can now run:")
print("  streamlit run app.py")
print()
print("Note: This is a tiny demo dataset (18 rows) for testing.")
print("For production use, provide the full dataset at:")
print("  /mnt/data/offline_resource_routing_lean.csv.gz")
print()
