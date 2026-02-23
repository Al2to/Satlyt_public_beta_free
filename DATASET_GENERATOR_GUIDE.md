# Large-Scale Dataset Generator Guide

This guide explains how to use the poliastro-based dataset generator to create a 1000-node satellite routing dataset for ML training.

## Overview

The dataset generator ([scripts/generate_large_dataset.py](scripts/generate_large_dataset.py)) creates realistic satellite routing data using:

- **Poliastro**: For accurate orbital mechanics and satellite positions
- **Custom mega-constellation**: 1000 satellites across 4 orbital shells (400-600km LEO)
- **Realistic metrics**: Network quality, distances, and synthetic load metrics
- **Multi-factor oracle**: Intelligent labeling based on distance, load, health, and progress

## Installation

First, install the required dependencies including poliastro:

```bash
cd sat-routing-streamlit
pip install -r requirements.txt
```

This will install poliastro >= 0.17.0 along with its dependencies (astropy, etc.).

## Quick Start

Generate a dataset with default settings (1000 satellites, 10 episodes, 20 ticks):

```bash
python scripts/generate_large_dataset.py
```

This will create `artifacts/large_dataset.csv` with approximately **1-2 million rows**.

## Configuration Options

Customize the dataset generation with command-line arguments:

```bash
python scripts/generate_large_dataset.py \
  --satellites 1000 \
  --episodes 10 \
  --ticks 20 \
  --scenarios 50 \
  --output artifacts/my_dataset.csv \
  --seed 42
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--satellites` | 1000 | Number of satellites in constellation |
| `--episodes` | 10 | Number of independent episodes |
| `--ticks` | 20 | Time steps per episode (1 minute each) |
| `--scenarios` | 50 | Routing scenarios per tick |
| `--output` | `artifacts/large_dataset.csv` | Output CSV file path |
| `--seed` | 42 | Random seed for reproducibility |

### Dataset Size Estimation

| Configuration | Episodes | Ticks | Scenarios/Tick | Est. Rows | Est. Size |
|--------------|----------|-------|----------------|-----------|-----------|
| Small | 5 | 10 | 50 | ~250K | ~25 MB |
| **Default** | **10** | **20** | **50** | **~1-2M** | **~150 MB** |
| Large | 20 | 30 | 50 | ~3M | ~300 MB |
| Huge | 50 | 50 | 100 | ~25M | ~2.5 GB |

Note: Actual row count depends on satellite visibility (typically 10-20 candidates per scenario).

## Constellation Architecture

The generator creates a **custom mega-constellation** with:

### Orbital Shells

4 shells distributed across altitude range 400-600km:

| Shell | Altitude | Inclination | Satellites | Description |
|-------|----------|-------------|------------|-------------|
| 1 | 400 km | 53° | 250 | Low orbit, mid-latitude coverage |
| 2 | 467 km | 70° | 250 | Medium orbit, high-latitude coverage |
| 3 | 533 km | 87.5° | 250 | High orbit, near-polar |
| 4 | 600 km | 97.6° | 250 | Highest orbit, polar sun-sync |

### Orbital Distribution

- **Planes per shell**: 6-16 (optimized for coverage)
- **Satellites per plane**: Uniformly distributed
- **RAAN spacing**: 360° / num_planes (uniform around equator)
- **True anomaly spacing**: 360° / sats_per_plane (uniform along orbit)

### Realistic Features (via Poliastro)

✅ Accurate Keplerian orbital elements
✅ Time-varying satellite positions (orbital propagation)
✅ Earth-centered inertial coordinate frame
✅ Circular orbits (zero eccentricity)
✅ Diverse inclinations for global coverage

## Generated Metrics

The dataset includes all metrics from the demo dataset schema:

### Network & Communication Metrics

| Metric | Range | Description | Source |
|--------|-------|-------------|--------|
| `self_to_dst_km` | 100-13,000 km | Source to destination distance | Poliastro positions |
| `cand_to_dst_km` | 100-13,000 km | Candidate to destination distance | Poliastro positions |
| `delay_s` | 0.001-0.05 s | Link propagation + queuing delay | Distance-based + noise |
| `snr_dB` | 5-30 dB | Signal-to-noise ratio | Free-space path loss model |
| `time_to_next_down_s` | 50-300 s | Time until satellite unavailable | Random (simplified) |

### Load & Resource Metrics

| Metric | Range | Distribution | Description |
|--------|-------|--------------|-------------|
| `cpu_load` | 0.1-0.9 | Log-normal | CPU utilization fraction |
| `compute_queue` | 1-30 | Gamma | Number of queued tasks |
| `service_rate` | 0.3-0.99 | Derived + noise | Task completion rate |
| `health_bad` | 0/1 | Bernoulli (5%) | Degraded satellite flag |

### Labels

Labels are generated using a **multi-factor cost oracle**:

```python
cost = α * distance + β * cpu_load + γ * queue + κ * health_bad + nonprogress_penalty
```

Weights (matching baseline algorithms):
- α (distance) = 1.0
- β (CPU load) = 0.5
- γ (queue) = 0.3
- κ (health penalty) = 10.0
- nonprogress_penalty = 100.0 (if candidate doesn't reduce distance to destination)

The candidate with **lowest cost** gets `label=1`, others get `label=0`.

## Output Format

The output CSV matches the exact schema of `demo_dataset.csv`:

### Columns (19 total)

```
episode, tick_idx, src, dst, candidate, label,
self_to_dst_km, cand_to_dst_km, delay_s, snr_dB, time_to_next_down_s,
self_cpu_load, self_compute_queue, self_service_rate, self_health_bad,
cand_cpu_load, cand_compute_queue, cand_service_rate, cand_health_bad
```

### Data Types

- `episode`, `tick_idx`: int32
- `label`, `self_health_bad`, `cand_health_bad`: int8
- All other numeric columns: float32
- `src`, `dst`, `candidate`: string (format: "sat-NNNN")

## Usage with Existing Pipeline

The generated dataset is **immediately compatible** with your existing training pipeline:

```bash
# Generate dataset
python scripts/generate_large_dataset.py --output artifacts/large_dataset.csv

# Train model with new dataset
python scripts/train_ranker.py --data artifacts/large_dataset.csv

# Or use in Streamlit app
streamlit run app.py
# Then upload large_dataset.csv in the sidebar
```

## Performance Considerations

### Generation Speed

- **~1-2 minutes** for default configuration (1000 sats, 10 episodes, 20 ticks)
- Bottleneck: Poliastro orbital propagation (highly accurate)
- Parallelization: Not implemented (could speed up with multiprocessing)

### Memory Usage

- **Peak memory**: ~500 MB - 2 GB depending on dataset size
- All rows accumulated in memory before writing
- For very large datasets (>10M rows), consider batch writing

### Optimization Tips

For faster generation:
```bash
# Fewer satellites
python scripts/generate_large_dataset.py --satellites 500

# Fewer ticks
python scripts/generate_large_dataset.py --ticks 10

# Fewer scenarios per tick
python scripts/generate_large_dataset.py --scenarios 25
```

## Extending the Generator

### Custom Constellation Designs

Edit `ConstellationGenerator.__init__()`:

```python
# Starlink-like configuration
constellation = ConstellationGenerator(
    num_satellites=1000,
    altitude_range_km=(550.0, 550.0),  # Single altitude
    num_shells=1,
    seed=42
)
```

### Custom Load Distributions

Edit `LoadMetricsGenerator.generate_metrics()`:

```python
# Uniform CPU load
cpu_load = self.rng.uniform(0.2, 0.8, size=num_satellites)

# Bimodal distribution (some stressed, some idle)
cpu_load = np.where(
    self.rng.rand(num_satellites) < 0.3,
    self.rng.uniform(0.7, 0.9, num_satellites),  # Stressed
    self.rng.uniform(0.1, 0.3, num_satellites)   # Idle
)
```

### Custom Labeling Strategies

Modify `MultifactorCostOracle.compute_cost()` or create new oracle class:

```python
# Distance-only oracle (simpler)
def compute_cost(self, cand_to_dst_km, **kwargs):
    return cand_to_dst_km

# ML-based oracle (using existing trained model)
def compute_cost_from_model(self, features):
    return model.predict(features)
```

## Validation

Verify the generated dataset:

```bash
# Check schema
python -c "
import pandas as pd
df = pd.read_csv('artifacts/large_dataset.csv')
print(df.info())
print(df.head())
print(f'Positive label rate: {df.label.mean():.2%}')
"

# Run sanity checks
python -c "
from core.sanity_checks import run_sanity_checks
run_sanity_checks('artifacts/large_dataset.csv')
"
```

Expected output:
- All 19 required columns present
- Positive label rate: 5-15% (one best candidate per group)
- No NaN values
- Satellites: sat-0001 to sat-1000

## Troubleshooting

### Import Error: No module named 'poliastro'

```bash
pip install poliastro>=0.17.0
```

### Memory Error on Large Datasets

Reduce dataset size:
```bash
python scripts/generate_large_dataset.py --episodes 5 --ticks 10
```

Or implement batch writing (modify script to write in chunks).

### Slow Generation

- Normal: ~1-2 minutes for 1M rows
- If much slower, check CPU usage and available memory
- Consider reducing `--scenarios` parameter

### Labels All Zero

Check oracle implementation - ensure at least one candidate per group gets label=1.
Verify candidates have different costs.

## References

- [Poliastro Documentation](https://docs.poliastro.space/)
- [Demo Dataset Schema](artifacts/demo_dataset.csv)
- [Training Pipeline](scripts/train_ranker.py)
- [Routing Algorithms](core/baselines.py)

## Next Steps

1. **Generate dataset**: `python scripts/generate_large_dataset.py`
2. **Verify output**: Check row count, label distribution, schema
3. **Train model**: `python scripts/train_ranker.py --data artifacts/large_dataset.csv`
4. **Evaluate**: Compare learned model vs baselines in Streamlit app
5. **Iterate**: Adjust constellation, load distributions, or labeling strategy as needed

---

**Questions?** Check the main [README.md](README.md) or open an issue.
