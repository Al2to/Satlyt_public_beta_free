This system demonstrates multi-hop routing in a satellite constellation using:
- **Baseline algorithms** (greedy progress, resource-aware)
- **Learned ranking** (supervised MLP)
- **Master node selection** (first hop from source)
- **Sanity checking** (route validation with warnings)
- **3D orbit visualization** (synthetic orbits, no STK required)
- **Integrated mission operations** (satellite_HIL CEN/node control, mission API, stats, and batch jobs)

## Unified App Surface

The Streamlit app now combines both feature sets in one shell:
- Route analytics tabs from this repo
- Mission Operations tab backed by `satellite_HIL/emulator`
- Single navigation and shared state patterns (`st.session_state` and cached data loaders)

## Quick Start
```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 1a. Environment configuration (optional)

Copy `.env.example` values into your environment if you need custom emulator paths or ports:
- `SAT_HIL_EMULATOR_DIR`
- `SAT_HIL_CEN_PORT`
- `SAT_HIL_CEN_BASE_URL`
- `SAT_HIL_NODE_IDS`
- `SAT_HIL_ROUTING_MODE`
- `SAT_HIL_MODEL_PATH`
- `SAT_HIL_DEFAULT_SCENARIO`
- `SAT_HIL_API_TIMEOUT_S`

The app does not require secrets.

### 2. Prepare Data

Place your dataset at `/mnt/data/offline_resource_routing_lean.csv.gz` or update the path in the UI.

**Dataset columns:**
- `episode`, `tick_idx`, `src`, `dst`, `candidate`, `label`
- `self_to_dst_km`, `cand_to_dst_km`, `delay_s`, `snr_dB`, `time_to_next_down_s`
- `self_cpu_load`, `self_compute_queue`, `self_service_rate`, `self_health_bad`
- `cand_cpu_load`, `cand_compute_queue`, `cand_service_rate`, `cand_health_bad`

### 3. Run Streamlit App

```bash
streamlit run app.py
```

`app.py` is the canonical entrypoint and now loads the latest UI implementation (`app_improved.py`) by default.

See `OPERATIONS.md` for startup, port management, and troubleshooting steps.

### 3a. Mission Operations workflow

1. Open the **Mission Operations** tab.
2. Start CEN server, then start selected node agents.
3. Use mission controls to start/stop/reset, apply tick/routing config, and load scenarios.
4. Refresh mission data to inspect health, node state, telemetry, and mission stats.
5. Trigger `run_and_collect.py` or `generate_dataset_offline.py` from the same tab when needed.

### 4. First-Time Usage

1. Click **"Load / Cache Data"** in the sidebar
   - Converts CSV.gz → Parquet (partitioned by episode)
   - Runs profiling and label verification
   - **First run may take 2-5 minutes** depending on dataset size

2. Review **Dataset Profile** tab
   - Check label interpretation
   - Note any constant columns (they provide no learning signal)

3. (Optional) **Train Model**
   - Select `learned_mlp` algorithm
   - Click "Train Model" in sidebar
   - Trains on subset of episodes (default: 30% of first 2 episodes)
   - Training takes 3-10 minutes on CPU

4. **Compute Routes**
   - Select episode, tick, source, and destination
   - Choose algorithm (progress_greedy, progress_compute, or learned_mlp)
   - Click "Compute Route"
   - View master node, path, metrics, and sanity checks

## Dataset Constraints & Label Meaning

### Known Constraints
- **~2.6M rows**, only **5 satellites** (sat-01 through sat-05)
- Some columns may be **constant** (e.g., `delay_s`, `snr_dB`, `time_to_next_down_s`)
  - Constant columns are flagged in the profile
  - They do NOT provide learning signal

### Label Verification

The system **empirically verifies** what the `label` column means by testing hypotheses:

1. **Progress Rule**: `label = 1` iff candidate is closer to destination
   - Computed as: `cand_to_dst_km < self_to_dst_km`

2. **Best Candidate Rule**: `label = 1` for the optimal choice in each decision group

3. **Resource/Health Correlations**: Checks if label relates to CPU, queue, or health

The **interpretation is shown in the UI** with match rates and correlations.

**Typical findings:**
- If progress_match_rate > 95%: Label indicates forward progress
- If progress_match_rate < 5%: Label indicates backward movement (unlikely)
- Otherwise: Label may be multi-factor or dataset-specific

## Algorithms

### 1. Progress Greedy (`progress_greedy`)

**Strategy**: Choose candidate with maximum progress toward destination.

```python
delta_dst_km = self_to_dst_km - cand_to_dst_km
if any delta_dst_km > 0:
    select max(delta_dst_km)
else:
    select min(cand_to_dst_km)  # fallback
```

### 2. Progress + Compute (`progress_compute`)

**Strategy**: Minimize weighted cost function balancing distance and resources.

```python
cost = α*cand_to_dst_km + β*cand_cpu_load + γ*cand_compute_queue + κ*cand_health_bad

if delta_dst_km <= 0:
    cost += nonprogress_penalty

select min(cost)
```

**Tunable parameters**: α, β, γ, κ, nonprogress_penalty (via UI sliders)

### 3. Learned MLP Ranker (`learned_mlp`)

**Strategy**: Supervised neural network trained on labeled decisions.

- **Architecture**: MLP with [64, 32, 16] hidden dims, dropout 0.2
- **Features**: 13 numeric features (distances, loads, queues, health, derived metrics)
- **Training**: Softmax cross-entropy (if 1 positive/group) or BCE
- **Metrics**: Top-1 accuracy, progress rate

**Training data split**: Episode-based (e.g., train on 0-1, validate on 2, test on 3+)

## Master Node

**Definition**: The **first hop** selected from the source satellite.

- Displayed prominently in the UI
- Represents the initial routing decision
- `None` if source == destination (0 hops)

## Sanity Checks

Every computed route is validated with:

### Failures (route invalid)
- Cycle detected
- Hop limit exceeded
- Missing required data

### Warnings (route works but suboptimal)
- Unhealthy hop chosen when healthy alternative exists
- Non-progress hop (moving away from destination)
- Dominated choice (another candidate is better on all metrics)
- Constant columns present (no learning signal)

Warnings are shown in the UI with details.

## Multi-Hop Routing

**Process:**

1. Start at `src`, target `dst`
2. For each hop (up to `hop_cap`):
   - If at destination: success
   - If decision group `(current, dst)` exists: use algorithm to select next hop
   - Else: **graph fallback** (Dijkstra on all edges at current tick)
   - Check for cycles
3. Return path, hop data, aggregates

**Graph Fallback**: When no direct decision group exists, builds a directed graph from all available edges and runs shortest path search.

## Orbit Visualization

**Synthetic 3D orbits** generated deterministically:

- Each satellite ID → hash → unique orbital parameters
- Inclination: 50-60° (typical LEO)
- RAAN and argument of periapsis: distributed from hash
- True anomaly: varies with `time_phase` slider

**Visualization includes:**
- Earth sphere (blue, semi-transparent)
- Satellites (color-coded: green=src, red=dst, orange=path, gray=other)
- Route links (blue lines connecting path nodes)
- Interactive 3D controls (rotate, zoom, pan)

**Note**: No STK integration. Positions are for demonstration only.

## Scripts

### `scripts/quick_profile.py`

Generate dataset profile and verify labels.

```bash
python scripts/quick_profile.py --data-path /mnt/data/offline_resource_routing_lean.csv.gz
```

### `scripts/train_ranker.py`

Train learned MLP ranker.

```bash
python scripts/train_ranker.py --train-episodes 0,1 --val-episodes 2 --sample-frac 0.3
```

**Options:**
- `--sample-frac`: Use subset of data (0.3 = 30%) for faster training

### `scripts/eval_all.py`

Evaluate all algorithms on held-out episodes.

```bash
python scripts/eval_all.py --test-episodes 3 --sample-frac 0.2
```

Generates comparison table and saves to `artifacts/eval_report.json`.

### `scripts/make_tiny_fixture.py`

Create synthetic tiny dataset for testing.

```bash
python scripts/make_tiny_fixture.py
```

## Testing

Run all tests:

```bash
pytest -v
```

Run specific test file:

```bash
pytest tests/test_baselines.py -v
pytest tests/test_router.py -v
pytest tests/test_sanity_checks.py -v
```

**Test coverage:**
- Baseline selection logic
- Multi-hop routing with cycle prevention
- Sanity check warnings and failures
- Fixture-based integration tests

## File Structure

```
sat-routing-streamlit/
├── app.py                          # Main Streamlit application
├── requirements.txt
├── README.md
├── core/
│   ├── config.py                   # Configuration constants
│   ├── data_loader.py              # Parquet caching and loading
│   ├── profiling.py                # Dataset profiling and label verification
│   ├── feature_engineering.py      # Derived features and normalization
│   ├── baselines.py                # Baseline algorithms
│   ├── learned_ranker.py           # PyTorch MLP ranker
│   ├── router.py                   # Multi-hop routing with fallback
│   ├── sanity_checks.py            # Route validation
│   ├── evaluation.py               # Metrics and comparison
│   └── viz_orbits.py               # Synthetic 3D orbit visualization
├── scripts/
│   ├── quick_profile.py            # Dataset profiling CLI
│   ├── train_ranker.py             # Model training CLI
│   ├── eval_all.py                 # Algorithm evaluation CLI
│   └── make_tiny_fixture.py        # Test fixture generator
├── tests/
│   ├── test_baselines.py
│   ├── test_router.py
│   ├── test_sanity_checks.py
│   └── fixtures/
│       └── tiny_dataset.csv
└── artifacts/
    ├── cache/                      # Parquet partitions (episode_*.parquet)
    ├── profile.json                # Dataset profile
    ├── model.pt                    # Trained MLP weights
    ├── scaler.pkl                  # Feature scaler
    ├── train_report.json           # Training metrics
    └── eval_report.json            # Evaluation results
```

## Interpreting Warnings

### "Constant columns detected"
- These columns have the same value for all rows
- They cannot help the model learn
- Example: If `delay_s = 0.1` everywhere, SNR-based routing is impossible

### "Unhealthy candidate chosen"
- A hop uses `cand_health_bad = 1`
- May be necessary if no healthy alternatives exist
- Check if healthier path was available

### "Non-progress hop"
- Hop moves away from destination (`delta_dst_km <= 0`)
- May indicate:
  - Limited connectivity forcing detour
  - Graph fallback used
  - Algorithm prioritizing resources over distance

### "Dominated choice"
- Another candidate was better (or equal) on ALL metrics
- Suggests suboptimal decision
- Baseline may need parameter tuning, or model needs retraining

## Performance Tips

### First Run
- Initial Parquet cache build: 2-5 minutes for 2.6M rows
- Profiling: ~1 minute on 100k sample
- **Cache persists** across runs (fast after first time)

### Training
- Full dataset training: 10-30 minutes on CPU
- Use `--sample-frac 0.3` for 3-5 minute training
- Model saved to `artifacts/model.pt` (reusable)

### Routing
- Single route: <1 second (after episode loaded)
- Episode loading: cached via Streamlit `@st.cache_data`
- Graph fallback adds ~0.1-0.5s per fallback hop

## Troubleshooting

### "No cached data found"
- Click "Load / Cache Data" button
- Check data path is correct
- Ensure .csv.gz file exists and is readable

### "Model not found"
- Train a model first (sidebar → Train Model)
- Or use baseline algorithms (don't require training)

### "Routing failed: No data for tick"
- Selected tick may not exist in episode
- Try different tick or episode
- Check episode partition loaded correctly

### Import errors
- Ensure all dependencies installed: `pip install -r requirements.txt`
- Activate virtual environment

### Memory issues
- Use `sample_frac < 1.0` for training
- Train on fewer episodes
- Reduce batch size in `core/config.py`

## Limitations & Future Work

### Current Limitations
1. **Small constellation**: Only 5 satellites limits routing complexity
2. **Constant features**: Some columns may not vary (no learning signal)
3. **CPU-only training**: GPU support available but not required
4. **Synthetic orbits**: Positions are illustrative, not physically accurate

### Potential Extensions
- Real orbital propagation (SGP4/TLE integration)
- Reinforcement learning for adaptive routing
- Multi-objective optimization (delay + reliability + cost)
- Time-series forecasting for link availability
- Larger constellation support
- Real-time streaming updates

## License & Attribution

Built with:
- Streamlit (UI framework)
- PyTorch (deep learning)
- Plotly (visualization)
- NetworkX (graph algorithms)
- Pandas/NumPy (data processing)

---

**Questions?** Check sanity warnings in the UI or run `pytest -v` to verify system integrity.
