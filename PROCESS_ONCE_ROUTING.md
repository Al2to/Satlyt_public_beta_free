# Process-Once Routing System

## Overview

This routing system models **end-to-end transmission time** for satellite networks with a critical constraint: **compute processing happens exactly once** on a satellite along the route (not at the source).

End-to-end time = **Communication delay** + **Processing delay**

## Architecture

### Core Components

1. **ProcessingDelayModel**: Computes processing delay from node compute metrics
2. **TimeSliceGraph**: Directed graph of satellite network at a specific time tick
3. **ProcessOnceRouter**: Expanded-state shortest path solver with "process exactly once" constraint
4. **RouteResult**: Container for routing results with processing node and time breakdown

### Files

- `core/process_once_router.py`: Main routing implementation
- `core/route_sanity_checks.py`: Validation and sanity checks
- `tests/test_process_once_router.py`: Unit tests
- `app_improved.py`: Streamlit UI integration

---

## Processing Delay Model

The processing delay for a node is computed as:

```python
ProcDelay(node) = BaseProc * UtilPenalty + HealthPenalty
```

Where:
- **BaseProc** = `compute_queue / service_rate`
  - Higher queue → longer delay
  - Lower service rate → longer delay

- **UtilPenalty** = `1 + λ * cpu_load`
  - Default: λ = 2.0
  - Higher CPU load increases processing time

- **HealthPenalty** = `1000.0` if `health_bad == 1`, else `0.0`
  - Unhealthy nodes get a huge penalty (effectively avoided)

### Configuration

```python
from core.process_once_router import ProcessingDelayConfig, ProcessingDelayModel

config = ProcessingDelayConfig(
    lambda_util=2.0,         # CPU utilization penalty multiplier
    health_penalty=1000.0,   # Penalty for unhealthy nodes (seconds)
    eps=1e-6                 # Epsilon to avoid division by zero
)

model = ProcessingDelayModel(config)
delay = model.compute_delay(
    cpu_load=0.5,
    compute_queue=10.0,
    service_rate=0.8,
    health_bad=0
)
```

---

## Time-Slice Graph

For a given `(episode, tick_idx)`, the graph represents the network topology:

- **Nodes**: All satellites appearing in the dataset
- **Edges**: `(src, candidate)` pairs from dataset rows
- **Edge features**: `delay_s`, `snr_dB`, `distance_km`, etc.
- **Node features**: Aggregated compute metrics

### Node Feature Aggregation

Node features are aggregated from multiple dataset rows:

1. For node `u` as **source**: Aggregate `self_*` features across rows where `src == u` (median)
2. For node `v` as **candidate**: Aggregate `cand_*` features across rows where `candidate == v` (median)
3. **Merge**: Prefer `self_*` features when available, else use `cand_*` aggregate

This ensures each node has a stable set of compute metrics independent of destination selection.

```python
from core.process_once_router import TimeSliceGraph

graph = TimeSliceGraph(df, tick_idx=5, episode=0)

# Get neighbors of a node
neighbors = graph.get_neighbors('sat-0042')

# Get edge delay
delay = graph.get_edge_delay('sat-0042', 'sat-0105')

# Get node features
features = graph.get_node_features('sat-0042')
print(f"CPU load: {features.cpu_load}")
```

---

## Expanded-State Routing Algorithm

The core challenge: **Cannot solve with normal shortest path** because cost depends on whether processing has already happened.

### Solution: Expanded-State Graph

**State** = `(node, processed_flag)`
- `processed_flag ∈ {0, 1}`
- Start: `(src, 0)` — at source, processing not yet done
- Goal: `(dst, 1)` — at destination, processing must be completed

### Transitions

For each directed edge `u → v` in the time-slice graph:

1. **Move without processing** at `v`:
   ```
   (u, p) → (v, p)
   cost += CommDelay(u→v)
   ```

2. **Process at `v`** (only if `p == 0` and `v != src`):
   ```
   (u, 0) → (v, 1)
   cost += CommDelay(u→v) + ProcDelay(v)
   ```

This enforces:
- Processing happens **at most once** (flag flips `0→1` once)
- Processing **cannot occur at source**
- To reach goal `(dst, 1)`, processing **must occur exactly once**

### Algorithm: Dijkstra on Expanded States

```python
from core.process_once_router import ProcessOnceRouter

router = ProcessOnceRouter(hop_cap=10)

result = router.route(
    df,
    src='sat-0001',
    dst='sat-0500',
    tick_idx=5,
    episode=0
)

if result.success:
    print(f"Path: {' → '.join(result.path)}")
    print(f"Processing node: {result.proc_node}")
    print(f"Total time: {result.total_time:.4f}s")
    print(f"  Comm delay: {result.total_comm_delay:.4f}s")
    print(f"  Proc delay: {result.total_proc_delay:.4f}s")
```

---

## Communication Delay

Edge communication delay is taken from the dataset:

```python
CommDelay(edge) = delay_s
```

**Note**: In the current dataset (`large_dataset.csv`), `delay_s` may be constant or vary minimally. If constant, the routing algorithm primarily optimizes:
1. **Hop count** (fewer hops = less comm delay)
2. **Processing delay** (choose node with low load/queue)

This is acceptable for the MVP. The architecture supports arbitrary edge costs for future datasets.

---

## Route Result

```python
@dataclass
class RouteResult:
    success: bool
    path: List[str]                # Node sequence: [src, ..., dst]
    proc_node: Optional[str]       # Node where processing occurred
    total_comm_delay: float        # Sum of edge delays
    total_proc_delay: float        # Processing delay at proc_node
    total_time: float              # = comm_delay + proc_delay
    hop_data: pd.DataFrame         # Per-hop metrics
    master_node: Optional[str]     # First hop (path[1])
    failure_reason: Optional[str]  # If failed
```

### Hop Data Schema

```python
hop_data columns:
- hop: int (hop number, starting from 0)
- from: str (source satellite of hop)
- to: str (destination satellite of hop)
- delay_s: float (communication delay for this hop)
- snr_dB: float (signal-to-noise ratio)
- distance_km: float (physical distance)
- next_cpu_load: float (CPU load at destination node)
- next_compute_queue: float (queue size at destination)
- next_service_rate: float (service rate at destination)
- next_health_bad: int (1 if unhealthy, 0 otherwise)
- is_proc_node: bool (True if this hop's destination is the processing node)
```

---

## Sanity Checks

All routes are validated with comprehensive sanity checks:

```python
from core.route_sanity_checks import check_route, validate_and_report

# Run sanity checks
check_result = check_route(route_result, graph, src, dst, hop_cap)

if check_result.is_valid():
    print("✓ Route valid")
else:
    print("✗ Route invalid:")
    for error in check_result.errors:
        print(f"  - {error}")
```

### Validation Rules

1. ✓ Path starts at source and ends at destination
2. ✓ All edges exist in time-slice graph
3. ✓ Processing happened exactly once
4. ✓ Processing node is on path
5. ✓ Processing node is not source
6. ✓ No cycles in path
7. ✓ Hop cap respected
8. ✓ Time breakdown consistent (`comm + proc == total`)
9. ✓ All delays non-negative
10. ✓ Master node is first hop
11. ⚠ Warning if processing node unhealthy

---

## Streamlit UI Integration

The Streamlit app (`app_improved.py`) displays:

### Route Explorer Tab

1. **Processing Node**: Highlighted in path display with "(PROC)" marker
2. **Time Breakdown**:
   - Total Time (end-to-end)
   - Communication Delay
   - Processing Delay
3. **Metrics Cards**:
   - Master Node
   - Processing Node
   - Hop Count
   - Time metrics
   - Avg CPU / SNR
4. **Force Processing**: Optional input to force processing on a specific satellite

### Summary Table

Columns:
- ID, Source, Destination
- Hops
- Master Node
- **Proc Node** (processing satellite)
- **Total Time (s)**
- **Comm (s)**
- **Proc (s)**
- Avg SNR (dB)

### Orbit Visualization

(Future enhancement) Processing node can be colored differently in 3D orbit view.

---

## Usage Examples

### Basic Routing

```python
from core.process_once_router import ProcessOnceRouter
import pandas as pd

# Load dataset
df = pd.read_csv('artifacts/large_dataset.csv')

# Create router
router = ProcessOnceRouter(hop_cap=10)

# Route
result = router.route(
    df,
    src='sat-0001',
    dst='sat-0500',
    tick_idx=5,
    episode=0
)

if result.success:
    print(f"Success! Path: {result.path}")
    print(f"Processing at: {result.proc_node}")
    print(f"Total time: {result.total_time:.4f}s")
```

### Force Processing on Specific Node

```python
result = router.route(
    df,
    src='sat-0001',
    dst='sat-0500',
    tick_idx=5,
    episode=0,
    force_proc_node='sat-0042'
)

assert result.proc_node == 'sat-0042'
```

### Custom Processing Delay Model

```python
from core.process_once_router import ProcessingDelayModel, ProcessingDelayConfig

# Create custom config
config = ProcessingDelayConfig(
    lambda_util=3.0,       # Higher CPU penalty
    health_penalty=2000.0, # Even larger health penalty
    eps=1e-6
)

model = ProcessingDelayModel(config)
router = ProcessOnceRouter(proc_delay_model=model, hop_cap=10)
```

### Batch Processing

```python
results = []
for src, dst in scenario_pairs:
    result = router.route(df, src, dst, tick_idx=5, episode=0)
    results.append(result)

# Aggregate stats
success_rate = sum(r.success for r in results) / len(results)
avg_time = sum(r.total_time for r in results if r.success) / sum(r.success for r in results)
```

---

## Testing

Run unit tests to verify correctness:

```bash
pytest tests/test_process_once_router.py -v
```

### Test Coverage

- ✓ Processing delay model computation
- ✓ Time-slice graph construction
- ✓ Basic routing (src to dst)
- ✓ Processing happens exactly once
- ✓ Processing not at source
- ✓ Force processing node
- ✓ No path failure cases
- ✓ Hop limit enforcement
- ✓ Processing delay tradeoff optimization
- ✓ Hop data structure
- ✓ Aggregate metrics

---

## Dataset Requirements

The dataset must have these columns:

```
episode, tick_idx, src, dst, candidate, label,
self_to_dst_km, cand_to_dst_km, src_to_cand_km,
delay_s, snr_dB, time_to_next_down_s,
self_cpu_load, self_compute_queue, self_service_rate, self_health_bad,
cand_cpu_load, cand_compute_queue, cand_service_rate, cand_health_bad
```

### Dataset Notes

- **delay_s**: May be constant in current dataset (acts as hop penalty)
- **Compute metrics**: `cpu_load`, `compute_queue`, `service_rate`, `health_bad`
- **Aggregation**: Node features aggregated from multiple rows (median)

### Compatible Datasets

- `artifacts/large_dataset.csv` (960 satellites, 10 episodes, 20 ticks)
- `artifacts/demo_dataset.csv` (5 satellites, smaller scale)
- Any dataset matching the schema

---

## Performance

### Time Complexity

- **Graph construction**: O(E) where E = number of edges at tick
- **Dijkstra**: O((V+E) log V) on expanded states
  - Expanded states: 2V (each node has 2 states: processed/not)
  - Effective: O((V+E) log V)

### Space Complexity

- **Graph**: O(V + E)
- **Dijkstra**: O(V) for priority queue and visited tracking

### Typical Performance

- 960 satellites, ~10k edges per tick
- Route computation: **~50-200ms** per route
- Batch processing (20 routes): **~2-5 seconds**

---

## Future Enhancements

### 1. Learned Edge Costs

Train a model to predict better edge costs:

```python
# Train model to predict edge quality score
score = model.predict(edge_features)

# Convert to cost
edge_cost = -log(sigmoid(score) + eps)

# Use in Dijkstra
router = ProcessOnceRouter(use_learned_costs=True)
```

The expanded-state structure remains the same; learned costs replace `delay_s`.

### 2. Multiple Processing Events

Extend to "process exactly K times":

```
State = (node, num_processed)  # num_processed ∈ {0, 1, ..., K}
Goal = (dst, K)
```

### 3. Resource Constraints

Add constraints (e.g., max total queue):

```python
State = (node, processed, total_queue_used)
```

### 4. Dynamic Programming Variants

For specific network structures (e.g., acyclic), use DP instead of Dijkstra for faster computation.

---

## Troubleshooting

### No Path Found

**Symptom**: `result.success == False`, reason: "No path found"

**Causes**:
1. Destination unreachable (no edges leading to `dst`)
2. All paths require processing at `src` (not allowed)
3. Hop limit too restrictive

**Solutions**:
- Increase `hop_cap`
- Check graph connectivity: `graph.get_neighbors(src)`
- Verify destination exists: `dst in graph.node_features`

### Processing Node is Source

**Symptom**: Sanity check fails: "Processing occurred at source"

This should never happen if the algorithm is correct. If it does, it's a bug in the expanded-state transitions.

### Time Breakdown Inconsistent

**Symptom**: Sanity check fails: `comm + proc != total`

Check for numerical precision issues or incorrect cost accumulation in Dijkstra.

### All Routes Fail

**Symptom**: 0% success rate

**Causes**:
1. Dataset has no edges at this `(episode, tick_idx)`
2. Graph construction failed
3. Source/destination not in graph

**Debug**:
```python
# Check if tick has data
tick_df = df[(df['episode'] == 0) & (df['tick_idx'] == 5)]
print(f"Rows at tick: {len(tick_df)}")

# Try building graph manually
from core.process_once_router import TimeSliceGraph
graph = TimeSliceGraph(df, tick_idx=5, episode=0)
print(f"Nodes: {len(graph.node_features)}, Edges: {len(graph.edges)}")
```

---

## References

- **Dataset Generator**: `DATASET_GENERATOR_GUIDE.md`
- **Training Pipeline**: `scripts/train_ranker.py`
- **Baseline Algorithms**: `core/baselines.py`
- **Streamlit App**: `app_improved.py`

---

## Authors

- Routing algorithm design: Based on expanded-state shortest path formulation
- Implementation: ProcessOnceRouter in `core/process_once_router.py`
- UI integration: Streamlit app updates in `app_improved.py`

---

**Questions?** Check the main [README.md](README.md) or open an issue.
