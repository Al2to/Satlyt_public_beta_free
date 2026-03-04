# Process-Once Routing - Quick Start Guide

## What It Does

Routes satellite transmissions with **one compute processing event** along the path:

```
Total Time = Communication Delay + Processing Delay (once)
```

Processing happens **exactly once** on a satellite along the route (not at source).

---

## Run Tests

```bash
# Unit tests (should see 11/11 pass)
pytest tests/test_process_once_router.py -v

# Real dataset test
python test_real_routing.py
```

---

## Python Usage

```python
from core.process_once_router import ProcessOnceRouter
import pandas as pd

# Load data
df = pd.read_csv('artifacts/large_dataset.csv')

# Create router
router = ProcessOnceRouter(hop_cap=10)

# Route
result = router.route(df, src='sat-0001', dst='sat-0500', tick_idx=5, episode=0)

# Check result
if result.success:
    print(f"Path: {' -> '.join(result.path)}")
    print(f"Processing at: {result.proc_node}")
    print(f"Total time: {result.total_time:.4f}s")
    print(f"  Comm: {result.total_comm_delay:.4f}s")
    print(f"  Proc: {result.total_proc_delay:.4f}s")
else:
    print(f"Failed: {result.failure_reason}")
```

---

## Streamlit UI

```bash
streamlit run app.py
```

`app.py` now forwards to the most up-to-date UI (`app_improved.py`), so this command is the recommended launch path.

1. Click **"Load / Cache Data"**
2. Go to **"Route Explorer"** tab
3. Select episode, tick, algorithm
4. (Optional) Force processing node: `sat-NNNN`
5. Click **"Generate Routes"**
6. View results with processing node highlighted

---

## Key Files

| File | Purpose |
|------|---------|
| `core/process_once_router.py` | Main routing engine |
| `core/route_sanity_checks.py` | Validation system |
| `tests/test_process_once_router.py` | Unit tests |
| `PROCESS_ONCE_ROUTING.md` | Full documentation |
| `IMPLEMENTATION_SUMMARY.md` | Implementation details |

---

## Processing Delay Model

```python
ProcDelay = (queue / service_rate) * (1 + λ * cpu_load) + health_penalty
```

- λ = 2.0 (CPU penalty)
- health_penalty = 1000s (if unhealthy)

**Customize**:
```python
from core.process_once_router import ProcessingDelayConfig, ProcessingDelayModel

config = ProcessingDelayConfig(lambda_util=3.0, health_penalty=2000.0)
model = ProcessingDelayModel(config)
router = ProcessOnceRouter(proc_delay_model=model)
```

---

## Route Result

```python
result.success              # bool: routing succeeded?
result.path                 # List[str]: node sequence
result.proc_node            # str: where processing occurred
result.total_time           # float: end-to-end time
result.total_comm_delay     # float: sum of edge delays
result.total_proc_delay     # float: processing time
result.master_node          # str: first hop
result.hop_data             # DataFrame: per-hop metrics
result.failure_reason       # str: why it failed (if failed)
```

---

## Common Issues

### "No path found"
- Destination unreachable in this time slice
- Try different tick or increase hop_cap
- Check graph: `TimeSliceGraph(df, tick_idx, episode)`

### "Destination not in graph"
- Satellite doesn't appear as source or candidate at this tick
- Try different src-dst pair from dataset

### Low success rate
- Dataset designed for single-hop decisions, not multi-hop paths
- Expected with current dataset (~10%)
- Generate denser constellation for higher success rates

---

## Sanity Checks

```python
from core.route_sanity_checks import validate_and_report
from core.process_once_router import TimeSliceGraph

graph = TimeSliceGraph(df, tick_idx=5, episode=0)
is_valid = validate_and_report(result, graph, src, dst, hop_cap=10)
```

Checks:
- Processing exactly once
- Processing not at source
- All edges exist
- No cycles
- Time breakdown consistent
- + 6 more checks

---

## Examples

### Force Processing Node
```python
result = router.route(df, src, dst, tick_idx=5, episode=0, force_proc_node='sat-0042')
assert result.proc_node == 'sat-0042'
```

### Batch Routing
```python
results = []
for src, dst in scenario_pairs:
    result = router.route(df, src, dst, tick_idx=5, episode=0)
    results.append(result)

success_rate = sum(r.success for r in results) / len(results)
```

### Time Breakdown Analysis
```python
if result.success:
    comm_pct = 100 * result.total_comm_delay / result.total_time
    proc_pct = 100 * result.total_proc_delay / result.total_time
    print(f"Comm: {comm_pct:.1f}%, Proc: {proc_pct:.1f}%")
```

---

## Algorithm Summary

**Expanded-State Dijkstra**:
- State = (node, processed_flag) where processed in {0, 1}
- Start: (src, 0)
- Goal: (dst, 1)
- Transitions enforce "process exactly once, not at src"

**Complexity**: O((V+E) log V)

**Typical performance**: 50-200ms per route (960 sats, 10k edges)

---

## Documentation

- **Full docs**: [PROCESS_ONCE_ROUTING.md](PROCESS_ONCE_ROUTING.md)
- **Implementation**: [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)
- **This guide**: QUICKSTART.md

---

## Need Help?

1. Check PROCESS_ONCE_ROUTING.md for details
2. Run unit tests to verify correctness
3. Check test_real_routing.py for real dataset examples
4. Review sanity check output for validation errors

---

**Status**: Complete, tested, validated
**Date**: 2026-02-02
