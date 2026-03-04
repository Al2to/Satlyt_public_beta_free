# 🛰️ Routing Algorithm Explained

## Overview

The satellite routing system uses a **greedy multi-hop approach** where each hop selects the next best satellite based on one of three algorithms. The system builds a path from source to destination one hop at a time.

---

## 🎯 High-Level Flow

```
Start → [Select Next Hop] → [Move to Next Hop] → [Repeat] → Destination
         ↓
    3 Algorithm Options:
    1. progress_greedy (distance-only)
    2. progress_compute (distance + resources)
    3. learned_mlp (ML model: 91% accurate)
```

---

## 📊 Step-by-Step Routing Process

### 1. **Initialization** (router.py:126-129)
```python
current = src              # Start at source satellite
path = [src]              # Track the route
hop_records = []          # Store metrics for each hop
visited = {src}           # Prevent cycles
```

### 2. **Iterative Hop Selection** (router.py:131-189)

For each hop (up to `hop_cap` = 10):

#### Step 2a: Check if Destination Reached
```python
if current == dst:
    return SUCCESS  # We're done!
```

#### Step 2b: Find Decision Group
```python
# Look for all candidates from current satellite to destination
group = data[(data['src'] == current) & (data['dst'] == dst)]
```

**Example Decision Group:**
```
Current: sat-01, Destination: sat-05

Available candidates:
  candidate | cand_to_dst_km | cpu_load | queue | health
  sat-02    | 1500 km        | 0.3      | 5.0   | OK
  sat-03    | 2000 km        | 0.7      | 15.0  | OK
  sat-04    | 1200 km        | 0.5      | 8.0   | BAD
```

#### Step 2c: Select Best Candidate

**Choose one of three algorithms:**

##### **Algorithm 1: progress_greedy** (baselines.py:18-46)
```python
# Calculate progress for each candidate
delta_dst_km = self_to_dst_km - cand_to_dst_km

# Choose candidate with MAXIMUM progress
if any delta_dst_km > 0:
    selected = argmax(delta_dst_km)  # Most progress
else:
    selected = argmin(cand_to_dst_km)  # Closest to destination
```

**Example:**
```
Current: sat-01 (2500 km from dst)

Candidates:
  sat-02: 1500 km → delta = 2500 - 1500 = +1000 km (best!)
  sat-03: 2000 km → delta = 2500 - 2000 = +500 km
  sat-04: 1200 km → delta = 2500 - 1200 = +1300 km (even better!)

Selected: sat-04 (maximum progress: +1300 km)
```

##### **Algorithm 2: progress_compute** (baselines.py:49-95)
```python
# Compute weighted cost function
cost = α × cand_to_dst_km           # Distance (α=1.0)
     + β × cand_cpu_load            # CPU load (β=0.5)
     + γ × cand_compute_queue       # Queue (γ=0.3)
     + κ × cand_health_bad          # Health penalty (κ=10.0)

# Add penalty if not making progress
if delta_dst_km <= 0:
    cost += nonprogress_penalty    # +100

# Choose MINIMUM cost
selected = argmin(cost)
```

**Example:**
```
Candidates with costs:

sat-02: cost = 1.0×1500 + 0.5×0.3 + 0.3×5.0 + 10×0 = 1501.65
sat-03: cost = 1.0×2000 + 0.5×0.7 + 0.3×15.0 + 10×0 = 2004.85
sat-04: cost = 1.0×1200 + 0.5×0.5 + 0.3×8.0 + 10×1 = 1212.65
                                                      ^^^unhealthy!

Selected: sat-02 (minimum cost, even though not closest!)
  Reason: sat-04 has +10 health penalty
```

##### **Algorithm 3: learned_mlp** (learned_ranker.py:339-371)
```python
# Normalize features using trained scaler
X_scaled = scaler.transform(features)

# Neural network forward pass
scores = MLP(X_scaled)  # [13 → 64 → 32 → 16 → 1]

# Choose candidate with HIGHEST score
selected = argmax(scores)
```

**Features used (13 total):**
1. `cand_to_dst_km` - Distance to destination
2. `delta_dst_km` - Progress amount
3. `cand_cpu_load` - Candidate CPU usage
4. `cand_compute_queue` - Candidate queue length
5. `cand_service_rate` - Candidate service rate
6. `cand_health_bad` - Candidate health flag
7. `self_cpu_load` - Current CPU usage
8. `self_compute_queue` - Current queue
9. `self_service_rate` - Current service rate
10. `self_health_bad` - Current health flag
11. `delay_s` - Link delay (constant in dataset)
12. `snr_dB` - Signal-to-noise ratio (constant)
13. `time_to_next_down_s` - Downtime (constant)

**Example:**
```
Model outputs:
  sat-02: score = 0.87 (high - likely good choice)
  sat-03: score = 0.23 (low)
  sat-04: score = 0.91 (highest!)

Selected: sat-04 (maximum ML score)

Why? Model learned from 19k training examples that:
- Large progress (1300 km) outweighs
- Minor health issues (can be tolerated)
- Given the specific resource profile
```

#### Step 2d: Cycle Prevention (router.py:172-179)
```python
if next_hop in visited:
    return FAILURE("Cycle detected")

visited.add(next_hop)
```

#### Step 2e: Record Hop and Continue
```python
path.append(next_hop)
hop_records.append(hop_metrics)
current = next_hop  # Move to next hop
```

### 3. **Graph Fallback** (router.py:209-254)

If no direct decision group exists for `(current, dst)`:

```python
# Build directed graph from ALL edges at this tick
G = DirectedGraph()
for edge in all_edges_at_tick:
    if edge.candidate not in visited:
        G.add_edge(edge.src, edge.candidate,
                   weight=edge.cand_to_dst_km)

# Use Dijkstra's shortest path algorithm
path = shortest_path(G, current, dst)
next_hop = path[1]  # Take first step
```

**When is this needed?**
- Sparse connectivity between satellites
- Dataset doesn't have explicit `(src=sat-X, dst=sat-Y)` rows
- Allows routing to "distant" destinations through intermediate nodes

---

## 🎯 Master Node Definition

**Master Node** = The **first hop** selected from the source satellite.

```python
master_node = path[1]  # Second element in path

# Example:
# path = [sat-01, sat-03, sat-05]
# master_node = sat-03 (first decision/hop)
```

**Why is it called "master"?**
- It's the initial routing decision
- Sets the trajectory for the rest of the path
- Critical for network performance

---

## 📊 Algorithm Comparison

### Real Data Performance (Episode 0-2, 30% sample)

| Algorithm | Validation Accuracy | Speed | Resource-Aware | Learned |
|-----------|-------------------|-------|----------------|---------|
| **progress_greedy** | ~100%* | ⚡ Instant | ❌ No | ❌ No |
| **progress_compute** | ~95%* | ⚡ Instant | ✅ Yes | ❌ No |
| **learned_mlp** | **91.29%** | 🚀 Fast | ✅ Yes | ✅ Yes |

*Estimated based on label = progress rule (100% match)

### When to Use Each:

**progress_greedy:**
- ✅ Simple, fast, explainable
- ✅ Works well when progress is king
- ❌ Ignores resource constraints
- ❌ May overload satellites

**progress_compute:**
- ✅ Balances distance + resources
- ✅ Tunable weights (α, β, γ, κ)
- ✅ Good for resource-constrained networks
- ❌ Requires manual parameter tuning

**learned_mlp:**
- ✅ Learns from data patterns
- ✅ 91% accurate predictions
- ✅ Balances multiple factors automatically
- ❌ Requires training data
- ❌ Less explainable ("black box")

---

## 🔍 Detailed Example: Full Route

**Scenario:**
- Source: `sat-01`
- Destination: `sat-05`
- Episode: 0, Tick: 0
- Algorithm: `progress_greedy`

### Step-by-Step Execution:

#### **Hop 1:**
```
Current: sat-01 (distance to sat-05: 2500 km)

Decision Group (src=sat-01, dst=sat-05):
  candidate | self_to_dst | cand_to_dst | delta_dst | selected?
  sat-02    | 2500        | 1800        | +700      |
  sat-03    | 2500        | 1200        | +1300     | ← BEST
  sat-04    | 2500        | 2000        | +500      |

Algorithm: Choose argmax(delta_dst_km)
Selected: sat-03 (+1300 km progress)
Master Node: sat-03

Path: [sat-01, sat-03]
```

#### **Hop 2:**
```
Current: sat-03 (distance to sat-05: 1200 km)

Decision Group (src=sat-03, dst=sat-05):
  candidate | self_to_dst | cand_to_dst | delta_dst | selected?
  sat-04    | 1200        | 800         | +400      |
  sat-05    | 1200        | 0           | +1200     | ← BEST
  sat-02    | 1200        | 1500        | -300      | (backwards!)

Selected: sat-05 (+1200 km progress - it's the destination!)

Path: [sat-01, sat-03, sat-05]
```

#### **Final Result:**
```
✅ SUCCESS
  Path: sat-01 → sat-03 → sat-05
  Master Node: sat-03
  Hops: 2
  Total Distance Progress: +1300 + +1200 = +2500 km

Aggregates:
  - Total Delay: 0.006 s
  - Avg CPU Load: 35%
  - Max Queue: 8.0
  - All Healthy: Yes
```

---

## 🧪 Testing the Algorithm

### Via Streamlit UI:
1. Open http://localhost:8501
2. Select episode, tick, source, destination
3. Choose algorithm
4. Click "Compute Route"
5. See master node + full path

### Via Python:
```python
from core.data_loader import load_partition
from core.baselines import BaselineSelector
from core.router import Router

# Load data
df = load_partition(episode=0)

# Create router
selector = BaselineSelector('progress_greedy')
router = Router(selector, hop_cap=10)

# Route
result = router.route(
    df,
    src='sat-01',
    dst='sat-05',
    tick_idx=0,
    episode=0
)

print(f"Master Node: {result.master_node}")
print(f"Path: {' -> '.join(result.path)}")
```

---

## 🎓 Key Insights

### 1. **Greedy ≠ Optimal**
The algorithm is **greedy** (makes local best choice at each hop), which doesn't guarantee global optimality. But it's:
- Fast: O(hops × candidates) per route
- Practical: Works well in dynamic networks
- Scalable: No need to explore all paths

### 2. **Label = Progress**
With 100% label match, we confirmed:
```
label = 1  ⟺  cand_to_dst_km < self_to_dst_km
```
This means the dataset labels "good" choices as those that **make progress**.

### 3. **Constant Features Don't Help**
Three columns were constant:
- `delay_s` = 0.0032
- `snr_dB` = 21.90
- `time_to_next_down_s` = 0.0

These provide **zero information** for routing decisions.

### 4. **ML Model Performance**
91.29% accuracy means:
- Model correctly predicts the "best" candidate ~91% of the time
- Remaining 9% may be:
  - Ambiguous cases (multiple good options)
  - Resource trade-offs model hasn't fully learned
  - Noisy labels

---

## 📚 Implementation Files

- **[core/router.py](core/router.py)** - Multi-hop routing logic
- **[core/baselines.py](core/baselines.py)** - progress_greedy & progress_compute
- **[core/learned_ranker.py](core/learned_ranker.py)** - PyTorch MLP model
- **[core/sanity_checks.py](core/sanity_checks.py)** - Route validation
- **[core/feature_engineering.py](core/feature_engineering.py)** - Feature computation

---

## 🔬 Advanced Topics

### Preventing Loops:
```python
visited = set()  # Track visited satellites
if next_hop in visited:
    return FAILURE  # Cycle detected
```

### Hop Limit:
```python
for hop_num in range(hop_cap):  # Default: 10
    if hop_num == hop_cap:
        return FAILURE  # Too many hops
```

### Sanity Checks:
After routing, validate:
- ✅ No cycles
- ⚠️ Health warnings (used unhealthy satellite?)
- ⚠️ Non-progress warnings (moved away from destination?)
- ⚠️ Dominated choices (better alternative existed?)

---

**Questions?** See [README.md](README.md) or run the Streamlit app to explore interactively!
