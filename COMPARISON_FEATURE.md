# ⚖️ Algorithm Comparison Feature

## New Tab Added: "Algorithm Comparison"

The Streamlit app now includes a **5th tab** that allows you to compare all three routing algorithms side-by-side on the same route!

---

## 🎯 What It Does

### Single-Click Comparison
Click **"Compare All Algorithms"** to automatically:
1. Compute the same route with all 3 algorithms
2. Display results side-by-side
3. Identify the "winner" for each performance metric
4. Export comparison data as CSV

---

## 📊 Algorithms Compared

### 1. 🎯 Progress Greedy
- **Strategy**: Choose candidate with maximum progress toward destination
- **Pros**: Fast, simple, explainable
- **Cons**: Ignores resource constraints

### 2. ⚖️ Progress + Compute
- **Strategy**: Balance distance + CPU load + queue + health
- **Pros**: Resource-aware, tunable weights
- **Cons**: Requires parameter tuning

### 3. 🤖 Learned MLP
- **Strategy**: Neural network trained on 19k decisions
- **Pros**: 91% validation accuracy, learns from data
- **Cons**: Requires training, less explainable

---

## 🔍 What Gets Compared

### Summary Table
Instant overview showing:
- ✅ Success/Failure status
- 🎯 Master node selected
- 🔢 Number of hops
- 🛤️ Full path taken
- ⏱️ Total delay
- 💻 Average CPU load
- 📊 Total queue length
- ⚠️ Number of warnings

### Side-by-Side Details
Three columns showing:
- Master node (large display)
- Complete path
- Key metrics per algorithm
- Sanity check warnings

### Winner Analysis
Automatic identification of best performer for:
- **Fewest Hops**: Which algorithm found the shortest path?
- **Lowest Delay**: Which minimized total latency?
- **Lowest CPU Load**: Which was most resource-efficient?
- **Most Progress Hops**: Which made forward progress most consistently?
- **Fewest Warnings**: Which had the cleanest route?

---

## 📸 Example Output

### Comparison Table
```
Algorithm              | Success | Master  | Hops | Path                    | Delay   | Avg CPU | Warnings
-----------------------|---------|---------|------|-------------------------|---------|---------|----------
🎯 Progress Greedy     | ✅      | sat-03  | 2    | sat-01 → sat-03 → sat-05| 0.006s  | 35.0%   | 0
⚖️ Progress + Compute  | ✅      | sat-02  | 3    | sat-01 → sat-02 → ...   | 0.008s  | 28.5%   | 1
🤖 Learned MLP         | ✅      | sat-04  | 2    | sat-01 → sat-04 → sat-05| 0.007s  | 32.0%   | 0
```

### Winner Analysis
```
🏆 Performance Analysis

Best Performance by Metric:
- Fewest Hops: 🎯 Progress Greedy (2 hops)
- Lowest Delay: 🎯 Progress Greedy (0.006 s)
- Lowest CPU Load: ⚖️ Progress + Compute (28.5%)
- Most Progress Hops: 🎯 Progress Greedy (2 hops)
- Fewest Warnings: 🎯 Progress Greedy (0 warnings)
```

---

## 🚀 How to Use

### Step 1: Select Route Parameters
In the sidebar:
1. Choose Episode (0-3)
2. Choose Tick (0-180)
3. Choose Source satellite (e.g., sat-01)
4. Choose Destination satellite (e.g., sat-05)
5. Set hop limit
6. *Optional*: Adjust progress_compute parameters (α, β, γ, κ)

### Step 2: Open Comparison Tab
Click the **"⚖️ Algorithm Comparison"** tab

### Step 3: Run Comparison
Click **"⚖️ Compare All Algorithms"** button

### Step 4: Analyze Results
- Review summary table
- Compare side-by-side details
- Check winner analysis
- Download CSV if needed

---

## 💡 Use Cases

### 1. **Algorithm Selection**
**Scenario**: You need to choose which algorithm to deploy.

**Solution**: Compare on representative routes:
- If progress_greedy wins most metrics → Use it (simplest)
- If progress_compute consistently wins → Tune and deploy
- If learned_mlp wins → Deploy trained model

### 2. **Parameter Tuning**
**Scenario**: You want to optimize progress_compute weights.

**Solution**:
1. Adjust α, β, γ, κ sliders
2. Run comparison
3. See if it beats other algorithms
4. Iterate until optimal

### 3. **Model Validation**
**Scenario**: You trained a new MLP model and want to verify performance.

**Solution**:
1. Run comparison on test routes
2. Check if learned_mlp matches or beats baselines
3. Review warnings for any issues
4. Validate on multiple episodes

### 4. **Route Analysis**
**Scenario**: You want to understand why algorithms make different choices.

**Solution**:
1. Compare on a specific route
2. See which satellites each algorithm selected
3. Check master nodes (first hop decision)
4. Analyze metrics to understand trade-offs

---

## 📊 Example Insights

### Different Master Nodes
```
Route: sat-01 → sat-05

Progress Greedy:   sat-01 → sat-03 → sat-05  (picks closest)
Progress Compute:  sat-01 → sat-02 → sat-05  (picks low CPU)
Learned MLP:       sat-01 → sat-04 → sat-05  (learned from data)
```

**Interpretation**:
- progress_greedy prioritizes distance
- progress_compute considers resources
- learned_mlp balances multiple factors based on training

### Trade-offs Visible
```
Algorithm          | Hops | CPU    | Delay  | Winner?
-------------------|------|--------|--------|----------
Progress Greedy    | 2    | 45%    | 0.006s | ✅ Fastest
Progress + Compute | 3    | 25%    | 0.008s | ✅ Lowest CPU
Learned MLP        | 2    | 35%    | 0.007s | ✅ Balanced
```

**Interpretation**:
- No single "best" algorithm
- Choose based on your priorities:
  - Minimize latency? → progress_greedy
  - Minimize CPU load? → progress_compute
  - Best overall balance? → learned_mlp

---

## 🎓 Understanding Results

### When Algorithms Agree
```
All 3 algorithms chose the same path: sat-01 → sat-03 → sat-05
```

**Meaning**: This is a clearly optimal route with no trade-offs needed.

### When Algorithms Disagree
```
Progress Greedy:  sat-01 → sat-03 → sat-05 (2 hops)
Progress Compute: sat-01 → sat-02 → sat-04 → sat-05 (3 hops, lower CPU)
Learned MLP:      sat-01 → sat-04 → sat-05 (2 hops, balanced)
```

**Meaning**: There are resource/distance trade-offs:
- Direct path uses more resources
- Longer path avoids congested satellites
- ML model found a middle ground

### When One Algorithm Fails
```
Progress Greedy:   ✅ Success
Progress + Compute: ❌ Failed (no path found with constraints)
Learned MLP:       ✅ Success
```

**Meaning**: progress_compute's constraints were too restrictive (high penalties made no viable path).

---

## 📥 Export & Analysis

### Download CSV
Click **"📥 Download Comparison CSV"** to get:
```csv
Algorithm,Success,Master Node,Hops,Path,Delay (s),Avg CPU,Total Queue,Progress Hops,Warnings
Progress Greedy,✅,sat-03,2,sat-01 → sat-03 → sat-05,0.006,35.0%,8.0,2/2,0
Progress + Compute,✅,sat-02,3,...,0.008,28.5%,12.0,3/3,1
Learned MLP,✅,sat-04,2,...,0.007,32.0%,10.0,2/2,0
```

Use for:
- Batch analysis across many routes
- Statistical comparison
- Visualization in external tools
- Reporting

---

## 🔧 Technical Details

### Performance
- **Comparison Time**: ~1-3 seconds for all 3 algorithms
- **Cached Data**: Episode data loaded once, reused for all algorithms
- **Progress Bar**: Shows real-time status during computation

### Error Handling
- If learned_mlp model not trained: Shows warning, compares only baselines
- If any algorithm fails: Shows error, continues with others
- If no data for route: Clear error message

### Consistency
- All algorithms use:
  - Same episode
  - Same tick
  - Same source/destination
  - Same hop limit
  - Same underlying data

---

## 🎯 Quick Tips

1. **Start Simple**: Try sat-01 → sat-05 on Episode 0, Tick 0
2. **Vary Distance**: Try nearby vs far destinations to see algorithm differences
3. **Check Resources**: Routes with high CPU/queue show more algorithm variation
4. **Multiple Episodes**: Compare across episodes to test consistency
5. **Adjust Parameters**: Tune progress_compute weights and re-compare

---

## 📚 Related Documentation

- [ROUTING_ALGORITHM_EXPLAINED.md](ROUTING_ALGORITHM_EXPLAINED.md) - How each algorithm works
- [REAL_DATA_RESULTS.md](REAL_DATA_RESULTS.md) - Training results for learned_mlp
- [README.md](README.md) - Complete system documentation

---

## ✅ What's New in the UI

### Tab Structure (Updated)
1. 📊 Dataset Profile
2. 🚀 Route Planner (single algorithm)
3. 📈 Hop Analysis
4. 🌍 Orbit Viz
5. **⚖️ Algorithm Comparison** ← NEW!

### Features
- ✅ One-click comparison
- ✅ Side-by-side results
- ✅ Winner analysis
- ✅ CSV export
- ✅ Visual metric cards
- ✅ Real-time progress bar

---

**Access the new feature at:** http://localhost:8501

Navigate to the **"⚖️ Algorithm Comparison"** tab and click **"Compare All Algorithms"**! 🚀
