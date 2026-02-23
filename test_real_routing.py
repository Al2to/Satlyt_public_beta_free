"""
Test ProcessOnceRouter with real dataset.
"""
import pandas as pd
from core.process_once_router import ProcessOnceRouter, ProcessingDelayModel, ProcessingDelayConfig, TimeSliceGraph
from core.route_sanity_checks import validate_and_report

def main():
    print("Loading dataset...")
    df = pd.read_csv('artifacts/large_dataset.csv', nrows=50000)  # Load subset for faster testing

    print(f"Dataset: {len(df)} rows")
    print(f"Episodes: {df['episode'].unique()}")
    print(f"Ticks per episode: {df.groupby('episode')['tick_idx'].nunique().values}")

    # Test routing
    episode = 0
    tick = 0

    # Get a random src-dst pair from the dataset
    tick_df = df[(df['episode'] == episode) & (df['tick_idx'] == tick)]
    print(f"\nTick {tick} data: {len(tick_df)} rows")

    # Sample a scenario
    scenarios = tick_df[['src', 'dst']].drop_duplicates()
    print(f"Available scenarios: {len(scenarios)}")

    if len(scenarios) == 0:
        print("No scenarios found!")
        return

    scenario = scenarios.iloc[0]
    src = scenario['src']
    dst = scenario['dst']

    print(f"\nRouting from {src} to {dst}")

    # Create router
    proc_config = ProcessingDelayConfig(lambda_util=2.0, health_penalty=1000.0)
    proc_model = ProcessingDelayModel(proc_config)
    router = ProcessOnceRouter(proc_delay_model=proc_model, hop_cap=10)

    # Route
    print("Computing route...")
    result = router.route(df, src=src, dst=dst, tick_idx=tick, episode=episode)

    if result.success:
        print("\nRouting successful!")
        print(f"  Path: {' -> '.join(result.path)}")
        print(f"  Processing node: {result.proc_node}")
        print(f"  Hop count: {len(result.path) - 1}")
        print(f"  Total time: {result.total_time:.4f}s")
        print(f"    Comm delay: {result.total_comm_delay:.4f}s")
        print(f"    Proc delay: {result.total_proc_delay:.4f}s")
        print(f"  Master node: {result.master_node}")

        # Sanity check
        print("\nRunning sanity checks...")
        graph = TimeSliceGraph(df, tick_idx=tick, episode=episode)
        is_valid = validate_and_report(result, graph, src, dst, hop_cap=10)

        if is_valid:
            print("All sanity checks passed!")
        else:
            print("Sanity check failed!")

        # Show hop data
        if len(result.hop_data) > 0:
            print("\nHop-by-hop details:")
            print(result.hop_data[['hop', 'from', 'to', 'delay_s', 'is_proc_node']].to_string(index=False))
    else:
        print(f"\nRouting failed: {result.failure_reason}")

    # Test multiple routes
    print("\n" + "="*60)
    print("Testing batch routing (10 scenarios)...")

    test_scenarios = scenarios.head(10)
    successes = 0
    failures = 0
    total_times = []

    for i, (_, scenario) in enumerate(test_scenarios.iterrows()):
        src = scenario['src']
        dst = scenario['dst']

        result = router.route(df, src=src, dst=dst, tick_idx=tick, episode=episode)

        if result.success:
            successes += 1
            total_times.append(result.total_time)
            print(f"  [{i+1}/10] OK {src} -> {dst}: {len(result.path)-1} hops, {result.total_time:.4f}s, proc@{result.proc_node}")
        else:
            failures += 1
            print(f"  [{i+1}/10] FAIL {src} -> {dst}: {result.failure_reason}")

    print(f"\nBatch results:")
    print(f"  Success rate: {successes}/{successes+failures} ({100*successes/(successes+failures):.1f}%)")
    if total_times:
        print(f"  Avg total time: {sum(total_times)/len(total_times):.4f}s")
        print(f"  Min/Max time: {min(total_times):.4f}s / {max(total_times):.4f}s")

if __name__ == '__main__':
    main()
