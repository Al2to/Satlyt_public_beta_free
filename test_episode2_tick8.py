"""
Test routing on Episode 2, Tick 8 (best connectivity).
"""
import pandas as pd
from core.process_once_router import ProcessOnceRouter, ProcessingDelayModel, ProcessingDelayConfig, TimeSliceGraph

def main():
    print("Loading dataset...")
    df = pd.read_csv('artifacts/large_dataset.csv')

    episode = 2
    tick = 8

    print(f"\nTesting Episode {episode}, Tick {tick}...")

    # Build graph
    graph = TimeSliceGraph(df, tick_idx=tick, episode=episode)
    print(f"Graph: {len(graph.node_features)} nodes, {len(graph.edges)} edges")

    # Get scenarios
    tick_df = df[(df['episode'] == episode) & (df['tick_idx'] == tick)]
    scenarios = tick_df[['src', 'dst']].drop_duplicates()
    print(f"Unique src-dst scenarios: {len(scenarios)}")

    # Test first 20 scenarios
    router = ProcessOnceRouter(hop_cap=10)

    successes = 0
    failures = 0
    failure_reasons = {}

    print("\nTesting 20 random scenarios...")
    for i, (_, scenario) in enumerate(scenarios.head(20).iterrows()):
        src = scenario['src']
        dst = scenario['dst']

        result = router.route(df, src=src, dst=dst, tick_idx=tick, episode=episode)

        if result.success:
            successes += 1
            print(f"  [{i+1}/20] SUCCESS {src} -> {dst}: {len(result.path)-1} hops, proc@{result.proc_node}, time={result.total_time:.4f}s")
        else:
            failures += 1
            reason = result.failure_reason
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
            print(f"  [{i+1}/20] FAIL {src} -> {dst}: {reason}")

    print(f"\n{'='*60}")
    print(f"Results: {successes} success, {failures} failures")
    print(f"Success rate: {100*successes/20:.1f}%")

    if failure_reasons:
        print(f"\nFailure reasons:")
        for reason, count in sorted(failure_reasons.items(), key=lambda x: x[1], reverse=True):
            print(f"  {count:2d}x {reason}")

if __name__ == '__main__':
    main()
