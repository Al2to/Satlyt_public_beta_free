"""
Check which episodes/ticks have better network connectivity.
"""
import pandas as pd
from core.process_once_router import TimeSliceGraph

def main():
    print("Loading dataset...")
    df = pd.read_csv('artifacts/large_dataset.csv')

    episodes = df['episode'].unique()[:3]  # Check first 3 episodes

    print("\nAnalyzing network connectivity...\n")
    print("Episode | Tick | Nodes | Edges | Density | Avg Degree")
    print("-" * 65)

    best_configs = []

    for episode in episodes:
        ep_df = df[df['episode'] == episode]
        ticks = ep_df['tick_idx'].unique()[:10]  # Check first 10 ticks

        for tick in ticks:
            try:
                graph = TimeSliceGraph(df, tick_idx=tick, episode=episode)
                nodes = len(graph.node_features)
                edges = len(graph.edges)
                density = edges / (nodes * (nodes - 1)) if nodes > 1 else 0
                avg_degree = (2 * edges) / nodes if nodes > 0 else 0

                print(f"{episode:7d} | {tick:4d} | {nodes:5d} | {edges:5d} | {density:7.4f} | {avg_degree:10.2f}")

                # Track best configurations (higher density and avg degree)
                best_configs.append({
                    'episode': episode,
                    'tick': tick,
                    'nodes': nodes,
                    'edges': edges,
                    'density': density,
                    'avg_degree': avg_degree
                })
            except Exception as e:
                print(f"{episode:7d} | {tick:4d} | Error: {e}")

    # Sort by average degree (better connectivity)
    best_configs.sort(key=lambda x: x['avg_degree'], reverse=True)

    print("\n" + "=" * 65)
    print("TOP 5 MOST CONNECTED CONFIGURATIONS:")
    print("=" * 65)
    for i, config in enumerate(best_configs[:5], 1):
        print(f"{i}. Episode {config['episode']}, Tick {config['tick']}: "
              f"{config['nodes']} nodes, {config['edges']} edges, "
              f"avg degree={config['avg_degree']:.2f}")

    print("\nRecommendation: Try routing with one of the top configurations above!")

if __name__ == '__main__':
    main()
