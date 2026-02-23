"""
Find source-destination pairs that have connected paths.
This can be used to demonstrate the routing system with guaranteed successes.
"""
import pandas as pd
import networkx as nx
from core.process_once_router import TimeSliceGraph

def find_connected_pairs(df, episode, tick, num_pairs=20):
    """Find src-dst pairs that have paths in the graph."""
    print(f"Finding connected pairs for Episode {episode}, Tick {tick}...")

    # Build graph
    graph = TimeSliceGraph(df, tick_idx=tick, episode=episode)
    print(f"Graph: {len(graph.node_features)} nodes, {len(graph.edges)} edges")

    # Build NetworkX graph for path finding
    G = nx.DiGraph()
    for (u, v) in graph.edges:
        G.add_edge(u, v)

    print(f"NetworkX graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Find connected pairs
    nodes = list(graph.node_features.keys())
    connected_pairs = []

    print(f"Searching for connected pairs among {len(nodes)} nodes...")

    # Try pairs until we find enough
    import random
    random.seed(42)
    attempts = 0
    max_attempts = 1000

    while len(connected_pairs) < num_pairs and attempts < max_attempts:
        src = random.choice(nodes)
        dst = random.choice(nodes)

        if src == dst:
            continue

        attempts += 1

        try:
            # Check if path exists
            if nx.has_path(G, src, dst):
                path = nx.shortest_path(G, src, dst)
                if len(path) >= 2:  # At least one hop
                    connected_pairs.append({
                        'src': src,
                        'dst': dst,
                        'hops': len(path) - 1,
                        'path_preview': ' -> '.join(path[:4]) + ('...' if len(path) > 4 else '')
                    })
                    if len(connected_pairs) % 5 == 0:
                        print(f"  Found {len(connected_pairs)}/{num_pairs}...")
        except nx.NetworkXNoPath:
            continue

    print(f"\nFound {len(connected_pairs)} connected pairs in {attempts} attempts")
    print(f"Success rate: {100*len(connected_pairs)/attempts:.1f}%")

    return connected_pairs

def main():
    print("Loading dataset...")
    df = pd.read_csv('artifacts/large_dataset.csv')

    # Find connected pairs for Episode 2, Tick 8
    connected_pairs = find_connected_pairs(df, episode=2, tick=8, num_pairs=30)

    if connected_pairs:
        print(f"\n{'='*70}")
        print(f"CONNECTED SOURCE-DESTINATION PAIRS (Episode 2, Tick 8)")
        print(f"{'='*70}")
        for i, pair in enumerate(connected_pairs[:20], 1):
            print(f"{i:2d}. {pair['src']} -> {pair['dst']}: {pair['hops']} hops, path: {pair['path_preview']}")

        # Save to file for reference
        pairs_df = pd.DataFrame(connected_pairs)
        output_file = 'artifacts/connected_pairs_ep2_tick8.csv'
        pairs_df.to_csv(output_file, index=False)
        print(f"\n✓ Saved {len(connected_pairs)} pairs to {output_file}")

        print(f"\n💡 Use these pairs for testing the routing system!")
        print(f"   These are GUARANTEED to have paths in the network.")

if __name__ == '__main__':
    main()
