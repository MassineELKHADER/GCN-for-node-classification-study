"""
k-Hop Connectivity Augmentation — adds long-range edges to combat oversquashing.
"""
import torch


def k_hop_augment(
    edge_index,
    num_nodes,
    k=2,
    max_added_per_node=None,
):
    """
    Augment the graph by adding all k-hop edges.

    For k=2: adds edges (i, j) for every pair connected by a 2-hop path.
    Original edges are preserved.

    Args:
        edge_index:  (2, E) original edge index.
        num_nodes:   Number of nodes N.
        k:           Maximum hop distance to add.

    Returns:
        (2, E') augmented edge index (no self-loops, no duplicates).
    """
    if k < 2:
        return edge_index

    adjacency = [set() for _ in range(num_nodes)]
    original_edges = set()

    for src, dst in edge_index.t().tolist():
        if src == dst:
            continue
        adjacency[src].add(dst)
        adjacency[dst].add(src)
        original_edges.add((src, dst))
        original_edges.add((dst, src))

    augmented_edges = set(original_edges)

    for source in range(num_nodes):
        frontier = {source}
        visited = {source}
        reachable = set()

        for _ in range(k):
            next_frontier = set()
            for node in frontier:
                next_frontier.update(adjacency[node])
            next_frontier.difference_update(visited)
            if not next_frontier:
                break
            reachable.update(next_frontier)
            visited.update(next_frontier)
            frontier = next_frontier

        candidates = sorted(reachable.difference(adjacency[source]).difference({source}))
        if max_added_per_node is not None:
            candidates = candidates[:max_added_per_node]

        for target in candidates:
            augmented_edges.add((source, target))
            augmented_edges.add((target, source))

    if not augmented_edges:
        return edge_index.new_empty((2, 0))

    ordered_edges = sorted(augmented_edges)
    return edge_index.new_tensor(ordered_edges, dtype=torch.long).t().contiguous()
