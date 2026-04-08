"""
Curvature-based graph rewiring — identifies and removes bottleneck edges
using Ollivier-Ricci curvature, then adds edges in negatively curved regions.

Reference: Topping et al. (2022) — "Understanding over-squashing and bottlenecks
on graphs via curvature" https://arxiv.org/abs/2111.14522
"""
import networkx as nx
import torch
from GraphRicciCurvature.OllivierRicci import OllivierRicci


def compute_ricci_curvature(edge_index, num_nodes):
    """
    Compute Ollivier-Ricci curvature for each edge.

    Args:
        edge_index:  (2, E) edge index.
        num_nodes:   Number of nodes.

    Returns:
        dict mapping (u, v) -> curvature_value.
    """
    graph = _build_undirected_graph(edge_index=edge_index, num_nodes=num_nodes)

    ricci = OllivierRicci(graph, alpha=0.5, verbose="ERROR")
    ricci.compute_ricci_curvature()
    return {
        tuple(sorted((u, v))): attrs.get("ricciCurvature", 0.0)
        for u, v, attrs in ricci.G.edges(data=True)
    }


def curvature_rewire(
    edge_index,
    num_nodes,
    remove_pct=0.1,
    add_pct=0.1,
):
    """
    Rewire graph based on Ricci curvature:
      - Remove top `remove_pct` fraction of most positively curved edges (over-squashing bottlenecks).
      - Add `add_pct` fraction of edges connecting nodes with negative curvature.

    Args:
        edge_index:   (2, E) original edge index.
        num_nodes:    Number of nodes.
        remove_pct:   Fraction of edges to remove.
        add_pct:      Fraction of new edges to add.

    Returns:
        (2, E') rewired edge index.
    """
    graph = _build_undirected_graph(edge_index=edge_index, num_nodes=num_nodes)
    if graph.number_of_edges() == 0:
        return edge_index

    curvature = compute_ricci_curvature(edge_index=edge_index, num_nodes=num_nodes)
    original_edges = list(graph.edges())

    remove_budget = min(int(len(original_edges) * remove_pct), len(original_edges))
    if remove_budget > 0:
        removable = sorted(
            original_edges,
            key=lambda edge: curvature.get(tuple(sorted(edge)), 0.0),
            reverse=True,
        )
        for edge in removable[:remove_budget]:
            if graph.has_edge(*edge):
                graph.remove_edge(*edge)

    add_budget = int(len(original_edges) * add_pct)
    if add_budget > 0:
        candidate_scores = {}
        negatively_curved_edges = sorted(
            original_edges,
            key=lambda edge: curvature.get(tuple(sorted(edge)), 0.0),
        )

        for u, v in negatively_curved_edges:
            edge_curvature = curvature.get(tuple(sorted((u, v))), 0.0)
            if edge_curvature >= 0:
                break

            neighbors_u = [node for node in graph.neighbors(u) if node != v]
            neighbors_v = [node for node in graph.neighbors(v) if node != u]

            for candidate in neighbors_v:
                if candidate == u or graph.has_edge(u, candidate):
                    continue
                key = tuple(sorted((u, candidate)))
                candidate_scores[key] = max(candidate_scores.get(key, float("-inf")), -edge_curvature)

            for candidate in neighbors_u:
                if candidate == v or graph.has_edge(v, candidate):
                    continue
                key = tuple(sorted((v, candidate)))
                candidate_scores[key] = max(candidate_scores.get(key, float("-inf")), -edge_curvature)

        for edge, _ in sorted(candidate_scores.items(), key=lambda item: item[1], reverse=True)[:add_budget]:
            graph.add_edge(*edge)

    return _graph_to_edge_index(graph, template=edge_index)


def _build_undirected_graph(edge_index, num_nodes):
    graph = nx.Graph()
    graph.add_nodes_from(range(num_nodes))
    for src, dst in edge_index.t().tolist():
        if src != dst:
            graph.add_edge(src, dst)
    return graph


def _graph_to_edge_index(graph, template):
    directed_edges = []
    for src, dst in graph.edges():
        directed_edges.append((src, dst))
        directed_edges.append((dst, src))

    if not directed_edges:
        return template.new_empty((2, 0))

    directed_edges.sort()
    return template.new_tensor(directed_edges, dtype=torch.long).t().contiguous()


def _augmented_forman_curvature(graph):
    curvature = {}
    for u, v in graph.edges():
        common_neighbors = len(set(graph.neighbors(u)).intersection(graph.neighbors(v)))
        value = 4.0 - graph.degree[u] - graph.degree[v] + 3.0 * common_neighbors
        curvature[tuple(sorted((u, v)))] = float(value)
    return curvature
