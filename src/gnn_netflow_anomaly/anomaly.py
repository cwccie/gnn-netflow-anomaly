"""Anomaly detection scoring at node, edge, and graph levels.

Implements three complementary anomaly detection strategies:
  - Node-level: identifies compromised hosts via embedding distance
  - Edge-level: flags suspicious flows via reconstruction error
  - Graph-level: detects network-wide attacks via aggregate statistics
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gnn_netflow_anomaly.graph import FlowGraph
from gnn_netflow_anomaly.models import GNNModel, GNNOutput


@dataclass
class AnomalyResult:
    """Container for multi-level anomaly detection results."""

    node_scores: np.ndarray  # (num_nodes,) in [0, 1]
    edge_scores: np.ndarray  # (num_edges,) in [0, 1]
    graph_score: float  # scalar in [0, 1]
    node_predictions: np.ndarray  # (num_nodes,) binary
    edge_predictions: np.ndarray  # (num_edges,) binary
    graph_prediction: int  # 0=normal, 1=attack
    threshold_node: float
    threshold_edge: float
    threshold_graph: float


def _reconstruction_error(
    embeddings: np.ndarray, adjacency: np.ndarray
) -> np.ndarray:
    """Compute edge-level reconstruction error.

    Uses inner product decoder: the probability of edge (i,j) is
    sigmoid(z_i^T z_j). Error is |actual - predicted|.
    """
    n = embeddings.shape[0]
    # Predicted adjacency via inner product
    pred_adj = 1.0 / (1.0 + np.exp(-(embeddings @ embeddings.T)))

    errors = np.zeros(n, dtype=np.float64)
    for i in range(n):
        actual = adjacency[i]
        predicted = pred_adj[i]
        errors[i] = np.mean(np.abs(actual - predicted))

    return errors


def _isolation_score(embeddings: np.ndarray) -> np.ndarray:
    """Compute isolation-based anomaly scores.

    Nodes whose embeddings are far from the centroid receive higher
    anomaly scores (analogous to Isolation Forest logic).
    """
    centroid = embeddings.mean(axis=0)
    distances = np.linalg.norm(embeddings - centroid, axis=1)
    max_dist = distances.max()
    if max_dist > 0:
        distances = distances / max_dist
    return distances


def compute_edge_anomaly_scores(
    graph: FlowGraph, embeddings: np.ndarray
) -> np.ndarray:
    """Score each edge based on embedding reconstruction probability.

    High score = edge is unexpected given the learned structure.
    """
    if graph.num_edges == 0:
        return np.array([], dtype=np.float64)

    scores = np.zeros(graph.num_edges, dtype=np.float64)
    for idx in range(graph.num_edges):
        src, dst = graph.adjacency[idx]
        # Inner product similarity
        sim = np.dot(embeddings[src], embeddings[dst])
        prob = 1.0 / (1.0 + np.exp(-np.clip(sim, -500, 500)))
        # Low probability = anomalous edge
        scores[idx] = 1.0 - prob

    return scores


def compute_graph_anomaly_score(
    node_scores: np.ndarray,
    edge_scores: np.ndarray,
    node_weight: float = 0.4,
    edge_weight: float = 0.6,
) -> float:
    """Aggregate node and edge scores into a graph-level anomaly score.

    Combines the fraction of high-scoring nodes and edges with
    configurable weights.
    """
    if len(node_scores) == 0 and len(edge_scores) == 0:
        return 0.0

    node_component = float(np.mean(node_scores)) if len(node_scores) > 0 else 0.0
    edge_component = float(np.mean(edge_scores)) if len(edge_scores) > 0 else 0.0

    return node_weight * node_component + edge_weight * edge_component


def detect_anomalies(
    graph: FlowGraph,
    model: GNNModel,
    threshold_node: float = 0.5,
    threshold_edge: float = 0.5,
    threshold_graph: float = 0.3,
) -> AnomalyResult:
    """Run full anomaly detection pipeline.

    Steps:
        1. Forward pass through GNN model to get embeddings + node scores
        2. Compute edge anomaly scores via reconstruction error
        3. Compute graph-level aggregate score
        4. Apply thresholds for binary predictions

    Args:
        graph: Input FlowGraph.
        model: GNN model implementing the GNNModel interface.
        threshold_node: Score above which a node is flagged.
        threshold_edge: Score above which an edge is flagged.
        threshold_graph: Score above which the graph is flagged.

    Returns:
        AnomalyResult with scores and binary predictions.
    """
    adj_matrix = graph.adjacency_matrix()
    output: GNNOutput = model.forward(graph.node_features, adj_matrix)

    # Node-level: combine model scores with isolation scores
    isolation = _isolation_score(output.node_embeddings)
    node_scores = 0.6 * output.node_scores + 0.4 * isolation

    # Edge-level
    edge_scores = compute_edge_anomaly_scores(graph, output.node_embeddings)

    # Graph-level
    graph_score = compute_graph_anomaly_score(node_scores, edge_scores)

    return AnomalyResult(
        node_scores=node_scores,
        edge_scores=edge_scores,
        graph_score=graph_score,
        node_predictions=(node_scores >= threshold_node).astype(np.int64),
        edge_predictions=(edge_scores >= threshold_edge).astype(np.int64),
        graph_prediction=int(graph_score >= threshold_graph),
        threshold_node=threshold_node,
        threshold_edge=threshold_edge,
        threshold_graph=threshold_graph,
    )
