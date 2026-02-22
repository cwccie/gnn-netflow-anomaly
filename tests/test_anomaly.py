"""Tests for anomaly detection pipeline."""

from __future__ import annotations

import numpy as np

from gnn_netflow_anomaly.anomaly import (
    AnomalyResult,
    compute_edge_anomaly_scores,
    compute_graph_anomaly_score,
    detect_anomalies,
)
from gnn_netflow_anomaly.graph import FlowGraph
from gnn_netflow_anomaly.models import GCNModel


class TestAnomalyDetection:
    """Tests for the multi-level anomaly detection pipeline."""

    def test_detect_produces_result(self, sample_graph: FlowGraph) -> None:
        """detect_anomalies should return a valid AnomalyResult."""
        model = GCNModel(input_dim=sample_graph.node_feat_dim, seed=42)
        result = detect_anomalies(sample_graph, model)

        assert isinstance(result, AnomalyResult)
        assert result.node_scores.shape == (sample_graph.num_nodes,)
        assert result.edge_scores.shape == (sample_graph.num_edges,)
        assert 0.0 <= result.graph_score <= 1.0

    def test_predictions_binary(self, sample_graph: FlowGraph) -> None:
        """Predictions should be binary (0 or 1)."""
        model = GCNModel(input_dim=sample_graph.node_feat_dim, seed=42)
        result = detect_anomalies(sample_graph, model)

        assert set(np.unique(result.node_predictions)).issubset({0, 1})
        assert set(np.unique(result.edge_predictions)).issubset({0, 1})
        assert result.graph_prediction in (0, 1)

    def test_graph_score_composition(self) -> None:
        """Graph score should be weighted sum of node and edge components."""
        node_scores = np.array([0.8, 0.2, 0.6])
        edge_scores = np.array([0.5, 0.7, 0.3, 0.9])

        score = compute_graph_anomaly_score(
            node_scores, edge_scores,
            node_weight=0.4, edge_weight=0.6,
        )

        expected = 0.4 * np.mean(node_scores) + 0.6 * np.mean(edge_scores)
        np.testing.assert_almost_equal(score, expected)

    def test_edge_scores_bounded(self, sample_graph: FlowGraph) -> None:
        """Edge anomaly scores should be in [0, 1]."""
        model = GCNModel(input_dim=sample_graph.node_feat_dim, seed=42)
        adj = sample_graph.adjacency_matrix()
        output = model.forward(sample_graph.node_features, adj)

        scores = compute_edge_anomaly_scores(sample_graph, output.node_embeddings)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)
