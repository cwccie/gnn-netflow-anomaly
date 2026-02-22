"""Tests for graph construction from NetFlow records."""

from __future__ import annotations

import numpy as np

from gnn_netflow_anomaly.graph import FlowGraph, FlowRecord, build_graph


class TestGraphConstruction:
    """Test FlowGraph construction from NetFlow records."""

    def test_node_count(self, sample_graph: FlowGraph) -> None:
        """Graph should contain one node per unique IP address."""
        # 10.0.0.1, 10.0.0.2, 10.0.0.3, 10.1.0.1, 10.1.0.2,
        # 192.168.0.1, 192.168.0.2 = 7 unique IPs
        assert sample_graph.num_nodes == 7

    def test_edge_count(self, sample_graph: FlowGraph) -> None:
        """Edge count should match the number of flow records."""
        assert sample_graph.num_edges == 10

    def test_node_feature_dimensions(self, sample_graph: FlowGraph) -> None:
        """Node features should have 8 dimensions."""
        assert sample_graph.node_feat_dim == 8
        assert sample_graph.node_features.shape == (7, 8)

    def test_edge_feature_dimensions(self, sample_graph: FlowGraph) -> None:
        """Edge features should have 6 dimensions."""
        assert sample_graph.edge_feat_dim == 6
        assert sample_graph.edge_features.shape == (10, 6)

    def test_edge_labels_propagated(self, sample_graph: FlowGraph) -> None:
        """Edge labels should correctly mark malicious flows."""
        assert sample_graph.edge_labels.sum() == 5  # 5 malicious flows

    def test_node_labels_propagated(self, sample_graph: FlowGraph) -> None:
        """Nodes touching malicious flows should be labeled malicious."""
        # 192.168.0.1 -> 10.1.0.1 (both labeled)
        # 192.168.0.2 -> 10.0.0.1 (both labeled)
        # 10.0.0.1 -> 192.168.0.2 (both labeled)
        malicious_ips = {"192.168.0.1", "192.168.0.2", "10.1.0.1", "10.0.0.1"}
        assert sample_graph.node_labels.sum() == len(malicious_ips)

    def test_adjacency_matrix_shape(self, sample_graph: FlowGraph) -> None:
        """Adjacency matrix should be square with node count dimensions."""
        adj = sample_graph.adjacency_matrix()
        assert adj.shape == (7, 7)

    def test_node_features_normalized(self, sample_graph: FlowGraph) -> None:
        """Node features should be z-score normalized (mean near 0)."""
        means = sample_graph.node_features.mean(axis=0)
        np.testing.assert_allclose(means, 0.0, atol=1e-10)

    def test_empty_records(self) -> None:
        """Building from empty records should produce empty graph."""
        graph = build_graph([])
        assert graph.num_nodes == 0
        assert graph.num_edges == 0

    def test_single_flow(self) -> None:
        """Single flow should create 2 nodes and 1 edge."""
        records = [FlowRecord("1.1.1.1", "2.2.2.2", 80, 443, 6, 100, 1, 10.0, 0.0)]
        graph = build_graph(records)
        assert graph.num_nodes == 2
        assert graph.num_edges == 1
