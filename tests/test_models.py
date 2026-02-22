"""Tests for GNN model implementations."""

from __future__ import annotations

import numpy as np

from gnn_netflow_anomaly.graph import FlowGraph
from gnn_netflow_anomaly.models import (
    GATModel,
    GCNModel,
    GraphSAGEModel,
    TGNInterface,
)


class TestGCN:
    """Tests for Graph Convolutional Network."""

    def test_forward_output_shape(self, sample_graph: FlowGraph) -> None:
        """GCN forward pass should produce correct output dimensions."""
        model = GCNModel(input_dim=sample_graph.node_feat_dim, hidden_dim=16, output_dim=8)
        adj = sample_graph.adjacency_matrix()
        output = model.forward(sample_graph.node_features, adj)

        assert output.node_embeddings.shape == (sample_graph.num_nodes, 8)
        assert output.node_scores.shape == (sample_graph.num_nodes,)

    def test_scores_bounded(self, sample_graph: FlowGraph) -> None:
        """Anomaly scores should be in [0, 1] due to sigmoid."""
        model = GCNModel(input_dim=sample_graph.node_feat_dim)
        adj = sample_graph.adjacency_matrix()
        output = model.forward(sample_graph.node_features, adj)

        assert np.all(output.node_scores >= 0.0)
        assert np.all(output.node_scores <= 1.0)

    def test_deterministic(self, sample_graph: FlowGraph) -> None:
        """Same seed should produce identical results."""
        model1 = GCNModel(input_dim=sample_graph.node_feat_dim, seed=123)
        model2 = GCNModel(input_dim=sample_graph.node_feat_dim, seed=123)
        adj = sample_graph.adjacency_matrix()

        out1 = model1.forward(sample_graph.node_features, adj)
        out2 = model2.forward(sample_graph.node_features, adj)

        np.testing.assert_array_equal(out1.node_scores, out2.node_scores)


class TestGAT:
    """Tests for Graph Attention Network."""

    def test_forward_output_shape(self, sample_graph: FlowGraph) -> None:
        """GAT forward pass should produce correct output dimensions."""
        model = GATModel(input_dim=sample_graph.node_feat_dim, hidden_dim=16, output_dim=8)
        adj = sample_graph.adjacency_matrix()
        output = model.forward(sample_graph.node_features, adj)

        assert output.node_embeddings.shape == (sample_graph.num_nodes, 8)
        assert output.node_scores.shape == (sample_graph.num_nodes,)

    def test_attention_scores_bounded(self, sample_graph: FlowGraph) -> None:
        """GAT scores should be bounded in [0, 1]."""
        model = GATModel(input_dim=sample_graph.node_feat_dim)
        adj = sample_graph.adjacency_matrix()
        output = model.forward(sample_graph.node_features, adj)

        assert np.all(output.node_scores >= 0.0)
        assert np.all(output.node_scores <= 1.0)


class TestGraphSAGE:
    """Tests for GraphSAGE model."""

    def test_forward_output_shape(self, sample_graph: FlowGraph) -> None:
        """GraphSAGE forward pass should produce correct output dimensions."""
        model = GraphSAGEModel(
            input_dim=sample_graph.node_feat_dim, hidden_dim=16, output_dim=8
        )
        adj = sample_graph.adjacency_matrix()
        output = model.forward(sample_graph.node_features, adj)

        assert output.node_embeddings.shape == (sample_graph.num_nodes, 8)
        assert output.node_scores.shape == (sample_graph.num_nodes,)

    def test_mean_aggregation(self, sample_graph: FlowGraph) -> None:
        """GraphSAGE should produce different embeddings for different nodes."""
        model = GraphSAGEModel(input_dim=sample_graph.node_feat_dim)
        adj = sample_graph.adjacency_matrix()
        output = model.forward(sample_graph.node_features, adj)

        # Not all embeddings should be identical
        unique_rows = np.unique(output.node_embeddings, axis=0)
        assert len(unique_rows) > 1


class TestTGN:
    """Tests for Temporal Graph Network interface."""

    def test_memory_update(self) -> None:
        """TGN memory should update after processing events."""
        tgn = TGNInterface(node_dim=8)
        feat = np.random.default_rng(42).normal(size=8)

        tgn.update_memory(src=0, dst=1, node_feat_src=feat,
                          timestamp=1000.0, last_timestamp=0.0)

        mem = tgn._get_memory(0)
        assert not np.allclose(mem, 0.0)

    def test_embedding_computation(self) -> None:
        """TGN should produce embeddings for requested nodes."""
        tgn = TGNInterface(node_dim=4, memory_dim=8)
        features = np.random.default_rng(42).normal(size=(5, 4))

        embeddings = tgn.compute_embeddings(features, [0, 1, 2])
        assert embeddings.shape == (3, 8)

    def test_score_output(self) -> None:
        """TGN scores should be bounded in [0, 1]."""
        tgn = TGNInterface(node_dim=4, memory_dim=8)
        features = np.random.default_rng(42).normal(size=(5, 4))

        embeddings = tgn.compute_embeddings(features, [0, 1, 2, 3, 4])
        scores = tgn.score_nodes(embeddings)

        assert scores.shape == (5,)
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    def test_memory_reset(self) -> None:
        """Reset should clear all node memory states."""
        tgn = TGNInterface(node_dim=4)
        tgn.update_memory(0, 1, np.zeros(4), 100.0, 0.0)
        assert len(tgn.memory) > 0

        tgn.reset_memory()
        assert len(tgn.memory) == 0
