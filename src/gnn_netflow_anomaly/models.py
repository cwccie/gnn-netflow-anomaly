"""GNN model implementations using pure numpy.

Provides simplified GCN, GAT, and GraphSAGE message-passing layers
implemented with numpy matrix operations. These are research-grade
implementations for understanding and benchmarking, not production
inference. For real training, use the PyG-compatible interfaces.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    """Element-wise ReLU activation."""
    return np.maximum(0, x)


def _leaky_relu(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    """Element-wise Leaky ReLU activation."""
    return np.where(x > 0, x, alpha * x)


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    """Row-wise softmax, numerically stable."""
    shifted = x - x.max(axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / (exp_x.sum(axis=1, keepdims=True) + 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Element-wise sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    """Symmetric normalization: D^{-1/2} A D^{-1/2}.

    Adds self-loops before normalization (standard GCN preprocessing).
    """
    adj_hat = adj + np.eye(adj.shape[0])
    degree = adj_hat.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(degree, 1e-12)))
    return d_inv_sqrt @ adj_hat @ d_inv_sqrt


@dataclass
class GNNOutput:
    """Output container for GNN forward pass."""

    node_embeddings: np.ndarray  # (num_nodes, hidden_dim)
    node_scores: np.ndarray  # (num_nodes,) anomaly scores
    edge_scores: np.ndarray | None = None  # (num_edges,) if computed


class GNNModel(ABC):
    """Abstract base for numpy-based GNN models."""

    @abstractmethod
    def forward(
        self,
        node_features: np.ndarray,
        adjacency: np.ndarray,
        edge_index: np.ndarray | None = None,
    ) -> GNNOutput:
        """Run forward pass and return embeddings + anomaly scores."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Return model name for reporting."""
        ...


class GCNModel(GNNModel):
    """Graph Convolutional Network (Kipf & Welling, 2017).

    Two-layer GCN with ReLU activation. Message passing via symmetric
    normalized adjacency multiplication.

    H^{(l+1)} = ReLU( D^{-1/2} A_hat D^{-1/2} H^{(l)} W^{(l)} )
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        output_dim: int = 16,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / (input_dim + hidden_dim))
        scale2 = np.sqrt(2.0 / (hidden_dim + output_dim))
        self.w1 = rng.normal(0, scale1, (input_dim, hidden_dim))
        self.w2 = rng.normal(0, scale2, (hidden_dim, output_dim))
        self.w_score = rng.normal(0, np.sqrt(2.0 / output_dim), (output_dim, 1))

    def name(self) -> str:
        return "GCN"

    def forward(
        self,
        node_features: np.ndarray,
        adjacency: np.ndarray,
        edge_index: np.ndarray | None = None,
    ) -> GNNOutput:
        adj_norm = _normalize_adjacency(adjacency)

        # Layer 1
        h1 = _relu(adj_norm @ node_features @ self.w1)

        # Layer 2
        h2 = adj_norm @ h1 @ self.w2

        # Anomaly scores via learned projection
        scores = _sigmoid(h2 @ self.w_score).flatten()

        return GNNOutput(node_embeddings=h2, node_scores=scores)


class GATModel(GNNModel):
    """Graph Attention Network (Velickovic et al., 2018).

    Single-head attention mechanism. Attention coefficients computed as:
        e_{ij} = LeakyReLU(a^T [Wh_i || Wh_j])
        alpha_{ij} = softmax_j(e_{ij})
        h_i' = ReLU(sum_j alpha_{ij} W h_j)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        output_dim: int = 16,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / (input_dim + hidden_dim))
        self.w1 = rng.normal(0, scale1, (input_dim, hidden_dim))
        # Attention vector for concatenated features [Wh_i || Wh_j]
        self.attn = rng.normal(0, np.sqrt(1.0 / hidden_dim), (2 * hidden_dim,))
        scale2 = np.sqrt(2.0 / (hidden_dim + output_dim))
        self.w2 = rng.normal(0, scale2, (hidden_dim, output_dim))
        self.w_score = rng.normal(0, np.sqrt(2.0 / output_dim), (output_dim, 1))

    def name(self) -> str:
        return "GAT"

    def forward(
        self,
        node_features: np.ndarray,
        adjacency: np.ndarray,
        edge_index: np.ndarray | None = None,
    ) -> GNNOutput:
        n = node_features.shape[0]
        adj_hat = adjacency + np.eye(n)

        # Transform features
        wh = node_features @ self.w1  # (N, hidden)

        # Compute attention coefficients
        # For each pair (i,j) where adj_hat[i,j] > 0:
        #   e_ij = LeakyReLU(a^T [wh_i || wh_j])
        attn_matrix = np.full((n, n), -1e9, dtype=np.float64)

        for i in range(n):
            for j in range(n):
                if adj_hat[i, j] > 0:
                    concat = np.concatenate([wh[i], wh[j]])
                    attn_matrix[i, j] = _leaky_relu(
                        np.array([self.attn @ concat])
                    )[0]

        # Softmax over neighbors
        alpha = _softmax_rows(attn_matrix)
        alpha = alpha * (adj_hat > 0).astype(np.float64)

        # Renormalize after masking
        row_sums = alpha.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        alpha = alpha / row_sums

        # Aggregate
        h1 = _relu(alpha @ wh)

        # Second layer (simple linear)
        h2 = h1 @ self.w2

        scores = _sigmoid(h2 @ self.w_score).flatten()

        return GNNOutput(
            node_embeddings=h2,
            node_scores=scores,
        )


class GraphSAGEModel(GNNModel):
    """GraphSAGE (Hamilton et al., 2017).

    Mean aggregator variant. For each node, aggregates neighbor features
    via mean pooling, then concatenates with self features:

        h_N(v) = MEAN({h_u : u in N(v)})
        h_v' = ReLU(W * CONCAT(h_v, h_N(v)))
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        output_dim: int = 16,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        # Layer 1: transforms concatenated self + neighbor features
        concat_dim = input_dim * 2
        scale1 = np.sqrt(2.0 / (concat_dim + hidden_dim))
        self.w1 = rng.normal(0, scale1, (concat_dim, hidden_dim))
        # Layer 2
        concat_dim2 = hidden_dim * 2
        scale2 = np.sqrt(2.0 / (concat_dim2 + output_dim))
        self.w2 = rng.normal(0, scale2, (concat_dim2, output_dim))
        self.w_score = rng.normal(0, np.sqrt(2.0 / output_dim), (output_dim, 1))

    def name(self) -> str:
        return "GraphSAGE"

    def _aggregate_mean(
        self, features: np.ndarray, adjacency: np.ndarray
    ) -> np.ndarray:
        """Mean aggregation of neighbor features."""
        n = features.shape[0]
        adj_hat = adjacency + np.eye(n)
        degree = adj_hat.sum(axis=1, keepdims=True)
        degree[degree == 0] = 1.0
        neighbor_mean = (adj_hat @ features) / degree
        return neighbor_mean

    def forward(
        self,
        node_features: np.ndarray,
        adjacency: np.ndarray,
        edge_index: np.ndarray | None = None,
    ) -> GNNOutput:
        # Layer 1: CONCAT(self, mean_neighbors) -> W1
        neighbor_agg = self._aggregate_mean(node_features, adjacency)
        h_concat = np.concatenate([node_features, neighbor_agg], axis=1)
        h1 = _relu(h_concat @ self.w1)

        # Layer 2
        neighbor_agg2 = self._aggregate_mean(h1, adjacency)
        h_concat2 = np.concatenate([h1, neighbor_agg2], axis=1)
        h2 = h_concat2 @ self.w2

        scores = _sigmoid(h2 @ self.w_score).flatten()

        return GNNOutput(node_embeddings=h2, node_scores=scores)


class TGNInterface:
    """Temporal Graph Network interface (Rossi et al., 2020).

    This provides the skeleton for TGN with time-windowed graph snapshots.
    The actual temporal message passing requires sequential processing
    of events, which is outlined here but delegated to PyG for real training.

    Key components:
        - Memory module: per-node state updated after each interaction
        - Message function: computes messages from raw events
        - Aggregator: combines messages for same destination
        - Embedding module: uses memory + graph structure for final embeddings
    """

    def __init__(
        self,
        node_dim: int,
        memory_dim: int = 32,
        time_dim: int = 8,
        seed: int = 42,
    ) -> None:
        self.node_dim = node_dim
        self.memory_dim = memory_dim
        self.time_dim = time_dim
        rng = np.random.default_rng(seed)
        self.memory: dict[int, np.ndarray] = {}
        self.w_msg = rng.normal(
            0, 0.1, (node_dim + memory_dim + time_dim, memory_dim)
        )
        self.w_embed = rng.normal(0, 0.1, (memory_dim + node_dim, memory_dim))
        self.w_score = rng.normal(0, 0.1, (memory_dim, 1))

    def name(self) -> str:
        return "TGN"

    def _time_encoding(self, dt: float) -> np.ndarray:
        """Encode time delta using sinusoidal features."""
        freqs = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0])
        freqs = freqs[: self.time_dim]
        # Pad if time_dim > len(freqs)
        if len(freqs) < self.time_dim:
            freqs = np.concatenate([
                freqs,
                np.ones(self.time_dim - len(freqs)),
            ])
        return np.sin(dt * freqs / 1000.0)

    def _get_memory(self, node_id: int) -> np.ndarray:
        """Retrieve memory state for a node."""
        if node_id not in self.memory:
            self.memory[node_id] = np.zeros(self.memory_dim)
        return self.memory[node_id]

    def update_memory(
        self,
        src: int,
        dst: int,
        node_feat_src: np.ndarray,
        timestamp: float,
        last_timestamp: float,
    ) -> None:
        """Update memory for source node after an interaction event."""
        dt = timestamp - last_timestamp
        time_enc = self._time_encoding(dt)
        mem = self._get_memory(src)

        # Ensure dimensions match for concatenation
        feat_truncated = node_feat_src[: self.node_dim]
        if len(feat_truncated) < self.node_dim:
            feat_truncated = np.concatenate([
                feat_truncated,
                np.zeros(self.node_dim - len(feat_truncated)),
            ])

        msg_input = np.concatenate([feat_truncated, mem, time_enc])
        new_mem = np.tanh(msg_input @ self.w_msg)
        self.memory[src] = new_mem

    def compute_embeddings(
        self, node_features: np.ndarray, node_indices: list[int]
    ) -> np.ndarray:
        """Compute temporal embeddings for a batch of nodes."""
        embeddings = []
        for idx in node_indices:
            mem = self._get_memory(idx)
            feat = node_features[idx] if idx < len(node_features) else np.zeros(self.node_dim)
            if len(feat) < self.node_dim:
                feat = np.concatenate([feat, np.zeros(self.node_dim - len(feat))])
            feat = feat[: self.node_dim]
            combined = np.concatenate([mem, feat])
            emb = np.tanh(combined @ self.w_embed)
            embeddings.append(emb)
        return np.stack(embeddings)

    def score_nodes(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute anomaly scores from temporal embeddings."""
        return _sigmoid(embeddings @ self.w_score).flatten()

    def reset_memory(self) -> None:
        """Clear all node memory states."""
        self.memory.clear()
