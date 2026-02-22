"""Graph construction from NetFlow records.

Converts NetFlow records into graph representations where IP addresses
are nodes and flows are directed edges. Computes per-node and per-edge
features suitable for GNN consumption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class FlowRecord:
    """A single NetFlow v5/v9 record."""

    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int  # 6=TCP, 17=UDP, 1=ICMP
    bytes_sent: int
    packets: int
    duration_ms: float
    timestamp: float
    label: int = 0  # 0=benign, 1=malicious


@dataclass
class FlowGraph:
    """Graph representation of network flows.

    Attributes:
        node_ids: mapping from IP string to integer node index.
        adjacency: sparse adjacency as (num_edges, 2) source-target pairs.
        node_features: (num_nodes, node_feat_dim) feature matrix.
        edge_features: (num_edges, edge_feat_dim) feature matrix.
        edge_labels: (num_edges,) ground truth labels.
        node_labels: (num_nodes,) ground truth labels (1 if any incident edge is malicious).
    """

    node_ids: dict[str, int]
    adjacency: np.ndarray
    node_features: np.ndarray
    edge_features: np.ndarray
    edge_labels: np.ndarray
    node_labels: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return self.node_features.shape[0]

    @property
    def num_edges(self) -> int:
        return self.adjacency.shape[0]

    @property
    def node_feat_dim(self) -> int:
        return self.node_features.shape[1]

    @property
    def edge_feat_dim(self) -> int:
        return self.edge_features.shape[1]

    def adjacency_matrix(self) -> np.ndarray:
        """Return dense adjacency matrix (num_nodes, num_nodes)."""
        n = self.num_nodes
        adj = np.zeros((n, n), dtype=np.float64)
        for i in range(self.num_edges):
            src, dst = self.adjacency[i]
            adj[src, dst] = 1.0
        return adj

    def degree_matrix(self) -> np.ndarray:
        """Return diagonal degree matrix."""
        adj = self.adjacency_matrix()
        degrees = adj.sum(axis=1) + adj.sum(axis=0)  # in + out degree
        return np.diag(degrees)


def _port_entropy(ports: list[int]) -> float:
    """Shannon entropy of port distribution."""
    if not ports:
        return 0.0
    counts: dict[int, int] = {}
    for p in ports:
        counts[p] = counts.get(p, 0) + 1
    total = len(ports)
    entropy = 0.0
    for count in counts.values():
        prob = count / total
        if prob > 0:
            entropy -= prob * math.log2(prob)
    return entropy


def _protocol_distribution(protocols: list[int]) -> np.ndarray:
    """Distribution over TCP(6), UDP(17), ICMP(1), Other."""
    dist = np.zeros(4, dtype=np.float64)
    for p in protocols:
        if p == 6:
            dist[0] += 1
        elif p == 17:
            dist[1] += 1
        elif p == 1:
            dist[2] += 1
        else:
            dist[3] += 1
    total = dist.sum()
    if total > 0:
        dist /= total
    return dist


def build_graph(records: list[FlowRecord]) -> FlowGraph:
    """Construct a FlowGraph from a list of NetFlow records.

    Node features (8 dims):
        [total_bytes_out, total_bytes_in, total_packets_out, total_packets_in,
         port_entropy, proto_tcp, proto_udp, proto_icmp_other]

    Edge features (6 dims):
        [bytes_sent, packets, duration_ms, src_port, dst_port, protocol_onehot_tcp]
    """
    # Assign node IDs
    node_ids: dict[str, int] = {}
    for rec in records:
        if rec.src_ip not in node_ids:
            node_ids[rec.src_ip] = len(node_ids)
        if rec.dst_ip not in node_ids:
            node_ids[rec.dst_ip] = len(node_ids)

    num_nodes = len(node_ids)

    # Aggregate per-node statistics
    bytes_out: dict[int, int] = {i: 0 for i in range(num_nodes)}
    bytes_in: dict[int, int] = {i: 0 for i in range(num_nodes)}
    packets_out: dict[int, int] = {i: 0 for i in range(num_nodes)}
    packets_in: dict[int, int] = {i: 0 for i in range(num_nodes)}
    ports_used: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
    protocols_used: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
    node_label_flags: dict[int, int] = {i: 0 for i in range(num_nodes)}

    edges: list[tuple[int, int]] = []
    edge_feats: list[np.ndarray] = []
    edge_labels: list[int] = []

    for rec in records:
        src = node_ids[rec.src_ip]
        dst = node_ids[rec.dst_ip]

        bytes_out[src] += rec.bytes_sent
        bytes_in[dst] += rec.bytes_sent
        packets_out[src] += rec.packets
        packets_in[dst] += rec.packets
        ports_used[src].append(rec.src_port)
        ports_used[dst].append(rec.dst_port)
        protocols_used[src].append(rec.protocol)
        protocols_used[dst].append(rec.protocol)

        if rec.label == 1:
            node_label_flags[src] = 1
            node_label_flags[dst] = 1

        edges.append((src, dst))
        is_tcp = 1.0 if rec.protocol == 6 else 0.0
        edge_feats.append(np.array([
            rec.bytes_sent,
            rec.packets,
            rec.duration_ms,
            rec.src_port / 65535.0,  # normalize port
            rec.dst_port / 65535.0,
            is_tcp,
        ], dtype=np.float64))
        edge_labels.append(rec.label)

    # Build node features
    node_features = np.zeros((num_nodes, 8), dtype=np.float64)
    for i in range(num_nodes):
        proto_dist = _protocol_distribution(protocols_used[i])
        node_features[i] = [
            bytes_out[i],
            bytes_in[i],
            packets_out[i],
            packets_in[i],
            _port_entropy(ports_used[i]),
            proto_dist[0],  # TCP fraction
            proto_dist[1],  # UDP fraction
            proto_dist[2] + proto_dist[3],  # ICMP + other fraction
        ]

    # Normalize node features (z-score per column)
    means = node_features.mean(axis=0, keepdims=True)
    stds = node_features.std(axis=0, keepdims=True)
    stds[stds == 0] = 1.0
    node_features = (node_features - means) / stds

    adjacency = np.array(edges, dtype=np.int64) if edges else np.zeros((0, 2), dtype=np.int64)
    edge_feature_matrix = (
        np.stack(edge_feats) if edge_feats else np.zeros((0, 6), dtype=np.float64)
    )
    edge_label_array = np.array(edge_labels, dtype=np.int64)
    node_label_array = np.array(
        [node_label_flags[i] for i in range(num_nodes)], dtype=np.int64
    )

    return FlowGraph(
        node_ids=node_ids,
        adjacency=adjacency,
        node_features=node_features,
        edge_features=edge_feature_matrix,
        edge_labels=edge_label_array,
        node_labels=node_label_array,
        metadata={
            "num_records": len(records),
            "feature_names_node": [
                "bytes_out", "bytes_in", "packets_out", "packets_in",
                "port_entropy", "proto_tcp", "proto_udp", "proto_icmp_other",
            ],
            "feature_names_edge": [
                "bytes_sent", "packets", "duration_ms",
                "src_port_norm", "dst_port_norm", "is_tcp",
            ],
        },
    )
