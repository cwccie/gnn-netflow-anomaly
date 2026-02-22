"""Temporal graph construction and time-windowed snapshots.

Provides utilities for building temporal graph sequences from
time-ordered NetFlow records. Supports fixed-window and sliding-window
strategies for capturing evolving network topology.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gnn_netflow_anomaly.graph import FlowGraph, FlowRecord, build_graph


@dataclass
class TemporalSnapshot:
    """A single time-windowed graph snapshot."""

    graph: FlowGraph
    window_start: float
    window_end: float
    window_index: int


@dataclass
class TemporalGraphSequence:
    """Ordered sequence of temporal graph snapshots."""

    snapshots: list[TemporalSnapshot]
    window_size_ms: float
    stride_ms: float

    @property
    def num_windows(self) -> int:
        return len(self.snapshots)

    def get_node_trajectory(self, ip: str) -> list[tuple[int, np.ndarray | None]]:
        """Track a node's feature vector across time windows.

        Returns list of (window_index, feature_vector_or_None) tuples.
        """
        trajectory: list[tuple[int, np.ndarray | None]] = []
        for snap in self.snapshots:
            if ip in snap.graph.node_ids:
                node_idx = snap.graph.node_ids[ip]
                trajectory.append(
                    (snap.window_index, snap.graph.node_features[node_idx])
                )
            else:
                trajectory.append((snap.window_index, None))
        return trajectory


def build_temporal_sequence(
    records: list[FlowRecord],
    window_size_ms: float = 60000.0,
    stride_ms: float | None = None,
) -> TemporalGraphSequence:
    """Build a temporal graph sequence from time-ordered flow records.

    Args:
        records: List of FlowRecord, need not be sorted.
        window_size_ms: Duration of each time window in milliseconds.
        stride_ms: Step between consecutive windows. Defaults to window_size_ms
            (non-overlapping). Use smaller values for sliding windows.

    Returns:
        TemporalGraphSequence with one FlowGraph per time window.
    """
    if not records:
        return TemporalGraphSequence(
            snapshots=[], window_size_ms=window_size_ms, stride_ms=window_size_ms
        )

    if stride_ms is None:
        stride_ms = window_size_ms

    # Sort by timestamp
    sorted_records = sorted(records, key=lambda r: r.timestamp)
    t_min = sorted_records[0].timestamp
    t_max = sorted_records[-1].timestamp

    snapshots: list[TemporalSnapshot] = []
    window_start = t_min
    window_index = 0

    while window_start <= t_max:
        window_end = window_start + window_size_ms
        window_records = [
            r for r in sorted_records
            if window_start <= r.timestamp < window_end
        ]

        if window_records:
            graph = build_graph(window_records)
            snapshots.append(TemporalSnapshot(
                graph=graph,
                window_start=window_start,
                window_end=window_end,
                window_index=window_index,
            ))

        window_start += stride_ms
        window_index += 1

    return TemporalGraphSequence(
        snapshots=snapshots,
        window_size_ms=window_size_ms,
        stride_ms=stride_ms,
    )


def compute_temporal_drift(
    sequence: TemporalGraphSequence,
) -> list[dict[str, float]]:
    """Compute graph-level statistics drift across time windows.

    Returns per-window metrics: node count, edge count, density,
    mean degree, and malicious ratio.
    """
    metrics: list[dict[str, float]] = []
    for snap in sequence.snapshots:
        g = snap.graph
        n = g.num_nodes
        e = g.num_edges
        max_edges = n * (n - 1) if n > 1 else 1
        density = e / max_edges if max_edges > 0 else 0.0
        mean_degree = (2 * e) / n if n > 0 else 0.0
        mal_ratio = float(g.edge_labels.mean()) if len(g.edge_labels) > 0 else 0.0

        metrics.append({
            "window_index": float(snap.window_index),
            "num_nodes": float(n),
            "num_edges": float(e),
            "density": density,
            "mean_degree": mean_degree,
            "malicious_ratio": mal_ratio,
        })

    return metrics
