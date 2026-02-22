"""Tests for temporal graph construction."""

from __future__ import annotations

from gnn_netflow_anomaly.graph import FlowRecord
from gnn_netflow_anomaly.temporal import (
    build_temporal_sequence,
    compute_temporal_drift,
)


class TestTemporalGraphs:
    """Tests for time-windowed graph construction."""

    def test_window_count(self, sample_records: list[FlowRecord]) -> None:
        """Number of windows should cover the time range."""
        seq = build_temporal_sequence(sample_records, window_size_ms=500.0)
        assert seq.num_windows > 0

    def test_all_records_covered(self, sample_records: list[FlowRecord]) -> None:
        """Total edges across snapshots should equal total records."""
        seq = build_temporal_sequence(sample_records, window_size_ms=10000.0)
        total_edges = sum(s.graph.num_edges for s in seq.snapshots)
        assert total_edges == len(sample_records)

    def test_sliding_window(self, sample_records: list[FlowRecord]) -> None:
        """Sliding window should produce more snapshots than non-overlapping."""
        seq_fixed = build_temporal_sequence(
            sample_records, window_size_ms=500.0, stride_ms=500.0
        )
        seq_sliding = build_temporal_sequence(
            sample_records, window_size_ms=500.0, stride_ms=100.0
        )
        assert seq_sliding.num_windows >= seq_fixed.num_windows

    def test_temporal_drift_metrics(self, sample_records: list[FlowRecord]) -> None:
        """Temporal drift should return one metric dict per window."""
        seq = build_temporal_sequence(sample_records, window_size_ms=500.0)
        drift = compute_temporal_drift(seq)
        assert len(drift) == seq.num_windows
        for entry in drift:
            assert "num_nodes" in entry
            assert "density" in entry
            assert "malicious_ratio" in entry

    def test_empty_records(self) -> None:
        """Empty records should produce empty sequence."""
        seq = build_temporal_sequence([], window_size_ms=1000.0)
        assert seq.num_windows == 0
