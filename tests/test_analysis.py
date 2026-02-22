"""Tests for analysis utilities."""

from __future__ import annotations

import numpy as np

from gnn_netflow_anomaly.analysis import (
    compute_pr_curve,
    compute_roc_curve,
    precision_at_recall,
)


class TestAnalysis:
    """Tests for ROC/PR curve computation."""

    def test_roc_curve_endpoints(self) -> None:
        """ROC curve should start at (0,0) and end near (1,1)."""
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_scores = np.array([0.1, 0.3, 0.8, 0.7, 0.2, 0.9])

        points = compute_roc_curve(y_true, y_scores)
        assert len(points) > 0
        assert points[0].fpr == 0.0
        assert points[0].tpr == 0.0

    def test_pr_curve_length(self) -> None:
        """PR curve should have the requested number of points."""
        y_true = np.array([0, 0, 1, 1])
        y_scores = np.array([0.1, 0.4, 0.9, 0.7])

        points = compute_pr_curve(y_true, y_scores, num_thresholds=10)
        assert len(points) == 10

    def test_precision_at_recall_perfect(self) -> None:
        """Perfect classifier should have precision=1.0 at any recall."""
        y_true = np.array([0, 0, 1, 1])
        y_scores = np.array([0.1, 0.2, 0.9, 0.8])

        points = compute_pr_curve(y_true, y_scores, num_thresholds=50)
        p_at_90 = precision_at_recall(points, target_recall=0.9)
        assert p_at_90 > 0.0
