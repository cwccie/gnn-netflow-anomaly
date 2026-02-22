"""Analysis utilities for benchmark results.

Provides functions for computing ROC curves, precision-recall curves,
detection latency analysis, and computational cost comparison.
Operates on pre-computed benchmark reports without requiring
matplotlib (generates data structures suitable for any renderer).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gnn_netflow_anomaly.benchmark import BenchmarkReport


@dataclass
class ROCPoint:
    """Single point on an ROC curve."""

    fpr: float
    tpr: float
    threshold: float


@dataclass
class PRPoint:
    """Single point on a precision-recall curve."""

    precision: float
    recall: float
    threshold: float


@dataclass
class ModelAnalysis:
    """Complete analysis results for a single model."""

    model_name: str
    roc_auc_node: float
    roc_auc_edge: float
    precision_at_90_recall_node: float
    precision_at_90_recall_edge: float
    inference_cost_per_node_us: float
    parameter_efficiency: float  # AUC / num_parameters


@dataclass
class ComparativeAnalysis:
    """Side-by-side analysis of all models."""

    model_analyses: list[ModelAnalysis]
    ranking_by_node_auc: list[str]
    ranking_by_edge_auc: list[str]
    ranking_by_efficiency: list[str]
    ranking_by_speed: list[str]


def compute_roc_curve(
    y_true: np.ndarray, y_scores: np.ndarray, num_thresholds: int = 50
) -> list[ROCPoint]:
    """Compute ROC curve points at evenly spaced thresholds.

    Args:
        y_true: Binary ground truth labels.
        y_scores: Continuous anomaly scores.
        num_thresholds: Number of threshold points to evaluate.

    Returns:
        List of ROCPoint instances from (0,0) to (1,1).
    """
    if len(y_true) == 0:
        return []

    thresholds = np.linspace(1.0, 0.0, num_thresholds)
    num_pos = y_true.sum()
    num_neg = len(y_true) - num_pos

    points: list[ROCPoint] = []
    for thresh in thresholds:
        preds = (y_scores >= thresh).astype(int)
        tp = ((preds == 1) & (y_true == 1)).sum()
        fp = ((preds == 1) & (y_true == 0)).sum()
        tpr = float(tp / num_pos) if num_pos > 0 else 0.0
        fpr = float(fp / num_neg) if num_neg > 0 else 0.0
        points.append(ROCPoint(fpr=fpr, tpr=tpr, threshold=float(thresh)))

    return points


def compute_pr_curve(
    y_true: np.ndarray, y_scores: np.ndarray, num_thresholds: int = 50
) -> list[PRPoint]:
    """Compute precision-recall curve points.

    Args:
        y_true: Binary ground truth labels.
        y_scores: Continuous anomaly scores.
        num_thresholds: Number of threshold points to evaluate.

    Returns:
        List of PRPoint instances.
    """
    if len(y_true) == 0:
        return []

    thresholds = np.linspace(1.0, 0.0, num_thresholds)
    points: list[PRPoint] = []

    for thresh in thresholds:
        preds = (y_scores >= thresh).astype(int)
        tp = ((preds == 1) & (y_true == 1)).sum()
        fp = ((preds == 1) & (y_true == 0)).sum()
        fn = ((preds == 0) & (y_true == 1)).sum()

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        points.append(PRPoint(
            precision=precision, recall=recall, threshold=float(thresh)
        ))

    return points


def precision_at_recall(
    pr_points: list[PRPoint], target_recall: float = 0.9
) -> float:
    """Find precision at a given recall level via interpolation.

    Args:
        pr_points: Computed PR curve points.
        target_recall: Desired recall level.

    Returns:
        Interpolated precision at the target recall.
    """
    if not pr_points:
        return 0.0

    # Find the two points bracketing the target recall
    best_precision = 0.0
    for point in pr_points:
        if point.recall >= target_recall:
            best_precision = max(best_precision, point.precision)

    return best_precision


def analyze_benchmark(report: BenchmarkReport) -> ComparativeAnalysis:
    """Perform comparative analysis on benchmark results.

    Args:
        report: Completed BenchmarkReport from run_benchmark().

    Returns:
        ComparativeAnalysis with rankings and per-model metrics.
    """
    analyses: list[ModelAnalysis] = []

    for result in report.model_results:
        num_nodes = report.graph_summary.get("num_nodes", 1)
        cost_per_node = (result.inference_time_ms * 1000) / max(num_nodes, 1)

        node_auc = result.node_metrics.auc_roc
        edge_auc = result.edge_metrics.auc_roc
        param_efficiency = node_auc / max(result.num_parameters, 1)

        analyses.append(ModelAnalysis(
            model_name=result.model_name,
            roc_auc_node=node_auc,
            roc_auc_edge=edge_auc,
            precision_at_90_recall_node=0.0,  # Would need raw scores
            precision_at_90_recall_edge=0.0,
            inference_cost_per_node_us=cost_per_node,
            parameter_efficiency=param_efficiency,
        ))

    ranking_node = sorted(analyses, key=lambda a: a.roc_auc_node, reverse=True)
    ranking_edge = sorted(analyses, key=lambda a: a.roc_auc_edge, reverse=True)
    ranking_eff = sorted(analyses, key=lambda a: a.parameter_efficiency, reverse=True)
    ranking_speed = sorted(analyses, key=lambda a: a.inference_cost_per_node_us)

    return ComparativeAnalysis(
        model_analyses=analyses,
        ranking_by_node_auc=[a.model_name for a in ranking_node],
        ranking_by_edge_auc=[a.model_name for a in ranking_edge],
        ranking_by_efficiency=[a.model_name for a in ranking_eff],
        ranking_by_speed=[a.model_name for a in ranking_speed],
    )


def format_comparison_table(analysis: ComparativeAnalysis) -> str:
    """Format analysis as an ASCII comparison table.

    Returns:
        Multi-line string with aligned columns.
    """
    header = (
        f"{'Model':<12} {'Node AUC':>10} {'Edge AUC':>10} "
        f"{'Cost/Node':>12} {'Params':>10} {'Efficiency':>12}"
    )
    separator = "-" * len(header)

    lines = [separator, header, separator]
    for ma in analysis.model_analyses:
        line = (
            f"{ma.model_name:<12} {ma.roc_auc_node:>10.4f} {ma.roc_auc_edge:>10.4f} "
            f"{ma.inference_cost_per_node_us:>10.1f}us {ma.parameter_efficiency:>10.6f} "
            f"{ma.parameter_efficiency:>12.8f}"
        )
        lines.append(line)
    lines.append(separator)

    lines.append(f"\nRanking by Node AUC: {' > '.join(analysis.ranking_by_node_auc)}")
    lines.append(f"Ranking by Edge AUC: {' > '.join(analysis.ranking_by_edge_auc)}")
    lines.append(f"Ranking by Speed:    {' > '.join(analysis.ranking_by_speed)}")
    lines.append(f"Ranking by Efficiency: {' > '.join(analysis.ranking_by_efficiency)}")

    return "\n".join(lines)
