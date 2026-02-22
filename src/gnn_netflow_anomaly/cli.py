"""Command-line interface for gnn-flow.

Provides three commands:
    gnn-flow run       -- Generate data, build graph, run all models
    gnn-flow evaluate  -- Run benchmark and display comparison table
    gnn-flow visualize -- Output ASCII visualization of graph structure
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import click
import numpy as np

from gnn_netflow_anomaly.analysis import analyze_benchmark, format_comparison_table
from gnn_netflow_anomaly.benchmark import run_benchmark, save_report
from gnn_netflow_anomaly.graph import build_graph
from gnn_netflow_anomaly.synthetic import DatasetConfig, generate_dataset

logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool) -> None:
    """Configure logging for CLI output."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )


@click.group()
@click.version_option(package_name="gnn-netflow-anomaly")
def main() -> None:
    """GNN-based NetFlow anomaly detection research toolkit."""


@main.command()
@click.option("--num-benign", default=2000, help="Number of benign flows.")
@click.option("--num-attack", default=500, help="Number of attack flows.")
@click.option("--seed", default=42, help="Random seed.")
@click.option("--output", "-o", default="results/benchmark.json", help="Output JSON path.")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
def run(
    num_benign: int,
    num_attack: int,
    seed: int,
    output: str,
    verbose: bool,
) -> None:
    """Generate synthetic data, build graph, and run all GNN models."""
    _setup_logging(verbose)

    config = DatasetConfig(
        num_benign_flows=num_benign,
        num_attack_flows=num_attack,
        seed=seed,
    )

    logger.info("Generating synthetic dataset...")
    dataset = generate_dataset(config)
    logger.info(
        "Dataset: %d records (%s)",
        len(dataset.records),
        ", ".join(f"{k}={v}" for k, v in dataset.attack_summary.items()),
    )

    graph = build_graph(dataset.records)
    logger.info(
        "Graph: %d nodes, %d edges, %d malicious edges",
        graph.num_nodes, graph.num_edges, int(graph.edge_labels.sum()),
    )

    logger.info("Running benchmark across all models...")
    report = run_benchmark(dataset, seed=seed)

    save_report(report, output)
    logger.info("Results saved to %s", output)

    # Log summary
    for result in report.model_results:
        logger.info(
            "%s: Node AUC=%.4f, Edge AUC=%.4f, Time=%.1fms",
            result.model_name,
            result.node_metrics.auc_roc,
            result.edge_metrics.auc_roc,
            result.inference_time_ms,
        )


@main.command()
@click.option("--input", "-i", "input_path", default="results/benchmark.json",
              help="Benchmark JSON to analyze.")
@click.option("--seed", default=42, help="Random seed (if regenerating).")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
def evaluate(input_path: str, seed: int, verbose: bool) -> None:
    """Run benchmark and display comparative analysis table."""
    _setup_logging(verbose)

    input_file = Path(input_path)
    if input_file.exists():
        logger.info("Loading existing results from %s", input_path)

    logger.info("Running benchmark for full analysis...")
    report = run_benchmark(seed=seed)
    analysis = analyze_benchmark(report)
    table = format_comparison_table(analysis)

    click.echo(table)


@main.command()
@click.option("--num-benign", default=200, help="Number of benign flows.")
@click.option("--num-attack", default=50, help="Number of attack flows.")
@click.option("--seed", default=42, help="Random seed.")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
def visualize(
    num_benign: int, num_attack: int, seed: int, verbose: bool
) -> None:
    """Output ASCII visualization of graph structure and statistics."""
    _setup_logging(verbose)

    config = DatasetConfig(
        num_benign_flows=num_benign,
        num_attack_flows=num_attack,
        seed=seed,
    )
    dataset = generate_dataset(config)
    graph = build_graph(dataset.records)

    click.echo("=" * 60)
    click.echo("  NetFlow Graph Structure Summary")
    click.echo("=" * 60)
    click.echo(f"  Nodes:           {graph.num_nodes}")
    click.echo(f"  Edges:           {graph.num_edges}")
    click.echo(f"  Node features:   {graph.node_feat_dim}")
    click.echo(f"  Edge features:   {graph.edge_feat_dim}")
    click.echo(f"  Malicious nodes: {int(graph.node_labels.sum())}")
    click.echo(f"  Malicious edges: {int(graph.edge_labels.sum())}")
    click.echo(f"  Attack ratio:    {graph.edge_labels.mean():.2%}")
    click.echo()

    # Degree distribution summary
    adj = graph.adjacency_matrix()
    out_degrees = adj.sum(axis=1)
    in_degrees = adj.sum(axis=0)

    click.echo("  Degree Distribution:")
    click.echo(f"    Out-degree: min={out_degrees.min():.0f}, "
               f"max={out_degrees.max():.0f}, "
               f"mean={out_degrees.mean():.1f}, "
               f"std={out_degrees.std():.1f}")
    click.echo(f"    In-degree:  min={in_degrees.min():.0f}, "
               f"max={in_degrees.max():.0f}, "
               f"mean={in_degrees.mean():.1f}, "
               f"std={in_degrees.std():.1f}")
    click.echo()

    # ASCII degree histogram
    click.echo("  Out-Degree Histogram:")
    max_degree = int(out_degrees.max())
    if max_degree > 0:
        num_bins = min(20, max_degree + 1)
        bin_edges = np.linspace(0, max_degree + 1, num_bins + 1)
        for i in range(num_bins):
            count = int(((out_degrees >= bin_edges[i]) & (out_degrees < bin_edges[i + 1])).sum())
            bar = "#" * min(count, 50)
            click.echo(f"    [{bin_edges[i]:5.0f}-{bin_edges[i+1]:5.0f}) {bar} ({count})")

    click.echo()
    click.echo("  Dataset Composition:")
    for attack_type, count in dataset.attack_summary.items():
        pct = count / len(dataset.records) * 100
        bar = "#" * int(pct / 2)
        click.echo(f"    {attack_type:<15} {bar} {count:>5} ({pct:.1f}%)")

    click.echo("=" * 60)
