"""Tests for the benchmark harness."""

from __future__ import annotations

from gnn_netflow_anomaly.benchmark import BenchmarkReport, run_benchmark
from gnn_netflow_anomaly.synthetic import DatasetConfig, generate_dataset


class TestBenchmark:
    """Tests for the model comparison benchmark."""

    def test_benchmark_runs(self) -> None:
        """Full benchmark should complete without errors."""
        config = DatasetConfig(
            num_benign_hosts=10,
            num_servers=2,
            num_attacker_hosts=2,
            num_benign_flows=50,
            num_attack_flows=20,
            seed=42,
        )
        dataset = generate_dataset(config)
        report = run_benchmark(dataset, seed=42)

        assert isinstance(report, BenchmarkReport)
        assert len(report.model_results) >= 3  # GCN, GAT, GraphSAGE (+ TGN if temporal)

    def test_all_models_present(self) -> None:
        """Benchmark should include GCN, GAT, and GraphSAGE at minimum."""
        config = DatasetConfig(
            num_benign_hosts=10,
            num_servers=2,
            num_attacker_hosts=2,
            num_benign_flows=50,
            num_attack_flows=20,
            seed=42,
        )
        dataset = generate_dataset(config)
        report = run_benchmark(dataset, seed=42)

        model_names = {r.model_name for r in report.model_results}
        assert "GCN" in model_names
        assert "GAT" in model_names
        assert "GraphSAGE" in model_names

    def test_metrics_valid(self) -> None:
        """All metric values should be in valid ranges."""
        config = DatasetConfig(
            num_benign_hosts=10,
            num_servers=2,
            num_attacker_hosts=2,
            num_benign_flows=50,
            num_attack_flows=20,
            seed=42,
        )
        dataset = generate_dataset(config)
        report = run_benchmark(dataset, seed=42)

        for result in report.model_results:
            assert 0.0 <= result.node_metrics.precision <= 1.0
            assert 0.0 <= result.node_metrics.recall <= 1.0
            assert 0.0 <= result.node_metrics.f1_score <= 1.0
            assert 0.0 <= result.node_metrics.auc_roc <= 1.0
            assert result.inference_time_ms > 0
