"""Shared fixtures for the test suite."""

from __future__ import annotations

import pytest

from gnn_netflow_anomaly.graph import FlowGraph, FlowRecord, build_graph
from gnn_netflow_anomaly.synthetic import DatasetConfig, generate_dataset


@pytest.fixture
def sample_records() -> list[FlowRecord]:
    """Small set of labeled flow records for unit tests."""
    return [
        FlowRecord("10.0.0.1", "10.1.0.1", 12345, 80, 6, 1500, 10, 200.0, 1000.0, 0),
        FlowRecord("10.0.0.1", "10.1.0.2", 12346, 443, 6, 3000, 20, 400.0, 1100.0, 0),
        FlowRecord("10.0.0.2", "10.1.0.1", 23456, 80, 6, 800, 5, 100.0, 1200.0, 0),
        FlowRecord("10.0.0.2", "10.1.0.2", 23457, 22, 6, 500, 3, 50.0, 1300.0, 0),
        FlowRecord("10.0.0.3", "10.1.0.1", 34567, 53, 17, 200, 2, 10.0, 1400.0, 0),
        # Malicious flows
        FlowRecord("192.168.0.1", "10.1.0.1", 55555, 80, 17, 60, 1, 5.0, 1500.0, 1),
        FlowRecord("192.168.0.1", "10.1.0.1", 55556, 80, 17, 60, 1, 5.0, 1510.0, 1),
        FlowRecord("192.168.0.1", "10.1.0.1", 55557, 80, 17, 60, 1, 5.0, 1520.0, 1),
        FlowRecord("192.168.0.2", "10.0.0.1", 44444, 4444, 6, 256, 2, 100.0, 1600.0, 1),
        FlowRecord("10.0.0.1", "192.168.0.2", 4444, 44445, 6, 50000, 35, 3000.0, 1700.0, 1),
    ]


@pytest.fixture
def sample_graph(sample_records: list[FlowRecord]) -> FlowGraph:
    """FlowGraph built from sample records."""
    return build_graph(sample_records)


@pytest.fixture
def small_dataset() -> generate_dataset:
    """Small synthetic dataset for integration tests."""
    config = DatasetConfig(
        num_benign_hosts=10,
        num_servers=2,
        num_attacker_hosts=2,
        num_benign_flows=100,
        num_attack_flows=40,
        seed=42,
    )
    return generate_dataset(config)
