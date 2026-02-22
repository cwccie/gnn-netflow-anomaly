"""Tests for synthetic dataset generation."""

from __future__ import annotations

from gnn_netflow_anomaly.synthetic import (
    AttackType,
    DatasetConfig,
    generate_dataset,
)


class TestSyntheticDataset:
    """Tests for the CICIDS2017-like data generator."""

    def test_default_generation(self) -> None:
        """Default config should produce a valid dataset."""
        dataset = generate_dataset()
        assert len(dataset.records) > 0
        assert len(dataset.benign_ips) == 50
        assert len(dataset.server_ips) == 5
        assert len(dataset.attacker_ips) == 3

    def test_record_count(self) -> None:
        """Total records should equal benign + attack flows."""
        config = DatasetConfig(num_benign_flows=100, num_attack_flows=40, seed=99)
        dataset = generate_dataset(config)
        assert len(dataset.records) == 140

    def test_attack_labels(self) -> None:
        """Attack flows should have label=1, benign should have label=0."""
        config = DatasetConfig(num_benign_flows=50, num_attack_flows=20, seed=77)
        dataset = generate_dataset(config)

        benign_count = sum(1 for r in dataset.records if r.label == 0)
        attack_count = sum(1 for r in dataset.records if r.label == 1)

        assert benign_count == 50
        assert attack_count == 20

    def test_attack_types_in_summary(self) -> None:
        """All configured attack types should appear in the summary."""
        config = DatasetConfig(
            num_benign_flows=50,
            num_attack_flows=40,
            attack_types=[AttackType.DDOS, AttackType.PORT_SCAN],
            seed=42,
        )
        dataset = generate_dataset(config)

        assert "ddos" in dataset.attack_summary
        assert "port_scan" in dataset.attack_summary
        assert "benign" in dataset.attack_summary

    def test_reproducibility(self) -> None:
        """Same seed should produce identical datasets."""
        config = DatasetConfig(num_benign_flows=50, num_attack_flows=20, seed=42)
        ds1 = generate_dataset(config)
        ds2 = generate_dataset(config)

        assert len(ds1.records) == len(ds2.records)
        for r1, r2 in zip(ds1.records, ds2.records, strict=True):
            assert r1.src_ip == r2.src_ip
            assert r1.dst_ip == r2.dst_ip
            assert r1.bytes_sent == r2.bytes_sent
