"""Synthetic dataset generator mimicking CICIDS2017 and UNSW-NB15 patterns.

Generates realistic NetFlow records with labeled benign and attack traffic.
Attack patterns include DDoS, port scan, botnet C2, and infiltration,
modeled after the statistical distributions observed in CICIDS2017.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from gnn_netflow_anomaly.graph import FlowRecord


class AttackType(Enum):
    """Supported synthetic attack patterns."""

    BENIGN = "benign"
    DDOS = "ddos"
    PORT_SCAN = "port_scan"
    BOTNET = "botnet"
    INFILTRATION = "infiltration"


@dataclass
class DatasetConfig:
    """Configuration for synthetic dataset generation."""

    num_benign_hosts: int = 50
    num_servers: int = 5
    num_attacker_hosts: int = 3
    num_benign_flows: int = 2000
    num_attack_flows: int = 500
    attack_types: list[AttackType] | None = None
    duration_seconds: float = 300.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.attack_types is None:
            self.attack_types = [
                AttackType.DDOS,
                AttackType.PORT_SCAN,
                AttackType.BOTNET,
                AttackType.INFILTRATION,
            ]


@dataclass
class SyntheticDataset:
    """Generated synthetic dataset with metadata."""

    records: list[FlowRecord]
    config: DatasetConfig
    attack_summary: dict[str, int]
    benign_ips: list[str]
    server_ips: list[str]
    attacker_ips: list[str]


def _generate_ip(prefix: str, index: int) -> str:
    """Generate a plausible private IP address."""
    octet3 = (index // 254) % 256
    octet4 = (index % 254) + 1
    return f"{prefix}.{octet3}.{octet4}"


def _generate_benign_flows(
    rng: np.random.Generator,
    benign_ips: list[str],
    server_ips: list[str],
    num_flows: int,
    t_start: float,
    duration_s: float,
) -> list[FlowRecord]:
    """Generate normal enterprise traffic patterns."""
    records: list[FlowRecord] = []
    common_ports = [80, 443, 53, 22, 25, 110, 143, 993, 8080, 3389]

    for _ in range(num_flows):
        src = rng.choice(benign_ips)
        dst = rng.choice(server_ips)
        dst_port = int(rng.choice(common_ports))
        src_port = int(rng.integers(1024, 65535))
        protocol = 6 if dst_port != 53 else 17  # TCP unless DNS

        # Normal traffic characteristics
        bytes_sent = int(rng.lognormal(7, 1.5))  # median ~1KB
        packets = max(1, int(bytes_sent / rng.integers(64, 1500)))
        duration_ms = float(rng.exponential(500))
        timestamp = t_start + rng.uniform(0, duration_s * 1000)

        records.append(FlowRecord(
            src_ip=src,
            dst_ip=dst,
            src_port=src_port,
            dst_port=dst_port,
            protocol=protocol,
            bytes_sent=bytes_sent,
            packets=packets,
            duration_ms=duration_ms,
            timestamp=timestamp,
            label=0,
        ))

    return records


def _generate_ddos_flows(
    rng: np.random.Generator,
    attacker_ips: list[str],
    target_ip: str,
    num_flows: int,
    t_start: float,
    window_s: float,
) -> list[FlowRecord]:
    """Generate DDoS volumetric attack traffic.

    Characteristics: many small packets, high rate, single target,
    common DDoS ports (80, 443, 53), spoofed source ports.
    """
    records: list[FlowRecord] = []
    ddos_ports = [80, 443, 53]

    for _ in range(num_flows):
        src = rng.choice(attacker_ips)
        dst_port = int(rng.choice(ddos_ports))

        # DDoS: small packets, high volume, short duration
        bytes_sent = int(rng.integers(40, 200))
        packets = int(rng.integers(1, 10))
        duration_ms = float(rng.exponential(10))
        # Concentrated in a narrow time window
        timestamp = t_start + rng.uniform(0, window_s * 1000 * 0.3)

        records.append(FlowRecord(
            src_ip=src,
            dst_ip=target_ip,
            src_port=int(rng.integers(1024, 65535)),
            dst_port=dst_port,
            protocol=17,  # UDP flood
            bytes_sent=bytes_sent,
            packets=packets,
            duration_ms=duration_ms,
            timestamp=timestamp,
            label=1,
        ))

    return records


def _generate_port_scan_flows(
    rng: np.random.Generator,
    scanner_ip: str,
    target_ips: list[str],
    num_flows: int,
    t_start: float,
    window_s: float,
) -> list[FlowRecord]:
    """Generate port scan traffic.

    Characteristics: sequential ports, SYN packets, many targets,
    very short duration, minimal data transfer.
    """
    records: list[FlowRecord] = []
    scan_ports = list(range(1, 1024))  # Well-known ports

    for i in range(num_flows):
        target = rng.choice(target_ips)
        dst_port = scan_ports[i % len(scan_ports)]

        # Port scan: minimal packets, sequential timing
        bytes_sent = int(rng.integers(40, 80))  # SYN packet
        packets = 1
        duration_ms = float(rng.exponential(2))
        timestamp = t_start + (i * 50) + rng.uniform(0, 20)

        records.append(FlowRecord(
            src_ip=scanner_ip,
            dst_ip=target,
            src_port=int(rng.integers(49152, 65535)),
            dst_port=dst_port,
            protocol=6,  # TCP SYN
            bytes_sent=bytes_sent,
            packets=packets,
            duration_ms=duration_ms,
            timestamp=timestamp,
            label=1,
        ))

    return records


def _generate_botnet_flows(
    rng: np.random.Generator,
    bot_ips: list[str],
    c2_ip: str,
    num_flows: int,
    t_start: float,
    window_s: float,
) -> list[FlowRecord]:
    """Generate botnet command-and-control traffic.

    Characteristics: periodic beacons, consistent small payloads,
    unusual ports, regular intervals (heartbeat pattern).
    """
    records: list[FlowRecord] = []
    c2_ports = [8443, 4444, 6667, 31337]
    beacon_interval_ms = 30000  # 30-second heartbeat

    for i in range(num_flows):
        bot = bot_ips[i % len(bot_ips)]
        c2_port = int(rng.choice(c2_ports))

        # Botnet C2: regular, small, encrypted-looking
        bytes_sent = int(rng.normal(256, 32))
        bytes_sent = max(64, bytes_sent)
        packets = int(rng.integers(1, 5))
        duration_ms = float(rng.normal(100, 20))
        # Regular beacon timing with slight jitter
        timestamp = t_start + (i * beacon_interval_ms) + rng.normal(0, 500)

        records.append(FlowRecord(
            src_ip=bot,
            dst_ip=c2_ip,
            src_port=int(rng.integers(49152, 65535)),
            dst_port=c2_port,
            protocol=6,
            bytes_sent=bytes_sent,
            packets=packets,
            duration_ms=max(1.0, duration_ms),
            timestamp=max(t_start, timestamp),
            label=1,
        ))

    return records


def _generate_infiltration_flows(
    rng: np.random.Generator,
    compromised_ip: str,
    exfil_target: str,
    internal_ips: list[str],
    num_flows: int,
    t_start: float,
    window_s: float,
) -> list[FlowRecord]:
    """Generate infiltration / lateral movement traffic.

    Characteristics: internal-to-internal flows, unusual protocols,
    data exfiltration (large outbound), credential harvesting patterns.
    """
    records: list[FlowRecord] = []
    lateral_ports = [445, 3389, 5985, 22, 135]  # SMB, RDP, WinRM, SSH, RPC

    # Phase 1: Lateral movement (internal scanning)
    lateral_count = num_flows // 2
    for _i in range(lateral_count):
        target = rng.choice(internal_ips)
        port = int(rng.choice(lateral_ports))

        bytes_sent = int(rng.integers(100, 2000))
        packets = int(rng.integers(2, 20))
        duration_ms = float(rng.exponential(200))
        timestamp = t_start + rng.uniform(0, window_s * 500)

        records.append(FlowRecord(
            src_ip=compromised_ip,
            dst_ip=target,
            src_port=int(rng.integers(49152, 65535)),
            dst_port=port,
            protocol=6,
            bytes_sent=bytes_sent,
            packets=packets,
            duration_ms=duration_ms,
            timestamp=timestamp,
            label=1,
        ))

    # Phase 2: Data exfiltration (large outbound)
    exfil_count = num_flows - lateral_count
    for _i in range(exfil_count):
        # Large data transfers to external target
        bytes_sent = int(rng.lognormal(12, 1))  # ~160KB median
        packets = max(1, bytes_sent // 1460)
        duration_ms = float(rng.exponential(5000))
        timestamp = t_start + window_s * 500 + rng.uniform(0, window_s * 500)

        records.append(FlowRecord(
            src_ip=compromised_ip,
            dst_ip=exfil_target,
            src_port=int(rng.integers(49152, 65535)),
            dst_port=443,
            protocol=6,
            bytes_sent=bytes_sent,
            packets=packets,
            duration_ms=duration_ms,
            timestamp=timestamp,
            label=1,
        ))

    return records


def generate_dataset(config: DatasetConfig | None = None) -> SyntheticDataset:
    """Generate a complete synthetic NetFlow dataset.

    Creates benign enterprise traffic mixed with configurable attack
    patterns, following the statistical distributions observed in
    CICIDS2017 and UNSW-NB15 datasets.

    Args:
        config: Dataset generation parameters. Uses defaults if None.

    Returns:
        SyntheticDataset with labeled flow records and metadata.
    """
    if config is None:
        config = DatasetConfig()

    rng = np.random.default_rng(config.seed)
    assert config.attack_types is not None

    # Generate IP pools
    benign_ips = [_generate_ip("10.0", i) for i in range(config.num_benign_hosts)]
    server_ips = [_generate_ip("10.1", i) for i in range(config.num_servers)]
    attacker_ips = [_generate_ip("192.168", i) for i in range(config.num_attacker_hosts)]

    t_start = 0.0
    duration_s = config.duration_seconds
    all_records: list[FlowRecord] = []
    attack_summary: dict[str, int] = {}

    # Generate benign traffic
    benign = _generate_benign_flows(
        rng, benign_ips, server_ips, config.num_benign_flows, t_start, duration_s
    )
    all_records.extend(benign)
    attack_summary["benign"] = len(benign)

    # Distribute attack flows across types
    flows_per_attack = config.num_attack_flows // len(config.attack_types)

    for attack_type in config.attack_types:
        if attack_type == AttackType.DDOS:
            target = rng.choice(server_ips)
            flows = _generate_ddos_flows(
                rng, attacker_ips, target, flows_per_attack, t_start, duration_s
            )
        elif attack_type == AttackType.PORT_SCAN:
            scanner = rng.choice(attacker_ips)
            targets = list(rng.choice(benign_ips, size=min(10, len(benign_ips)), replace=False))
            flows = _generate_port_scan_flows(
                rng, scanner, targets, flows_per_attack, t_start, duration_s
            )
        elif attack_type == AttackType.BOTNET:
            bots = list(rng.choice(benign_ips, size=min(5, len(benign_ips)), replace=False))
            c2 = rng.choice(attacker_ips)
            flows = _generate_botnet_flows(
                rng, bots, c2, flows_per_attack, t_start, duration_s
            )
        elif attack_type == AttackType.INFILTRATION:
            compromised = rng.choice(benign_ips)
            exfil = rng.choice(attacker_ips)
            internals = [ip for ip in benign_ips if ip != compromised][:10]
            flows = _generate_infiltration_flows(
                rng, compromised, exfil, internals,
                flows_per_attack, t_start, duration_s,
            )
        else:
            flows = []

        all_records.extend(flows)
        attack_summary[attack_type.value] = len(flows)

    return SyntheticDataset(
        records=all_records,
        config=config,
        attack_summary=attack_summary,
        benign_ips=benign_ips,
        server_ips=server_ips,
        attacker_ips=attacker_ips,
    )
