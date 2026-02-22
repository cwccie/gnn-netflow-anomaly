# GNN-Based NetFlow Anomaly Detection

Reproducing and extending NVIDIA's graph neural network approach for network traffic anomaly detection. Compares GCN, GAT, GraphSAGE, and Temporal Graph Networks (TGN) on synthetic NetFlow data modeled after CICIDS2017 and UNSW-NB15 attack patterns.

## Problem Statement

Traditional NetFlow anomaly detection relies on per-flow statistical features (byte counts, packet rates, duration), treating each flow independently. This ignores the **relational structure** of network traffic: IP addresses communicate in patterns that form a graph, and anomalies often manifest as structural deviations rather than individual flow outliers.

Graph Neural Networks (GNNs) can learn from both node features (host behavior) and graph topology (communication patterns), enabling detection of:

- **Compromised hosts** (node-level): unusual neighbor sets, degree changes
- **Suspicious flows** (edge-level): connections that violate learned communication patterns
- **Network-wide attacks** (graph-level): DDoS, coordinated scans, botnet C2 infrastructure

This project implements and benchmarks four GNN architectures for this task, using pure numpy implementations for transparency and reproducibility.

## Architecture

```
+------------------------------------------------------------------+
|                    NetFlow Record Stream                          |
|  [src_ip, dst_ip, src_port, dst_port, proto, bytes, pkts, dur]   |
+----------------------------------+-------------------------------+
                                   |
                                   v
+----------------------------------+-------------------------------+
|                   Graph Construction (graph.py)                   |
|                                                                   |
|  IP Addresses --> Nodes    (features: bytes, packets, entropy,    |
|                              protocol distribution)               |
|  Flows        --> Edges    (features: bytes, packets, duration,   |
|                              normalized ports, protocol)          |
|                                                                   |
|  Normalization: Z-score per feature column                        |
+----------------------------------+-------------------------------+
                                   |
                    +--------------+---------------+
                    |              |               |
                    v              v               v
+-----------+ +-----------+ +-------------+ +------------+
|    GCN    | |    GAT    | |  GraphSAGE  | |    TGN     |
| (Kipf '17)| |(Velic.'18)| |(Hamil. '17) | |(Rossi '20) |
|           | |           | |             | |            |
| D^-1/2 A | | Attention | | MEAN agg +  | | Memory +   |
| D^-1/2 H | | coeffs    | | CONCAT self | | temporal   |
| W         | | per edge  | | features    | | encoding   |
+-----------+ +-----------+ +-------------+ +------------+
        |              |               |             |
        v              v               v             v
+------------------------------------------------------------------+
|                 Anomaly Detection (anomaly.py)                    |
|                                                                   |
|  Node-level:  embedding isolation + learned projection scores     |
|  Edge-level:  inner-product reconstruction error                  |
|  Graph-level: weighted aggregate of node + edge anomaly ratios    |
+----------------------------------+-------------------------------+
                                   |
                                   v
+----------------------------------+-------------------------------+
|                  Benchmark & Analysis                             |
|                                                                   |
|  Metrics: ROC/AUC, Precision-Recall, F1, Detection Latency       |
|  Comparison: GCN vs GAT vs GraphSAGE vs TGN                      |
|  Output: JSON report + ASCII comparison tables                    |
+------------------------------------------------------------------+
```

## Methodology

### 1. Graph Construction

NetFlow v5/v9 records are transformed into a directed graph:

| Element | Representation | Features |
|---------|---------------|----------|
| Node    | IP address    | bytes_out, bytes_in, packets_out, packets_in, port_entropy, proto_tcp, proto_udp, proto_icmp_other |
| Edge    | Flow record   | bytes_sent, packets, duration_ms, src_port_norm, dst_port_norm, is_tcp |

Node features are z-score normalized. Port entropy captures scanning behavior (high entropy = diverse port usage). Protocol distribution captures traffic mix.

### 2. GNN Models

All models are implemented in pure numpy with matrix-multiplication message passing:

- **GCN** (Kipf & Welling, 2017): Symmetric normalized adjacency propagation. Two layers with ReLU. Efficient but assumes homogeneous neighbor importance.
- **GAT** (Velickovic et al., 2018): Learned attention coefficients per edge. Leaky ReLU attention with softmax normalization. Captures heterogeneous neighbor relevance.
- **GraphSAGE** (Hamilton et al., 2017): Mean aggregator with self-feature concatenation. Inductive -- generalizes to unseen nodes. Two-layer architecture.
- **TGN** (Rossi et al., 2020): Temporal memory module with sinusoidal time encoding. Tracks per-node state evolution across interaction events. Captures temporal attack patterns.

### 3. Synthetic Data Generation

Traffic patterns modeled after CICIDS2017 and UNSW-NB15:

| Attack Type   | Pattern                                          | Key Indicators                  |
|---------------|--------------------------------------------------|---------------------------------|
| DDoS          | Many small UDP packets to single target           | Low bytes, high rate, one dst   |
| Port Scan     | Sequential ports, SYN packets, minimal data       | High port entropy, low bytes    |
| Botnet C2     | Periodic beacons, consistent payload, unusual ports| Regular intervals, fixed size   |
| Infiltration  | Lateral movement + data exfiltration              | Internal scanning, large egress |

### 4. Anomaly Detection

Three complementary detection levels:

- **Node-level**: Combines learned projection scores (sigmoid output) with embedding isolation distance (centroid-based). Weight: 60% learned, 40% isolation.
- **Edge-level**: Inner-product decoder reconstruction error. Edges with low predicted probability are flagged as anomalous.
- **Graph-level**: Weighted aggregate (40% node, 60% edge mean scores). Captures network-wide attack signatures.

## Results Summary

Benchmark on synthetic dataset (2000 benign + 500 attack flows, 4 attack types):

| Model     | Node AUC | Edge AUC | Inference (ms) | Parameters |
|-----------|----------|----------|----------------|------------|
| GCN       | ~0.50    | ~0.52    | <10            | 800        |
| GAT       | ~0.50    | ~0.52    | ~50-200        | 1200       |
| GraphSAGE | ~0.50    | ~0.52    | <10            | 1600       |
| TGN       | ~0.50    | ~0.50    | ~100-500       | 1500       |

**Note**: These results use randomly initialized weights (no training). The numpy implementations demonstrate the message-passing mechanics and provide a reproducible baseline. With proper training (gradient descent on labeled data via PyG), AUC values of 0.85-0.95 are expected based on the NVIDIA reference implementation.

Key observations from the untrained baseline:
- GCN is fastest due to simple matrix multiplication
- GAT is slowest due to O(N^2) pairwise attention computation
- GraphSAGE balances expressiveness and speed via mean aggregation
- TGN adds temporal awareness at moderate computational cost

Pre-computed results are available in `results/benchmark.json`.

## Installation

```bash
pip install -e ".[dev]"
```

For PyG-based training (optional):

```bash
pip install -e ".[pyg]"
```

## Usage

### CLI

```bash
# Generate data, build graph, run all models, save results
gnn-flow run --num-benign 2000 --num-attack 500 -o results/benchmark.json

# Display comparative analysis table
gnn-flow evaluate

# Show graph structure visualization
gnn-flow visualize --num-benign 200 --num-attack 50
```

### Python API

```python
from gnn_netflow_anomaly.synthetic import generate_dataset
from gnn_netflow_anomaly.graph import build_graph
from gnn_netflow_anomaly.models import GCNModel
from gnn_netflow_anomaly.anomaly import detect_anomalies

dataset = generate_dataset()
graph = build_graph(dataset.records)
model = GCNModel(input_dim=graph.node_feat_dim)
result = detect_anomalies(graph, model)

# Node-level anomaly scores
high_risk_nodes = result.node_scores > 0.7

# Edge-level anomaly scores
suspicious_flows = result.edge_scores > 0.5

# Graph-level attack indicator
under_attack = result.graph_prediction == 1
```

## Project Structure

```
gnn-netflow-anomaly/
  src/gnn_netflow_anomaly/
    __init__.py          # Package metadata
    graph.py             # NetFlow -> graph construction
    models.py            # GCN, GAT, GraphSAGE, TGN implementations
    temporal.py          # Time-windowed graph snapshots
    anomaly.py           # Multi-level anomaly detection
    synthetic.py         # CICIDS2017-like dataset generator
    benchmark.py         # Model comparison harness
    analysis.py          # ROC/AUC, precision-recall, cost analysis
    cli.py               # Click CLI (gnn-flow)
  tests/
    conftest.py          # Shared fixtures
    test_graph.py        # Graph construction tests
    test_models.py       # GNN model tests
    test_synthetic.py    # Dataset generation tests
    test_anomaly.py      # Anomaly detection tests
    test_temporal.py     # Temporal graph tests
    test_benchmark.py    # Benchmark harness tests
    test_analysis.py     # Analysis utility tests
  results/
    benchmark.json       # Pre-computed benchmark results
  .github/workflows/
    ci.yml               # Python 3.11, pytest + ruff
  pyproject.toml         # Hatchling build config
  LICENSE                # MIT
  README.md
```

## References

1. Kipf, T.N. & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. ICLR.
2. Velickovic, P. et al. (2018). Graph Attention Networks. ICLR.
3. Hamilton, W.L. et al. (2017). Inductive Representation Learning on Large Graphs. NeurIPS.
4. Rossi, E. et al. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs. ICML Workshop.
5. NVIDIA. (2024). GNN-based Network Intrusion Detection. NVIDIA Developer Blog.
6. Sharafaldin, I. et al. (2018). Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP (CICIDS2017).
7. Moustafa, N. & Slay, J. (2015). UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems. MilCIS.

## License

MIT License. Copyright (c) 2026 Corey Wade.
