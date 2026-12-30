# GreenML

MSc project at King's College London on energy use in ML training pipelines.

## What it does

1. Measures energy for CIFAR-10 training under different settings (batch size, optimiser, precision, architecture) using CodeCarbon.
2. Ships a small static linter (`greenml_lint.py`) that flags energy-related code smells in Python ML scripts.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Needs Python 3.12. The numbers in the dissertation were measured on Apple Silicon (MPS).

## Commands

```bash
# Baseline (SimpleCNN, 10 epochs, CodeCarbon)
python scripts/train_baseline.py

# Phase 2 matrix (3 runs per config; skips ones already in results/)
python scripts/run_experiments.py

# Summary table + charts in ./charts/
python scripts/analyse_results.py

# Linter
python greenml_lint.py scripts/train_baseline.py
python greenml_lint.py experiments/smelly_training.py
```

## Comparison engine prototype

The new local comparison engine runs trusted baseline and candidate entry points in separate subprocesses, records repeated execution time, checks output agreement and saves the measurement coverage explicitly. It does not claim an energy result when no validated energy backend is configured.

```bash
PYTHONPATH=src python3 -m greenml.cli doctor
PYTHONPATH=src python3 -m greenml.cli compare --config examples/comparison.toml
```

The example is a deterministic engine smoke workload. It does not represent real-world model accuracy or establish energy savings.

## Layout

| Path | What it is |
|------|------------|
| `models/simple_cnn.py` | Baseline CNN |
| `scripts/train_baseline.py` | Baseline training |
| `scripts/run_experiments.py` | Experiment runner |
| `scripts/analyse_results.py` | Tables and charts |
| `greenml_lint.py` | Energy smell linter |
| `experiments/smelly_training.py` | Intentionally bad script for linter tests |
| `test_scripts/` | External scripts used in the linter eval |
| `results/` | JSON outputs from training runs |
| `charts/` | Figures |
| `data/` | CIFAR-10 download |
| `emissions/` | CodeCarbon CSV logs |

## Baseline config

- Dataset: CIFAR-10
- Model: SimpleCNN
- Optimiser: Adam (lr=0.001)
- Batch size: 64
- Precision: FP32
- Epochs: 10
- Seed: 42
- Device: MPS (Apple M4)

## Author

Sanjana Rajendra Shinde - MSc Advanced Computing, King's College London  
Supervisor: Prof. Kevin Lano
