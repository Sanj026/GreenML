"""Load Phase 2 result JSONs, print a summary table, and save charts."""

from __future__ import annotations

import json
import os
import statistics
import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from greenml_lint import scan_file

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CHARTS_DIR = os.path.join(PROJECT_ROOT, "charts")

# How configs map to experiment names in the JSON files
BATCH_ORDER = [32, 64, 128, 256]
BATCH_EXPERIMENT = {
  32: "batch_32",
  64: "baseline",  # Phase 1 baseline is Adam, batch 64, FP32
  128: "batch_128",
  256: "batch_256",
}

OPTIMISER_ORDER = ["SGD", "Adam", "RMSprop"]
OPTIMISER_EXPERIMENT = {
  "SGD": "optimiser_sgd",
  "Adam": "baseline",
  "RMSprop": "optimiser_rmsprop",
}

ARCH_ORDER = [
  "SimpleCNN FP32\n(baseline)",
  "SimpleCNN FP16",
  "ResNet18 FP32",
]
ARCH_EXPERIMENT = {
  "SimpleCNN FP32\n(baseline)": "baseline",
  "SimpleCNN FP16": "precision_fp16",
  "ResNet18 FP32": "architecture_resnet18",
}


def load_results(results_dir: str) -> dict[str, list[dict]]:
  grouped: dict[str, list[dict]] = {}
  if not os.path.isdir(results_dir):
    return grouped

  for filename in sorted(os.listdir(results_dir)):
    if not filename.endswith(".json"):
      continue
    path = os.path.join(results_dir, filename)
    try:
      with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    except (json.JSONDecodeError, OSError):
      continue
    name = data.get("experiment")
    if not name:
      continue
    grouped.setdefault(name, []).append(data)
  return grouped


def summarise(runs: list[dict]) -> dict:
  accs = [r["final_test_acc"] for r in runs]
  energies = [r["energy_kwh"] for r in runs]
  n = len(runs)
  mean_acc = statistics.mean(accs)
  mean_energy = statistics.mean(energies)
  std_acc = statistics.stdev(accs) if n > 1 else 0.0
  std_energy = statistics.stdev(energies) if n > 1 else 0.0
  return {
    "n": n,
    "mean_acc": mean_acc,
    "std_acc": std_acc,
    "mean_energy": mean_energy,
    "std_energy": std_energy,
  }


def apply_style() -> None:
  plt.rcParams.update({
    "figure.figsize": (8, 5),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#d0d0d0",
    "grid.linewidth": 0.6,
    "xtick.bottom": True,
    "ytick.left": True,
  })


def label_bars(ax, bars, fmt="{:.6f}", offset_frac=0.02) -> None:
  y_max = max(bar.get_height() for bar in bars) if bars else 1.0
  pad = y_max * offset_frac
  for bar in bars:
    height = bar.get_height()
    ax.text(
      bar.get_x() + bar.get_width() / 2.0,
      height + pad,
      fmt.format(height),
      ha="center",
      va="bottom",
      fontsize=9,
    )


def save_chart(fig, filename: str) -> str:
  os.makedirs(CHARTS_DIR, exist_ok=True)
  path = os.path.join(CHARTS_DIR, filename)
  fig.tight_layout()
  fig.savefig(path, dpi=150, bbox_inches="tight")
  plt.close(fig)
  return path


def chart_batch_size(stats: dict[str, dict]) -> str:
  labels = [str(b) for b in BATCH_ORDER]
  means = []
  stds = []
  for batch in BATCH_ORDER:
    key = BATCH_EXPERIMENT[batch]
    s = stats[key]
    means.append(s["mean_energy"])
    stds.append(s["std_energy"])

  colours = ["#0d7377", "#14919b", "#2a9d8f", "#7fcdb3"]
  fig, ax = plt.subplots()
  ax.yaxis.grid(True)
  ax.xaxis.grid(False)
  bars = ax.bar(
    labels, means, yerr=stds, capsize=5, color=colours,
    edgecolor="white", linewidth=0.5, error_kw={"elinewidth": 1.2},
  )
  ax.set_xlabel("Batch size")
  ax.set_ylabel("Energy (kWh)")
  ax.set_title("Energy Consumption by Batch Size")
  label_bars(ax, bars, fmt="{:.6f}")
  ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.25)
  return save_chart(fig, "chart1_energy_by_batch_size.png")


def chart_optimiser(stats: dict[str, dict]) -> str:
  labels = OPTIMISER_ORDER
  means = []
  stds = []
  for name in labels:
    key = OPTIMISER_EXPERIMENT[name]
    s = stats[key]
    means.append(s["mean_energy"])
    stds.append(s["std_energy"])

  colours = ["#5b2c6f", "#7d3c98", "#af7ac5"]
  fig, ax = plt.subplots()
  ax.yaxis.grid(True)
  ax.xaxis.grid(False)
  bars = ax.bar(
    labels, means, yerr=stds, capsize=5, color=colours,
    edgecolor="white", linewidth=0.5, error_kw={"elinewidth": 1.2},
  )
  ax.set_xlabel("Optimiser")
  ax.set_ylabel("Energy (kWh)")
  ax.set_title("Energy Consumption by Optimiser")
  label_bars(ax, bars, fmt="{:.6f}")
  ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.25)
  return save_chart(fig, "chart2_energy_by_optimiser.png")


def chart_architecture_precision(stats: dict[str, dict]) -> str:
  labels = ARCH_ORDER
  energies = []
  energy_stds = []
  accs = []
  for label in labels:
    key = ARCH_EXPERIMENT[label]
    s = stats[key]
    energies.append(s["mean_energy"])
    energy_stds.append(s["std_energy"])
    accs.append(s["mean_acc"])

  colours = ["#1b4332", "#2d6a4f", "#95d5b2"]
  fig, ax1 = plt.subplots()
  ax1.yaxis.grid(True)
  ax1.xaxis.grid(False)

  x = list(range(len(labels)))
  bars = ax1.bar(
    x, energies, yerr=energy_stds, capsize=5, color=colours,
    edgecolor="white", linewidth=0.5, error_kw={"elinewidth": 1.2},
    width=0.6, label="Energy (kWh)",
  )
  ax1.set_xticks(x)
  ax1.set_xticklabels(labels)
  ax1.set_ylabel("Energy (kWh)")
  ax1.set_xlabel("Configuration")
  ax1.set_title("Energy vs Accuracy: Architecture and Precision Comparison")
  label_bars(ax1, bars, fmt="{:.6f}")

  ax2 = ax1.twinx()
  ax2.plot(
    x, accs, color="#bc4749", marker="o", linewidth=2,
    markersize=7, label="Accuracy (%)",
  )
  for i, acc in enumerate(accs):
    ax2.annotate(
      "{:.2f}%".format(acc),
      (x[i], acc),
      textcoords="offset points",
      xytext=(0, 10),
      ha="center",
      fontsize=9,
      color="#bc4749",
    )
  ax2.set_ylabel("Accuracy (%)", color="#bc4749")
  ax2.tick_params(axis="y", colors="#bc4749")
  ax2.spines["top"].set_visible(False)
  ax2.set_ylim(min(accs) - 5, max(accs) + 8)
  ax2.yaxis.grid(False)

  ax1.set_ylim(0, max(e + s for e, s in zip(energies, energy_stds)) * 1.3)

  lines1, labels1 = ax1.get_legend_handles_labels()
  lines2, labels2 = ax2.get_legend_handles_labels()
  ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False)

  return save_chart(fig, "chart3_energy_vs_accuracy_arch_precision.png")


def chart_linter_smells() -> str:
  targets = [
    ("Clean code\n(baseline)", os.path.join(PROJECT_ROOT, "scripts", "train_baseline.py")),
    ("Naturally written\n(run_experiments)", os.path.join(PROJECT_ROOT, "scripts", "run_experiments.py")),
    ("Deliberately smelly\n(smelly_training)", os.path.join(PROJECT_ROOT, "experiments", "smelly_training.py")),
  ]

  labels = []
  counts = []
  for label, path in targets:
    smells, _ = scan_file(path)
    labels.append(label)
    counts.append(len(smells))

  colours = ["#e07a3d", "#f4a261", "#e9c46a"]
  fig, ax = plt.subplots()
  ax.yaxis.grid(True)
  ax.xaxis.grid(False)
  bars = ax.bar(
    labels, counts, color=colours, edgecolor="white", linewidth=0.5, width=0.6,
  )
  ax.set_ylabel("Number of smells detected")
  ax.set_xlabel("Code quality level")
  ax.set_title("GreenML Linter: Smells Detected Across Code Quality Levels")
  ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
  ax.set_ylim(0, max(counts) * 1.25 if counts else 1)

  for bar, count in zip(bars, counts):
    ax.text(
      bar.get_x() + bar.get_width() / 2.0,
      bar.get_height() + max(counts) * 0.03,
      str(count),
      ha="center",
      va="bottom",
      fontsize=11,
      fontweight="bold",
    )

  return save_chart(fig, "chart4_linter_smells_by_code_quality.png")


def print_summary_table(stats: dict[str, dict]) -> None:
  baseline_energy = stats["baseline"]["mean_energy"]

  # Same order as the dissertation table
  order = [
    ("baseline", "baseline (batch_64)"),
    ("batch_32", "batch_32"),
    ("batch_128", "batch_128"),
    ("batch_256", "batch_256"),
    ("optimiser_sgd", "optimiser_sgd"),
    ("optimiser_rmsprop", "optimiser_rmsprop"),
    ("precision_fp16", "precision_fp16"),
    ("architecture_resnet18", "architecture_resnet18"),
  ]

  print()
  print("=" * 92)
  print(
    "{:<26} {:>12} {:>16} {:>14} {:>16}".format(
      "Experiment", "Mean Acc %", "Mean Energy kWh", "Std Energy", "% vs baseline",
    )
  )
  print("-" * 92)

  for key, label in order:
    if key not in stats:
      continue
    s = stats[key]
    if baseline_energy > 0:
      pct = 100.0 * (s["mean_energy"] - baseline_energy) / baseline_energy
      pct_str = "{:+.1f}%".format(pct)
    else:
      pct_str = "-"
    print(
      "{:<26} {:>12.2f} {:>16.6f} {:>14.6f} {:>16}".format(
        label,
        s["mean_acc"],
        s["mean_energy"],
        s["std_energy"],
        pct_str,
      )
    )

  print("=" * 92)
  print("Baseline energy reference: {:.6f} kWh (Adam, batch 64, FP32, SimpleCNN)".format(
    baseline_energy
  ))
  print()


def main() -> None:
  apply_style()
  grouped = load_results(RESULTS_DIR)
  if "baseline" not in grouped:
    raise SystemExit("No baseline results found in {}".format(RESULTS_DIR))

  stats = {name: summarise(runs) for name, runs in grouped.items()}

  print("Loaded experiments:")
  for name in sorted(stats.keys()):
    print("  {} - {} run(s)".format(name, stats[name]["n"]))

  paths = [
    chart_batch_size(stats),
    chart_optimiser(stats),
    chart_architecture_precision(stats),
    chart_linter_smells(),
  ]

  print_summary_table(stats)

  print("Charts saved:")
  for path in paths:
    print("  {}".format(path))


if __name__ == "__main__":
  main()
