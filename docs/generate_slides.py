"""Generate GreenML progress slides PDF."""

import os
from datetime import date

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUTPUT = os.path.join(os.path.dirname(__file__), "GreenML_Progress_Slides.pdf")

# KCL-inspired palette
GREEN = "#006633"
DARK = "#1a1a2e"
GRAY = "#4a4a5a"
LIGHT = "#f5f5f5"
ACCENT = "#2d8f5f"
DONE = "#2e7d32"
NEXT = "#e65100"
PENDING = "#9e9e9e"


def new_slide(fig, title):
  fig.patch.set_facecolor("white")
  fig.text(0.05, 0.93, title, fontsize=22, fontweight="bold", color=DARK)
  fig.text(0.05, 0.89, "─" * 80, fontsize=8, color=GREEN)
  return fig


def footer(fig, n, total):
  fig.text(
    0.05, 0.04,
    f"GreenML - Sanjana Shinde - KCL MSc - {date.today().strftime('%B %Y')}",
    fontsize=8, color=GRAY,
  )
  fig.text(0.95, 0.04, f"{n}/{total}", fontsize=8, color=GRAY, ha="right")


def bullet_slide(ax, items, y_start=0.78, size=13):
  ax.axis("off")
  y = y_start
  for item in items:
    ax.text(0.05, y, f"•  {item}", fontsize=size, color=DARK, va="top", wrap=True)
    y -= 0.09


def table_slide(ax, headers, rows, col_widths=None):
  ax.axis("off")
  table = ax.table(
    cellText=rows,
    colLabels=headers,
    loc="center",
    cellLoc="center",
    colWidths=col_widths or [0.22] * len(headers),
  )
  table.auto_set_font_size(False)
  table.set_fontsize(10)
  table.scale(1, 1.8)

  for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#dddddd")
    if row == 0:
      cell.set_facecolor(GREEN)
      cell.set_text_props(color="white", fontweight="bold")
    elif col == len(headers) - 1 and row > 0:
      text = cell.get_text().get_text()
      if "Done" in text or "✓" in text:
        cell.set_facecolor("#e8f5e9")
      elif "Next" in text or "In progress" in text:
        cell.set_facecolor("#fff3e0")
      elif "Not started" in text or "—" in text:
        cell.set_facecolor("#fafafa")


def main():
  total = 9
  with PdfPages(OUTPUT) as pdf:
    # Slide 1 - Title
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.patch.set_facecolor(DARK)
    fig.text(0.5, 0.62, "GreenML", fontsize=48, fontweight="bold", color="white", ha="center")
    fig.text(
      0.5, 0.50,
      "Energy-Aware ML Training Pipelines",
      fontsize=22, color=ACCENT, ha="center",
    )
    fig.text(
      0.5, 0.38,
      "Progress Update - Phase 1 & Baseline Complete",
      fontsize=16, color="#cccccc", ha="center",
    )
    fig.text(0.5, 0.22, "Sanjana Shinde", fontsize=14, color="white", ha="center")
    fig.text(0.5, 0.16, "Supervisor: Prof. Kevin Lano", fontsize=12, color="#aaaaaa", ha="center")
    fig.text(0.5, 0.10, "King's College London - MSc Dissertation", fontsize=12, color="#aaaaaa", ha="center")
    fig.text(0.5, 0.04, date.today().strftime("%d %B %Y"), fontsize=10, color="#888888", ha="center")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Slide 2 - Project aim
    fig = plt.figure(figsize=(13.33, 7.5))
    new_slide(fig, "Project Aim")
    ax = fig.add_axes([0, 0, 1, 0.85])
    bullet_slide(ax, [
      "Measure energy consumption of ML training pipelines on CIFAR-10",
      "Compare how design choices affect energy vs model accuracy",
      "Build GreenML Linter - flags energy-inefficient code patterns",
      "Produce practical recommendations for energy-efficient ML development",
    ], y_start=0.72, size=14)
    fig.text(
      0.05, 0.28,
      "Research question: Which design choices (architecture, hyperparameters,\n"
      "precision, code quality) affect energy consumption - and which\n"
      "optimisations give the best efficiency gains?",
      fontsize=12, color=GRAY, style="italic",
    )
    footer(fig, 2, total)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Slide 3 - What we built
    fig = plt.figure(figsize=(13.33, 7.5))
    new_slide(fig, "Phase 1 Complete - Infrastructure Built")
    ax = fig.add_axes([0, 0, 1, 0.85])
    bullet_slide(ax, [
      "Python 3.12 environment on Apple M4 Mac (PyTorch + MPS GPU)",
      "SimpleCNN model - 3 conv blocks + classifier (10 classes)",
      "train_baseline.py - trains on CIFAR-10 for 10 epochs",
      "CodeCarbon integration - energy tracked for full training loop",
      "Auto-saved JSON results per run (config, energy, accuracy, history)",
      "Project structure: models / scripts / results / emissions / data",
    ], y_start=0.72, size=13)
    footer(fig, 3, total)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Slide 4 - Baseline config
    fig = plt.figure(figsize=(13.33, 7.5))
    new_slide(fig, "Baseline Configuration (Reference Point)")
    ax = fig.add_axes([0.08, 0.12, 0.84, 0.68])
    table_slide(
      ax,
      ["Parameter", "Value"],
      [
        ["Dataset", "CIFAR-10 (60k images, 10 classes)"],
        ["Model", "SimpleCNN"],
        ["Optimiser", "Adam, lr = 0.001"],
        ["Batch size", "64"],
        ["Precision", "FP32"],
        ["Epochs", "10"],
        ["Seed", "42 (fixed)"],
        ["Device", "MPS (Apple M4 GPU)"],
      ],
      col_widths=[0.35, 0.55],
    )
    footer(fig, 4, total)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Slide 5 - Results
    fig = plt.figure(figsize=(13.33, 7.5))
    new_slide(fig, "Baseline Results - 3 Runs Complete")
    ax = fig.add_axes([0.04, 0.22, 0.92, 0.58])
    table_slide(
      ax,
      ["Run", "Time (sec)", "Energy (kWh)", "CO₂ (kg)", "Accuracy"],
      [
        ["Run 1", "133.5", "0.000255", "0.000061", "76.25%"],
        ["Run 2", "146.1", "0.000213", "0.000051", "76.25%"],
        ["Run 3", "152.2", "0.000213", "0.000051", "76.25%"],
        ["Mean ± Std", "144 ± 9.5", "0.000227 ± 0.000024", "0.000054 ± 0.000006", "76.25 ± 0.00%"],
      ],
      col_widths=[0.14, 0.18, 0.22, 0.22, 0.18],
    )
    fig.text(
      0.05, 0.14,
      "✓  Identical accuracy across all runs confirms reproducible pipeline",
      fontsize=12, color=DONE, fontweight="bold",
    )
    footer(fig, 5, total)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Slide 6 - Experiment matrix
    fig = plt.figure(figsize=(13.33, 7.5))
    new_slide(fig, "Experiment Matrix - Status")
    ax = fig.add_axes([0.02, 0.10, 0.96, 0.72])
    table_slide(
      ax,
      ["Variable", "Planned values", "Baseline", "Status"],
      [
        ["Architecture", "SimpleCNN, ResNet18", "SimpleCNN", "✓ Baseline done"],
        ["Batch size", "16, 32, 64, 128", "64", "✓ Baseline done"],
        ["Optimiser", "SGD, Adam, RMSprop", "Adam", "✓ Baseline done"],
        ["Precision", "FP32, FP16 / mixed", "FP32", "✓ Baseline done"],
        ["Code smells", "Recursion, large fn, loops", "—", "Not started"],
        ["Measurement", "CodeCarbon (+ RAPL HPC)", "CodeCarbon (M4)", "In progress"],
      ],
      col_widths=[0.18, 0.30, 0.22, 0.22],
    )
    footer(fig, 6, total)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Slide 7 - Tech stack
    fig = plt.figure(figsize=(13.33, 7.5))
    new_slide(fig, "Technology Stack")
    ax = fig.add_axes([0.08, 0.12, 0.84, 0.68])
    table_slide(
      ax,
      ["Tool", "Purpose"],
      [
        ["Python 3.12", "Programming language"],
        ["PyTorch + MPS", "Model training on Apple M4 GPU"],
        ["torchvision", "CIFAR-10 dataset loading"],
        ["CodeCarbon", "Energy & CO₂ tracking during training"],
        ["pandas / matplotlib", "Results analysis & charts (Phase 4)"],
        ["Pylint / Flake8", "Static code analysis (Phase 3 linter)"],
      ],
      col_widths=[0.35, 0.55],
    )
    footer(fig, 7, total)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Slide 8 - Timeline
    fig = plt.figure(figsize=(13.33, 7.5))
    new_slide(fig, "Project Timeline - Where We Are")
    ax = fig.add_axes([0.02, 0.08, 0.96, 0.75])
    table_slide(
      ax,
      ["Phase", "Timeline", "Focus", "Status"],
      [
        ["Phase 1", "Feb–Mar 2026", "Literature, setup, tools", "✓ Complete"],
        ["Phase 2", "Mar–Apr 2026", "Baseline design & measurement", "✓ Baseline done"],
        ["Phase 3", "Apr–May 2026", "Variable experiments + matrix", "→ Next"],
        ["Phase 4", "May–Jun 2026", "Analysis & pattern identification", "Pending"],
        ["Phase 5", "Jun–Jul 2026", "Recommendations & draft report", "Pending"],
        ["Phase 6", "Jul–Aug 2026", "Final submission (6 Aug 2026)", "Pending"],
      ],
      col_widths=[0.12, 0.18, 0.42, 0.22],
    )
    footer(fig, 8, total)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Slide 9 - Next steps
    fig = plt.figure(figsize=(13.33, 7.5))
    new_slide(fig, "Next Steps & Limitations")
    ax = fig.add_axes([0, 0, 1, 0.85])
    bullet_slide(ax, [
      "NEXT: Build run_experiments.py - vary batch size, optimiser, precision, architecture",
      "NEXT: 3 runs per configuration with mean ± std reporting",
      "NEXT: GreenML Linter - detect code smells linked to energy waste",
      "LIMITATION: CodeCarbon estimates power on M4 (chip not in database yet)",
      "LIMITATION: RAPL not available on Apple Silicon - CodeCarbon primary on Mac",
      "ASK: Confirm experiment priority order and methodology for measurement",
    ], y_start=0.72, size=12)
    footer(fig, 9, total)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

  print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
  main()
