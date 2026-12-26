# GreenML — Supervisor Meeting Script
**Sanjana Shinde | KCL MSc | Supervisor: Prof. Kevin Lano | June 2026**

---

## OPENING (30 seconds)

"Good morning/afternoon Professor Lano. Thank you for meeting with me today.

I want to give you a progress update on my dissertation — *Energy-Aware Software: Detecting and Reducing Energy Inefficiency in ML Training Pipelines*.

The short version is: **Phase 1 and the baseline part of Phase 2 are complete.** I have a working end-to-end pipeline that trains a model, measures energy automatically, and saves reproducible results. I've also completed the required **three baseline runs** with consistent accuracy."

---

## SLIDE 1 — WHAT THE PROJECT IS (45 seconds)

"My project has two main parts.

**Part one** is controlled experiments: I train machine learning models under different settings and measure how much energy each setup uses.

**Part two** — which comes later — is a static analysis linter called GreenML that flags energy-inefficient code patterns in Python training scripts, building on Chiu's code smell detector work from KCL.

The core research question is: *which design choices in ML training pipelines — architecture, hyperparameters, precision, code quality — affect energy consumption, and which optimisations give the best efficiency gains without hurting accuracy?*"

---

## SLIDE 2 — WHAT I'VE BUILT (1 minute)

"Since our last update, I've gone from project setup to a **fully working baseline pipeline** on my M4 MacBook.

Specifically, I've built:

1. **A Python 3.12 environment** with PyTorch, torchvision, CodeCarbon, pandas, and matplotlib — all running on Apple Silicon with GPU acceleration via MPS.

2. **SimpleCNN** — our baseline neural network. It has three convolution blocks with batch normalisation, ReLU, and max pooling, plus a classifier head. Ten output classes for CIFAR-10.

3. **A training script** — `train_baseline.py` — that downloads CIFAR-10 automatically, trains for 10 epochs, and wraps the entire training loop in CodeCarbon's energy tracker.

4. **Automatic results logging** — every run saves a timestamped JSON file with configuration, device, wall time, energy in kilowatt-hours, CO₂ emissions, test accuracy, and per-epoch history.

The project structure matches what we planned: models, scripts, results, emissions, and data folders."

---

## SLIDE 3 — BASELINE CONFIGURATION (30 seconds)

"Our baseline is the **reference point** everything else will be compared against. It's deliberately simple and fixed:

- Dataset: **CIFAR-10** — 60,000 small images, 10 classes
- Model: **SimpleCNN**
- Optimiser: **Adam**, learning rate 0.001
- Batch size: **64**
- Precision: **FP32**
- Epochs: **10**
- Random seed: **42** — fixed for reproducibility
- Device: **MPS** — Apple's GPU backend on my M4 chip

This matches the experimental matrix in my dissertation proposal."

---

## SLIDE 4 — BASELINE RESULTS: 3 RUNS (1 minute)

"I've completed **three independent baseline runs**, as required by our methodology — we report mean plus or minus standard deviation, never a single run.

Here are the individual results:

| Run | Time | Energy | CO₂ | Accuracy |
|-----|------|--------|-----|----------|
| Run 1 | 133 sec | 0.000255 kWh | 0.000061 kg | 76.25% |
| Run 2 | 146 sec | 0.000213 kWh | 0.000051 kg | 76.25% |
| Run 3 | 152 sec | 0.000213 kWh | 0.000051 kg | 76.25% |

**Aggregated (mean ± std):**
- Wall time: **144 ± 9.5 seconds** (~2.4 minutes per run)
- Energy: **0.000227 ± 0.000024 kWh**
- Emissions: **0.000054 ± 0.000006 kg CO₂**
- Test accuracy: **76.25 ± 0.00%**

The accuracy is **identical across all three runs** — that confirms our fixed seed and reproducible pipeline are working correctly. The small variation in time and energy is expected from background system activity."

---

## SLIDE 5 — EXPERIMENT MATRIX STATUS (1 minute)

"This slide shows where we are on the experiment matrix from Phase 3 of my schedule.

| Variable | Planned values | Baseline (done) | Status |
|----------|---------------|-----------------|--------|
| **Architecture** | SimpleCNN, ResNet18 | SimpleCNN | Baseline done |
| **Batch size** | 16, 32, 64, 128 | 64 | Baseline done |
| **Optimiser** | SGD, Adam, RMSprop | Adam | Baseline done |
| **Precision** | FP32, FP16/mixed | FP32 | Baseline done |
| **Code smells** | Recursion, large functions, loops | — | Phase 3 — not started |
| **Measurement** | CodeCarbon (+ RAPL on HPC) | CodeCarbon on M4 | Partially done |

So the **baseline row of the matrix is complete** with three runs. The next step is to vary one factor at a time while holding everything else fixed — that's the controlled experiment design from my proposal."

---

## SLIDE 6 — TOOLS USED (30 seconds)

"Quick summary of the toolchain:

- **PyTorch + MPS** — builds and trains the model on my Mac's GPU
- **torchvision** — loads CIFAR-10
- **CodeCarbon** — tracks energy and carbon emissions during the full training loop
- **JSON results files** — structured, timestamped output for later analysis with pandas and matplotlib

I should note: on Apple Silicon, CodeCarbon doesn't fully recognise the M4 chip yet, so it uses CPU-load-based power estimation unless Apple's `powermetrics` tool is enabled with sudo. The numbers are real CodeCarbon measurements, not placeholders, but absolute energy values should be interpreted with that caveat. For the dissertation I'll document this limitation clearly."

---

## SLIDE 7 — WHAT'S COMPLETE vs WHAT'S NEXT (1 minute)

"**Completed:**
- Phase 1: Environment setup, literature foundation, tool validation
- Phase 2 (partial): Baseline protocol designed, implemented, and measured — 3 runs done
- Reproducible pipeline with automatic logging

**Next — Phase 3 (April–May):**
- Build `run_experiments.py` to automate varying batch size, optimiser, precision, and architecture
- Run 3 repetitions per configuration
- Produce comparison charts: energy vs accuracy trade-offs

**Phase 3 (later part) — Code smell experiments:**
- Create 'smelly' code variants in the experiments folder
- Link static analysis findings to measured energy impact

**Phase 4 (May–June):**
- Statistical analysis, pattern identification
- Interim findings for supervisor review

**Phase 5–6 (June–August):**
- Recommendations guide, final dissertation, video presentation
- Submission deadline: 6 August 2026"

---

## SLIDE 8 — LIMITATIONS & HONEST NOTES (30 seconds)

"I want to flag three things transparently:

1. **Energy measurement on Mac** — CodeCarbon estimates power on M4 rather than direct hardware metering. I'm documenting this and may configure `powermetrics` for better accuracy.

2. **RAPL** — mentioned in my proposal for Intel HPC; not applicable on Apple Silicon. I'll use CodeCarbon as primary on Mac and discuss measurement scope in the methodology chapter.

3. **Only baseline so far** — we have one row of the matrix. The comparative experiments are the core contribution and that's the immediate next work."

---

## CLOSING (30 seconds)

"To summarise: I have a working, reproducible baseline pipeline. Three runs are complete with identical 76.25% accuracy and consistent energy measurements. The infrastructure is ready for Phase 3 variable experiments.

I'd appreciate your feedback on:
1. Whether the baseline configuration looks appropriate before I start varying factors
2. Priority order for the experiment matrix — batch size first, or precision?
3. How you'd like me to handle the Apple Silicon measurement limitation in the methodology section

Thank you — happy to show you the terminal output or a results JSON file if you'd like to see the raw data."

---

## IF ASKED — QUICK ANSWERS

**"What is CIFAR-10?"**
"A standard benchmark dataset of 32×32 colour images in 10 categories — planes, cars, birds, etc. Widely used so our results are comparable to other research."

**"What is CodeCarbon?"**
"A Python library that monitors your program while it runs and estimates electricity use and CO₂ based on hardware activity and your country's energy mix."

**"Why 3 runs?"**
"To account for random variation in system load and give statistically valid mean ± standard deviation, as stated in our methodology."

**"Is 76% accuracy good?"**
"For a simple CNN on CIFAR-10 with only 10 epochs and no tuning, yes — it's a reasonable baseline. The point isn't state-of-the-art accuracy; it's having a stable reference for energy comparisons."

**"What can you demo live?"**
"I can run `python scripts/train_baseline.py` — it prints one line per epoch and saves a JSON file. Takes about 2–3 minutes."
