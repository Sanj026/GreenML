# GreenML project source of truth

Status — Active source of truth for the comparison engine and research direction

Created — 26 December 2026

This document records the product scope, implementation sequence, evidence requirements and delivery criteria. It is the authoritative project plan following the user's hardware and availability answers. Future changes should update the relevant section and the decision log. Planned capabilities must remain distinguishable from implemented and validated capabilities.

## Product purpose

GreenML is a local Python software tool that compares baseline and candidate ML inference workloads, checks user-defined quality requirements, measures resource consumption and reports whether the evidence supports an improvement.

Its central question is whether a particular change reduces energy consumption while satisfying the workload's quality requirements.

The recommendation applies to the tested inputs, hardware, software and execution conditions. GreenML does not guarantee improvements for every model or future input and does not claim to find the global optimum.

## Combined direction and research findings

The project combines two layers. The comparison engine is the first implementation milestone. It answers whether a developer-supplied change improved a fixed workload under controlled conditions. A later analysis layer will detect likely inefficiencies and propose candidates for that engine to test.

The broad workflow of detecting an energy smell, editing code, measuring savings and checking behaviour already exists in related research and tools, including GREENS, GreenCode, CodeGreen, Zeus, MLScent and TorchFix. GreenML must not claim that workflow as novel by itself. Our research direction is narrower and testable: determine when ML inference optimisations help or hurt across hardware and workloads, while enforcing application-specific quality, latency and memory constraints.

The evidence we intend to contribute is a versioned dataset of beneficial, neutral and harmful changes, with raw measurements, quality results, hardware metadata and unsuccessful cases. Recommendations will be based on measured conditions and will expose uncertainty. A recommendation can be supported only for the tested workload and environment.

The product sequence is therefore:

1. Build a deterministic local comparison engine with explicit measurement coverage.
2. Add validated energy and memory adapters and task-quality evaluation.
3. Add three bounded static checks for repeated model loading, unnecessary inference gradients and unbatched independent inputs.
4. Collect controlled outcomes for beneficial, neutral and harmful changes.
5. Add constrained search and hardware-aware recommendations only after the evidence supports them.

This plan supports an open-source tool, a defensible research study and a possible commercial product without treating any of those outcomes as already established.

## Current state

- GreenML's existing repository contains CIFAR-10 training experiments, CodeCarbon integration, analysis scripts and an AST-based linter.
- The original dissertation training experiments and historical energy readings have not been independently reproduced or validated in this session.
- The repository now contains the first comparison-engine implementation under `src/greenml/`. It is an engineering smoke milestone, not a validated energy result.
- Python was not found under the `python` command in the current shell. This does not establish whether another Python installation exists.
- Hardware discovery through Windows CIM was denied. The user supplied the hardware information recorded below.

### Confirmed project resources

Two people are contributing. One has an Apple M4 MacBook Air; its RAM and macOS version remain unspecified. The other has Windows 11, an Intel Core i5-9300H and 16 GB RAM. GPU availability on the Windows laptop is unspecified and is not a dependency.

The user selected 1–2 focused hours per day and a Python CLI installed into a virtual environment. The schedule conservatively assumes 1–2 hours of shared project progress per day, or 7–14 hours during week one. If both contributors can each supply that time independently, the combined budget is 14–28 person-hours, with coordination and review overhead. This larger budget is optional capacity rather than an assumed commitment.

Use CPU execution as the first implementation path. Validate the same comparison on macOS and Windows before making portability claims. MPS optimisation is a later extension. Measure baseline and candidate on the same computer; do not combine Windows and Mac observations into a single paired energy comparison.

Preserve the original dissertation results and their original interpretation. New experiments need separate versioned results and methodology. Correct unsupported linter impact claims before carrying them into the new tool.

## First-release audience and workflow

The initial user is a Python developer evaluating a change to a small local PyTorch inference workload.

1. Install GreenML into a virtual environment.
2. Run a bundled example and an environment diagnostic.
3. Supply baseline and candidate entry points, fixed inputs and a comparison configuration.
4. Run repeated comparisons on the same computer.
5. Inspect a terminal summary and saved JSON results. HTML reporting follows the week-one core.
6. Reproduce the run using saved configuration and environment information.

The tool executes developer-supplied Python code locally. A subprocess provides process separation, not a security sandbox. Workloads must be trusted.

## Week-one scope

The first target is a minimal comparison engine and installable CLI, validated with one bundled CPU inference workload. macOS and Windows smoke checks are portability gates. Broader platform support is not established until those checks pass.

### Included

- Python package with a `greenml` command.
- CPU execution as the initial portable path, subject to validation on the target machine.
- A small PyTorch classifier with fixed local weights and deterministic synthetic fixtures for engine tests. These fixtures establish engine correctness and output agreement, not real-world classification accuracy.
- Output agreement on fixed fixtures. A labelled task-quality dataset and real accuracy-preservation claims follow the engine milestone. Dataset selection must not block the first local example.
- Baseline and candidate adapters with documented inputs and outputs.
- Configuration for workload size, warm-up, repetitions, seed and quality constraints.
- Separate subprocess execution and failure handling.
- Execution time and throughput. Detailed memory collection follows the minimal core.
- Energy-backend diagnostics and explicit unavailable status. A real collector is a stretch goal when it can be integrated and checked within the time budget.
- Raw observations, configuration, run identifiers and environment metadata.
- Terminal summary and JSON results.
- Focused automated tests and a clean-install smoke test.

### Deferred beyond the week-one commitment

- Arbitrary model and framework support.
- Automatic code editing and automatic model selection.
- Broad hyperparameter search and model retraining.
- CUDA and MPS support claims until separately tested.
- Ten-rule static-analysis coverage.
- Agents, RAG tracing, pruning, distillation and model redundancy analysis.
- Hosted dashboards, accounts, telemetry and cloud services.
- A general-purpose browser application or standalone executable installer.
- LLM integration and paid API calls.
- Distribution through PyPI until release readiness and package-name availability are checked.
- HTML report rendering, detailed memory profiling and a labelled task-quality study.
- A mandatory working energy collector or a claim of verified energy savings within week one.

## Comparison contract

Every comparison must specify the following.

| Field | Required meaning |
| --- | --- |
| Workload | Fixed input identities, order, sample count and repetitions |
| Model | Weight identity, model configuration and evaluation mode |
| Baseline and candidate | Entry points and source/version identities |
| Boundary | Whether loading, preprocessing and output handling are included |
| Execution mode | Cold start or warmed inference |
| Quality | Metric, direction, absolute threshold and/or allowed degradation |
| Precision | Requested and effective precision |
| Hardware | CPU, accelerator if used, memory and operating system |
| Energy | Backend, coverage, units, sample interval and estimation fallbacks |

Unsupported configurations should fail clearly. A precision fallback must not silently retain the original precision label.

Different batching strategies must process the same logical input workload. Completion of accelerator work must be accounted for before timing ends when accelerator support is added.

## Quality and statistical evidence

Output agreement and task quality are separate checks. Numerical closeness on fixture outputs does not establish preserved task quality on deployment data.

- Check output shapes, finite values and configured numerical tolerances.
- For labelled classification, compare predictions and accuracy on the same examples.
- Treat quality tolerances as absolute units, such as 0.5 percentage points, with explicit units in the configuration and report.
- Use validation inputs to select candidates and separate confirmation inputs when claiming generalisation beyond selection data.
- Retain paired per-example results for quality analysis where possible.
- Perform repeated measurements with balanced or randomised baseline/candidate order.
- Preserve raw data and report the method used to estimate variability and confidence intervals.
- Do not interpret a statistically insignificant difference as proof of equivalent quality.
- Do not present a confidence level as the probability that an individual recommendation is correct.

Week one should preserve repeated timing observations, report descriptive variability and test output agreement with known fixtures. Formal energy-improvement decisions and quality non-inferiority analysis follow once collectors and representative data are validated. Small-sample uncertainty must remain visible. Measurement methodology may evolve through recorded decisions.

## Report outcomes

| Outcome | Meaning |
| --- | --- |
| Improvement supported | Quality passes and the measured energy benefit meets the configured evidence criteria |
| Quality requirement failed | The candidate violates a quality requirement |
| No improvement observed | Measurements do not favour the candidate under the selected objective |
| Inconclusive | Variability or inadequate sample size prevents a supported conclusion |
| Measurement unavailable | The energy backend or coverage is insufficient for an energy conclusion |
| Execution failed | Workload execution or collection failed |

Runtime improvements may be reported even when energy is unavailable. They must not be described as verified energy or carbon savings.

## Energy and carbon policy

Use an established collector where appropriate. Record the installed collector version and actual backend behaviour rather than assuming that a successful tracker call means complete hardware measurement.

Distinguish direct hardware counters, software estimates and unavailable components. Record whether the scope covers a process, device or broader machine activity. Missing readings remain missing, never zero by default.

External power meters and paid hardware are optional later validation resources. The first release must work without them, although its energy conclusions may then be limited or unavailable.

Report energy in joules and/or watt-hours with consistent conversions. Carbon estimates require a documented electricity carbon-intensity source and matching scope. Reduced energy implies reduced operational emissions only under comparable carbon-intensity assumptions. Operational estimates do not establish a full lifecycle footprint.

Keep setup, download, warm-up, search and measured execution boundaries explicit. For optimisation search, report its overhead and estimate an energy break-even point where enough data exists.

## Local compute and cost budget

No additional rented compute, paid GPU, model training service or LLM API is required for the week-one milestone.

The Windows i5 laptop with 16 GB RAM and the M4 Air can be targeted with a small CPU workload without purchasing compute. Exact dependency compatibility must be checked during setup. Verify the Mac's RAM and macOS version before sizing its workload. No accelerator is required. Keep example assets small and avoid training or large model downloads.

An initial setup may need internet access for Python packages and optional data or weight downloads. Cache dependencies and assets so subsequent benchmark runs can operate offline. Distributed package installation must not require an LLM key or cloud account.

Provisional operating targets, to be calibrated on the actual machines, are a bundled smoke run within five minutes and a small comparison within fifteen minutes. Keep initial benchmark batches within thirty minutes per development session. These are planning limits, not measured performance claims. If exceeded, reduce fixture size and repetitions while explicitly limiting the resulting evidence.

Local execution consumes electricity. The budget avoids additional purchased compute rather than claiming zero energy or zero setup cost.

## Software delivery

Use a conventional Python package layout with `pyproject.toml`, a `src/greenml/` package, examples and focused tests. Keep the comparison core independent of the CLI and report renderer.

The initial installable deliverable is a wheel plus installation instructions. Provide a base installation for the engine and optional dependencies for PyTorch examples and energy collection where practical. Use pinned development dependencies for reproducible implementation work and documented compatible runtime ranges.

Proposed commands, not implemented yet, are shown below.

```bash
python -m pip install ./greenml-<version>-py3-none-any.whl
greenml doctor
greenml compare --config examples/comparison.toml
greenml report results/<run-id>/result.json
```

The exact wheel tag depends on the final package build. `doctor` should explain environment support, measurement coverage and missing optional dependencies. The CLI must expose actionable failures and meaningful exit codes.

Energy-specific CI gates require an appropriately controlled runner. Standard hosted CI should initially check functionality, package installation and report/schema correctness.

## One-week plan with LLM-assisted development

These estimates include code generation assistance, human review, local execution and integration. Assistance reduces drafting time but cannot replace hardware validation, scientific judgement or debugging. The reduced week-one plan fits a provisional 7–14 hour shared-session budget. It is a target rather than a guarantee; setup failures can move completion into the following week.

| Day | Primary outcome | Focused joint development effort |
| --- | --- | --- |
| 1 | Check Python/dependencies; define adapter contract and package skeleton | 1–2 hours |
| 2 | Run baseline and candidate in separate subprocesses; save timing | 1–2 hours |
| 3 | Add output-agreement checks and known failure examples | 1–2 hours |
| 4 | Repeat comparisons with balanced order; preserve raw observations | 1–2 hours |
| 5 | Add terminal/JSON reports and energy-unavailable diagnostics | 1–2 hours |
| 6 | Build wheel, document installation and perform a clean-install check | 1–2 hours |
| 7 | Rerun the example, fix issues and attempt Mac CPU smoke validation | 1–2 hours |

Total planned focused effort for the reduced milestone is 7–14 shared-session hours, with a further 3–5 hours of contingency potentially moving completion beyond seven days. Benchmark wall time can overlap with review but should be counted separately. These hours represent interactive build/review sessions with assistance, not a promise of unattended agent availability.

The fuller comparison prototype originally estimated at 24–33 hours plus 4–7 hours contingency remains a later milestone. At 1–2 shared hours per day, allow approximately 2–4 calendar weeks for that scope. Two independent contributors may shorten elapsed time, but environment debugging and integration remain dependencies. Suggested ownership is implementation/integration on Windows and independent review, examples and Mac smoke validation on the M4 Air; both review shared interfaces before diverging.

If time is tight, preserve correctness, saved results, diagnostics and installation. Keep HTML reports, detailed memory profiling, formal statistical decisions and real energy collection outside the minimum completion gate. Energy-backend unavailability must remain visible and prevents an energy-verification claim. A reliable week-one engine is the foundation for the energy tool, not completion of all its scientific validation.

## Definition of reliable week-one completion

- A clean virtual environment can install the built package and execute the bundled example.
- Baseline and candidate run independently with recorded boundaries and identical logical workloads.
- Known output failures, workload failures and missing measurements produce correct outcomes.
- Repeated runs retain raw data and can be interpreted without referring to development chat.
- Results identify environment, inputs and effective settings. Energy fields explicitly show unavailable status unless a checked collector is present.
- At least one small local comparison has been rerun for confirmation.
- The report describes timing and output-agreement observations without claiming task-level accuracy preservation or verified energy savings from unavailable measurements.
- Tests cover adapter behaviour, invalid configuration, quality failures, aggregation, cleanup and missing energy.
- Supported hardware and remaining limitations are documented.
- No broad reliability percentage or energy-saving claim is published without evaluation evidence.

This milestone establishes an engineering prototype with bounded validation. It does not establish support for arbitrary user projects or publication-grade research findings.

## Development after week one

1. Complete a checked energy adapter, detailed memory measurement, labelled task-quality evaluation and HTML reports. Define and test evidence thresholds before enabling supported-energy-improvement conclusions. Confirm Mac CPU portability if still pending.
2. Add three bounded static checks for repeated model loading, unnecessary inference gradient tracking and individual processing of independent examples. Test false positives and supply worked candidate changes.
3. Collect a versioned empirical dataset of beneficial, neutral and harmful changes. Use held-out examples for detection and recommendation evaluation.
4. Add a bounded batch-size and precision search with quality, latency and memory constraints. Confirm the selected candidate independently.
5. Validate energy measurement separately on both computers before introducing cross-hardware recommendations. Passing a CPU smoke test does not validate energy coverage.
6. Add energy regression comparisons on a controlled machine.
7. Add small LLM inference and embedding workloads through adapters.
8. Consider automatic refactoring, agent traces and model redundancy only as separately scoped extensions.

## Optional LLM report interface

An LLM can later explain a completed report, answer questions about measured trade-offs and help users navigate findings. This can make results easier to understand without changing the measurement engine.

- Feed it the structured report and relevant documentation.
- Keep computations, quality checks and pass/fail decisions in deterministic software.
- Require explanations to reference result fields and distinguish observations from suggestions.
- Never let generated explanations upgrade an inconclusive result into a verified claim.
- Preserve full CLI and report functionality without an LLM.
- Make remote APIs opt-in and explain any data sent externally.
- A small local LLM would require extra RAM and compete with benchmarks for resources. Run it after measurement and check hardware suitability before committing to support it.

Initial allowance after the report schema stabilises is 1–3 focused days for a basic explanation adapter, excluding local-model setup, extensive evaluation and interface work. This is a planning estimate, not part of week one.

## Research and portfolio evidence

The main research direction is to investigate when detected inference inefficiencies produce measurable waste and when controlled comparison supports a quality-preserving improvement.

Track detection precision/recall, independently confirmed recommendation success, coverage, uncertainty, energy savings, quality differences and evaluation overhead separately. No initial 90% recommendation-success figure is an established capability. Any numerical target requires an evaluation protocol and adequate sample size.

Publish or share a technical report, reproducible commands, benchmark data and unsuccessful cases once validated. Review related work before claiming novelty. The intended portfolio evidence is a usable tool accompanied by defensible experiments.

## Pending decisions

These details can be resolved during the relevant implementation stage and do not block the agreed plan.

1. Mac RAM, macOS version and installed Python environments on both machines.
2. Whether 1–2 daily hours is shared availability or per contributor. The plan uses the conservative shared assumption.
3. Concrete labelled task-quality dataset and download size for the post-core validation study.
4. Actual energy-backend availability and coverage on each machine, established through diagnostics rather than hardware names alone.

## Change management

Update this file whenever scope, supported hardware, evidence criteria or release goals change. Record the rationale and effect on the schedule. After implementation begins, link decisions to code, tests and actual results. Do not mark a capability complete based only on generated code.

| Date | Decision | State |
| --- | --- | --- |
| 26 December 2026 | Centre GreenML on controlled evaluation of baseline and candidate inference workloads | Agreed direction |
| 26 December 2026 | Keep week-one execution local and avoid required paid compute or LLM services | User requirement |
| 26 December 2026 | Deliver installable software and target a reliable milestone within one week | User requirement |
| 26 December 2026 | Use a CLI, one hardware platform, optional energy adapter and three later static rules | Proposed implementation scope |
| 26 December 2026 | Keep LLM explanations optional and downstream of measured evidence | Proposed future extension |
| 26 December 2026 | Two contributors with M4 Air and Windows 11 i5-9300H/16 GB; CLI accepted | User confirmed |
| 26 December 2026 | Use CPU execution first and validate the comparison on both macOS and Windows | Planning choice |
| 30 December 2026 | Treat controlled comparison as the first milestone and detection as a later layer | Combined direction |
| 30 December 2026 | Do not claim novelty for generic energy smell detection or detect-repair-measure workflows | Research finding |
| 30 December 2026 | Focus research on when ML inference optimisations help or hurt across hardware and workloads | Research direction |
| 26 December 2026 | Reduce week-one scope for 1–2 daily shared hours; defer full energy validation and HTML | Revised delivery baseline |


