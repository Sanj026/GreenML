"""Controlled baseline and candidate comparison."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ComparisonConfig:
    baseline: str
    candidate: str
    workload_size: int = 16
    warmups: int = 1
    repetitions: int = 5
    output_tolerance: float = 0.0


def _run_subprocess(entrypoint: str, config: ComparisonConfig) -> dict[str, Any]:
    request = json.dumps({
        "entrypoint": entrypoint,
        "workload_size": config.workload_size,
        "warmups": config.warmups,
        "repetitions": config.repetitions,
    })
    environment = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(
        [source_root, environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    completed = subprocess.run(
        [sys.executable, "-m", "greenml.worker"],
        input=request,
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    if completed.returncode:
        message = completed.stderr.strip() or "workload subprocess failed"
        raise RuntimeError(f"{entrypoint}: {message}")
    return json.loads(completed.stdout)


def _outputs_agree(left: Any, right: Any, tolerance: float) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(left - right) <= tolerance
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return all(_outputs_agree(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        return all(_outputs_agree(left[key], right[key], tolerance) for key in left)
    return left == right


def compare(config: ComparisonConfig) -> dict[str, Any]:
    started = time.perf_counter()
    baseline = _run_subprocess(config.baseline, config)
    candidate = _run_subprocess(config.candidate, config)
    baseline_durations = baseline["durations_seconds"]
    candidate_durations = candidate["durations_seconds"]
    baseline_mean = sum(baseline_durations) / len(baseline_durations)
    candidate_mean = sum(candidate_durations) / len(candidate_durations)
    output_agrees = _outputs_agree(
        baseline["output"], candidate["output"], config.output_tolerance
    )
    return {
        "schema_version": 1,
        "status": "output_agreement_passed" if output_agrees else "quality_requirement_failed",
        "config": asdict(config),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "executable": sys.executable,
        },
        "measurements": {
            "baseline_durations_seconds": baseline_durations,
            "candidate_durations_seconds": candidate_durations,
            "baseline_mean_seconds": baseline_mean,
            "candidate_mean_seconds": candidate_mean,
            "candidate_speedup_percent": (1 - candidate_mean / baseline_mean) * 100,
        },
        "quality": {"output_agreement": output_agrees},
        "energy": {"status": "unavailable", "reason": "No validated backend configured"},
        "wall_time_seconds": time.perf_counter() - started,
    }
