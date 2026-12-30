"""Controlled baseline and candidate comparison."""

from __future__ import annotations

import json
import math
import statistics
import uuid
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ComparisonConfig:
    baseline: str
    candidate: str
    workload_size: int = 16
    warmups: int = 1
    repetitions: int = 5
    output_tolerance: float = 0.0

    def __post_init__(self):
        for spec in (self.baseline, self.candidate):
            if (not isinstance(spec, str) or spec.count(":") != 1
                    or not all(p.isidentifier() for p in spec.replace(":", ".").split("."))):
                raise ValueError("Expected module:function entry points")
        for key in ("workload_size", "warmups", "repetitions"):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key == "warmups" else 1):
                raise ValueError(f"Invalid {key}")
        t = self.output_tolerance
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError("Expected a finite nonnegative output_tolerance")


def _run_subprocess(entrypoint: str, config: ComparisonConfig) -> dict[str, Any]:
    request = json.dumps({
        "spec": entrypoint,
        "workload_size": config.workload_size,
        "warmups": config.warmups,
        "repetitions": 1,
    })
    completed = subprocess.run(
        [sys.executable, "-m", "greenml.worker"],
        input=request,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if completed.returncode:
        message = completed.stderr.strip() or "workload subprocess failed"
        raise RuntimeError(f"{entrypoint}: {message}")
    return json.loads(completed.stdout)


def _outputs_agree(left: Any, right: Any, tolerance: float) -> bool:
    if type(left) in (int, float) and type(right) in (int, float):
        return math.isfinite(left) and math.isfinite(right) and abs(left - right) <= tolerance
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return all(_outputs_agree(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        return all(_outputs_agree(left[key], right[key], tolerance) for key in left)
    return False


def compare(config: ComparisonConfig) -> dict[str, Any]:
    started = time.perf_counter()
    durations = {"baseline": [], "candidate": []}
    order = []
    agreements = []
    for i in range(config.repetitions):
        pair = {}
        for role in (reversed(durations) if i % 2 else durations):
            order.append(role)
            result = _run_subprocess(getattr(config, role), config)
            durations[role].append(result["durations_seconds"][0])
            pair[role] = result["outputs"][0]
        agreements.append(_outputs_agree(pair["baseline"], pair["candidate"], config.output_tolerance))
    output_agrees = all(agreements)
    measurements = {"execution_order": order}
    for role, times in durations.items():
        mean = statistics.mean(times)
        measurements[f"{role}_durations_seconds"] = times
        measurements[f"{role}_mean_seconds"] = mean
        measurements[f"{role}_stdev_seconds"] = statistics.stdev(times) if len(times) > 1 else None
        measurements[f"{role}_samples_per_second"] = config.workload_size / mean if mean else None
    base = measurements["baseline_mean_seconds"]
    candidate = measurements["candidate_mean_seconds"]
    measurements["candidate_speedup_percent"] = (1 - candidate / base) * 100 if base else None
    return {
        "run_id": uuid.uuid4().hex,
        "schema_version": 1,
        "status": "output_agreement_passed" if output_agrees else "quality_requirement_failed",
        "config": asdict(config),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "executable": sys.executable,
        },
        "measurements": measurements,
        "quality": {"output_agreement": output_agrees, "pairs": agreements},
        "energy": {"status": "unavailable", "reason": "No validated backend configured"},
        "wall_time_seconds": time.perf_counter() - started,
    }
