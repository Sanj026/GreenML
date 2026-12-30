"""Trusted subprocess worker for one workload entry point."""

from __future__ import annotations

import importlib
from contextlib import redirect_stdout
import json
import sys
import time
from typing import Any, Callable


def load_entrypoint(spec: str) -> Callable[[int], Any]:
    try:
        module_name, function_name = spec.split(":", 1)
        function = getattr(importlib.import_module(module_name), function_name)
    except (ValueError, AttributeError, ImportError) as exc:
        raise ValueError(f"Invalid workload entry point {spec!r}") from exc
    if not callable(function):
        raise TypeError(f"Workload entry point is not callable: {spec}")
    return function


def run(spec: str, warmups: int, repetitions: int, workload_size: int) -> dict[str, Any]:
    function = load_entrypoint(spec)
    for _ in range(warmups):
        function(workload_size)
    observations: list[float] = []
    outputs = []
    for _ in range(repetitions):
        started = time.perf_counter()
        output = function(workload_size)
        observations.append(time.perf_counter() - started)
        outputs.append(json.loads(json.dumps(output, allow_nan=False)))
    return {"outputs": outputs, "durations_seconds": observations}


def main() -> int:
    request = json.loads(sys.stdin.read())
    with redirect_stdout(sys.stderr):
        response = run(**request)
    json.dump(response, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
