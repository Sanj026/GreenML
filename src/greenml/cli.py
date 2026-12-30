"""Command line interface for GreenML."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
import tomllib
from pathlib import Path

from .compare import ComparisonConfig, compare


def _config(path: Path) -> ComparisonConfig:
    with path.open("rb") as handle:
        values = tomllib.load(handle)
    return ComparisonConfig(**values)


def main() -> int:
    parser = argparse.ArgumentParser(prog="greenml")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("doctor")
    comparison = subcommands.add_parser("compare")
    comparison.add_argument("--config", required=True, type=Path)
    comparison.add_argument("--out", type=Path, default=Path("comparison-results"))
    report = subcommands.add_parser("report")
    report.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "doctor":
            try:
                torch = version("torch")
            except PackageNotFoundError:
                torch = "missing (install greenml[demo] for CPU inference)"
            result = {"python": platform.python_version(), "platform": platform.platform(),
                      "torch": torch, "energy": "unavailable (no validated collector)"}
        elif args.command == "compare":
            result = compare(_config(args.config))
            path = args.out / result["run_id"] / "result.json"
            path.parent.mkdir(parents=True)
            result["report_path"] = str(path)
            path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        else:
            result = json.loads(args.path.read_text(encoding="utf-8"))
            if not isinstance(result, dict) or result.get("schema_version") != 1:
                raise ValueError("Expected a GreenML schema v1 report")
    except (OSError, TypeError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"greenml: {exc}\\n")
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") != "quality_requirement_failed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
