"""Command line interface for GreenML."""

from __future__ import annotations

import argparse
import json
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
    doctor = subcommands.add_parser("doctor")
    doctor.set_defaults(handler=lambda _: {"status": "ready"})
    comparison = subcommands.add_parser("compare")
    comparison.add_argument("--config", required=True, type=Path)
    comparison.set_defaults(handler=lambda args: compare(_config(args.config)))
    args = parser.parse_args()
    result = args.handler(args)
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") != "quality_requirement_failed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
