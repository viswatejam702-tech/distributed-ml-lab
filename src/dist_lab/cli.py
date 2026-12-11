"""CLI entrypoint for Distributed ML Systems Lab."""

from __future__ import annotations

import argparse
import json

from .benchmark_suite import run_systems_benchmark_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed ML Systems Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run-benchmark", help="Run profiling, optimizations, DDP/sharding, and recovery suite")
    p_run.add_argument("--out-dir", default="reports")
    p_run.add_argument("--experiments-dir", default="experiments")
    args = parser.parse_args()
    if args.command == "run-benchmark":
        res = run_systems_benchmark_suite(
            out_dir=args.out_dir, experiments_dir=args.experiments_dir
        )
        print(json.dumps({"status": "ok", "exact_parity": res["reliability_recovery"]["exact_parity_verified"]}, indent=2))


if __name__ == "__main__":
    main()
