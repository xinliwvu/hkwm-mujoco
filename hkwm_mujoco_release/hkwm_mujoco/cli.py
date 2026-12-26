"""Unified CLI entrypoint for `hkwm-bench`."""

from __future__ import annotations

import argparse
import mujoco

from hkwm_mujoco import autonomous_graph, envs_3d


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HKWM MuJoCo 4.1.0 benchmarks.")
    parser.add_argument("--suite", choices=["3d", "2d", "all"], default="3d",
                        help="Benchmark suite to run (default: 3d)")
    args = parser.parse_args()
    print(f"[hkwm-mujoco] Active MuJoCo version: {mujoco.__version__}")
    if args.suite in ("3d", "all"):
        envs_3d.main()
    if args.suite in ("2d", "all"):
        autonomous_graph.main()


if __name__ == "__main__":
    main()
