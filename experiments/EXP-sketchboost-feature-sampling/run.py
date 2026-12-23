"""Run the seven feature-selection configurations on Helena/Otto with matched seeds, ordinary and profiled fits. Use --dry-plan to print the schedule. Writes plan.json and per-fit metrics/profiles to artifacts/runs by default."""

from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "experiments.benchmark_helena",
                    "--scenario", "sketchboost_feature_sampling", *sys.argv[1:]],
                   cwd=HERE.parents[1], check=True)
