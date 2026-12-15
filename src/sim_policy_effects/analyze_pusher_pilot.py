"""Analyze paired stale/corrected evaluation for one Pusher checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def interval(values: np.ndarray, rng: np.random.Generator, draws: int = 20_000) -> list[float]:
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stale", type=Path, required=True)
    parser.add_argument("--corrected", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stale = json.loads(args.stale.read_text())
    corrected = json.loads(args.corrected.read_text())
    stale_records = stale["records"]
    corrected_records = corrected["records"]
    if [r["reset_seed"] for r in stale_records] != [r["reset_seed"] for r in corrected_records]:
        raise ValueError("evaluation seeds are not paired")
    rng = np.random.default_rng(20260925)
    metrics = ("reported_return", "task_progress", "final_object_goal_distance", "max_object_displacement")
    result = {
        "episodes": len(stale_records),
        "contrast": "corrected minus stale",
        "metrics": {},
    }
    for metric in metrics:
        stale_values = np.asarray([r[metric] for r in stale_records], dtype=np.float64)
        corrected_values = np.asarray([r[metric] for r in corrected_records], dtype=np.float64)
        differences = corrected_values - stale_values
        result["metrics"][metric] = {
            "stale_mean": float(stale_values.mean()),
            "corrected_mean": float(corrected_values.mean()),
            "paired_mean_difference": float(differences.mean()),
            "paired_bootstrap_95_interval": interval(differences, rng),
            "paired_median_difference": float(np.median(differences)),
            "paired_p95_absolute_difference": float(np.quantile(np.abs(differences), 0.95)),
            "paired_max_absolute_difference": float(np.max(np.abs(differences))),
        }
    start_stale = np.asarray([r["start_object_goal_distance"] for r in stale_records])
    start_corrected = np.asarray([r["start_object_goal_distance"] for r in corrected_records])
    result["maximum_start_state_difference"] = float(np.max(np.abs(start_stale - start_corrected)))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
