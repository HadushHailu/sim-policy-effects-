"""Analyze the three-seed Pusher PPO training-by-evaluation pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def interval(values: np.ndarray, rng: np.random.Generator, draws: int = 50_000) -> list[float]:
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def load_means(run_dir: Path) -> dict[str, dict[str, float]]:
    result = {}
    for version in ("stale", "corrected"):
        data = json.loads((run_dir / f"eval_{version}.json").read_text())
        result[version] = {
            metric: float(np.mean([record[metric] for record in data["records"]]))
            for metric in (
                "reported_return",
                "task_progress",
                "final_object_goal_distance",
                "max_object_displacement",
            )
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corrected-seed0-dir", type=Path, required=True)
    parser.add_argument("--corrected-main-root", type=Path, required=True)
    parser.add_argument("--corrected-new-root", type=Path)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = tuple(range(args.seeds))
    corrected_runs = {0: args.corrected_seed0_dir}
    for seed in seeds[1:]:
        if seed <= 4:
            corrected_runs[seed] = args.corrected_main_root / f"seed_{seed}"
        else:
            if args.corrected_new_root is None:
                raise ValueError("--corrected-new-root is required for seeds above 4")
            corrected_runs[seed] = args.corrected_new_root / f"seed_{seed}"
    runs = {
        "stale": {seed: args.root / "train_stale" / f"seed_{seed}" for seed in seeds},
        "corrected": corrected_runs,
    }
    policy_means = {
        treatment: {str(seed): load_means(path) for seed, path in treatment_runs.items()}
        for treatment, treatment_runs in runs.items()
    }
    rng = np.random.default_rng(20260927)
    metrics = ("reported_return", "task_progress", "final_object_goal_distance", "max_object_displacement")
    result = {
        "training_seeds": list(seeds),
        "episodes_per_cell_per_policy": 200,
        "policy_means": policy_means,
        "metrics": {},
    }
    for metric in metrics:
        cell = {
            treatment: {
                version: np.asarray(
                    [policy_means[treatment][str(seed)][version][metric] for seed in seeds]
                )
                for version in ("stale", "corrected")
            }
            for treatment in ("stale", "corrected")
        }
        training_effects = {
            version: cell["corrected"][version] - cell["stale"][version]
            for version in ("stale", "corrected")
        }
        evaluation_effects = {
            treatment: cell[treatment]["corrected"] - cell[treatment]["stale"]
            for treatment in ("stale", "corrected")
        }
        interaction = evaluation_effects["corrected"] - evaluation_effects["stale"]
        result["metrics"][metric] = {
            "cell_policy_values": {
                treatment: {version: values.tolist() for version, values in by_version.items()}
                for treatment, by_version in cell.items()
            },
            "cell_means": {
                treatment: {version: float(values.mean()) for version, values in by_version.items()}
                for treatment, by_version in cell.items()
            },
            "training_effect_corrected_minus_stale": {
                version: {
                    "seed_effects": values.tolist(),
                    "mean": float(values.mean()),
                    "bootstrap_95_interval": interval(values, rng),
                }
                for version, values in training_effects.items()
            },
            "evaluation_effect_corrected_minus_stale": {
                treatment: {
                    "seed_effects": values.tolist(),
                    "mean": float(values.mean()),
                    "bootstrap_95_interval": interval(values, rng),
                }
                for treatment, values in evaluation_effects.items()
            },
            "interaction": {
                "seed_effects": interaction.tolist(),
                "mean": float(interaction.mean()),
                "bootstrap_95_interval": interval(interaction, rng),
            },
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
