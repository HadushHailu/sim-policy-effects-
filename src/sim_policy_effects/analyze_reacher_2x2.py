"""Produce seed-level estimates for the Reacher 2x2 study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = rng.choice(values, size=(100_000, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stale = json.loads((args.root / "eval_stale.json").read_text())
    corrected = json.loads((args.root / "eval_corrected.json").read_text())
    rng = np.random.default_rng(20261209)

    matrix = {}
    for train in ("stale", "corrected"):
        matrix[train] = {}
        for eval_name, data in (("stale", stale), ("corrected", corrected)):
            values = np.asarray(
                [
                    data["models"][f"train_{train}_seed_{seed}"]["physical_return"]["mean"]
                    for seed in range(5)
                ]
            )
            matrix[train][eval_name] = {
                "seed_means": values.tolist(),
                "mean": float(values.mean()),
                "std_across_training_seeds": float(values.std(ddof=1)),
            }

    training_effects = np.asarray(
        [
            matrix["corrected"]["corrected"]["seed_means"][seed]
            - matrix["stale"]["corrected"]["seed_means"][seed]
            for seed in range(5)
        ]
    )
    version_effects = []
    for train in ("stale", "corrected"):
        for seed in range(5):
            key = f"train_{train}_seed_{seed}"
            stale_eps = stale["models"][key]["episodes"]
            corrected_eps = corrected["models"][key]["episodes"]
            version_effects.append(
                np.mean(
                    [
                        corrected_eps[i]["physical_return"]
                        - stale_eps[i]["physical_return"]
                        for i in range(len(stale_eps))
                    ]
                )
            )
    version_effects = np.asarray(version_effects)
    result = {
        "matrix": matrix,
        "training_effect_corrected_minus_stale_common_corrected_eval": {
            "paired_seed_effects": training_effects.tolist(),
            "mean": float(training_effects.mean()),
            "bootstrap_95_ci": bootstrap_mean_ci(training_effects, rng),
        },
        "evaluation_version_effect_corrected_minus_stale": {
            "model_level_effects": version_effects.tolist(),
            "mean": float(version_effects.mean()),
            "bootstrap_95_ci": bootstrap_mean_ci(version_effects, rng),
            "max_absolute_model_mean": float(np.abs(version_effects).max()),
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
