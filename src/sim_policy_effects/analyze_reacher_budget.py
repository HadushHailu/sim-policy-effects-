"""Summarize the three-seed Reacher training-budget study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = {"training_seeds": [0, 1, 2], "budgets": {}}
    for budget in (102_400, 204_800, 307_200, 512_000):
        stale_eval = json.loads((args.root / f"eval_stale_{budget}.json").read_text())
        corrected_eval = json.loads(
            (args.root / f"eval_corrected_{budget}.json").read_text()
        )
        groups, version_effects = {}, []
        for train in ("stale", "corrected"):
            values = []
            for seed in range(3):
                key = f"train_{train}_seed_{seed}"
                values.append(corrected_eval["models"][key]["physical_return"]["mean"])
                version_effects.append(
                    corrected_eval["models"][key]["physical_return"]["mean"]
                    - stale_eval["models"][key]["physical_return"]["mean"]
                )
            groups[train] = values
        effects = np.asarray(groups["corrected"]) - np.asarray(groups["stale"])
        output["budgets"][str(budget)] = {
            "stale_training_mean": float(np.mean(groups["stale"])),
            "corrected_training_mean": float(np.mean(groups["corrected"])),
            "paired_training_effects": effects.tolist(),
            "mean_training_effect": float(effects.mean()),
            "mean_evaluation_version_effect": float(np.mean(version_effects)),
            "max_absolute_evaluation_version_effect": float(
                np.max(np.abs(version_effects))
            ),
        }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
