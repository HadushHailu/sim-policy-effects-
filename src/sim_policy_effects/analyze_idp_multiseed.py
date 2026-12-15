"""Aggregate the registered InvertedDoublePendulum multi-policy study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    policies = []
    for seed in range(5):
        directory = (
            root / "04_experiments/pilots/idp_ppo_seed0"
            if seed == 0
            else root / f"04_experiments/main_runs/idp_multiseed/seed{seed}"
        )
        feedback_name = (
            "ulp_perturbation_200ep.json" if seed == 0 else "ulp_feedback_200ep.json"
        )
        training = read(directory / "training_metadata.json")["checkpoints"][-1]
        feedback = read(directory / feedback_name)
        shared = read(directory / "ulp_shared_actions_200ep.json")
        feedback_summary = feedback["summary"]
        shared_summary = shared["summary"]
        policy = {
            "seed": seed,
            "validation_return_mean": training["evaluation"]["return_mean"],
            "validation_survival_1000_fraction": training["evaluation"][
                "survival_1000_fraction"
            ],
            "shared_termination_mismatch_fraction": shared_summary[
                "termination_mismatch_fraction"
            ],
            "feedback_termination_mismatch_fraction": feedback_summary[
                "termination_mismatch_fraction"
            ],
            "shared_maximum_state_separation": shared_summary[
                "maximum_state_separation"
            ]["max"],
            "feedback_maximum_state_separation": feedback_summary[
                "maximum_state_separation"
            ]["max"],
            "feedback_maximum_absolute_return_difference": max(
                abs(feedback_summary["return_difference"]["min"]),
                abs(feedback_summary["return_difference"]["max"]),
            ),
            "shared_to_feedback_max_separation_ratio": (
                shared_summary["maximum_state_separation"]["max"]
                / feedback_summary["maximum_state_separation"]["max"]
            ),
        }
        policies.append(policy)

    shared_mismatch = np.asarray(
        [p["shared_termination_mismatch_fraction"] for p in policies]
    )
    feedback_mismatch = np.asarray(
        [p["feedback_termination_mismatch_fraction"] for p in policies]
    )
    result = {
        "design": {
            "policies": 5,
            "episodes_per_policy_condition": 200,
            "perturbation": "one ULP upward in qpos[0]",
            "conditions": ["shared_nominal", "closed_loop_feedback"],
        },
        "policies": policies,
        "aggregate": {
            "shared_termination_mismatch_fraction_mean": float(
                shared_mismatch.mean()
            ),
            "shared_termination_mismatch_fraction_range": [
                float(shared_mismatch.min()),
                float(shared_mismatch.max()),
            ],
            "feedback_termination_mismatches": int(
                feedback_mismatch.sum() * 200
            ),
            "feedback_episode_pairs": 1000,
            "feedback_maximum_state_separation_across_policies": max(
                p["feedback_maximum_state_separation"] for p in policies
            ),
            "feedback_maximum_absolute_return_difference_across_policies": max(
                p["feedback_maximum_absolute_return_difference"] for p in policies
            ),
            "shared_to_feedback_max_separation_ratio_range": [
                min(p["shared_to_feedback_max_separation_ratio"] for p in policies),
                max(p["shared_to_feedback_max_separation_ratio"] for p in policies),
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
