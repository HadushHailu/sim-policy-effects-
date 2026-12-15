"""Aggregate fixed-policy Pusher effects with trained policy as the unit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def bootstrap(values: np.ndarray, rng: np.random.Generator, draws: int = 50_000) -> list[float]:
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed0-dir", type=Path, required=True)
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_dirs = {0: args.seed0_dir, **{seed: args.main_root / f"seed_{seed}" for seed in range(1, 5)}}
    rng = np.random.default_rng(20260926)
    metrics = ("reported_return", "task_progress", "final_object_goal_distance", "max_object_displacement")
    result = {
        "policy_seeds": list(run_dirs),
        "analysis_roles": {
            "pilot_seed": 0,
            "predetermined_confirmation_seeds": [1, 2, 3, 4],
        },
        "episodes_per_version_per_policy": 200,
        "policies": {},
        "aggregate_all_five_descriptive": {},
        "aggregate_confirmation_seeds": {},
    }
    for seed, run_dir in run_dirs.items():
        stale = json.loads((run_dir / "eval_stale.json").read_text())
        corrected = json.loads((run_dir / "eval_corrected.json").read_text())
        sensitivity = json.loads((run_dir / "fixed_policy_sensitivity.json").read_text())
        if [r["reset_seed"] for r in stale["records"]] != [r["reset_seed"] for r in corrected["records"]]:
            raise ValueError(f"unpaired evaluation for seed {seed}")
        effects = {}
        for metric in metrics:
            stale_values = np.asarray([r[metric] for r in stale["records"]])
            corrected_values = np.asarray([r[metric] for r in corrected["records"]])
            effects[metric] = float((corrected_values - stale_values).mean())
        result["policies"][str(seed)] = {
            "run_dir": str(run_dir),
            "effects_corrected_minus_stale": effects,
            "same_state_mean_action_error_l2": sensitivity["summary"]["raw_action_mean_error_l2"]["mean"],
            "same_state_mean_value_error_abs": sensitivity["summary"]["value_error_abs"]["mean"],
            "same_state_mean_reward_change": sensitivity["summary"]["reward_corrected_minus_stale"]["mean"],
            "same_state_mean_object_error_m": sensitivity["summary"]["object_error_l2"]["mean"],
        }
    for metric in metrics:
        values = np.asarray(
            [result["policies"][str(seed)]["effects_corrected_minus_stale"][metric] for seed in run_dirs]
        )
        result["aggregate_all_five_descriptive"][metric] = {
            "policy_effects": values.tolist(),
            "mean_policy_effect": float(values.mean()),
            "median_policy_effect": float(np.median(values)),
            "policy_bootstrap_95_interval": bootstrap(values, rng),
            "positive_policy_count": int(np.sum(values > 0)),
            "negative_policy_count": int(np.sum(values < 0)),
        }
    for name in (
        "same_state_mean_action_error_l2",
        "same_state_mean_value_error_abs",
        "same_state_mean_reward_change",
        "same_state_mean_object_error_m",
    ):
        values = np.asarray([result["policies"][str(seed)][name] for seed in run_dirs])
        result["aggregate_all_five_descriptive"][name] = {
            "policy_values": values.tolist(),
            "mean_across_policies": float(values.mean()),
            "range": [float(values.min()), float(values.max())],
        }
    confirmation_seeds = (1, 2, 3, 4)
    for metric in metrics:
        values = np.asarray(
            [result["policies"][str(seed)]["effects_corrected_minus_stale"][metric] for seed in confirmation_seeds]
        )
        result["aggregate_confirmation_seeds"][metric] = {
            "policy_effects": values.tolist(),
            "mean_policy_effect": float(values.mean()),
            "median_policy_effect": float(np.median(values)),
            "policy_bootstrap_95_interval": bootstrap(values, rng),
            "positive_policy_count": int(np.sum(values > 0)),
            "negative_policy_count": int(np.sum(values < 0)),
        }
    for name in (
        "same_state_mean_action_error_l2",
        "same_state_mean_value_error_abs",
        "same_state_mean_reward_change",
        "same_state_mean_object_error_m",
    ):
        values = np.asarray([result["policies"][str(seed)][name] for seed in confirmation_seeds])
        result["aggregate_confirmation_seeds"][name] = {
            "policy_values": values.tolist(),
            "mean_across_policies": float(values.mean()),
            "range": [float(values.min()), float(values.max())],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate_confirmation_seeds"], indent=2))


if __name__ == "__main__":
    main()
