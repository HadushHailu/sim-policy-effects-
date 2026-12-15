"""Measure how a one-ULP state perturbation affects an IDP policy.

The two environments use the same implementation. One receives the smallest
representable upward perturbation to one generalized coordinate after reset.
This estimates numerical sensitivity without mislabelling the case as a
stale/corrected simulator defect.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO


THRESHOLDS = (1e-12, 1e-9, 1e-6, 1e-3, 1e-2)


def first_crossing(values: list[float], threshold: float) -> int | None:
    return next((index for index, value in enumerate(values) if value >= threshold), None)


def run_episode(
    model: PPO, reset_seed: int, coordinate: int, action_coupling: str
) -> dict:
    nominal = gym.make("InvertedDoublePendulum-v5")
    perturbed = gym.make("InvertedDoublePendulum-v5")
    try:
        nominal_observation, _ = nominal.reset(seed=reset_seed)
        perturbed.reset(seed=reset_seed)
        base = nominal.unwrapped
        shifted = perturbed.unwrapped

        qpos = base.data.qpos.copy()
        qvel = base.data.qvel.copy()
        shifted_qpos = qpos.copy()
        shifted_qpos[coordinate] = np.nextafter(shifted_qpos[coordinate], np.inf)
        requested_delta = float(shifted_qpos[coordinate] - qpos[coordinate])
        shifted.set_state(shifted_qpos, qvel)
        actual_delta = float(shifted.data.qpos[coordinate] - base.data.qpos[coordinate])
        perturbed_observation = shifted._get_obs()

        state_separation = []
        observation_separation = []
        action_separation = []
        reward_difference = []
        height_margin_nominal = []
        height_margin_perturbed = []
        nominal_return = 0.0
        perturbed_return = 0.0
        termination_mismatch_step = None

        for step in range(1000):
            nominal_action, _ = model.predict(nominal_observation, deterministic=True)
            if action_coupling == "closed_loop":
                perturbed_action, _ = model.predict(
                    perturbed_observation, deterministic=True
                )
            elif action_coupling == "shared_nominal":
                perturbed_action = nominal_action.copy()
            else:
                raise ValueError(f"unknown action coupling: {action_coupling}")
            action_separation.append(
                float(np.max(np.abs(nominal_action - perturbed_action)))
            )
            nominal_observation, nominal_reward, nominal_terminated, nominal_truncated, _ = (
                nominal.step(nominal_action)
            )
            (
                perturbed_observation,
                perturbed_reward,
                perturbed_terminated,
                perturbed_truncated,
                _,
            ) = perturbed.step(perturbed_action)
            nominal_return += float(nominal_reward)
            perturbed_return += float(perturbed_reward)
            reward_difference.append(float(perturbed_reward - nominal_reward))
            observation_separation.append(
                float(np.max(np.abs(perturbed_observation - nominal_observation)))
            )
            physical_nominal = np.concatenate([base.data.qpos, base.data.qvel])
            physical_perturbed = np.concatenate([shifted.data.qpos, shifted.data.qvel])
            state_separation.append(
                float(np.max(np.abs(physical_perturbed - physical_nominal)))
            )
            height_margin_nominal.append(float(base.data.site_xpos[0, 2] - 1.0))
            height_margin_perturbed.append(float(shifted.data.site_xpos[0, 2] - 1.0))

            nominal_done = nominal_terminated or nominal_truncated
            perturbed_done = perturbed_terminated or perturbed_truncated
            if nominal_done != perturbed_done and termination_mismatch_step is None:
                termination_mismatch_step = step
            if nominal_done or perturbed_done:
                break

        crossings = {
            f"{threshold:.0e}": first_crossing(state_separation, threshold)
            for threshold in THRESHOLDS
        }
        return {
            "reset_seed": reset_seed,
            "coordinate": coordinate,
            "action_coupling": action_coupling,
            "requested_delta": requested_delta,
            "actual_delta": actual_delta,
            "steps_compared": len(state_separation),
            "nominal_return": nominal_return,
            "perturbed_return": perturbed_return,
            "return_difference": perturbed_return - nominal_return,
            "termination_mismatch_step": termination_mismatch_step,
            "maximum_state_separation": max(state_separation, default=0.0),
            "maximum_observation_separation": max(observation_separation, default=0.0),
            "maximum_action_separation": max(action_separation, default=0.0),
            "maximum_absolute_reward_difference": max(
                map(abs, reward_difference), default=0.0
            ),
            "minimum_absolute_nominal_height_margin": min(
                map(abs, height_margin_nominal), default=np.inf
            ),
            "minimum_absolute_perturbed_height_margin": min(
                map(abs, height_margin_perturbed), default=np.inf
            ),
            "first_state_separation_crossing": crossings,
            "trace": {
                "state_separation": state_separation,
                "observation_separation": observation_separation,
                "action_separation": action_separation,
                "reward_difference": reward_difference,
                "height_margin_nominal": height_margin_nominal,
                "height_margin_perturbed": height_margin_perturbed,
            },
        }
    finally:
        nominal.close()
        perturbed.close()


def summarize(records: list[dict]) -> dict:
    def values(name: str) -> np.ndarray:
        return np.asarray([record[name] for record in records], dtype=np.float64)

    summary = {}
    for name in (
        "return_difference",
        "maximum_state_separation",
        "maximum_observation_separation",
        "maximum_action_separation",
        "maximum_absolute_reward_difference",
    ):
        array = values(name)
        summary[name] = {
            "mean": float(array.mean()),
            "median": float(np.median(array)),
            "p95": float(np.quantile(array, 0.95)),
            "min": float(array.min()),
            "max": float(array.max()),
        }
    summary["termination_mismatch_fraction"] = float(
        np.mean([record["termination_mismatch_step"] is not None for record in records])
    )
    summary["identical_episode_fraction"] = float(
        np.mean([record["maximum_state_separation"] == 0.0 for record in records])
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=80_000)
    parser.add_argument("--coordinate", type=int, default=0)
    parser.add_argument(
        "--action-coupling",
        choices=("closed_loop", "shared_nominal"),
        default="closed_loop",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = PPO.load(args.checkpoint, device="cpu")
    records = [
        run_episode(model, args.seed + episode, args.coordinate, args.action_coupling)
        for episode in range(args.episodes)
    ]
    result = {
        "environment": "InvertedDoublePendulum-v5",
        "checkpoint": str(args.checkpoint.resolve()),
        "episodes": args.episodes,
        "seed": args.seed,
        "coordinate": args.coordinate,
        "action_coupling": args.action_coupling,
        "perturbation": "np.nextafter(qpos[coordinate], +inf)",
        "python_version": platform.python_version(),
        "gymnasium_version": gym.__version__,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "mujoco_version": mujoco.__version__,
        "summary": summarize(records),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
