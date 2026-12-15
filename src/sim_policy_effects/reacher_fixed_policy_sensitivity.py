"""Measure one policy on paired stale and corrected Reacher observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO


def distribution_and_value(model: PPO, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    observation_tensor, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        distribution = model.policy.get_distribution(observation_tensor).distribution
        value = model.policy.predict_values(observation_tensor)
    mean = distribution.loc.cpu().numpy()[0]
    std = distribution.scale.cpu().numpy()[0]
    return mean, std, float(value.cpu().numpy().reshape(-1)[0])


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "max": float(array.max()),
    }


def evaluate_checkpoint(
    checkpoint: Path,
    transitions: int,
    seed: int,
) -> dict:
    model = PPO.load(checkpoint, device="cpu")
    env = gym.make("Reacher-v5")
    unwrapped = env.unwrapped
    observation, _ = env.reset(seed=seed)
    records = []
    episode = 0
    episode_step = 0

    try:
        while len(records) < transitions:
            behavior_action, _ = model.predict(observation, deterministic=True)
            stale_observation, stale_reward, terminated, truncated, stale_info = env.step(
                behavior_action
            )

            stale_mean, stale_std, stale_value = distribution_and_value(
                model, stale_observation
            )
            mujoco.mj_kinematics(unwrapped.model, unwrapped.data)
            corrected_observation = unwrapped._get_obs().copy()
            corrected_reward, corrected_info = unwrapped._get_rew(behavior_action)
            corrected_mean, corrected_std, corrected_value = distribution_and_value(
                model, corrected_observation
            )

            stale_mean_64 = stale_mean.astype(np.float64)
            corrected_mean_64 = corrected_mean.astype(np.float64)
            stale_std_64 = stale_std.astype(np.float64)
            variance = np.square(stale_std_64)
            if not np.array_equal(stale_std, corrected_std):
                raise RuntimeError("PPO policy standard deviation changed across observations")
            gaussian_kl = 0.5 * np.sum(
                np.square(stale_mean_64 - corrected_mean_64) / variance
            )
            stale_action = np.clip(stale_mean, env.action_space.low, env.action_space.high)
            corrected_action = np.clip(
                corrected_mean, env.action_space.low, env.action_space.high
            )
            observation_error = float(
                np.linalg.norm(stale_observation - corrected_observation)
            )
            raw_action_error = float(np.linalg.norm(stale_mean - corrected_mean))
            records.append(
                {
                    "episode": episode,
                    "episode_step": episode_step,
                    "behavior_action_norm": float(np.linalg.norm(behavior_action)),
                    "joint_velocity_norm": float(
                        np.linalg.norm(unwrapped.data.qvel[:2])
                    ),
                    "observation_error_l2": observation_error,
                    "raw_action_mean_error_l2": raw_action_error,
                    "clipped_action_error_l2": float(
                        np.linalg.norm(stale_action - corrected_action)
                    ),
                    "directional_action_gain": raw_action_error
                    / max(observation_error, np.finfo(np.float64).eps),
                    "action_distribution_kl": float(gaussian_kl),
                    "value_error_abs": float(abs(stale_value - corrected_value)),
                    "reward_error_abs": float(abs(stale_reward - corrected_reward)),
                    "reward_dist_error_abs": float(
                        abs(
                            float(stale_info["reward_dist"])
                            - float(corrected_info["reward_dist"])
                        )
                    ),
                }
            )

            observation = stale_observation
            episode_step += 1
            if terminated or truncated:
                episode += 1
                episode_step = 0
                observation, _ = env.reset(seed=seed + episode)
    finally:
        env.close()

    metric_names = tuple(records[0].keys())[2:]
    observation_errors = np.asarray(
        [record["observation_error_l2"] for record in records], dtype=np.float64
    )
    action_errors = np.asarray(
        [record["raw_action_mean_error_l2"] for record in records], dtype=np.float64
    )
    velocity_norms = np.asarray(
        [record["joint_velocity_norm"] for record in records], dtype=np.float64
    )
    return {
        "checkpoint": str(checkpoint),
        "transitions": transitions,
        "episodes": episode + 1,
        "summary": {
            metric: summarize([float(record[metric]) for record in records])
            for metric in metric_names
        },
        "correlations": {
            "observation_error_vs_action_error": float(
                np.corrcoef(observation_errors, action_errors)[0, 1]
            ),
            "joint_velocity_vs_observation_error": float(
                np.corrcoef(velocity_norms, observation_errors)[0, 1]
            ),
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--transitions", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=40_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)

    checkpoints = {
        "initial": args.checkpoint_dir / "ppo_seed0_initial.zip",
        "partial": args.checkpoint_dir / "ppo_seed0_partial.zip",
        "late": args.checkpoint_dir / "ppo_seed0_late.zip",
    }
    result = {
        "environment": "Reacher-v5",
        "visitation": "deterministic policy acting on stale observations",
        "seed": args.seed,
        "checkpoints": {
            name: evaluate_checkpoint(path, args.transitions, args.seed)
            for name, path in checkpoints.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: data["summary"]
                for name, data in result["checkpoints"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
