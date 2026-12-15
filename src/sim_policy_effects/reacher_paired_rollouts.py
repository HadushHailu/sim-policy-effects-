"""Compare stale and corrected Reacher rollouts from matched reset states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO


def summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def run_checkpoint(model: PPO, episodes: int, seed: int) -> dict:
    stale_env = gym.make("Reacher-v5")
    corrected_env = gym.make("Reacher-v5")
    episode_records = []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            stale_obs, _ = stale_env.reset(seed=episode_seed)
            corrected_obs, _ = corrected_env.reset(seed=episode_seed)
            stale_return = corrected_return = 0.0
            step_records = []
            for step in range(50):
                stale_action, _ = model.predict(stale_obs, deterministic=True)
                corrected_action, _ = model.predict(corrected_obs, deterministic=True)
                stale_obs, stale_reward, _, stale_truncated, _ = stale_env.step(
                    stale_action
                )
                _, _, _, corrected_truncated, _ = corrected_env.step(corrected_action)
                corrected_u = corrected_env.unwrapped
                mujoco.mj_kinematics(corrected_u.model, corrected_u.data)
                corrected_obs = corrected_u._get_obs().copy()
                corrected_reward, _ = corrected_u._get_rew(corrected_action)

                stale_return += float(stale_reward)
                corrected_return += float(corrected_reward)
                stale_state = np.concatenate(
                    [stale_env.unwrapped.data.qpos, stale_env.unwrapped.data.qvel]
                )
                corrected_state = np.concatenate(
                    [corrected_u.data.qpos, corrected_u.data.qvel]
                )
                step_records.append(
                    {
                        "step": step,
                        "action_error_l2": float(
                            np.linalg.norm(stale_action - corrected_action)
                        ),
                        "physical_state_error_l2": float(
                            np.linalg.norm(stale_state - corrected_state)
                        ),
                    }
                )
                if stale_truncated or corrected_truncated:
                    break
            episode_records.append(
                {
                    "episode": episode,
                    "stale_return": stale_return,
                    "corrected_return": corrected_return,
                    "return_difference": corrected_return - stale_return,
                    "absolute_return_difference": abs(
                        corrected_return - stale_return
                    ),
                    "final_state_error_l2": step_records[-1][
                        "physical_state_error_l2"
                    ],
                    "max_state_error_l2": max(
                        row["physical_state_error_l2"] for row in step_records
                    ),
                    "max_action_error_l2": max(
                        row["action_error_l2"] for row in step_records
                    ),
                    "steps": step_records,
                }
            )
    finally:
        stale_env.close()
        corrected_env.close()

    metrics = (
        "return_difference",
        "absolute_return_difference",
        "final_state_error_l2",
        "max_state_error_l2",
        "max_action_error_l2",
    )
    return {
        "episodes": episodes,
        "summary": {
            metric: summary([row[metric] for row in episode_records])
            for metric in metrics
        },
        "records": episode_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=50_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoints = {
        name: args.checkpoint_dir / f"ppo_seed0_{name}.zip"
        for name in ("initial", "partial", "late")
    }
    result = {
        "environment": "Reacher-v5",
        "seed": args.seed,
        "checkpoints": {
            name: run_checkpoint(PPO.load(path, device="cpu"), args.episodes, args.seed)
            for name, path in checkpoints.items()
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v["summary"] for k, v in result["checkpoints"].items()}, indent=2))


if __name__ == "__main__":
    main()
