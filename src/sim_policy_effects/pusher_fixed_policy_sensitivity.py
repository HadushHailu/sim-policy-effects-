"""Measure one Pusher policy on paired stale and corrected same-state readings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO


def policy_outputs(model: PPO, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    tensor, _ = model.policy.obs_to_tensor(observation)
    with torch.no_grad():
        distribution = model.policy.get_distribution(tensor).distribution
        value = model.policy.predict_values(tensor)
    return (
        distribution.loc.cpu().numpy()[0],
        distribution.scale.cpu().numpy()[0],
        float(value.cpu().numpy().reshape(-1)[0]),
    )


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "max": float(array.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--transitions", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=40_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)

    model = PPO.load(args.checkpoint, device="cpu")
    env = gym.make("Pusher-v5")
    base = env.unwrapped
    observation, _ = env.reset(seed=args.seed)
    records = []
    episode = 0
    step = 0
    try:
        while len(records) < args.transitions:
            behavior_action, _ = model.predict(observation, deterministic=True)
            stale_observation, stale_reward, terminated, truncated, stale_info = env.step(
                behavior_action
            )
            stale_mean, stale_std, stale_value = policy_outputs(model, stale_observation)
            mujoco.mj_kinematics(base.model, base.data)
            corrected_observation = base._get_obs().copy()
            corrected_reward, corrected_info = base._get_rew(behavior_action)
            corrected_mean, corrected_std, corrected_value = policy_outputs(
                model, corrected_observation
            )
            if not np.array_equal(stale_std, corrected_std):
                raise RuntimeError("policy standard deviation changed across observations")
            variance = np.square(stale_std.astype(np.float64))
            gaussian_kl = 0.5 * np.sum(
                np.square(stale_mean.astype(np.float64) - corrected_mean.astype(np.float64))
                / variance
            )
            tip_object_distance = float(
                np.linalg.norm(corrected_observation[14:17] - corrected_observation[17:20])
            )
            records.append(
                {
                    "episode": episode,
                    "episode_step": step,
                    "near_object": float(tip_object_distance <= 0.06),
                    "tip_object_distance": tip_object_distance,
                    "tip_error_l2": float(
                        np.linalg.norm(stale_observation[14:17] - corrected_observation[14:17])
                    ),
                    "object_error_l2": float(
                        np.linalg.norm(stale_observation[17:20] - corrected_observation[17:20])
                    ),
                    "observation_error_l2": float(
                        np.linalg.norm(stale_observation - corrected_observation)
                    ),
                    "raw_action_mean_error_l2": float(np.linalg.norm(stale_mean - corrected_mean)),
                    "clipped_action_error_l2": float(
                        np.linalg.norm(
                            np.clip(stale_mean, env.action_space.low, env.action_space.high)
                            - np.clip(corrected_mean, env.action_space.low, env.action_space.high)
                        )
                    ),
                    "action_distribution_kl": float(gaussian_kl),
                    "value_error_abs": float(abs(stale_value - corrected_value)),
                    "reward_error_abs": float(abs(stale_reward - corrected_reward)),
                    "reward_corrected_minus_stale": float(corrected_reward - stale_reward),
                    "reward_near_error_abs": float(
                        abs(float(stale_info["reward_near"]) - float(corrected_info["reward_near"]))
                    ),
                    "reward_near_corrected_minus_stale": float(
                        float(corrected_info["reward_near"]) - float(stale_info["reward_near"])
                    ),
                    "reward_dist_error_abs": float(
                        abs(float(stale_info["reward_dist"]) - float(corrected_info["reward_dist"]))
                    ),
                    "reward_dist_corrected_minus_stale": float(
                        float(corrected_info["reward_dist"]) - float(stale_info["reward_dist"])
                    ),
                }
            )
            observation = stale_observation
            step += 1
            if terminated or truncated:
                episode += 1
                step = 0
                observation, _ = env.reset(seed=args.seed + episode)
    finally:
        env.close()

    metrics = tuple(records[0])[2:]
    near = [record for record in records if record["near_object"]]
    far = [record for record in records if not record["near_object"]]
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "transitions": args.transitions,
        "episodes": episode + 1,
        "seed": args.seed,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "summary": {metric: summarize([record[metric] for record in records]) for metric in metrics},
        "stratified_action_error": {
            "near_object": summarize([record["raw_action_mean_error_l2"] for record in near]),
            "far_from_object": summarize([record["raw_action_mean_error_l2"] for record in far]),
            "near_count": len(near),
            "far_count": len(far),
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"summary": result["summary"], "stratified_action_error": result["stratified_action_error"]}, indent=2))


if __name__ == "__main__":
    main()
