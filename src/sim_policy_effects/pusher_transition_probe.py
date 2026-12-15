"""Measure Pusher observation and reward errors against current-qpos kinematics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


def summarize(x: list[float]) -> dict[str, float]:
    a = np.asarray(x)
    return {
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.quantile(a, 0.95)),
        "max": float(a.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transitions", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    env = gym.make("Pusher-v5", disable_env_checker=True)
    u = env.unwrapped
    reference = mujoco.MjData(u.model)
    env.action_space.seed(args.seed)
    obs, _ = env.reset(seed=args.seed)
    records = []
    try:
        for index in range(args.transitions):
            action = env.action_space.sample()
            obs, reward, _, truncated, info = env.step(action)
            reference.qpos[:] = u.data.qpos
            mujoco.mj_kinematics(u.model, reference)
            tip = reference.body("tips_arm").xpos.copy()
            obj = reference.body("object").xpos.copy()
            goal = reference.body("goal").xpos.copy()
            reward_near = -u._reward_near_weight * np.linalg.norm(obj - tip)
            reward_dist = -u._reward_dist_weight * np.linalg.norm(obj - goal)
            reward_ctrl = -u._reward_control_weight * np.square(action).sum()
            expected_reward = reward_near + reward_dist + reward_ctrl
            records.append(
                {
                    "tip_error_l2": float(np.linalg.norm(obs[14:17] - tip)),
                    "object_error_l2": float(np.linalg.norm(obs[17:20] - obj)),
                    "body_observation_error_l2": float(
                        np.linalg.norm(obs[14:23] - np.concatenate([tip, obj, goal]))
                    ),
                    "reward_near_error_abs": float(abs(info["reward_near"] - reward_near)),
                    "reward_dist_error_abs": float(abs(info["reward_dist"] - reward_dist)),
                    "total_reward_error_abs": float(abs(reward - expected_reward)),
                }
            )
            if truncated:
                obs, _ = env.reset(seed=args.seed + index + 1)
    finally:
        env.close()
    metrics = records[0].keys()
    result = {
        "transitions": args.transitions,
        "seed": args.seed,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "mujoco_version": mujoco.__version__,
        "summary": {
            metric: summarize([row[metric] for row in records]) for metric in metrics
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
