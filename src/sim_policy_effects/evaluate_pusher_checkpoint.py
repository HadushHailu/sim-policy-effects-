"""Evaluate a Pusher checkpoint using physical qpos-based task metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=70_000)
    parser.add_argument("--treatment", choices=("stale", "corrected"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = PPO.load(args.checkpoint, device="cpu")
    env = gym.make("Pusher-v5")
    base = env.unwrapped
    records = []
    try:
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            start_object = base.data.qpos[-4:-2].copy()
            goal = base.data.qpos[-2:].copy()
            start_distance = float(np.linalg.norm(start_object - goal))
            reported_return = 0.0
            min_physical_distance = start_distance
            max_object_displacement = 0.0
            terminated = truncated = False
            steps = 0
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                obj = base.data.qpos[-4:-2].copy()
                goal = base.data.qpos[-2:].copy()
                distance = float(np.linalg.norm(obj - goal))
                min_physical_distance = min(min_physical_distance, distance)
                max_object_displacement = max(
                    max_object_displacement, float(np.linalg.norm(obj - start_object))
                )
                reported_return += float(reward)
                steps += 1
            final_distance = float(np.linalg.norm(base.data.qpos[-4:-2] - base.data.qpos[-2:]))
            records.append(
                {
                    "episode": episode,
                    "reset_seed": args.seed + episode,
                    "reported_return": reported_return,
                    "start_object_goal_distance": start_distance,
                    "final_object_goal_distance": final_distance,
                    "minimum_object_goal_distance": min_physical_distance,
                    "task_progress": start_distance - final_distance,
                    "max_object_displacement": max_object_displacement,
                    "steps": steps,
                }
            )
    finally:
        env.close()
    result = {
        "treatment": args.treatment,
        "checkpoint": str(args.checkpoint.resolve()),
        "episodes": args.episodes,
        "seed": args.seed,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for metric in ("reported_return", "task_progress", "final_object_goal_distance"):
        values = np.asarray([record[metric] for record in records])
        print(metric, float(values.mean()), float(values.std(ddof=1)))


if __name__ == "__main__":
    main()
