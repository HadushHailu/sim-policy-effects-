"""Evaluate all trained policies under one selected Reacher treatment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO


def summarize(values: list[float]) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)),
        "median": float(np.median(x)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def evaluate(model_path: Path, episodes: int, base_seed: int) -> dict:
    model = PPO.load(model_path, device="cpu")
    env = gym.make("Reacher-v5")
    u = env.unwrapped
    reported_returns, physical_returns, mean_distances = [], [], []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=base_seed + episode)
            terminated = truncated = False
            reported = physical = distance_sum = 0.0
            steps = 0
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                t1, t2 = u.data.qpos[:2]
                fingertip = np.array(
                    [
                        0.1 * np.cos(t1) + 0.11 * np.cos(t1 + t2),
                        0.1 * np.sin(t1) + 0.11 * np.sin(t1 + t2),
                    ]
                )
                target = u.data.qpos[2:4]
                distance = float(np.linalg.norm(fingertip - target))
                physical_reward = (
                    -distance * float(u._reward_dist_weight)
                    - float(np.square(action).sum()) * float(u._reward_control_weight)
                )
                reported += float(reward)
                physical += physical_reward
                distance_sum += distance
                steps += 1
            reported_returns.append(reported)
            physical_returns.append(physical)
            mean_distances.append(distance_sum / steps)
    finally:
        env.close()
    return {
        "reported_return": summarize(reported_returns),
        "physical_return": summarize(physical_returns),
        "mean_distance": summarize(mean_distances),
        "episodes": [
            {
                "seed": base_seed + i,
                "reported_return": reported_returns[i],
                "physical_return": physical_returns[i],
                "mean_distance": mean_distances[i],
            }
            for i in range(episodes)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--eval-treatment", choices=("stale", "corrected"), required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=100_000)
    parser.add_argument("--checkpoint", default="model.zip")
    parser.add_argument("--training-seeds", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {}
    for train_treatment in ("stale", "corrected"):
        for seed in range(args.training_seeds):
            key = f"train_{train_treatment}_seed_{seed}"
            model_path = args.models_root / f"train_{train_treatment}" / f"seed_{seed}" / args.checkpoint
            results[key] = evaluate(model_path, args.episodes, args.base_seed)
    output = {
        "eval_treatment": args.eval_treatment,
        "episodes_per_model": args.episodes,
        "base_seed": args.base_seed,
        "checkpoint": args.checkpoint,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v["physical_return"]["mean"] for k, v in results.items()}))


if __name__ == "__main__":
    main()
