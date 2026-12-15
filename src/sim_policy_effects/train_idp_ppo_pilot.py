"""Train a PPO pilot for InvertedDoublePendulum numerical-sensitivity tests."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO


def evaluate(model: PPO, episodes: int, seed: int) -> dict:
    env = gym.make("InvertedDoublePendulum-v5")
    records = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            terminated = truncated = False
            episode_return = 0.0
            minimum_tip_height = np.inf
            steps = 0
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                minimum_tip_height = min(
                    minimum_tip_height, float(env.unwrapped.data.site_xpos[0, 2])
                )
                episode_return += float(reward)
                steps += 1
            records.append(
                {
                    "episode": episode,
                    "reset_seed": seed + episode,
                    "reported_return": episode_return,
                    "steps": steps,
                    "minimum_tip_height": minimum_tip_height,
                }
            )
    finally:
        env.close()
    returns = np.asarray([record["reported_return"] for record in records])
    lengths = np.asarray([record["steps"] for record in records])
    return {
        "episodes": episodes,
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std(ddof=1)),
        "length_mean": float(lengths.mean()),
        "survival_1000_fraction": float(np.mean(lengths == 1000)),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--targets", type=int, nargs="+", default=[102_400, 512_000])
    parser.add_argument("--evaluation-episodes", type=int, default=30)
    args = parser.parse_args()
    targets = sorted(set(args.targets))
    if not targets or targets[0] <= 0:
        raise ValueError("targets must contain positive cumulative step counts")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = gym.make("InvertedDoublePendulum-v5")
    env.reset(seed=args.seed)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [64, 64]},
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    metadata = {
        "environment": "InvertedDoublePendulum-v5",
        "seed": args.seed,
        "targets": targets,
        "python_version": platform.python_version(),
        "gymnasium_version": gym.__version__,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "mujoco_version": mujoco.__version__,
        "stable_baselines3_version": stable_baselines3.__version__,
        "torch_version": torch.__version__,
        "checkpoints": [],
    }
    started = time.monotonic()
    try:
        for target in targets:
            stage_started = time.monotonic()
            model.learn(total_timesteps=target - model.num_timesteps, reset_num_timesteps=False)
            path = args.output_dir / f"model_{target}"
            model.save(path)
            checkpoint = {
                "target": target,
                "completed": model.num_timesteps,
                "path": str(path.with_suffix(".zip").resolve()),
                "elapsed_seconds": time.monotonic() - stage_started,
                "evaluation": evaluate(
                    model, args.evaluation_episodes, args.seed + 10_000 + target
                ),
            }
            metadata["checkpoints"].append(checkpoint)
            (args.output_dir / "training_metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )
            print(json.dumps(checkpoint, indent=2), flush=True)
    finally:
        env.close()
    metadata["elapsed_seconds"] = time.monotonic() - started
    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
