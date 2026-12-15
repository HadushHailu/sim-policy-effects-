"""Train one PPO pilot and preserve initialization, partial, and late checkpoints."""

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


def evaluate(model: PPO, episodes: int, seed: int) -> dict[str, float]:
    env = gym.make("Reacher-v5")
    returns = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            terminated = truncated = False
            episode_return = 0.0
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                episode_return += float(reward)
            returns.append(episode_return)
    finally:
        env.close()
    values = np.asarray(returns, dtype=np.float64)
    return {
        "episodes": episodes,
        "mean_return": float(values.mean()),
        "std_return": float(values.std(ddof=1)),
        "median_return": float(np.median(values)),
        "min_return": float(values.min()),
        "max_return": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--partial-steps", type=int, default=10_240)
    parser.add_argument("--total-steps", type=int, default=102_400)
    parser.add_argument("--evaluation-episodes", type=int, default=50)
    args = parser.parse_args()
    if args.partial_steps >= args.total_steps:
        raise ValueError("partial-steps must be smaller than total-steps")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = gym.make("Reacher-v5")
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
        "seed": args.seed,
        "partial_steps_requested": args.partial_steps,
        "total_steps_requested": args.total_steps,
        "python_version": platform.python_version(),
        "gymnasium_version": gym.__version__,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "mujoco_version": mujoco.__version__,
        "stable_baselines3_version": stable_baselines3.__version__,
        "torch_version": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "checkpoints": {},
    }

    try:
        started = time.monotonic()
        initial_path = args.output_dir / "ppo_seed0_initial"
        model.save(initial_path)
        metadata["checkpoints"]["initial"] = {
            "path": str(initial_path.with_suffix(".zip")),
            "timesteps": model.num_timesteps,
            "evaluation": evaluate(model, args.evaluation_episodes, args.seed + 10_000),
        }

        model.learn(total_timesteps=args.partial_steps, reset_num_timesteps=False)
        partial_path = args.output_dir / "ppo_seed0_partial"
        model.save(partial_path)
        metadata["checkpoints"]["partial"] = {
            "path": str(partial_path.with_suffix(".zip")),
            "timesteps": model.num_timesteps,
            "evaluation": evaluate(model, args.evaluation_episodes, args.seed + 20_000),
        }

        model.learn(
            total_timesteps=args.total_steps - model.num_timesteps,
            reset_num_timesteps=False,
        )
        late_path = args.output_dir / "ppo_seed0_late"
        model.save(late_path)
        metadata["checkpoints"]["late"] = {
            "path": str(late_path.with_suffix(".zip")),
            "timesteps": model.num_timesteps,
            "evaluation": evaluate(model, args.evaluation_episodes, args.seed + 30_000),
        }
        metadata["elapsed_seconds"] = time.monotonic() - started
    finally:
        env.close()

    metadata_path = args.output_dir / "training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
