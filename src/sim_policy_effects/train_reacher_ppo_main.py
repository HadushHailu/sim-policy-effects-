"""Train one version-labelled Reacher PPO run for the 2x2 study."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import stable_baselines3
import torch
from stable_baselines3 import PPO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--treatment", choices=("stale", "corrected"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--timesteps", type=int, default=102_400)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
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
    started = time.monotonic()
    try:
        model.learn(total_timesteps=args.timesteps)
        model.save(args.output_dir / "model")
    finally:
        env.close()
    metadata = {
        "treatment": args.treatment,
        "seed": args.seed,
        "timesteps_requested": args.timesteps,
        "timesteps_completed": model.num_timesteps,
        "elapsed_seconds": time.monotonic() - started,
        "python_version": platform.python_version(),
        "gymnasium_version": gym.__version__,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "mujoco_version": mujoco.__version__,
        "stable_baselines3_version": stable_baselines3.__version__,
        "torch_version": torch.__version__,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
