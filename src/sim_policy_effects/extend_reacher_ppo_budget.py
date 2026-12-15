"""Extend an existing PPO run and preserve budget-study checkpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import PPO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--treatment", choices=("stale", "corrected"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    env = gym.make("Reacher-v5")
    model = PPO.load(args.run_dir / "model.zip", env=env, device="cpu")
    targets = (204_800, 307_200, 512_000)
    stages = []
    try:
        for target in targets:
            started = time.monotonic()
            additional = target - model.num_timesteps
            if additional > 0:
                model.learn(total_timesteps=additional, reset_num_timesteps=False)
            checkpoint = args.run_dir / f"model_{target}"
            model.save(checkpoint)
            stages.append(
                {
                    "target": target,
                    "completed": model.num_timesteps,
                    "elapsed_seconds": time.monotonic() - started,
                    "path": str(checkpoint.with_suffix(".zip")),
                }
            )
    finally:
        env.close()
    result = {
        "treatment": args.treatment,
        "seed": args.seed,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "stages": stages,
    }
    (args.run_dir / "budget_extension.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
