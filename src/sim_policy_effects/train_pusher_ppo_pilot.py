"""Train a corrected Pusher PPO pilot and measure contact-rich visitation."""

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
    env = gym.make("Pusher-v5")
    episode_records = []
    try:
        for episode in range(episodes):
            observation, _ = env.reset(seed=seed + episode)
            start_object = observation[17:20].copy()
            goal = observation[20:23].copy()
            start_distance = float(np.linalg.norm(start_object - goal))
            terminated = truncated = False
            reported_return = 0.0
            min_tip_object_distance = np.inf
            max_object_displacement = 0.0
            final_distance = start_distance
            proximity_steps = 0
            steps = 0
            while not (terminated or truncated):
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = env.step(action)
                tip = observation[14:17]
                obj = observation[17:20]
                goal = observation[20:23]
                tip_object = float(np.linalg.norm(tip - obj))
                min_tip_object_distance = min(min_tip_object_distance, tip_object)
                max_object_displacement = max(
                    max_object_displacement, float(np.linalg.norm(obj - start_object))
                )
                final_distance = float(np.linalg.norm(obj - goal))
                proximity_steps += int(tip_object <= 0.06)
                reported_return += float(reward)
                steps += 1
            episode_records.append(
                {
                    "reported_return": reported_return,
                    "start_object_goal_distance": start_distance,
                    "final_object_goal_distance": final_distance,
                    "task_progress": start_distance - final_distance,
                    "min_tip_object_distance": min_tip_object_distance,
                    "max_object_displacement": max_object_displacement,
                    "proximity_steps": proximity_steps,
                    "steps": steps,
                }
            )
    finally:
        env.close()

    def summary(name: str) -> dict[str, float]:
        values = np.asarray([record[name] for record in episode_records], dtype=np.float64)
        return {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p95": float(np.quantile(values, 0.95)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    return {
        "episodes": episodes,
        "reported_return": summary("reported_return"),
        "task_progress": summary("task_progress"),
        "min_tip_object_distance": summary("min_tip_object_distance"),
        "max_object_displacement": summary("max_object_displacement"),
        "proximity_step_fraction": float(
            sum(record["proximity_steps"] for record in episode_records)
            / sum(record["steps"] for record in episode_records)
        ),
        "episodes_with_5mm_object_motion": float(
            np.mean([record["max_object_displacement"] >= 0.005 for record in episode_records])
        ),
        "episode_records": episode_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--targets", type=int, nargs="+", default=[102_400, 307_200, 512_000])
    parser.add_argument("--evaluation-episodes", type=int, default=30)
    args = parser.parse_args()
    targets = sorted(set(args.targets))
    if not targets or targets[0] <= 0:
        raise ValueError("targets must contain positive cumulative step counts")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    env = gym.make("Pusher-v5")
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
            metadata["checkpoints"].append(
                {
                    "target": target,
                    "completed": model.num_timesteps,
                    "path": str(path.with_suffix(".zip").resolve()),
                    "elapsed_seconds": time.monotonic() - stage_started,
                    "evaluation": evaluate(
                        model, args.evaluation_episodes, args.seed + 10_000 + target
                    ),
                }
            )
            (args.output_dir / "training_metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )
            print(json.dumps(metadata["checkpoints"][-1], indent=2), flush=True)
    finally:
        env.close()
    metadata["elapsed_seconds"] = time.monotonic() - started
    (args.output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
