"""Probe Reacher's post-step kinematic consistency.

Run this module with a selected Gymnasium source tree on ``PYTHONPATH``. It
does not compare installations internally, which keeps each output tied to one
explicit simulator treatment.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np


def summarize(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def run_probe(environment: str, samples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    env = gym.make(environment, disable_env_checker=True)
    unwrapped = env.unwrapped
    env.reset(seed=seed)
    records = []

    try:
        for sample in range(samples):
            qpos = unwrapped.data.qpos.copy()
            qpos[0] = rng.uniform(-np.pi, np.pi)
            qpos[1] = rng.uniform(-2.9, 2.9)
            qpos[2:] = rng.uniform(-0.15, 0.15, size=2)
            qvel = rng.uniform(-1.0, 1.0, size=unwrapped.model.nv)
            qvel[2:] = 0.0
            unwrapped.set_state(qpos, qvel)

            action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            observation, reward, terminated, truncated, info = env.step(action)

            theta_1, theta_2 = unwrapped.data.qpos[:2]
            expected_fingertip = np.array(
                [
                    0.1 * np.cos(theta_1) + 0.11 * np.cos(theta_1 + theta_2),
                    0.1 * np.sin(theta_1) + 0.11 * np.sin(theta_1 + theta_2),
                ]
            )
            body_fingertip = unwrapped.data.body("fingertip").xpos[:2].copy()
            body_target = unwrapped.data.body("target").xpos[:2].copy()
            expected_relative = expected_fingertip - body_target
            observed_relative = np.asarray(observation[-2:], dtype=np.float64)
            reward_weight = float(getattr(unwrapped, "_reward_dist_weight", 1.0))
            expected_reward_dist = -np.linalg.norm(expected_relative) * reward_weight

            records.append(
                {
                    "sample": sample,
                    "action_norm": float(np.linalg.norm(action)),
                    "joint_velocity_norm": float(np.linalg.norm(unwrapped.data.qvel[:2])),
                    "fk_error_l2": float(np.linalg.norm(body_fingertip - expected_fingertip)),
                    "observation_relative_error_l2": float(
                        np.linalg.norm(observed_relative - expected_relative)
                    ),
                    "reward_dist_error_abs": float(
                        abs(float(info["reward_dist"]) - expected_reward_dist)
                    ),
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }
            )
    finally:
        env.close()

    metric_names = (
        "fk_error_l2",
        "observation_relative_error_l2",
        "reward_dist_error_abs",
    )
    return {
        "environment": environment,
        "samples": samples,
        "seed": seed,
        "python_version": platform.python_version(),
        "gymnasium_version": gym.__version__,
        "gymnasium_source": str(Path(gym.__file__).resolve()),
        "mujoco_version": mujoco.__version__,
        "summary": {
            name: summarize([float(record[name]) for record in records])
            for name in metric_names
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", default="Reacher-v5")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = run_probe(args.environment, args.samples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
