"""Paired Humanoid kinematics audit; see saved pilot protocol."""
import hashlib
import inspect
import json
import subprocess
from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.envs.mujoco.humanoid_v5 import HumanoidEnv, mass_center
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv

class SynchronizedHumanoid(HumanoidEnv):
    def _step_mujoco_simulation(self, ctrl, n_frames):
        super()._step_mujoco_simulation(ctrl, n_frames)
        mujoco.mj_kinematics(self.model, self.data)

def make(sync):
    return gym.wrappers.TimeLimit((SynchronizedHumanoid if sync else HumanoidEnv)(), 1000)

def probe(policy=None, steps=3000, reset_seed=80000):
    a, b = make(False), make(True)
    rng = np.random.default_rng(20261209)
    scratch = mujoco.MjData(a.unwrapped.model)
    rows = []
    episode = 0
    def reference(env):
        mujoco.mj_copyData(scratch, env.model, env.data)
        mujoco.mj_kinematics(env.model, scratch)
        return mass_center(env.model, scratch).copy()
    try:
        oa, _ = a.reset(seed=reset_seed); b.reset(seed=reset_seed)
        for step in range(steps):
            ua, ub = a.unwrapped, b.unwrapped
            before = reference(ua)
            if policy is None:
                action = rng.uniform(a.action_space.low, a.action_space.high).astype(np.float32)
            else:
                action, _ = policy.predict(oa, deterministic=True)
            oa, ra, ta, xa, ia = a.step(action)
            ob, rb, tb, xb, ib = b.step(action)
            velocity = (reference(ua) - before) / ua.dt
            assert np.array_equal(ua.state_vector(), ub.state_vector())
            assert np.array_equal(oa, ob)
            for field in ('cfrc_ext', 'qfrc_actuator', 'cinert', 'cvel'):
                assert np.array_equal(getattr(ua.data, field), getattr(ub.data, field)), field
            assert (ta, xa) == (tb, xb)
            for field in ('reward_ctrl', 'reward_contact', 'reward_survive'):
                assert ia[field] == ib[field], field
            assert abs(ib['x_velocity'] - velocity[0]) < 1e-10
            assert abs((rb-ra)-(ib['reward_forward']-ia['reward_forward'])) < 1e-10
            # Only the scratch data receives the broader recomputation.
            mujoco.mj_forward(ua.model, scratch)
            rows.append(dict(step=step, episode=episode, contacts=int(ua.data.ncon),
                stale_velocity_error=float(ia['x_velocity']-velocity[0]),
                reward_delta=float(rb-ra),
                cinert_refresh_max=float(np.max(np.abs(ua.data.cinert[1:]-scratch.cinert[1:]))),
                cvel_refresh_max=float(np.max(np.abs(ua.data.cvel[1:]-scratch.cvel[1:])))))
            if ta or xa:
                episode += 1
                oa, _ = a.reset(seed=reset_seed+episode); b.reset(seed=reset_seed+episode)
        source = Path(inspect.getfile(HumanoidEnv)).resolve()
        hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  (source, Path(inspect.getfile(MujocoEnv)).resolve(), Path(__file__).resolve())}
        errors = np.abs([r['stale_velocity_error'] for r in rows])
        return dict(provenance=dict(gymnasium=gym.__version__, mujoco=mujoco.__version__,
                    source_revision=subprocess.check_output(['git','-C',str(source.parent),'rev-parse','HEAD'],text=True).strip(), hashes=hashes),
                    summary=dict(policy='random' if policy is None else 'PPO', reset_seed=reset_seed, steps=len(rows), completed_episodes=episode,
                    mean_abs_velocity_error=float(errors.mean()), max_abs_velocity_error=float(errors.max()),
                    p95_abs_velocity_error=float(np.quantile(errors,.95)),
                    max_cinert_refresh_difference=max(r['cinert_refresh_max'] for r in rows),
                    max_cvel_refresh_difference=max(r['cvel_refresh_max'] for r in rows),
                    identical_state_observation_forces_and_done=True,
                    synchronized_velocity_matches_reference=True), records=rows)
    finally:
        a.close(); b.close()

if __name__ == '__main__':
    result = probe()
    output = Path('04_experiments/pilots/humanoid_sync/random_probe.json')
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result['summary'], indent=2))
