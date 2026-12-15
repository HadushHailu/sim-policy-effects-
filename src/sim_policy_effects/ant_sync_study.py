"""Ant reward synchronization: isolated intervention and paired validation.

Run with external/gymnasium:src on PYTHONPATH to pin the source checkout.
"""
import argparse
import hashlib
import inspect
import json
import subprocess
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from gymnasium.envs.mujoco.ant_v5 import AntEnv
from gymnasium.envs.mujoco.mujoco_env import MujocoEnv
from stable_baselines3 import PPO


class SynchronizedAnt(AntEnv):
    def _step_mujoco_simulation(self, ctrl, n_frames):
        super()._step_mujoco_simulation(ctrl, n_frames)
        # Match proposed PR #1870 ordering; preserve forces from the step.
        mujoco.mj_kinematics(self.model, self.data)


def make(sync):
    return gym.wrappers.TimeLimit((SynchronizedAnt if sync else AntEnv)(), 1000)


def provenance():
    source = Path(inspect.getfile(AntEnv)).resolve()
    return dict(gymnasium=gym.__version__, mujoco=mujoco.__version__,
                ant_source=str(source), ant_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                base_source_sha256=hashlib.sha256(Path(inspect.getfile(MujocoEnv)).read_bytes()).hexdigest(),
                source_revision=subprocess.check_output(['git','-C',str(source.parent),'rev-parse','HEAD'],text=True).strip(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def probe(steps, seed, model=None):
    a,b=make(False),make(True)
    rng=np.random.default_rng(seed)
    rows=[]
    episode=0
    try:
        oa,_=a.reset(seed=seed); ob,_=b.reset(seed=seed)
        start_x=float(a.unwrapped.data.qpos[0])
        sums=[0.,0.]
        endpoint_errors=[]
        for t in range(steps):
            ua,ub=a.unwrapped,b.unwrapped
            before=float(ua.data.qpos[0])
            if model is None:
                action=rng.uniform(-1,1,a.action_space.shape).astype(np.float32)
            else:
                action,_=model.predict(oa,deterministic=True)
            oa,ra,ta,xa,ia=a.step(action)
            ob,rb,tb,xb,ib=b.step(action)
            true_velocity=(float(ua.data.qpos[0])-before)/ua.dt
            state_error=float(np.max(np.abs(ua.state_vector()-ub.state_vector())))
            observation_error=float(np.max(np.abs(oa-ob)))
            force_error=float(np.max(np.abs(ua.data.cfrc_ext-ub.data.cfrc_ext)))
            assert state_error==0 and observation_error==0 and force_error==0
            assert ta==tb and xa==xb
            for k in ('reward_ctrl','reward_contact','reward_survive'):
                assert ia[k]==ib[k], k
            assert abs(ib['x_velocity']-true_velocity)<1e-10
            assert abs((rb-ra)-(ib['reward_forward']-ia['reward_forward']))<1e-10
            sums[0]+=ia['reward_forward']; sums[1]+=ib['reward_forward']
            rows.append(dict(step=t,episode=episode,contacts=int(ua.data.ncon),
                             physical_velocity=true_velocity,
                             stale_velocity_error=float(ia['x_velocity']-true_velocity),
                             reward_delta=float(rb-ra),state_error=state_error,
                             observation_error=observation_error,force_error=force_error))
            if ta or xa or t==steps-1:
                displacement=float(ua.data.qpos[0])-start_x
                # Sum of velocity-reward corrections telescopes to endpoint lag.
                endpoint=float((ub.data.body(ub._main_body).xpos[0]-ua.data.body(ua._main_body).xpos[0])/ua.dt)
                assert abs((sums[1]-sums[0])-endpoint)<1e-8
                assert abs(sums[1]-displacement/ua.dt)<1e-8
                endpoint_errors.append(dict(episode=episode,forward_sum_delta=sums[1]-sums[0],endpoint_prediction=endpoint,displacement=displacement))
                episode+=1
                oa,_=a.reset(seed=seed+episode); ob,_=b.reset(seed=seed+episode)
                start_x=float(a.unwrapped.data.qpos[0]); sums=[0.,0.]
    finally:
        a.close(); b.close()
    error=np.abs([r['stale_velocity_error'] for r in rows])
    return dict(provenance=provenance(),steps=steps,seed=seed,policy='random' if model is None else 'PPO',
                summary=dict(mean_abs_velocity_error=float(np.mean(error)),max_abs_velocity_error=float(np.max(error)),
                             p95_abs_velocity_error=float(np.quantile(error,.95)),
                             episodes=episode,identical_state_observation_force_and_done=True,
                             endpoint_identity_verified=True),records=rows,episodes=endpoint_errors)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3000); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--train',action='store_true'); p.add_argument('--checkpoint',type=Path)
    args=p.parse_args(); torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    model=None
    if args.train:
        env=make(True)
        model=PPO('MlpPolicy',env,seed=args.seed,n_steps=1024,batch_size=64,n_epochs=10,
                  policy_kwargs=dict(net_arch=[64,64]),device='cpu',verbose=0)
        model.learn(total_timesteps=args.steps)
        model.save(args.output.parent/'model_512000')
        env.close()
        result=probe(10000,70000,model)
        result['training']=dict(seed=args.seed,steps=model.num_timesteps,treatment='synchronized',algorithm='PPO')
    else:
        if args.checkpoint: model=PPO.load(args.checkpoint,device='cpu')
        result=probe(args.steps,args.seed,model)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['summary'],indent=2),flush=True)


if __name__=='__main__': main()
