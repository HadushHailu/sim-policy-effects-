"""Frozen five-pair Ant experiment; independently execute both evaluation cells."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from sim_policy_effects.ant_sync_study import make, provenance


def save(path, data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


class Progress(BaseCallback):
    def __init__(self,path):
        super().__init__(); self.path=path; self.started=time.monotonic()
    def _on_step(self):
        if self.num_timesteps%10240==0:
            save(self.path,dict(stage='training',steps=self.num_timesteps,
                               elapsed_seconds=time.monotonic()-self.started))
        return True


def evaluate(model,sync,episodes,reset_seed):
    env=make(sync); rows=[]
    try:
        for ep in range(episodes):
            obs,_=env.reset(seed=reset_seed+ep)
            x0=float(env.unwrapped.data.qpos[0]); ret=0.; steps=0
            while True:
                action,_=model.predict(obs,deterministic=True)
                obs,r,term,trunc,_=env.step(action)
                ret+=float(r); steps+=1
                if term or trunc: break
            rows.append(dict(reset_seed=reset_seed+ep,displacement=float(env.unwrapped.data.qpos[0])-x0,
                             reported_return=ret,steps=steps,terminated=bool(term),truncated=bool(trunc)))
    finally: env.close()
    return rows


def main():
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,required=True)
    p.add_argument('--treatment',choices=['original','synchronized'],required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--steps',type=int,default=512000); p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--reset-seed',type=int,default=90000); args=p.parse_args()
    torch.set_num_threads(1); out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists(): raise RuntimeError('Completed result exists; refusing overwrite')
    config=dict(learning_rate=3e-4,n_steps=1024,batch_size=64,n_epochs=10,gamma=.99,
                gae_lambda=.95,clip_range=.2,ent_coef=0.,vf_coef=.5,max_grad_norm=.5,
                policy_kwargs=dict(net_arch=[64,64]),seed=args.seed,device='cpu',verbose=0)
    meta=dict(seed=args.seed,treatment=args.treatment,steps_requested=args.steps,
              episodes=args.episodes,reset_seed=args.reset_seed,config=config,
              provenance=provenance(),torch=torch.__version__,sb3=stable_baselines3.__version__,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/'manifest.json',meta)
    env=make(args.treatment=='synchronized'); started=time.monotonic()
    try:
        model=PPO('MlpPolicy',env,**config)
        model.learn(args.steps,callback=Progress(out/'progress.json'))
        model.save(out/'model')
        meta['completed_steps']=model.num_timesteps
    finally: env.close()
    save(out/'progress.json',dict(stage='evaluation',steps=meta['completed_steps']))
    a=evaluate(model,False,args.episodes,args.reset_seed)
    b=evaluate(model,True,args.episodes,args.reset_seed)
    for original,synchronized in zip(a,b):
        for key in ('reset_seed','displacement','steps','terminated','truncated'):
            assert original[key]==synchronized[key], (key,original,synchronized)
    meta.update(elapsed_seconds=time.monotonic()-started,
                checkpoint_sha256=hashlib.sha256((out/'model.zip').read_bytes()).hexdigest())
    save(out/'results.json',dict(manifest=meta,evaluation_original=a,evaluation_synchronized=b,
                               physical_evaluation_identity_verified=True))
    save(out/'progress.json',dict(stage='complete',steps=meta['completed_steps'],elapsed_seconds=meta['elapsed_seconds']))
    print(json.dumps(dict(seed=args.seed,treatment=args.treatment,
                         displacement_mean=float(np.mean([r['displacement'] for r in b])))),flush=True)


if __name__=='__main__': main()
