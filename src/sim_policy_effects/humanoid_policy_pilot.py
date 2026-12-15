"""Fixed-budget feasibility pilot, not a comparative training experiment."""
import hashlib
import json
from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from .humanoid_sync_study import make, probe, mass_center

OUT = Path('04_experiments/pilots/humanoid_sync')
def save(name, value):
    p=OUT/name
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n'); tmp.replace(p)

class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps % 10240 == 0:
            save('training_progress.json',dict(status='training',steps=self.num_timesteps,target=512000))
            print(f'training {self.num_timesteps}/512000',flush=True)
        return True

def evaluate(model,sync,reset_seed=82000):
    env=make(sync); u=env.unwrapped
    scratch=mujoco.MjData(u.model)
    episodes=[]
    def com():
        mujoco.mj_copyData(scratch,u.model,u.data)
        mujoco.mj_kinematics(u.model,scratch)
        return float(mass_center(u.model,scratch)[0])
    try:
        for seed in range(reset_seed,reset_seed+50):
            obs,_=env.reset(seed=seed); start=com(); total=0.; digest=hashlib.sha256()
            for length in range(1,1001):
                action,_=model.predict(obs,deterministic=True)
                obs,reward,terminated,truncated,_=env.step(action)
                total+=float(reward)
                digest.update(u.state_vector().tobytes()); digest.update(obs.tobytes()); digest.update(action.tobytes())
                if terminated or truncated: break
            episodes.append(dict(seed=seed,displacement_m=com()-start,length=length,
                    terminated=bool(terminated),truncated=bool(truncated),return_value=total,
                    full_horizon=bool(length==1000 and not terminated),trajectory_hash=digest.hexdigest()))
        return episodes
    finally: env.close()

def main():
    torch.set_num_threads(1)
    if (OUT/'trained_policy_results.json').exists() or (OUT/'policy_512000.zip').exists():
        raise RuntimeError('Pilot artifacts already exist; refusing overwrite')
    config=dict(seed=0,n_steps=1024,batch_size=64,n_epochs=10,learning_rate=3e-4,
        gamma=.99,gae_lambda=.95,clip_range=.2,ent_coef=0.,vf_coef=.5,max_grad_norm=.5,
        policy_kwargs=dict(net_arch=[64,64]),device='cpu')
    save('training_manifest.json',dict(config=config,budget=512000,
        gymnasium=gym.__version__,mujoco=mujoco.__version__,torch=torch.__version__,
        stable_baselines3=stable_baselines3.__version__,
        scripts={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path(__file__).with_name('humanoid_sync_study.py'))}))
    env=make(True)
    try:
        model=PPO('MlpPolicy',env,verbose=0,**config)
        model.learn(total_timesteps=512000,callback=Progress())
        model.save(OUT/'policy_512000')
    finally: env.close()
    save('training_progress.json',dict(status='probing',steps=model.num_timesteps))
    result=probe(model,steps=10000,reset_seed=81000)
    save('trained_probe.json',result)
    original=evaluate(model,False); corrected=evaluate(model,True)
    for a,b in zip(original,corrected):
        for key in ('seed','displacement_m','length','terminated','truncated','full_horizon','trajectory_hash'):
            assert a[key]==b[key], (key,a,b)
    summary=dict(mean_displacement_m=float(np.mean([r['displacement_m'] for r in corrected])),
        mean_episode_length=float(np.mean([r['length'] for r in corrected])),
        full_horizon_fraction=float(np.mean([r['full_horizon'] for r in corrected])),
        mean_original_return=float(np.mean([r['return_value'] for r in original])),
        mean_corrected_return=float(np.mean([r['return_value'] for r in corrected])),
        independent_evaluation_trajectory_identity=True)
    save('trained_policy_results.json',dict(training_steps=model.num_timesteps,
        checkpoint_sha256=hashlib.sha256((OUT/'policy_512000.zip').read_bytes()).hexdigest(),
        probe_summary=result['summary'],evaluation_summary=summary,
        original_evaluation=original,corrected_evaluation=corrected))
    save('training_progress.json',dict(status='complete',steps=model.num_timesteps))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
