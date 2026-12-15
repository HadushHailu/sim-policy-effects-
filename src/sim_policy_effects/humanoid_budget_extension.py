"""Prospectively fixed checkpoint continuation for Humanoid feasibility."""
import hashlib
import inspect
import json
import subprocess
from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from .humanoid_sync_study import make, probe, HumanoidEnv, MujocoEnv
from .humanoid_policy_pilot import evaluate

OUT=Path('04_experiments/pilots/humanoid_budget_extension')
SOURCE=Path('04_experiments/pilots/humanoid_sync/policy_512000.zip')
TARGET=2048000

def save(name,value):
    dest=OUT/name; tmp=dest.with_suffix(dest.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n'); tmp.replace(dest)

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps%10240==0:
            save('progress.json',dict(status='training',steps=self.num_timesteps,target=TARGET))
            print(f'training {self.num_timesteps}/{TARGET}',flush=True)
        if self.num_timesteps%512000==0:
            self.model.save(OUT/f'recovery_{self.num_timesteps}')
        return True

def main():
    torch.set_num_threads(1)
    if (OUT/'manifest.json').exists(): raise RuntimeError('Refusing to overwrite existing run')
    previous=json.loads(SOURCE.with_name('trained_policy_results.json').read_text())
    assert digest(SOURCE)==previous['checkpoint_sha256']
    env=make(True)
    try:
        model=PPO.load(SOURCE,env=env,device='cpu',force_reset=True)
        assert model.num_timesteps==512000
        model.set_random_seed(0)
        model.verbose=0
        files=[Path(__file__),Path(inspect.getfile(HumanoidEnv)),Path(inspect.getfile(MujocoEnv)),
               Path(inspect.getfile(probe)),Path(inspect.getfile(evaluate)),Path(env.unwrapped.fullpath),OUT/'protocol.md']
        save('manifest.json',dict(start_steps=model.num_timesteps,target_steps=TARGET,
            source_checkpoint=str(SOURCE),source_checkpoint_sha256=digest(SOURCE),seed=0,
            source_revision=subprocess.check_output(['git','-C','external/gymnasium','rev-parse','HEAD'],text=True).strip(),
            gymnasium=gym.__version__,mujoco=mujoco.__version__,torch=torch.__version__,stable_baselines3=stable_baselines3.__version__,
            file_hashes={str(p.resolve()):digest(p) for p in files},
            hyperparameters=dict(n_steps=model.n_steps,batch_size=model.batch_size,n_epochs=model.n_epochs,
                gamma=model.gamma,gae_lambda=model.gae_lambda,learning_rate=model.learning_rate,
                ent_coef=model.ent_coef,vf_coef=model.vf_coef,max_grad_norm=model.max_grad_norm,
                policy_kwargs=model.policy_kwargs)))
        model.learn(total_timesteps=TARGET-model.num_timesteps,reset_num_timesteps=False,callback=Progress())
        assert model.num_timesteps==TARGET
        model.save(OUT/'policy_2048000')
    finally: env.close()
    save('progress.json',dict(status='evaluating',steps=model.num_timesteps,target=TARGET))
    original=evaluate(model,False,reset_seed=83000)
    corrected=evaluate(model,True,reset_seed=83000)
    for a,b in zip(original,corrected):
        for k in ('seed','displacement_m','length','terminated','truncated','full_horizon','trajectory_hash'):
            assert a[k]==b[k],(k,a,b)
    displacement=np.array([x['displacement_m'] for x in corrected])
    survival=sum(x['full_horizon'] for x in corrected)
    summary=dict(episodes=50,mean_displacement_m=float(displacement.mean()),median_displacement_m=float(np.median(displacement)),
        mean_episode_length=float(np.mean([x['length'] for x in corrected])),full_horizon_episodes=survival,
        full_horizon_fraction=survival/50,mean_original_return=float(np.mean([x['return_value'] for x in original])),
        mean_corrected_return=float(np.mean([x['return_value'] for x in corrected])),
        independent_trajectory_identity=True,feasibility_passed=bool(survival>=40 and np.median(displacement)>=5))
    save('evaluation.json',dict(summary=summary,original=original,corrected=corrected,checkpoint_sha256=digest(OUT/'policy_2048000.zip')))
    audit=probe(model,steps=10000,reset_seed=84000);save('trained_probe.json',audit)
    save('progress.json',dict(status='complete',steps=model.num_timesteps,target=TARGET))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
