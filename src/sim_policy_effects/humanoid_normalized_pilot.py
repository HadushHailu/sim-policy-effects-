"""Normalized PPO feasibility pilot, using frozen transforms for raw evaluation."""
import argparse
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
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from .humanoid_sync_study import make, probe, HumanoidEnv, MujocoEnv
from .humanoid_policy_pilot import evaluate

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(out,name,value):
    p=out/name;tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)

def stats_hash(norm):
    h=hashlib.sha256()
    for rms in (norm.obs_rms,norm.ret_rms):
        for value in (rms.mean,rms.var,rms.count): h.update(np.asarray(value).tobytes())
    return h.hexdigest()

class FrozenPolicy:
    def __init__(self,model,norm):
        assert not norm.training
        self.model,self.norm=model,norm
    def predict(self,obs,deterministic=True):
        return self.model.predict(self.norm.normalize_obs(obs),deterministic=deterministic)

class Progress(BaseCallback):
    def __init__(self,out,target):
        super().__init__(); self.out,self.target=out,target
    def _on_step(self):
        if self.num_timesteps%10240==0:
            save(self.out,'progress.json',dict(status='training',steps=self.num_timesteps,target=self.target))
            print(f'training {self.num_timesteps}/{self.target}',flush=True)
        if self.num_timesteps%512000==0:
            self.model.save(self.out/f'recovery_{self.num_timesteps}')
            self.training_env.save(self.out/f'recovery_normalization_{self.num_timesteps}.pkl')
        return True

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    out=Path('/tmp/humanoid-normalized-smoke-20261209') if args.smoke else Path('04_experiments/pilots/humanoid_normalized')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists(): raise RuntimeError('Refusing to overwrite run')
    target=512 if args.smoke else 2048000
    seed=99 if args.smoke else 0
    torch.set_num_threads(1)
    norm=VecNormalize(DummyVecEnv([lambda:make(True)]),norm_obs=True,norm_reward=True,
                      clip_obs=10.,clip_reward=10.,gamma=.95,epsilon=1e-8)
    config=dict(seed=seed,n_steps=512,batch_size=256,n_epochs=5,gamma=.95,learning_rate=3.56987e-5,
        ent_coef=.00238306,clip_range=.3,gae_lambda=.9,max_grad_norm=2.,vf_coef=.431892,
        policy_kwargs=dict(log_std_init=-2,ortho_init=False,activation_fn=torch.nn.ReLU,
                           net_arch=dict(pi=[256,256],vf=[256,256])),device='cpu',use_sde=False)
    files=[Path(__file__),Path(inspect.getfile(probe)),Path(inspect.getfile(evaluate)),Path(inspect.getfile(HumanoidEnv)),
           Path(inspect.getfile(MujocoEnv)),Path(norm.venv.envs[0].unwrapped.fullpath)]
    if not args.smoke: files.append(out/'protocol.md')
    manifest=dict(smoke=args.smoke,seed=seed,target=target,config={**config,'policy_kwargs':{**config['policy_kwargs'],'activation_fn':'torch.nn.ReLU'}},
        gymnasium=gym.__version__,mujoco=mujoco.__version__,torch=torch.__version__,stable_baselines3=stable_baselines3.__version__,
        source_revision=subprocess.check_output(['git','-C','external/gymnasium','rev-parse','HEAD'],text=True).strip(),
        file_hashes={str(p.resolve()):digest(p) for p in files},
        normalization=dict(norm_obs=True,norm_reward=True,clip_obs=10.,clip_reward=10.,gamma=.95,epsilon=1e-8))
    save(out,'manifest.json',manifest)
    loaded_norm=None
    try:
        model=PPO('MlpPolicy',norm,verbose=0,**config)
        model.learn(total_timesteps=target,callback=Progress(out,target))
        assert model.num_timesteps==target
        model.save(out/'policy');norm.save(out/'normalization.pkl')
        save(out,'progress.json',dict(status='evaluating',steps=target,target=target))
        norm.training=False;norm.norm_reward=False
        loaded_norm=VecNormalize.load(out/'normalization.pkl',DummyVecEnv([lambda:make(True)]))
        loaded_norm.training=False;loaded_norm.norm_reward=False
        loaded=PPO.load(out/'policy.zip',device='cpu')
        adapter=FrozenPolicy(loaded,loaded_norm)
        stats_before=stats_hash(loaded_norm)
        assert stats_before==stats_hash(norm)
        check_env=make(True)
        try:
            obs,_=check_env.reset(seed=85000)
            for _ in range(32):
                x,_=FrozenPolicy(model,norm).predict(obs);y,_=adapter.predict(obs)
                assert np.array_equal(x,y)
                obs,_,term,trunc,_=check_env.step(x)
                if term or trunc:obs,_=check_env.reset(seed=85001)
        finally:check_env.close()
        if args.smoke:
            result=probe(adapter,steps=100,reset_seed=87000)
            assert stats_before==stats_hash(loaded_norm)
            save(out,'smoke_result.json',dict(summary=result['summary'],reload_actions_identical=True,normalization_frozen=True))
        else:
            original=evaluate(adapter,False,reset_seed=85000);corrected=evaluate(adapter,True,reset_seed=85000)
            for a,b in zip(original,corrected):
                for k in ('seed','displacement_m','length','terminated','truncated','full_horizon','trajectory_hash'):assert a[k]==b[k],k
            displacement=[r['displacement_m'] for r in corrected];survival=sum(r['full_horizon'] for r in corrected)
            summary=dict(episodes=50,mean_displacement_m=float(np.mean(displacement)),median_displacement_m=float(np.median(displacement)),
                mean_episode_length=float(np.mean([r['length'] for r in corrected])),full_horizon_episodes=survival,full_horizon_fraction=survival/50,
                mean_original_raw_return=float(np.mean([r['return_value'] for r in original])),
                mean_corrected_raw_return=float(np.mean([r['return_value'] for r in corrected])),
                feasibility_passed=bool(survival>=40 and np.median(displacement)>=5),independent_trajectory_identity=True)
            audit=probe(adapter,steps=10000,reset_seed=86000);save(out,'trained_probe.json',audit)
            assert stats_before==stats_hash(loaded_norm)
            save(out,'evaluation.json',dict(summary=summary,original=original,corrected=corrected,
                checkpoint_sha256=digest(out/'policy.zip'),normalization_sha256=digest(out/'normalization.pkl'),
                reload_actions_identical=True,normalization_statistics_unchanged=True,statistics_hash=stats_before))
            print(json.dumps(summary,indent=2),flush=True)
        save(out,'progress.json',dict(status='complete',steps=target,target=target))
    finally:
        norm.close()
        if loaded_norm is not None:loaded_norm.close()

if __name__=='__main__': main()
