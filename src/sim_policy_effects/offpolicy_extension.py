"""Frozen SAC/Ant and DQN/Acrobot pilot-gated extension."""
import argparse,hashlib,inspect,json,subprocess,time
from pathlib import Path
import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import SAC,DQN
from stable_baselines3.common.callbacks import BaseCallback
from . import ant_sync_study as ant
from . import acrobot_policy_pilot as acr
ROOT=Path('04_experiments/main_runs/offpolicy_extension')

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(out,name,value):
    p=out/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def config(algorithm,seed):
    shared=dict(seed=seed,device='cpu',verbose=0,policy_kwargs=dict(net_arch=[256,256]))
    if algorithm=='sac':return dict(**shared,learning_rate=3e-4,buffer_size=512000,learning_starts=10000,batch_size=256,gamma=.99,tau=.005,train_freq=4,gradient_steps=1,ent_coef='auto',target_entropy='auto',target_update_interval=1,use_sde=False)
    return dict(**shared,learning_rate=.00063,buffer_size=50000,learning_starts=0,batch_size=128,gamma=.99,tau=1.,target_update_interval=250,train_freq=4,gradient_steps=-1,exploration_fraction=.12,exploration_initial_eps=1.,exploration_final_eps=.1,max_grad_norm=10.)

class Progress(BaseCallback):
    def __init__(self,out,target):super().__init__();self.out=out;self.target=target;self.start=time.monotonic()
    def _on_step(self):
        if self.num_timesteps%10000==0:
            save(self.out,'progress.json',dict(stage='training',steps=self.num_timesteps,target=self.target,elapsed_seconds=time.monotonic()-self.start))
            print(f'training {self.num_timesteps}/{self.target}',flush=True)
        return True

def eval_ant(model,changed,episodes=50,reset_seed=91000):
    env=ant.make(changed);rows=[]
    try:
        for seed in range(reset_seed,reset_seed+episodes):
            obs,_=env.reset(seed=seed);u=env.unwrapped;start=float(u.data.qpos[0]);ret=0.;h=hashlib.sha256()
            for length in range(1,1001):
                action,_=model.predict(obs,deterministic=True)
                obs,reward,term,trunc,_=env.step(action);ret+=float(reward)
                for x in (u.state_vector(),obs,action):h.update(np.asarray(x).tobytes())
                if term or trunc:break
            rows.append(dict(seed=seed,displacement=float(u.data.qpos[0])-start,length=length,success=bool(length==1000 and not term),terminated=bool(term),truncated=bool(trunc),return_value=ret,trajectory_hash=h.hexdigest()))
        return rows
    finally:env.close()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--algorithm',choices=['sac','dqn'],required=True);parser.add_argument('--seed',type=int,required=True);parser.add_argument('--treatment',choices=['original','changed'],required=True);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1)
    if args.smoke:out=Path('/tmp')/f'offpolicy-{args.algorithm}-smoke-20261210';target=256
    else:
        assert args.seed in range(6)
        if args.seed>0:
            gate=json.loads((ROOT/args.algorithm/'pilot0_original'/'results.json').read_text());assert gate['pilot_gate_passed'],'pilot gate must pass before comparisons'
        else:assert args.treatment=='original'
        out=ROOT/args.algorithm/(f'pilot0_original' if args.seed==0 else f'seed{args.seed}_{args.treatment}');target=512000 if args.algorithm=='sac' else 100000
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():raise RuntimeError('Refusing overwrite')
    cfg=config(args.algorithm,args.seed)
    if args.smoke:cfg.update(buffer_size=1000,learning_starts=32)
    env=ant.make(args.treatment=='changed') if args.algorithm=='sac' else acr.make(4 if args.treatment=='changed' else 1)
    sources=[Path(__file__),Path(inspect.getfile(ant)),Path(inspect.getfile(acr)),Path(inspect.getfile(acr.integrate)),Path(inspect.getfile(ant.AntEnv)),Path(inspect.getfile(ant.MujocoEnv)),Path(inspect.getfile(acr.AcrobotEnv)),ROOT/'protocol.md']
    if args.algorithm=='sac':sources.append(Path(env.unwrapped.fullpath))
    meta=dict(algorithm=args.algorithm,seed=args.seed,treatment=args.treatment,target=target,smoke=args.smoke,config=cfg,gymnasium=gym.__version__,mujoco=mujoco.__version__,numpy=np.__version__,torch=torch.__version__,sb3=stable_baselines3.__version__,source_revision=subprocess.check_output(['git','-C','external/gymnasium','rev-parse','HEAD'],text=True).strip(),hashes={str(p.resolve()):digest(p) for p in sources})
    save(out,'manifest.json',meta);start=time.monotonic()
    try:
        cls=SAC if args.algorithm=='sac' else DQN
        model=cls('MlpPolicy',env,**cfg);model.learn(total_timesteps=target,callback=Progress(out,target));assert model.num_timesteps==target
        assert all(torch.isfinite(t).all() for t in model.policy.parameters())
        model.save(out/'policy');model.save_replay_buffer(out/'replay_buffer.pkl')
    finally:env.close()
    save(out,'progress.json',dict(stage='evaluating',steps=target,target=target))
    loaded=cls.load(out/'policy.zip',device='cpu')
    check=ant.make(False) if args.algorithm=='sac' else acr.make(1)
    try:
        obs,_=check.reset(seed=91999)
        assert np.array_equal(model.predict(obs,deterministic=True)[0],loaded.predict(obs,deterministic=True)[0])
    finally:check.close()
    if args.smoke:
        audit=ant.probe(100,91999,loaded) if args.algorithm=='sac' else {'smoke':'model saved and reloaded'}
        save(out,'smoke.json',audit);save(out,'progress.json',dict(stage='complete',steps=target));return
    if args.algorithm=='sac':
        original=eval_ant(loaded,False);changed=eval_ant(loaded,True)
        for a,b in zip(original,changed):
            for k in ('seed','displacement','length','success','terminated','truncated','trajectory_hash'):assert a[k]==b[k],(k,a,b)
        audit=ant.probe(3000,92000,loaded)
        gate=bool(np.median([e['displacement'] for e in original])>=10 and np.mean([e['success'] for e in original])>=.5)
    else:
        original=acr.evaluate(loaded,1);changed=acr.evaluate(loaded,4)
        audit=dict(original_visited=acr.audit(loaded,original),changed_visited=acr.audit(loaded,changed))
        gate=sum(e['success'] for e in original)>=90
    save(out,'audit.json',audit)
    summary={}
    for name,episodes in [('original',original),('changed',changed)]:
        summary[name]=dict(mean_length=float(np.mean([e['length'] for e in episodes])),success_rate=float(np.mean([e['success'] for e in episodes])),mean_return=float(np.mean([e['return_value'] for e in episodes])))
        if args.algorithm=='sac':summary[name].update(mean_displacement=float(np.mean([e['displacement'] for e in episodes])),median_displacement=float(np.median([e['displacement'] for e in episodes])))
    save(out,'results.json',dict(summary=summary,original=original,changed=changed,pilot_gate_passed=bool(gate) if args.seed==0 else None,policy_sha256=digest(out/'policy.zip'),replay_sha256=digest(out/'replay_buffer.pkl'),elapsed_seconds=time.monotonic()-start))
    save(out,'progress.json',dict(stage='complete',steps=target,target=target,elapsed_seconds=time.monotonic()-start))
    print(json.dumps(dict(summary=summary,pilot_gate=gate if args.seed==0 else None)),flush=True)

if __name__=='__main__':main()
