"""Record continuous-training histories and evaluate checkpoints in separate processes."""
from pathlib import Path
import argparse, hashlib, inspect, json, os, shutil, time
from datetime import datetime, timezone
import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3 as sb3
import torch
from stable_baselines3 import PPO, SAC, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from . import ant_sync_study as ant
from . import acrobot_policy_pilot as acrobot
from .offpolicy_extension import config as offpolicy_config

ROOT = Path(os.environ.get('SIM_POLICY_ROOT', Path(__file__).resolve().parents[2]))
BASE = ROOT/'04_experiments/main_runs/learning_curves'
STUDIES = {
    'reacher_ppo': dict(env='reacher', algorithm='ppo', target=512000, interval=25600, seeds=list(range(5)), reset=220000),
    'pusher_ppo': dict(env='pusher', algorithm='ppo', target=512000, interval=25600, seeds=list(range(10)), reset=230000),
    'ant_ppo': dict(env='ant', algorithm='ppo', target=512000, interval=25600, seeds=list(range(1,6)), reset=240000),
    'ant_sac': dict(env='ant', algorithm='sac', target=512000, interval=25600, seeds=list(range(1,6)), reset=240000),
    'acrobot_ppo': dict(env='acrobot', algorithm='ppo', target=204800, interval=10240, seeds=list(range(1,6)), reset=250000),
    'acrobot_dqn': dict(env='acrobot', algorithm='dqn', target=100000, interval=5000, seeds=list(range(1,6)), reset=250000),
}

def now(): return datetime.now(timezone.utc).isoformat()
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n'); tmp.replace(path)
def space_guard(path, extra=0):
    free=shutil.disk_usage(path).free
    if free < 3*2**30+extra: raise RuntimeError(f'Disk reserve reached: {free/2**30:.2f} GiB free')
def expected_source(study, treatment):
    e=STUDIES[study]['env']
    return ROOT/('external/worktrees/'+e+'-'+('stale' if treatment=='original' else 'corrected') if e in ['reacher','pusher'] else 'external/gymnasium')
def verify_source(study,treatment):
    assert Path(gym.__file__).resolve().is_relative_to(expected_source(study,treatment)), str(gym.__file__)
def make_env(study,treatment):
    e=STUDIES[study]['env']
    if e=='ant': return ant.make(treatment=='changed')
    if e=='acrobot': return acrobot.make(4 if treatment=='changed' else 1)
    return gym.make(e.capitalize()+'-v5')
def config(study,seed,smoke=False):
    algo=STUDIES[study]['algorithm']
    if algo!='ppo':
        cfg=offpolicy_config(algo,seed)
        if smoke: cfg.update(buffer_size=1000,learning_starts=32)
        return cfg
    return dict(seed=seed,n_steps=1024,batch_size=64,n_epochs=10,learning_rate=3e-4,
        gamma=.99,gae_lambda=.95,clip_range=.2,ent_coef=0.,vf_coef=.5,max_grad_norm=.5,
        policy_kwargs=dict(net_arch=[64,64]),device='cpu',verbose=0)
def provenance(env):
    paths={Path(__file__),Path(inspect.getfile(type(env.unwrapped))),Path(inspect.getfile(ant)),
           Path(inspect.getfile(acrobot)),Path(inspect.getfile(acrobot.integrate)),
           Path(inspect.getfile(offpolicy_config)),Path(gym.__file__),BASE/'protocol.md'}
    for cls in type(env.unwrapped).__mro__:
        try: paths.add(Path(inspect.getfile(cls)))
        except (TypeError,OSError): pass
    if hasattr(env.unwrapped,'fullpath'): paths.add(Path(env.unwrapped.fullpath))
    return dict(gymnasium=gym.__version__,gymnasium_source=str(Path(gym.__file__).resolve()),
        mujoco=mujoco.__version__,torch=torch.__version__,sb3=sb3.__version__,numpy=np.__version__,
        hashes={str(p.resolve()):digest(p) for p in paths if p.is_file()})

class History:
    def __init__(self,out,target,interval):
        self.out=Path(out); self.target=target; self.interval=interval; self.started=time.monotonic()
        self.index=[]; self.updates=0
        self.handle=(self.out/'updates.jsonl').open('x')
    def checkpoint(self,model):
        space_guard(self.out)
        step=model.num_timesteps
        path=self.out/f'checkpoint_{step:07d}.zip'
        assert not path.exists()
        model.save(path)
        self.index.append(dict(step=step,path=path.name,sha256=digest(path),updates=self.updates))
        self.handle.flush()
        save(self.out/'checkpoints.json',self.index)
        save(self.out/'progress.json',dict(stage='training',step=step,target=self.target,
            checkpoints=len(self.index),elapsed_seconds=time.monotonic()-self.started,updated=now()))
        print(f'Checkpoint {step}/{self.target}',flush=True)
    def after_update(self,model):
        self.updates+=1
        metrics={k:float(v) for k,v in model.logger.name_to_value.items()
                 if k.startswith('train/') and np.isscalar(v) and np.isfinite(v)}
        self.handle.write(json.dumps(dict(step=model.num_timesteps,update_call=self.updates,
            elapsed_seconds=time.monotonic()-self.started,metrics=metrics),allow_nan=False)+'\n')
        if model.num_timesteps%self.interval==0: self.checkpoint(model)

class RecordedMixin:
    history=None
    def train(self,*args,**kwargs):
        result=super().train(*args,**kwargs)
        if self.history is not None: self.history.after_update(self)
        return result
    def _excluded_save_params(self): return super()._excluded_save_params()+['history']
class RecordedPPO(RecordedMixin,PPO): pass
class RecordedSAC(RecordedMixin,SAC): pass
class RecordedDQN(RecordedMixin,DQN): pass
RECORDED=dict(ppo=RecordedPPO,sac=RecordedSAC,dqn=RecordedDQN)
PLAIN=dict(ppo=PPO,sac=SAC,dqn=DQN)

def train(args):
    verify_source(args.study,args.treatment)
    spec=STUDIES[args.study]; target=spec['target']; interval=spec['interval']
    if args.smoke: target,interval=(2048,1024) if spec['algorithm']=='ppo' else (128,64)
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists(): raise RuntimeError('Refusing to overwrite an existing training run')
    space_guard(out)
    env=Monitor(make_env(args.study,args.treatment),filename=str(out/'episodes.monitor.csv'))
    cfg=config(args.study,args.seed,args.smoke)
    meta=dict(study=args.study,treatment=args.treatment,seed=args.seed,target=target,interval=interval,
        smoke=args.smoke,config=cfg,started=now(),provenance=provenance(env),
        design='Continuous rerun; never pooled with earlier seeds as new independent replicates')
    save(out/'manifest.json',meta)
    model=RECORDED[spec['algorithm']]('MlpPolicy',env,**cfg)
    model.set_logger(configure(str(out/'logger'),['csv']))
    history=History(out,target,interval); model.history=history
    try:
        history.checkpoint(model)
        # Single learn call preserves exploration/progress schedules and uninterrupted RNG.
        model.learn(total_timesteps=target,log_interval=1)
        assert model.num_timesteps==target
        assert [x['step'] for x in history.index]==list(range(0,target+1,interval))
        assert all(torch.isfinite(p).all() for p in model.policy.parameters())
        # Explicit final dump includes the last PPO update, normally logged one rollout later.
        model.logger.dump(step=target)
        if spec['algorithm']!='ppo' and not args.smoke:
            extra=900*2**20 if spec['algorithm']=='sac' else 5*2**20
            space_guard(out,extra)
            model.save_replay_buffer(out/'final_replay_buffer.pkl')
        save(out/'training_complete.json',dict(step=target,checkpoints=len(history.index),
            elapsed_seconds=time.monotonic()-history.started,finished=now(),
            replay_buffer_sha256=digest(out/'final_replay_buffer.pkl') if (out/'final_replay_buffer.pkl').exists() else None))
    finally:
        history.handle.close(); env.close(); model.logger.close()

def evaluate_policy(model,study,treatment,episodes,reset):
    env=make_env(study,treatment); e=STUDIES[study]['env']; rows=[]
    try:
        for seed in range(reset,reset+episodes):
            obs,_=env.reset(seed=seed); u=env.unwrapped
            if e=='ant': start=float(u.data.qpos[0])
            if e=='pusher': start=float(np.linalg.norm(u.data.qpos[-4:-2]-u.data.qpos[-2:]))
            total=physical=0.; h=hashlib.sha256(); length=0
            while True:
                action,_=model.predict(obs,deterministic=True)
                obs,reward,term,trunc,_=env.step(action); total+=float(reward); length+=1
                state=u.state if e=='acrobot' else u.state_vector()
                for value in [state,obs,action]: h.update(np.asarray(value).tobytes())
                if e=='reacher':
                    t1,t2=u.data.qpos[:2]
                    tip=np.array([.1*np.cos(t1)+.11*np.cos(t1+t2),.1*np.sin(t1)+.11*np.sin(t1+t2)])
                    distance=float(np.linalg.norm(tip-u.data.qpos[2:4]))
                    physical+=-distance*float(u._reward_dist_weight)-float(np.square(action).sum())*float(u._reward_control_weight)
                if term or trunc: break
            row=dict(seed=seed,reported_return=total,length=length,terminated=bool(term),truncated=bool(trunc),trajectory_hash=h.hexdigest())
            if e=='reacher': row['physical_return']=physical
            if e=='pusher': row['task_progress']=start-float(np.linalg.norm(u.data.qpos[-4:-2]-u.data.qpos[-2:]))
            if e=='ant': row.update(displacement=float(u.data.qpos[0])-start,success=bool(length==1000 and not term))
            if e=='acrobot': row['success']=bool(term)
            rows.append(row)
    finally: env.close()
    metrics=['reported_return','length']+dict(reacher=['physical_return'],pusher=['task_progress'],ant=['displacement','success'],acrobot=['success'])[e]
    return dict(summary={k:float(np.mean([r[k] for r in rows])) for k in metrics},episodes=rows)

def evaluate(args):
    verify_source(args.study,args.treatment)
    out=args.output; meta=json.loads((out/'manifest.json').read_text())
    assert (out/'training_complete.json').exists()
    index=json.loads((out/'checkpoints.json').read_text()); spec=STUDIES[args.study]
    folder=out/('eval_'+args.treatment); folder.mkdir(exist_ok=True)
    env=make_env(args.study,args.treatment); prov=provenance(env); env.close()
    for item in index:
        path=out/item['path']; assert digest(path)==item['sha256']
        dest=folder/f"step_{item['step']:07d}.json"
        if dest.exists():
            d=json.loads(dest.read_text())
            assert d['checkpoint_sha256']==item['sha256'] and len(d['episodes'])==args.episodes
            continue
        space_guard(out)
        model=PLAIN[spec['algorithm']].load(path,device='cpu')
        data=evaluate_policy(model,args.study,args.treatment,args.episodes,spec['reset'])
        data.update(step=item['step'],study=args.study,training_seed=meta['seed'],training_treatment=meta['treatment'],
            evaluation_treatment=args.treatment,checkpoint_sha256=item['sha256'],provenance=prov)
        save(dest,data)
        save(out/'progress.json',dict(stage='evaluation',evaluation_treatment=args.treatment,
            step=item['step'],target=meta['target'],episodes=args.episodes,updated=now()))
        print(f"Evaluation {args.treatment}: {item['step']}",flush=True)

def validate(out,study):
    index=json.loads((out/'checkpoints.json').read_text()); identity=True
    for item in index:
        pair=[json.loads((out/f'eval_{t}'/f"step_{item['step']:07d}.json").read_text()) for t in ['original','changed']]
        assert [r['seed'] for r in pair[0]['episodes']]==[r['seed'] for r in pair[1]['episodes']]
        if STUDIES[study]['env']=='ant':
            for a,b in zip(pair[0]['episodes'],pair[1]['episodes']):
                for k in ['seed','length','terminated','truncated','displacement','success','trajectory_hash']:
                    assert a[k]==b[k],(item['step'],k,a,b)
    save(out/'complete.json',dict(finished=now(),checkpoints=len(index),
        ant_cross_version_physical_identity=True if STUDIES[study]['env']=='ant' else None))
    save(out/'progress.json',dict(stage='complete',updated=now()))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','evaluate','validate'])
    p.add_argument('--study',choices=STUDIES,required=True);p.add_argument('--treatment',choices=['original','changed'],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=50);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    torch.set_num_threads(1)
    if args.mode=='train':train(args)
    elif args.mode=='evaluate':evaluate(args)
    else:validate(args.output,args.study)
if __name__=='__main__': main()
