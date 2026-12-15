"""Acrobot fixed-policy integration sensitivity pilot."""
import hashlib,inspect,json,subprocess
from pathlib import Path
import gymnasium as gym
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from .acrobot_integration_audit import AcrobotEnv,RefinedAcrobot,integrate,boundary,errors,clipped,terminal
OUT=Path('04_experiments/pilots/acrobot_fixed_policy')
def save(name,value):
    p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
def make(n):return gym.wrappers.TimeLimit(AcrobotEnv() if n==1 else RefinedAcrobot(n),500)
class Progress(BaseCallback):
    def _on_step(self):
        if self.num_timesteps%10240==0:
            save('progress.json',dict(status='training',steps=self.num_timesteps,target=204800))
            print(f'training {self.num_timesteps}/204800',flush=True)
        return True

def evaluate(model,n):
    env=make(n);episodes=[]
    try:
        for seed in range(89000,89100):
            obs,_=env.reset(seed=seed);trajectory=[];total=0.
            for step in range(1,501):
                state=env.unwrapped.state.copy();action=int(model.predict(obs,deterministic=True)[0])
                obs,reward,terminated,truncated,_=env.step(action);total+=float(reward)
                trajectory.append(dict(state=state.tolist(),action=action,next_state=env.unwrapped.state.tolist()))
                if terminated or truncated:break
            episodes.append(dict(seed=seed,length=step,success=bool(terminated),truncated=bool(truncated),return_value=total,trajectory=trajectory))
        return episodes
    finally:env.close()

def audit(model,episodes):
    flat=[x for e in episodes for x in e['trajectory']]
    indices=np.linspace(0,len(flat)-1,100,dtype=int);env=AcrobotEnv();rows=[]
    try:
        for idx in indices:
            row=flat[idx];s=np.array(row['state']);torque=env.AVAIL_TORQUE[row['action']]
            refraw=integrate(env,s,torque,128);ref=boundary(env,refraw)
            check=boundary(env,integrate(env,s,torque,64));ca,cv=errors(check,ref)
            variants={};actions=[]
            for n in (1,4):
                raw=integrate(env,s,torque,n);value=boundary(env,raw);ae,ve=errors(value,ref)
                env.state=value;act=int(model.predict(env._get_ob(),deterministic=True)[0]);actions.append(act)
                variants[str(n)]=dict(angle_error_rad=ae,velocity_error_rad_s=ve,clipped=clipped(env,raw),terminal_disagreement=terminal(value)!=terminal(ref),next_action=act)
            rows.append(dict(flat_index=int(idx),state=s.tolist(),action=row['action'],reference_clipped=clipped(env,refraw),
                reference_angle_change_rad=ca,reference_velocity_change_rad_s=cv,variants=variants,next_action_disagreement=actions[0]!=actions[1]))
        ca=max(r['reference_angle_change_rad'] for r in rows);cv=max(r['reference_velocity_change_rad_s'] for r in rows)
        summary=dict(samples=len(rows),reference_max_angle_change_rad=ca,reference_max_velocity_change_rad_s=cv,reference_passed=ca<1e-6 and cv<1e-6,
            next_action_disagreements=sum(r['next_action_disagreement'] for r in rows),reference_clipping_events=sum(r['reference_clipped'] for r in rows),variants={})
        for n in ('1','4'):
            summary['variants'][n]=dict(mean_angle_error_rad=float(np.mean([r['variants'][n]['angle_error_rad'] for r in rows])),
                mean_velocity_error_rad_s=float(np.mean([r['variants'][n]['velocity_error_rad_s'] for r in rows])),
                terminal_disagreements=sum(r['variants'][n]['terminal_disagreement'] for r in rows),clipping_events=sum(r['variants'][n]['clipped'] for r in rows))
        return dict(summary=summary,records=rows)
    finally:env.close()

def main():
    if (OUT/'manifest.json').exists():raise RuntimeError('Refusing overwrite')
    torch.set_num_threads(1)
    config=dict(seed=0,n_steps=1024,batch_size=64,n_epochs=10,learning_rate=3e-4,gamma=.99,gae_lambda=.95,clip_range=.2,ent_coef=0.,vf_coef=.5,max_grad_norm=.5,policy_kwargs=dict(net_arch=[64,64]),device='cpu')
    sources=[Path(__file__),Path(inspect.getfile(integrate)),Path(inspect.getfile(AcrobotEnv)),OUT/'protocol.md']
    save('manifest.json',dict(config=config,target=204800,gymnasium=gym.__version__,numpy=np.__version__,torch=torch.__version__,stable_baselines3=stable_baselines3.__version__,
        source_revision=subprocess.check_output(['git','-C','external/gymnasium','rev-parse','HEAD'],text=True).strip(),hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    env=make(1)
    try:
        model=PPO('MlpPolicy',env,verbose=0,**config);model.learn(total_timesteps=204800,callback=Progress());assert model.num_timesteps==204800;model.save(OUT/'policy')
    finally:env.close()
    save('progress.json',dict(status='evaluating',steps=model.num_timesteps,target=204800))
    original=evaluate(model,1);refined=evaluate(model,4)
    pairs=[]
    for a,b in zip(original,refined):
        assert a['seed']==b['seed']
        common=list(zip(a['trajectory'],b['trajectory']))
        pairs.append(dict(seed=a['seed'],length_delta=b['length']-a['length'],success_delta=int(b['success'])-int(a['success']),return_delta=b['return_value']-a['return_value'],
            common_steps=len(common),action_disagreements=sum(x['action']!=y['action'] for x,y in common),
            max_common_angle_separation_rad=max(errors(np.array(x['next_state']),np.array(y['next_state']))[0] for x,y in common)))
    rng=np.random.default_rng(20261211);resamples=rng.integers(0,100,(10000,100));summary={}
    for name,episodes in [('original',original),('refined',refined)]:
        summary[name]=dict(success_rate=float(np.mean([e['success'] for e in episodes])),mean_capped_length=float(np.mean([e['length'] for e in episodes])),mean_return=float(np.mean([e['return_value'] for e in episodes])))
    summary['paired_differences']={}
    for metric in ('length_delta','success_delta','return_delta'):
        values=np.array([r[metric] for r in pairs]);summary['paired_differences'][metric]=dict(mean=float(values.mean()),conditional_reset_bootstrap_95ci=np.quantile(values[resamples].mean(axis=1),[.025,.975]).tolist())
    summary['episodes_with_action_disagreements']=sum(r['action_disagreements']>0 for r in pairs)
    numerical=dict(original_visited=audit(model,original),refined_visited=audit(model,refined))
    save('numerical_audit.json',numerical)
    save('evaluation.json',dict(summary=summary,original=original,refined=refined,pairs=pairs,checkpoint_sha256=hashlib.sha256((OUT/'policy.zip').read_bytes()).hexdigest()))
    save('progress.json',dict(status='complete',steps=model.num_timesteps,target=204800))
    print(json.dumps(summary,indent=2),flush=True)
    print(json.dumps({k:v['summary'] for k,v in numerical.items()},indent=2),flush=True)

if __name__=='__main__':main()
