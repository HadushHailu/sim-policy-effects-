"""Acrobot internal RK4 refinement at unchanged control interval."""
import hashlib
import inspect
import json
import subprocess
from pathlib import Path
import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.acrobot import AcrobotEnv, rk4, wrap, bound

OUT=Path('04_experiments/pilots/acrobot_integration')
COUNTS=(1,2,4,8)

def integrate(env,state,torque,n):
    return rk4(env._dsdt,np.append(state,torque),np.linspace(0.,env.dt,n+1))

def boundary(env,raw):
    ns=raw.copy()
    ns[0]=wrap(ns[0],-np.pi,np.pi);ns[1]=wrap(ns[1],-np.pi,np.pi)
    ns[2]=bound(ns[2],-env.MAX_VEL_1,env.MAX_VEL_1)
    ns[3]=bound(ns[3],-env.MAX_VEL_2,env.MAX_VEL_2)
    return ns

def terminal(state): return bool(-np.cos(state[0])-np.cos(state[0]+state[1])>1.)
def clipped(env,raw): return bool(abs(raw[2])>env.MAX_VEL_1 or abs(raw[3])>env.MAX_VEL_2)
def errors(a,b):
    angle=np.arctan2(np.sin(a[:2]-b[:2]),np.cos(a[:2]-b[:2]))
    return float(np.linalg.norm(angle)),float(np.linalg.norm(a[2:]-b[2:]))

class RefinedAcrobot(AcrobotEnv):
    def __init__(self,substeps=4,**kwargs):
        super().__init__(**kwargs)
        if not isinstance(substeps,int) or substeps<1:raise ValueError('positive integer substeps required')
        self.substeps=substeps
    def step(self,a):
        assert self.state is not None
        torque=self.AVAIL_TORQUE[a]
        if self.torque_noise_max>0:torque+=self.np_random.uniform(-self.torque_noise_max,self.torque_noise_max)
        self.state=boundary(self,integrate(self,self.state,torque,self.substeps))
        done=self._terminal()
        if self.render_mode=='human':self.render()
        return self._get_ob(),0. if done else -1.,done,False,{}

def energy(env,s):
    q1,q2,w1,w2=s
    m1,m2,l1,c1,c2,I=env.LINK_MASS_1,env.LINK_MASS_2,env.LINK_LENGTH_1,env.LINK_COM_POS_1,env.LINK_COM_POS_2,env.LINK_MOI
    d1=m1*c1*c1+m2*(l1*l1+c2*c2+2*l1*c2*np.cos(q2))+2*I
    d2=m2*(c2*c2+l1*c2*np.cos(q2))+I
    return float(.5*d1*w1*w1+d2*w1*w2+.5*(m2*c2*c2+I)*w2*w2-(m1*c1+m2*l1)*9.8*np.cos(q1)-m2*c2*9.8*np.cos(q1+q2))

def main():
    if (OUT/'results.json').exists():raise RuntimeError('Refusing to overwrite results')
    env=AcrobotEnv();clone=RefinedAcrobot(1)
    rng=np.random.default_rng(20261209)
    samples=[];episode=0;length=0
    env.reset(seed=88000);clone.reset(seed=88000)
    for i in range(500):
        action=int(rng.integers(3));state=env.state.copy()
        samples.append(('random_rollout',state,action))
        a=env.step(action);b=clone.step(action)
        assert np.array_equal(env.state,clone.state) and np.array_equal(a[0],b[0]) and a[1:]==b[1:]
        length+=1
        if a[2] or length==500:
            episode+=1;length=0;env.reset(seed=88000+episode);clone.reset(seed=88000+episode)
    for _ in range(200):
        s=np.concatenate((rng.uniform(-np.pi,np.pi,2),rng.uniform([-env.MAX_VEL_1,-env.MAX_VEL_2],[env.MAX_VEL_1,env.MAX_VEL_2])))
        samples.append(('stress',s,int(rng.integers(3))))
    records=[]
    for i,(stratum,state,action) in enumerate(samples):
        torque=env.AVAIL_TORQUE[action]
        refraw=integrate(env,state,torque,128);ref=boundary(env,refraw)
        check=boundary(env,integrate(env,state,torque,64))
        ca,cv=errors(check,ref)
        row=dict(sample=i,stratum=stratum,state=state.tolist(),action=action,reference_state=ref.tolist(),
            reference_clipped=clipped(env,refraw),reference_angle_check=ca,reference_velocity_check=cv,variants={})
        for n in COUNTS:
            raw=integrate(env,state,torque,n);value=boundary(env,raw);ae,ve=errors(value,ref)
            row['variants'][str(n)]=dict(angle_error_rad=ae,velocity_error_rad_s=ve,
                clipped=clipped(env,raw),terminal_disagreement=terminal(value)!=terminal(ref))
        records.append(row)
        if (i+1)%100==0:print(f'transitions {i+1}/700',flush=True)
    energy_records=[];energy_checks=[]
    initial=np.random.default_rng(20261210).uniform(-.5,.5,(10,4))
    for idx,s0 in enumerate(initial):
        eps=1e-5
        grad=np.array([(energy(env,s0+np.eye(4)[j]*eps)-energy(env,s0-np.eye(4)[j]*eps))/(2*eps) for j in range(4)])
        residual=float(grad@np.asarray(env._dsdt(np.append(s0,0.)))[:4]);energy_checks.append(residual)
        assert abs(residual)<1e-6
        for n in COUNTS:
            s=s0.copy();e0=energy(env,s);trajectory=[]
            for step in range(250):
                raw=integrate(env,s,0.,n);s=boundary(env,raw)
                trajectory.append(dict(step=step+1,energy_delta_j=energy(env,s)-e0,clipped=clipped(env,raw),terminal=terminal(s)))
            energy_records.append(dict(initial_index=idx,initial_state=s0.tolist(),substeps=n,
                clipping_events=sum(r['clipped'] for r in trajectory),
                max_abs_energy_drift_j=max(abs(r['energy_delta_j']) for r in trajectory),trajectory=trajectory))
    summary={}
    for group in ('random_rollout','stress'):
        rows=[r for r in records if r['stratum']==group]
        ca=max(r['reference_angle_check'] for r in rows);cv=max(r['reference_velocity_check'] for r in rows)
        summary[group]=dict(samples=len(rows),reference_max_angle_change_rad=ca,reference_max_velocity_change_rad_s=cv,
            reference_adequate=bool(ca<1e-6 and cv<1e-6),reference_clipping_events=sum(r['reference_clipped'] for r in rows),variants={})
        for n in COUNTS:
            data=[r['variants'][str(n)] for r in rows]
            summary[group]['variants'][str(n)]={k:float(np.mean([r[k] for r in data])) for k in ('angle_error_rad','velocity_error_rad_s')}
            summary[group]['variants'][str(n)].update(terminal_disagreements=sum(r['terminal_disagreement'] for r in data),clipping_events=sum(r['clipped'] for r in data))
    energy_summary={}
    for n in COUNTS:
        rows=[r for r in energy_records if r['substeps']==n];clean=[r for r in rows if r['clipping_events']==0]
        energy_summary[str(n)]=dict(unclipped_trajectories=len(clean),clipped_trajectories=len(rows)-len(clean),
            median_max_abs_drift_j=float(np.median([r['max_abs_energy_drift_j'] for r in clean])) if clean else None,
            max_abs_drift_j=max((r['max_abs_energy_drift_j'] for r in clean),default=None))
    sources=[Path(__file__),Path(inspect.getfile(AcrobotEnv)),OUT/'protocol.md']
    result=dict(provenance=dict(gymnasium=gym.__version__,numpy=np.__version__,source_revision=subprocess.check_output(['git','-C','external/gymnasium','rev-parse','HEAD'],text=True).strip(),
        hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}),
        one_substep_upstream_identity=True,control_interval_s=env.dt,summary=summary,energy_summary=energy_summary,
        energy_derivative_checks=energy_checks,records=records,energy_records=energy_records)
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    env.close();clone.close()
    print(json.dumps(dict(transitions=summary,energy=energy_summary),indent=2),flush=True)

if __name__=='__main__':main()
