"""Plot completed, matched cohorts only. Uses saved observations, never interpolated data."""
from pathlib import Path
import os,json,csv,hashlib
os.environ.setdefault('MPLCONFIGDIR','/tmp/sim-policy-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(os.environ['SIM_POLICY_ROOT']);BASE=ROOT/'04_experiments/main_runs/learning_curves'
OUT=ROOT/'07_results/figures/learning_curves';OUT.mkdir(parents=True,exist_ok=True)
plan=json.loads((BASE/'queue_plan.json').read_text());studies=plan['studies']
BLUE,ORANGE='#24658A','#BE5A2A'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
 'axes.titleweight':'bold','axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'pdf.fonttype':42,'svg.fonttype':'none'})
metrics={'reacher':'physical_return','pusher':'task_progress','ant':'displacement','acrobot':'length'}
ylabels={'reacher':'Physical return (higher is better)','pusher':'Object progress (mm)','ant':'Displacement (m)','acrobot':'Capped episode length'}
sources={};all_data={}
def read(p):
    raw=p.read_bytes();sources[str(p.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
for study,spec in studies.items():
    all_data[study]={}
    for treatment in ['original','changed']:
        values=[]
        for seed in spec['seeds']:
            folder=BASE/f'{study}/seed{seed}_{treatment}'
            assert (folder/'complete.json').exists(),folder
            index=read(folder/'checkpoints.json');rows=[]
            assert [x['step'] for x in index]==list(range(0,spec['target']+1,spec['interval']))
            for x in index:
                d=read(folder/'eval_changed'/f"step_{x['step']:07d}.json")
                rows.append(d['summary'])
            values.append(rows)
        all_data[study][treatment]=values

def finish(fig,name):
    fig.subplots_adjust(left=.10,right=.98,bottom=.10,top=.90,hspace=.60,wspace=.35)
    fig.text(.5,.965,'Continuous-training reruns: same seed pairs, common modified evaluator',ha='center',fontsize=10,fontweight='bold')
    fig.text(.5,.025,'Thin lines: individual seeds; thick lines: equal-weight means. 50 matched resets per point. Exploratory reruns.',ha='center',fontsize=7)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{name}.{ext}',dpi=220)
    plt.close(fig)

def panel(ax,study,key,factor=1,ylabel=None):
    spec=studies[study];x=np.arange(0,spec['target']+1,spec['interval'])/1000
    for treatment,color,label in [('original',BLUE,'Original training'),('changed',ORANGE,'Modified training')]:
        y=np.array([[r[key] for r in seed] for seed in all_data[study][treatment]])*factor
        ax.plot(x,y.T,color=color,alpha=.20,lw=.65)
        ax.plot(x,y.mean(axis=0),color=color,lw=1.8,marker='.',ms=3,label=label)
    ax.set_title(study.replace('_',' ').title()+f" (n={len(spec['seeds'])} pairs)",loc='left')
    ax.set_xlabel('Training steps (thousands)');ax.set_ylabel(ylabel or key)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)

for kind in ['physical','reported_return']:
    fig,axes=plt.subplots(3,2,figsize=(9,9))
    for ax,(study,spec) in zip(axes.flat,studies.items()):
        key=metrics[spec['env']] if kind=='physical' else 'reported_return'
        factor=1000 if key=='task_progress' else 1
        panel(ax,study,key,factor,ylabels[spec['env']] if kind=='physical' else 'Reported evaluation return')
    axes[0,0].legend(frameon=False,fontsize=7)
    finish(fig,'checkpoint_'+kind)
fig,axes=plt.subplots(2,2,figsize=(9,6.5))
for ax,study in zip(axes.flat,['ant_ppo','ant_sac','acrobot_ppo','acrobot_dqn']):
    panel(ax,study,'success',100,'Survival (%)' if study.startswith('ant') else 'Success (%)');ax.set_ylim(-2,102)
axes[0,0].legend(frameon=False,fontsize=7);finish(fig,'checkpoint_success_survival')
# Online rewards are logged during exploration, in each run's own training environment.
fig,axes=plt.subplots(3,2,figsize=(9,9))
for ax,(study,spec) in zip(axes.flat,studies.items()):
    edges=np.arange(0,spec['target']+1,spec['interval']);x=edges[1:]/1000
    for treatment,color in [('original',BLUE),('changed',ORANGE)]:
        curves=[]
        for seed in spec['seeds']:
            p=BASE/f'{study}/seed{seed}_{treatment}/episodes.monitor.csv'
            with p.open() as f:
                next(f);rows=list(csv.DictReader(f))
            ends=np.cumsum([int(r['l']) for r in rows]);rewards=np.array([float(r['r']) for r in rows])
            curve=[]
            for a,b in zip(edges[:-1],edges[1:]):
                v=rewards[(ends>a)&(ends<=b)];curve.append(float(v.mean()) if len(v) else np.nan)
            curves.append(curve)
        curves=np.array(curves);ax.plot(x,curves.T,color=color,alpha=.20,lw=.65)
        # Do not change cohort membership in a bin: gaps remain if any seed has no episode.
        ax.plot(x,curves.mean(axis=0),color=color,lw=1.8)
    ax.set_title(study.replace('_',' ').title(),loc='left');ax.set_ylabel('Online episode return');ax.set_xlabel('Training steps (thousands)')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18)
fig.subplots_adjust(left=.10,right=.98,bottom=.10,top=.90,hspace=.60,wspace=.35)
fig.text(.5,.965,'Online training rewards: original (blue), modified (orange)',ha='center',fontsize=10,fontweight='bold')
fig.text(.5,.025,'Episodes grouped by ending step in 20 fixed bins; thin lines = seeds, thick = means. Rewards use each training environment.',ha='center',fontsize=7)
for ext in ['pdf','svg','png']:fig.savefig(OUT/f'online_training_returns.{ext}',dpi=220)
plt.close(fig)
(OUT/'manifest.json').write_text(json.dumps(dict(sources=sources,data=all_data,interpretation='No interpolation; exploratory reruns; no pooled old/new seed counts.'),indent=2)+'\n')
print('Saved four figure sets to',OUT)
