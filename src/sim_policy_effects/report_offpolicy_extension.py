"""Validate pilot gates and completed off-policy 2x2 studies."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path('04_experiments/main_runs/offpolicy_extension')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(out):
    m=json.loads((out/'manifest.json').read_text());r=json.loads((out/'results.json').read_text());p=json.loads((out/'progress.json').read_text());audit=json.loads((out/'audit.json').read_text())
    assert p['stage']=='complete' and p['steps']==m['target']
    for name,h in m['hashes'].items():assert digest(name)==h,name
    assert digest(out/'policy.zip')==r['policy_sha256'] and digest(out/'replay_buffer.pkl')==r['replay_sha256']
    sac=m['algorithm']=='sac';seeds=list(range(91000,91050)) if sac else list(range(89000,89100))
    for treatment in ('original','changed'):
        assert [e['seed'] for e in r[treatment]]==seeds
        for e in r[treatment]:
            assert 1<=e['length']<=(1000 if sac else 500) and np.isfinite(e['return_value'])
            if sac:assert np.isfinite(e['displacement'])
            else:assert len(e['trajectory'])==e['length'] and e['return_value']==-e['length']+int(e['success'])
        summary=r['summary'][treatment]
        assert np.isclose(summary['mean_length'],np.mean([e['length'] for e in r[treatment]]))
        assert np.isclose(summary['success_rate'],np.mean([e['success'] for e in r[treatment]]))
    if sac:
        for a,b in zip(r['original'],r['changed']):
            for k in ('seed','trajectory_hash','displacement','length','success','terminated','truncated'):assert a[k]==b[k]
        assert audit['summary']['identical_state_observation_force_and_done']
        checks=True
    else:
        checks=all(v['summary']['reference_passed'] for v in audit.values())
    if m['seed']==0:
        gate=(r['summary']['original']['median_displacement']>=10 and r['summary']['original']['success_rate']>=.5) if sac else sum(e['success'] for e in r['original'])>=90
        assert gate==r['pilot_gate_passed']
    return m,r,checks

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--algorithm',choices=['sac','dqn']);args=parser.parse_args()
    outputs={};sections=[]
    selected=[args.algorithm] if args.algorithm else ['sac','dqn']
    suffix='_'+args.algorithm if args.algorithm else ''
    for algorithm in selected:
        pm,pilot,pc=load(ROOT/algorithm/'pilot0_original')
        title='SAC on Ant' if algorithm=='sac' else 'DQN on Acrobot'
        pilot_summary=pilot['summary']['original']
        if not pilot['pilot_gate_passed']:
            outputs[algorithm]=dict(pilot_gate_passed=False,pilot_summary=pilot_summary,comparative_stage='not_run')
            sections.append(f'## {title}\n\nPilot learning gate failed. Original-evaluation metrics: {json.dumps(pilot_summary)}. No comparative runs were authorized by the gate; this configuration cannot support a training-treatment conclusion. Preserve the failure and register any revised setup separately.\n');continue
        rows=[];checks=pc
        for seed in range(1,6):
            om,o,oc=load(ROOT/algorithm/f'seed{seed}_original');cm,c,cc=load(ROOT/algorithm/f'seed{seed}_changed')
            assert om['seed']==cm['seed']==seed and om['treatment']=='original' and cm['treatment']=='changed'
            for key in ('config','target','gymnasium','mujoco','numpy','torch','sb3','source_revision','hashes'):assert om[key]==cm[key],key
            assert {k:v for k,v in om['config'].items() if k!='seed'}=={k:v for k,v in pm['config'].items() if k!='seed'}
            assert all(om[k]==pm[k] for k in ('target','gymnasium','mujoco','numpy','torch','sb3','source_revision','hashes'))
            cells={f'{train}_train_{ev}_eval':r['summary'][ev] for train,r in [('original',o),('changed',c)] for ev in ('original','changed')}
            metrics=['mean_length','success_rate','mean_return']+(['mean_displacement'] if algorithm=='sac' else [])
            contrasts={}
            for metric in metrics:
                oo=cells['original_train_original_eval'][metric];ox=cells['original_train_changed_eval'][metric];xo=cells['changed_train_original_eval'][metric];xx=cells['changed_train_changed_eval'][metric]
                contrasts[metric]=dict(training_effect_changed_eval=xx-ox,training_effect_original_eval=xo-oo,evaluation_effect_original_train=ox-oo,evaluation_effect_changed_train=xx-xo,interaction=(xx-xo)-(ox-oo))
            rows.append(dict(seed=seed,cells=cells,contrasts=contrasts,checks_passed=bool(oc and cc)));checks=checks and oc and cc
        indices=np.random.default_rng(20261214 if algorithm=='sac' else 20261215).integers(0,5,(100000,5));effects={}
        for metric in rows[0]['contrasts']:
            effects[metric]={}
            for contrast in rows[0]['contrasts'][metric]:
                values=np.array([r['contrasts'][metric][contrast] for r in rows]);effects[metric][contrast]=dict(mean=float(values.mean()),seed_bootstrap_95ci=np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist(),per_seed=values.tolist())
        cells={cell:{metric:float(np.mean([r['cells'][cell][metric] for r in rows])) for metric in rows[0]['contrasts']} for cell in rows[0]['cells']}
        outputs[algorithm]=dict(pilot_gate_passed=True,pilot_summary=pilot_summary,seeds=rows,cells=cells,effects=effects,all_checks_passed=bool(checks))
        primary='mean_displacement' if algorithm=='sac' else 'mean_length';unit='metres' if algorithm=='sac' else 'steps'
        effect=effects[primary]['training_effect_changed_eval'];ci=effect['seed_bootstrap_95ci']
        table='\n'.join(f"| {t} | {ev} | {cells[f'{t}_train_{ev}_eval'][primary]:.3f} | {100*cells[f'{t}_train_{ev}_eval']['success_rate']:.1f}% | {cells[f'{t}_train_{ev}_eval']['mean_return']:.3f} |" for t in ('original','changed') for ev in ('original','changed'))
        label='Mean displacement (m)' if algorithm=='sac' else 'Mean capped length (steps)';success='Full-horizon survival' if algorithm=='sac' else 'Task success'
        interpretation='The interval includes zero; the five-pair estimate does not resolve a directional average effect.' if ci[0]<=0<=ci[1] else 'The exploratory interval excludes zero; five pairs still provide limited evidence and do not establish general benefit/harm.'
        secondary=effects['success_rate']['training_effect_changed_eval']
        sections.append(f'''## {title}

Pilot gate passed; seed 0 is excluded from main estimates. Five fresh paired training seeds (1–5) completed both treatments. Each cell contains {'50' if algorithm=='sac' else '100'} evaluation episodes per seed.

| Training | Evaluation | {label} | {success} | Mean raw return |
| --- | --- | ---: | ---: | ---: |
{table}

Primary changed-training minus original-training effect under changed evaluation: {effect['mean']:+.3f} {unit}, exploratory paired-seed bootstrap 95% interval [{ci[0]:.3f}, {ci[1]:.3f}]. Per-seed effects: {', '.join(f'{v:+.3f}' for v in effect['per_seed'])}. {interpretation}

The corresponding {success.lower()} effect is {100*secondary['mean']:+.2f} percentage points, with seed interval [{100*secondary['seed_bootstrap_95ci'][0]:.2f}, {100*secondary['seed_bootstrap_95ci'][1]:.2f}]. A degenerate zero success interval is not proof of equivalence.

All mechanism/reference checks passed: **{checks}**. {'All fixed-policy physical trajectory hashes and endpoints matched across evaluation versions. The generic Ant probe has a legacy policy-label field reading PPO; the saved manifests and SAC checkpoints identify the actual learner, SAC. This label does not change the measurements.' if algorithm=='sac' else 'The visited-state numerical reference gate was checked separately for each checkpoint and evaluation version. Failed gates limit numerical-accuracy claims; detailed records remain in audit.json.'}
''')
    (ROOT/f'analysis{suffix}.json').write_text(json.dumps(outputs,indent=2)+'\n')
    text='''# Off-policy algorithm extension

Protocol dated 2026-12-10. This extension adds SAC on Ant and DQN on Acrobot to existing PPO results. Configurations and learning gates were fixed before runs. Changed means synchronized reward timing for Ant and four internal integration steps for Acrobot. Neither is an algorithm leaderboard.

'''+ '\n'.join(sections)+'''
## Interpretation and reproducibility

Primary estimates average five training-seed pairs equally; bootstrap resampling uses these five pairs, not all evaluation episodes as independent policies. All seeds and episodes are retained. Pilot seed 0 is excluded. These are exploratory estimates, not equivalence tests or universal claims.

Within each algorithm, budgets and hyperparameters are identical across training treatments. They differ from PPO, so differing effect sizes across algorithms cannot be attributed to the learner alone. DQN reuses the earlier Acrobot reset panel; the SAC Ant panel differs from the PPO panel. Neither comparison is a controlled pure algorithm-interaction experiment. The paper should present conditional within-algorithm findings.

Ant displacement must be read alongside survival and raw return. Acrobot capped length must be read alongside success, since failures last to the cap. Unchanged fixed-policy Ant trajectories do not imply unchanged learning from altered rewards. Acrobot refinement changes physical transitions and is separate from stale-output corrections.

Per-run directories contain configuration/source hashes, runtime versions, checkpoint, replay buffer, evaluation records, numerical/mechanism audit, progress and logs. Sources and paired configurations were validated. Regenerate with `PYTHONPATH=external/gymnasium:src .venv/bin/python -m sim_policy_effects.report_offpolicy_extension` from the project root. No outcome-driven tuning, seed replacement or budget extension was performed.
'''
    (ROOT/f'report{suffix}.md').write_text(text)
    print(json.dumps({k:{key:v[key] for key in ('pilot_gate_passed','pilot_summary')} | ({'cells':v['cells'],'effects':v['effects']} if v['pilot_gate_passed'] else {}) for k,v in outputs.items()},indent=2))

if __name__=='__main__':main()
