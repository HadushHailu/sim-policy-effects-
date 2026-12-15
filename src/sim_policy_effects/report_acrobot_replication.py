"""Validate and summarize five-seed fixed-policy sensitivity."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path('04_experiments/main_runs/acrobot_fixed_policy')
def main():
    rows=[];canonical=None
    for seed in range(1,6):
        out=ROOT/f'seed{seed}';m=json.loads((out/'manifest.json').read_text());progress=json.loads((out/'progress.json').read_text())
        assert progress['status']=='complete' and progress['steps']==204800 and m['config']['seed']==seed
        for name,h in m['hashes'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
        comparable={**m,'config':{k:v for k,v in m['config'].items() if k!='seed'}}
        if canonical is None:canonical=comparable
        else:assert comparable==canonical
        r=json.loads((out/'evaluation.json').read_text());a=json.loads((out/'numerical_audit.json').read_text())
        assert r['training_seed']==seed and hashlib.sha256((out/'policy.zip').read_bytes()).hexdigest()==r['checkpoint_sha256']
        for group in ('original','refined'):
            assert [e['seed'] for e in r[group]]==list(range(89000,89100))
            for e in r[group]:
                assert 1<=e['length']<=500 and len(e['trajectory'])==e['length']
                assert e['return_value']==-e['length']+int(e['success'])
        for x,y,z in zip(r['original'],r['refined'],r['pairs']):assert y['length']-x['length']==z['length_delta'] and x['seed']==y['seed']==z['seed']
        d=np.array([x['length_delta'] for x in r['pairs']])
        row=dict(seed=seed,original_mean_length=float(np.mean([x['length'] for x in r['original']])),refined_mean_length=float(np.mean([x['length'] for x in r['refined']])),
            mean_length_delta=float(d.mean()),median_length_delta=float(np.median(d)),min_delta=int(d.min()),max_delta=int(d.max()),
            original_successes=sum(x['success'] for x in r['original']),refined_successes=sum(x['success'] for x in r['refined']),
            mean_success_delta=float(np.mean([x['success_delta'] for x in r['pairs']])),mean_return_delta=float(np.mean([x['return_delta'] for x in r['pairs']])),
            action_divergent_pairs=sum(x['action_disagreements']>0 for x in r['pairs']),reference_checks={k:v['summary'] for k,v in a.items()})
        for v in a.values():assert len(v['records'])==100
        rows.append(row)
    indices=np.random.default_rng(20261212).integers(0,5,(100000,5));effects={}
    for name in ('mean_length_delta','mean_success_delta','mean_return_delta'):
        values=np.array([r[name] for r in rows]);effects[name]=dict(mean=float(values.mean()),seed_bootstrap_95ci=np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist())
    passed=all(v['reference_passed'] for r in rows for v in r['reference_checks'].values())
    result=dict(seeds=rows,effects=effects,all_reference_checks_passed=passed,positive_length_effect_seeds=sum(r['mean_length_delta']>0 for r in rows),negative_length_effect_seeds=sum(r['mean_length_delta']<0 for r in rows))
    (ROOT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    table='\n'.join(f"| {r['seed']} | {r['original_mean_length']:.2f} | {r['refined_mean_length']:.2f} | {r['mean_length_delta']:+.2f} | {r['original_successes']}/100 | {r['refined_successes']}/100 |" for r in rows)
    e=effects['mean_length_delta'];ci=e['seed_bootstrap_95ci']
    interval_interpretation=('The interval includes zero, so this five-policy replication does not establish a consistent average directional effect.' if ci[0]<=0<=ci[1] else 'The exploratory interval excludes zero, but five training seeds provide limited precision and do not establish broad generality.')
    report=f'''# Acrobot five-policy replication

Completed 2026-12-09 under the prospectively saved protocol. Five new original-trained PPO policies (seeds 1–5), each 204,800 transitions, were evaluated deterministically in original and four-substep Acrobot. Seed 0 remains pilot-only and is excluded below. The policy action interval remained 0.2 seconds and episodes were capped at 500 steps.

## Per-policy outcomes

| Training seed | Original mean capped steps | Refined mean capped steps | Refined minus original | Original success | Refined success |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

Each row averages 100 paired reset seeds. Capped episode length includes timeouts; interpret it alongside success rather than treating every episode as a successful completion.

## Replication estimate

The equally weighted five-policy mean difference is {e['mean']:+.3f} steps, with exploratory training-seed percentile-bootstrap 95% interval [{ci[0]:.3f}, {ci[1]:.3f}]. There are {result['positive_length_effect_seeds']} positive (longer refined episodes) and {result['negative_length_effect_seeds']} negative policy-level effects. {interval_interpretation}

The mean success-rate change is {100*effects['mean_success_delta']['mean']:+.2f} percentage points; its exploratory seed interval is [{100*effects['mean_success_delta']['seed_bootstrap_95ci'][0]:.2f}, {100*effects['mean_success_delta']['seed_bootstrap_95ci'][1]:.2f}] percentage points. A degenerate zero interval when all observed outcomes agree is not an equivalence result.

All five policies use the same 100-reset panel as the pilot (89000–89099). This is new training-seed evidence, not an independent held-out reset panel. Bootstrap units are five policy-level effects, not 500 independent training runs. No policy or evaluation episode was excluded and no outcome-driven seed or budget extension occurred.

## Behaviour and reference checks

Across policies, {sum(r['action_divergent_pairs'] for r in rows)}/500 matched episodes had at least one action disagreement over the shared prefix. Each version was still evaluated through its own episode end. Per-policy medians, extrema, success and return effects are retained in analysis.json to expose tail sensitivity.

All 10 visited-state reference checks passed: **{passed}**. Each check uses 100 evenly spaced pre-step state/action samples, comparing 64 versus 128 RK4 substeps against the frozen 1e-6 angular/velocity thresholds. Detailed numerical errors, clipping and same-state next-action differences are in each seed's numerical_audit.json. Any failed gate limits that stratum's numerical-error claims; it does not erase observed episode outcomes. The earlier independent high-velocity stress reference failure remains documented.

## Scope

This study measures evaluation sensitivity of original-trained policies to refined physical transitions. It does not compare training under original versus refined integration and does not show deliberate exploitation of numerical errors. Integration accuracy and policy task performance remain distinct outcomes. Keep Acrobot separate from stale-output synchronization treatments.

Each seed directory contains its model, manifest, full evaluation trajectories, numerical checks and progress record. Simulator/source/protocol hashes and runtime/configuration equality were validated across runs. Regenerate this report and analysis with `PYTHONPATH=external/gymnasium:src .venv/bin/python -m sim_policy_effects.report_acrobot_replication` from the project root.
'''
    (ROOT/'report.md').write_text(report)
    print(json.dumps(dict(effects=effects,reference_passed=passed,rows=[{k:v for k,v in x.items() if k!='reference_checks'} for x in rows]),indent=2))

if __name__=='__main__':main()
