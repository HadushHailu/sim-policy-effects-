"""Validate exploratory Acrobot 2x2 and compute paired-seed estimates."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path('04_experiments/main_runs/acrobot_training_2x2')
ORIGINAL=Path('04_experiments/main_runs/acrobot_fixed_policy')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(base,seed):
    d=base/f'seed{seed}';m=json.loads((d/'manifest.json').read_text());r=json.loads((d/'evaluation.json').read_text());p=json.loads((d/'progress.json').read_text())
    assert m['config']['seed']==r['training_seed']==seed and p['status']=='complete' and p['steps']==204800
    assert digest(d/'policy.zip')==r['checkpoint_sha256']
    for path,h in m['hashes'].items():assert digest(path)==h,path
    for treatment in ('original','refined'):
        assert [e['seed'] for e in r[treatment]]==list(range(89000,89100))
        for e in r[treatment]:
            assert len(e['trajectory'])==e['length'] and 1<=e['length']<=500
            assert e['return_value']==-e['length']+int(e['success'])
            assert all(np.isfinite(x['state']).all() and np.isfinite(x['next_state']).all() for x in e['trajectory'])
    audit=json.loads((d/'numerical_audit.json').read_text())
    return m,r,audit

def main():
    for path,h in json.loads((ROOT/'original_inputs.json').read_text()).items():assert digest(path)==h,path
    rows=[];all_checks=True;canonical=None
    for seed in range(1,6):
        om,o,oa=load(ORIGINAL,seed);rm,r,ra=load(ROOT,seed)
        assert rm['training_substeps']==4
        for key in ('config','target','gymnasium','numpy','torch','stable_baselines3','source_revision'):assert om[key]==rm[key],key
        common=set(om['hashes'])&set(rm['hashes'])
        assert all(om['hashes'][k]==rm['hashes'][k] for k in common)
        stripped={k:v for k,v in rm['config'].items() if k!='seed'}
        if canonical is None:canonical=stripped
        else:assert canonical==stripped
        cells={}
        for train,data in [('original',o),('refined',r)]:
            for evaluation in ('original','refined'):
                es=data[evaluation];cells[f'{train}_train_{evaluation}_eval']=dict(mean_length=float(np.mean([e['length'] for e in es])),success_rate=float(np.mean([e['success'] for e in es])),mean_return=float(np.mean([e['return_value'] for e in es])))
        contrasts={}
        for metric in ('mean_length','success_rate','mean_return'):
            oo=cells['original_train_original_eval'][metric];orf=cells['original_train_refined_eval'][metric]
            ro=cells['refined_train_original_eval'][metric];rr=cells['refined_train_refined_eval'][metric]
            contrasts[metric]=dict(training_effect_refined_eval=rr-orf,training_effect_original_eval=ro-oo,
                evaluation_effect_original_train=orf-oo,evaluation_effect_refined_train=rr-ro,interaction=(rr-ro)-(orf-oo))
        checks={f'{t}_{ev}':v['summary'] for t,audit in [('original_train',oa),('refined_train',ra)] for ev,v in audit.items()}
        all_checks=all_checks and all(x['reference_passed'] for x in checks.values())
        rows.append(dict(seed=seed,cells=cells,contrasts=contrasts,reference_checks=checks))
    indices=np.random.default_rng(20261213).integers(0,5,(100000,5));effects={}
    for metric in rows[0]['contrasts']:
        effects[metric]={}
        for contrast in rows[0]['contrasts'][metric]:
            values=np.array([r['contrasts'][metric][contrast] for r in rows])
            effects[metric][contrast]=dict(mean=float(values.mean()),seed_bootstrap_95ci=np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist(),per_seed=values.tolist())
    cellmeans={k:{metric:float(np.mean([r['cells'][k][metric] for r in rows])) for metric in rows[0]['cells'][k]} for k in rows[0]['cells']}
    result=dict(seeds=rows,cell_means=cellmeans,effects=effects,all_visited_reference_checks_passed=all_checks)
    (ROOT/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    primary=effects['mean_length']['training_effect_refined_eval'];ci=primary['seed_bootstrap_95ci']
    uncertainty=('The interval includes zero: these five pairs do not resolve a directional average training effect.' if ci[0]<=0<=ci[1] else 'The exploratory interval excludes zero, but five pairs and this reused reset panel do not establish broad generality.')
    table='\n'.join(f"| {train} | {ev} | {cellmeans[f'{train}_train_{ev}_eval']['mean_length']:.3f} | {100*cellmeans[f'{train}_train_{ev}_eval']['success_rate']:.1f}% |" for train in ('original','refined') for ev in ('original','refined'))
    seeds='\n'.join(f"| {r['seed']} | {r['contrasts']['mean_length']['training_effect_refined_eval']:+.2f} | {100*r['contrasts']['success_rate']['training_effect_refined_eval']:+.1f} |" for r in rows)
    suc=effects['success_rate']['training_effect_refined_eval']
    ev=effects['mean_length']['evaluation_effect_refined_train']
    report=f'''# Acrobot exploratory training/evaluation study

Completed 2026-12-09. Five existing original-trained PPO checkpoints were paired by training seed (1–5) with five new refined-trained checkpoints. Each received 204,800 transitions with identical PPO settings. Only the internal integration resolution changed: one versus four RK4 substeps per 0.2-second action interval. Seed 0 is excluded.

## Full 2x2 outcomes

Each cell contains five policies evaluated on 100 matched reset seeds each. Lower capped length must be interpreted together with success: a failed episode reaches the 500-step cap.

| Training integration | Evaluation integration | Mean capped steps | Success |
| --- | --- | ---: | ---: |
{table}

## Primary training contrast

Under refined evaluation, refined-trained minus original-trained mean capped episode length was {primary['mean']:+.3f} steps, with exploratory paired-training-seed percentile-bootstrap 95% interval [{ci[0]:.3f}, {ci[1]:.3f}]. Negative values mean fewer steps. {uncertainty}

The corresponding success-rate difference was {100*suc['mean']:+.2f} percentage points, with seed interval [{100*suc['seed_bootstrap_95ci'][0]:.2f}, {100*suc['seed_bootstrap_95ci'][1]:.2f}]. A degenerate zero interval is not proof of equivalence.

| Paired training seed | Length difference under refined evaluation | Success difference (percentage points) |
| --- | ---: | ---: |
{seeds}

Within the refined-trained group, switching evaluation from original to refined changed mean capped length by {ev['mean']:+.3f} steps, with exploratory seed interval [{ev['seed_bootstrap_95ci'][0]:.3f}, {ev['seed_bootstrap_95ci'][1]:.3f}]. All secondary contrasts, including the interaction between training and evaluation integration, are in analysis.json. They are descriptive secondary outcomes, not separate confirmatory discoveries.

## Checks and limits

All visited-state numerical reference gates passed: **{all_checks}**. Each of ten checkpoints has 100 visited state/action samples from each evaluation version, checked using the frozen 64-vs-128 RK4 convergence threshold. See per-seed numerical_audit.json files for individual errors, clipping and next-action comparisons. A failed gate limits numerical-accuracy interpretations for that stratum; the earlier separate high-velocity stress limitation remains documented.

The original-trained results were known when this follow-up was designed. The refined-training protocol was saved before its runs, and hashes lock the original inputs, but this remains an exploratory follow-up, not independent confirmation. All cells reuse reset seeds 89000–89099. Uncertainty resamples five paired policy-level effects, not 500 episodes as independent training replicates. No seed, episode or checkpoint was excluded or selected by outcome, and no budgets were extended.

This study separates fixed-policy evaluation sensitivity from learning under refined dynamics. It cannot establish universal benefit or harm of numerical accuracy, deliberate exploitation of integration error, or equivalence. Acrobot changes physical transitions and remains distinct from the MuJoCo stale-output interventions.

## Reproducibility

Original checkpoints/evaluations are in ../acrobot_fixed_policy/seed1–seed5 and locked by original_inputs.json. New refined-trained artifacts are in this directory's seed1–seed5. Configurations, source/runtime identity, full evaluation trajectories, source and checkpoint hashes were validated. Regenerate the analysis with `PYTHONPATH=external/gymnasium:src .venv/bin/python -m sim_policy_effects.report_acrobot_training` from the project root.
'''
    (ROOT/'report.md').write_text(report)
    print(json.dumps(dict(cells=cellmeans,primary=primary,success=suc,refined_training_evaluation_shift=ev,reference_passed=all_checks),indent=2))

if __name__=='__main__':main()
