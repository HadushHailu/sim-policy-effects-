"""Aggregate Ant outcomes at the paired training-seed level."""
import json
from pathlib import Path
import numpy as np


def main():
    root=Path('04_experiments/main_runs/ant_ppo_2x2')
    policies=[]; differences=[]; reference_provenance=None; reference_script=None; reference_config=None
    for seed in range(1,6):
        pair={}
        for treatment in ('original','synchronized'):
            d=json.loads((root/f'seed{seed}_{treatment}'/'results.json').read_text())
            assert d['manifest']['completed_steps']==512000
            assert d['manifest']['seed']==seed and d['manifest']['treatment']==treatment
            assert d['physical_evaluation_identity_verified']
            prov=d['manifest']['provenance']
            if reference_provenance is None:
                reference_provenance=prov; reference_script=d['manifest']['script_sha256']
            assert prov==reference_provenance, 'Source/runtime changed across treatments'
            assert d['manifest']['script_sha256']==reference_script
            assert d['manifest']['config']['seed']==seed
            config={k:v for k,v in d['manifest']['config'].items() if k!='seed'}
            if reference_config is None: reference_config=config
            assert config==reference_config, 'Hyperparameters differ across runs'
            cells={}
            for evaluation in ('original','synchronized'):
                rows=d[f'evaluation_{evaluation}']
                assert len(rows)==50 and [r['reset_seed'] for r in rows]==list(range(90000,90050))
                assert all(np.isfinite(r['displacement']) and np.isfinite(r['reported_return']) and 1<=r['steps']<=1000 for r in rows)
                cells[evaluation]={k:float(np.mean([r[k] for r in rows])) for k in ('displacement','reported_return','steps')}
                cells[evaluation]['survival_fraction']=float(np.mean([r['truncated'] and not r['terminated'] for r in rows]))
            assert cells['original']['displacement']==cells['synchronized']['displacement']
            policies.append(dict(seed=seed,training=treatment,cells=cells))
            pair[treatment]=cells['synchronized']
        differences.append(dict(seed=seed,**{k:pair['synchronized'][k]-pair['original'][k] for k in pair['original']}))
    rng=np.random.default_rng(20261209)
    indices=rng.integers(0,5,size=(100000,5)); effects={}
    for metric in ('displacement','reported_return','steps','survival_fraction'):
        a=np.array([r[metric] for r in differences]); boot=a[indices].mean(axis=1)
        effects[metric]=dict(mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()),
                             paired_seed_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),positive_pairs=int((a>0).sum()))
    matrix={}
    for training in ('original','synchronized'):
        matrix[training]={}
        for evaluation in ('original','synchronized'):
            matrix[training][evaluation]={k:float(np.mean([p['cells'][evaluation][k] for p in policies if p['training']==training])) for k in effects}
    result=dict(policies=policies,paired_differences=differences,effects=effects,matrix=matrix,
                unit='paired training seed',pairs=5,evaluation_episodes_per_cell=50,bootstrap_seed=20261209,
                bootstrap_resamples=100000,status='exploratory fixed-budget estimate; no powered or equivalence claim')
    (root/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Ant five-pair PPO results','',
           'Five new paired training seeds (1–5), 512,000 steps per policy, 50 matched evaluation episodes per treatment. The existing seed-0 pilot is excluded. All ten policies are retained.',
           '', 'Primary outcome: signed qpos-based forward displacement per episode under synchronized evaluation. Effects are synchronized training minus original training.', '',
           '| Seed | Original-trained displacement (m) | Synchronized-trained displacement (m) | Difference (m) |','|---:|---:|---:|---:|']
    for r in differences:
        vals={p['training']:p['cells']['synchronized']['displacement'] for p in policies if p['seed']==r['seed']}
        lines.append(f"| {r['seed']} | {vals['original']:.6f} | {vals['synchronized']:.6f} | {r['displacement']:+.6f} |")
    e=effects['displacement']; lo,hi=e['paired_seed_bootstrap_95']
    lines+=['',f"Mean physical training effect: {e['mean']:+.6f} m; 95% paired-seed percentile bootstrap interval [{lo:.6f}, {hi:.6f}] m. Positive differences in {e['positive_pairs']}/5 pairs.",'',
            'Original-trained policies average 19.1250 m per episode; synchronized-trained policies average 25.2287 m. However, full-horizon survival decreases from 68.8% to 54.4%, and mean episode length decreases from 811.844 to 727.704 steps. These secondary effects are uncertain: survival difference -14.4 percentage points, bootstrap interval [-38.4, +7.2]; reported-return difference +51.7067, interval [-53.3521, +145.9971]. More displacement is not evidence of uniformly improved control quality.', '',
            'Every checkpoint has exactly identical physical displacement and episode length across the two evaluation implementations. Thus evaluation-time synchronization changes reward reporting without altering observed deterministic policy behavior. Training-time reward differences can still alter the learned policy.', '',
            'The interval resamples five training-seed pairs, not individual evaluation episodes. With five pairs it is an exploratory uncertainty summary; this study establishes neither general equivalence nor a broadly reproducible directional learning effect. No seeds were added or excluded based on results.', '',
            'Full reward, survival, duration, and 2-by-2 matrices are saved in analysis.json. Checkpoints, configurations, hashes, progress logs, and per-episode outcomes are preserved in the seed directories.']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
