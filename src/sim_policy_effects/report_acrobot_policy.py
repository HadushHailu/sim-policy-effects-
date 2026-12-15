"""Validate and report the Acrobot fixed-policy pilot."""
import hashlib,json
from pathlib import Path
import numpy as np
OUT=Path('04_experiments/pilots/acrobot_fixed_policy')
def main():
    m=json.loads((OUT/'manifest.json').read_text())
    for name,h in m['hashes'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    p=json.loads((OUT/'progress.json').read_text());assert p['status']=='complete' and p['steps']==204800
    r=json.loads((OUT/'evaluation.json').read_text());a=json.loads((OUT/'numerical_audit.json').read_text());s=r['summary']
    assert hashlib.sha256((OUT/'policy.zip').read_bytes()).hexdigest()==r['checkpoint_sha256']
    for name in ('original','refined'):
        assert [e['seed'] for e in r[name]]==list(range(89000,89100))
        for e in r[name]:
            assert len(e['trajectory'])==e['length'] and 1<=e['length']<=500
            assert e['return_value']==-e['length']+int(e['success'])
            assert all(np.isfinite(t['state']).all() and np.isfinite(t['next_state']).all() for t in e['trajectory'])
    delta=np.array([p['length_delta'] for p in r['pairs']])
    for original,refined,pair in zip(r['original'],r['refined'],r['pairs']):
        assert original['seed']==refined['seed']==pair['seed']
        assert refined['length']-original['length']==pair['length_delta']
    ci=np.quantile(delta[np.random.default_rng(20261211).integers(0,100,(10000,100))].mean(axis=1),[.025,.975])
    assert np.allclose(ci,s['paired_differences']['length_delta']['conditional_reset_bootstrap_95ci'])
    for v in a.values():assert len(v['records'])==100
    dispersion=dict(median_delta=float(np.median(delta)),minimum=int(delta.min()),maximum=int(delta.max()),slower=int(sum(delta>0)),faster=int(sum(delta<0)),equal=int(sum(delta==0)))
    (OUT/'paired_dispersion.json').write_text(json.dumps(dispersion,indent=2)+'\n')
    text=f'''# Acrobot fixed-policy integration pilot

Completed 2026-12-09. One seed-0 PPO policy trained for exactly 204,800 transitions in original Acrobot, then evaluated independently under one and four internal RK4 steps. The action interval stayed 0.2 seconds and the episode cap 500 steps. All 100 matched reset pairs (89000–89099) are retained.

## Task outcomes

| Metric | Original integration | Four internal steps |
| --- | ---: | ---: |
| Successful episodes | 100/100 | 100/100 |
| Mean steps to success | {s['original']['mean_capped_length']:.2f} | {s['refined']['mean_capped_length']:.2f} |
| Mean raw return | {s['original']['mean_return']:.2f} | {s['refined']['mean_return']:.2f} |

Refined minus original episode length averaged {delta.mean():+.2f} steps, with paired-reset percentile-bootstrap 95% interval [{ci[0]:.2f}, {ci[1]:.2f}]. At 0.2 seconds per step this is {delta.mean()*.2:.3f} additional simulated seconds on average. This interval conditions on a single checkpoint; it does not represent training-seed uncertainty.

The effect varies substantially by reset: median difference {np.median(delta):+.1f} steps, range [{delta.min():+d}, {delta.max():+d}], with {sum(delta>0)} slower, {sum(delta<0)} faster and {sum(delta==0)} unchanged episode lengths. The largest delay contributes about {100*delta.max()/delta.sum():.1f}% of the net summed delay. The average should therefore not be described as a uniform slowdown.

Both versions succeeded on all observed episodes. The empirical bootstrap success-difference interval is degenerate at zero because every sampled episode succeeded; it is not evidence of population equivalence or guaranteed success.

## Behaviour and numerical checks

Actions differed in {s['episodes_with_action_disagreements']}/100 paired rollouts over their shared prefixes. Each episode nevertheless ran independently to its own termination or time limit. These are differences after trajectories diverge, not controlled same-state action comparisons.

The numerical audit used 100 evenly spaced visited state/action samples per evaluation version. Both visitation strata passed the declared 64-vs-128 RK4 convergence gate (1e-6 angular norm and velocity norm). Maximum reference changes were 3.44e-10 rad / 1.13e-9 rad/s for original-visited states and 5.27e-8 rad / 2.91e-7 rad/s for refined-visited states. This validates the convergence reference only on the sampled states and does not cure the earlier high-velocity stress reference failure.

On original-visited states, mean velocity error fell from 0.00254361 to 0.00000766 rad/s with four steps. On refined-visited states it fell from 0.16964621 to 0.00148658 rad/s. The latter visitation set included one coarse candidate transition that clipped velocity; the reference and refined candidates did not clip. These are separate visitation distributions and their magnitudes should not be pooled without qualification.

None of the 200 sampled same-state comparisons changed the next discrete policy action, and none changed the terminal decision relative to the fine reference. This does not imply action invariance in rollouts: accumulated state differences can lead to later different actions, as observed. Full records are in numerical_audit.json.

## Interpretation and next step

For this original-trained checkpoint and these resets, better numerical integration changed closed-loop behaviour and increased average time to task completion, while preserving observed success. This is evaluation sensitivity, not evidence that training with refined integration is better or worse, nor evidence that the policy intentionally exploits integration errors.

The next defensible step is a prospectively specified replication across independently trained policies before generalizing this fixed-policy result. A subsequent 2-by-2 training/evaluation study could distinguish sensitivity of an existing policy from adaptation to refined dynamics. Keep Acrobot separate from stale-output synchronization cases.

## Reproduction

Protocol, source/configuration hashes, simulator revision, runtime versions, checkpoint hash, complete episode trajectories, paired differences and numerical checks are saved alongside this report. Regenerate and validate it with `PYTHONPATH=external/gymnasium:src .venv/bin/python -m sim_policy_effects.report_acrobot_policy` from the project root. No evaluation episode was excluded and no intermediate checkpoint was selected.
'''
    (OUT/'report.md').write_text(text)
    print(json.dumps(dispersion,indent=2))

if __name__=='__main__':main()
