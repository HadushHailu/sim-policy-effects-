"""Validate and summarize the fixed-budget Humanoid extension, without rerunning it."""
import hashlib
import json
from pathlib import Path
import numpy as np

OUT=Path('04_experiments/pilots/humanoid_budget_extension')

def main():
    progress=json.loads((OUT/'progress.json').read_text())
    assert progress['status']=='complete' and progress['steps']==2048000
    manifest=json.loads((OUT/'manifest.json').read_text())
    for name,digest in manifest['file_hashes'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
    result=json.loads((OUT/'evaluation.json').read_text())
    assert hashlib.sha256((OUT/'policy_2048000.zip').read_bytes()).hexdigest()==result['checkpoint_sha256']
    for name in ('original','corrected'):
        assert [x['seed'] for x in result[name]]==list(range(83000,83050))
        assert all(1<=x['length']<=1000 and np.isfinite(x['displacement_m']) and np.isfinite(x['return_value']) for x in result[name])
    for a,b in zip(result['original'],result['corrected']):
        for key in ('seed','trajectory_hash','displacement_m','length','terminated','truncated','full_horizon'):
            assert a[key]==b[key], key
    rows=result['corrected']; s=result['summary']
    assert s['full_horizon_episodes']==sum(r['full_horizon'] for r in rows)
    assert s['median_displacement_m']==float(np.median([r['displacement_m'] for r in rows]))
    passed=s['full_horizon_episodes']>=40 and s['median_displacement_m']>=5
    assert passed==s['feasibility_passed']
    probe=json.loads((OUT/'trained_probe.json').read_text())
    p=probe['summary']; assert p['steps']==10000 and len(probe['records'])==10000
    assert p['identical_state_observation_forces_and_done'] and p['synchronized_velocity_matches_reference']
    decision=('The prospectively specified feasibility criterion passed. This supports taking the configuration forward to a separately registered multi-seed comparison; it does not establish any benefit of the correction.' if passed else
              'The prospectively specified feasibility criterion failed. This configuration is not yet qualified for the planned sustained-locomotion comparison. Preserve the result and specify a separate configuration pilot before launching comparative training; do not silently extend or replace this run.')
    report=f'''# Humanoid fixed-budget extension

Completed 2026-12-09. The synchronized seed-0 PPO checkpoint was continued from 512,000 to 2,048,000 total transitions, with unchanged PPO hyperparameters and architecture. The environment and RNG were restarted at seed 0; this is a checkpoint continuation, not an uninterrupted run. Earlier pilot artifacts remain available.

## Feasibility result: {'PASS' if passed else 'FAIL'}

The frozen rule required at least 40 of 50 full-horizon episodes and at least 5 metres median signed forward center-of-mass displacement. These pragmatic planning thresholds are not an optimality or treatment-effect test.

| Metric | Result |
| --- | ---: |
| Full-horizon episodes | {s['full_horizon_episodes']}/50 |
| Full-horizon fraction | {100*s['full_horizon_fraction']:.1f}% |
| Median forward displacement | {s['median_displacement_m']:.6f} m |
| Mean forward displacement | {s['mean_displacement_m']:.6f} m |
| Mean episode length | {s['mean_episode_length']:.2f} / 1,000 steps |
| Mean original-evaluation return | {s['mean_original_return']:.6f} |
| Mean synchronized-evaluation return | {s['mean_corrected_return']:.6f} |

{decision}

## Fixed-policy consistency

All 50 independently evaluated episode pairs (fresh reset seeds 83000–83049) had identical action/observation/state trajectory hashes, displacement, length and termination in both environments. Different rewards did not alter this fixed deterministic policy's trajectories.

The separate 10,000-transition policy-driven probe (reset seeds starting at 84000) passed exact generalized-state, observation, actuator/contact-force and termination checks. Synchronized forward velocity agreed with scratch-data center-of-mass displacement within 1e-10. Original velocity error was {p['mean_abs_velocity_error']:.8f} m/s mean absolute, {p['p95_abs_velocity_error']:.8f} m/s at the 95th percentile, and {p['max_abs_velocity_error']:.8f} m/s maximum.

The narrow kinematics intervention leaves observation fields cinert/cvel unchanged. Their maximum component differences against separate scratch-data full-forward recomputation were {p['max_cinert_refresh_difference']:.8f} and {p['max_cvel_refresh_difference']:.8f}. Those heterogeneous component differences are not policy-effect estimates and do not validate a full-forward intervention.

## Interpretation and reproducibility

This is one continued policy, trained only under the synchronized reward. There is no original-training control and no estimate of a training-treatment effect. Do not infer that correction helps, harms, or has no effect on learning. The initial pilot used different evaluation reset seeds, so changes between pilot summaries are descriptive, not a paired causal estimate.

No episode or seed was excluded. No intermediate checkpoint was selected for evaluation. Recovery checkpoints were saved only for recovery; the final checkpoint includes the final optimizer update. Protocol, source and model hashes, checkpoint hash, runtime versions, raw evaluation episodes, probe records, and progress are saved alongside this report. Run `PYTHONPATH=external/gymnasium:src .venv/bin/python -m sim_policy_effects.report_humanoid_extension` from the project root to validate artifacts and regenerate this report.
'''
    (OUT/'report.md').write_text(report)
    print(json.dumps(s,indent=2));print(json.dumps(p,indent=2))

if __name__=='__main__': main()
