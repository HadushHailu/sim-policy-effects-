"""Validate normalized pilot artifacts and regenerate the research report."""
import hashlib
import json
from pathlib import Path
import numpy as np
OUT=Path('04_experiments/pilots/humanoid_normalized')

def main():
    m=json.loads((OUT/'manifest.json').read_text())
    for name,h in m['file_hashes'].items(): assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
    progress=json.loads((OUT/'progress.json').read_text());assert progress['status']=='complete' and progress['steps']==2048000
    r=json.loads((OUT/'evaluation.json').read_text());p=json.loads((OUT/'trained_probe.json').read_text())
    assert hashlib.sha256((OUT/'policy.zip').read_bytes()).hexdigest()==r['checkpoint_sha256']
    assert hashlib.sha256((OUT/'normalization.pkl').read_bytes()).hexdigest()==r['normalization_sha256']
    assert r['normalization_statistics_unchanged'] and r['reload_actions_identical']
    for treatment in ('original','corrected'):
        assert [x['seed'] for x in r[treatment]]==list(range(85000,85050))
        for x in r[treatment]: assert 1<=x['length']<=1000 and np.isfinite(x['displacement_m']) and np.isfinite(x['return_value'])
    for a,b in zip(r['original'],r['corrected']):
        for key in ('seed','displacement_m','length','terminated','truncated','full_horizon','trajectory_hash'):assert a[key]==b[key]
    s=r['summary'];a=p['summary']
    assert a['steps']==len(p['records'])==10000
    assert a['identical_state_observation_forces_and_done'] and a['synchronized_velocity_matches_reference']
    assert s['full_horizon_episodes']==sum(x['full_horizon'] for x in r['corrected'])
    assert s['median_displacement_m']==float(np.median([x['displacement_m'] for x in r['corrected']]))
    passed=s['full_horizon_episodes']>=40 and s['median_displacement_m']>=5
    assert passed==s['feasibility_passed']
    decision=('The frozen feasibility criterion passed. This setup is a candidate for a separately registered multi-seed training comparison. One successful pilot does not establish robustness across training seeds or any benefit of simulator correction.' if passed else 'The frozen feasibility criterion failed. The planned sustained-locomotion comparison remains pending a suitable configuration/budget. This shorter v5 screen does not establish failure of the 10-million-step v4 reference. Preserve this outcome and register any further configuration or budget changes separately.')
    report=f'''# Normalized Humanoid PPO feasibility pilot

Completed 2026-12-09. Fresh synchronized Humanoid-v5 training, seed 0, exactly 2,048,000 transitions. No intermediate policy selection or episode exclusions. The prior failed unnormalized pilots remain recorded.

## Feasibility: {'PASS' if passed else 'FAIL'}

The protocol required at least 40/50 full-horizon episodes and median signed forward center-of-mass displacement at least 5 m. These are pragmatic planning criteria, not a test of optimality or a treatment effect.

| Metric | Result |
| --- | ---: |
| Full-horizon episodes | {s['full_horizon_episodes']}/50 |
| Full-horizon fraction | {s['full_horizon_fraction']*100:.1f}% |
| Median forward displacement | {s['median_displacement_m']:.6f} m |
| Mean forward displacement | {s['mean_displacement_m']:.6f} m |
| Mean episode length | {s['mean_episode_length']:.2f} / 1,000 |
| Mean original-evaluation raw return | {s['mean_original_raw_return']:.6f} |
| Mean synchronized-evaluation raw return | {s['mean_corrected_raw_return']:.6f} |

{decision}

## Intervention and evaluation controls

Independent evaluation in original and synchronized versions used fresh matched reset seeds 85000–85049. All 50 episode pairs had identical action/observation/state trajectory hashes, displacement, lengths and termination. Evaluation applied the saved, frozen observation normalization in both versions and measured raw rewards. Normalization statistics were unchanged by evaluation and probing. Saving and reloading both policy and normalization preserved deterministic actions in the reload check.

The 10,000-step policy-driven probe (reset seeds starting at 86000) passed exact generalized-state, observation, force and termination identity checks. Synchronized velocity matched separate scratch-data center-of-mass displacement within 1e-10. Original velocity error was {a['mean_abs_velocity_error']:.8f} m/s mean absolute, {a['p95_abs_velocity_error']:.8f} m/s at the 95th percentile and {a['max_abs_velocity_error']:.8f} m/s maximum.

The narrow correction does not refresh cinert/cvel observation fields. Their maximum component differences from full-forward recomputation on scratch data were {a['max_cinert_refresh_difference']:.8f} and {a['max_cvel_refresh_difference']:.8f}. These heterogeneous field differences are not policy-effect estimates.

## Configuration and limits

The protocol adapts the [RL Baselines3 Zoo Humanoid-v4 PPO configuration](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml), consulted 2026-12-09. That reference specifies normalization, separate [256,256] policy/value networks and a 10-million-step budget on v4. This pilot uses v5 and a shorter budget; it is not a reproduction. Normalization, architecture and multiple optimizer/rollout settings differ from our earlier pilots. Consequently, any difference between pilot results cannot be attributed to normalization alone. Evaluation seeds also differ between pilots.

Only the corrected environment was used for training. There is no original-trained control and no multi-seed training-effect estimate. Exact fixed-policy trajectory agreement does not imply that training would be unchanged by reward synchronization. Any later training comparison must hold this configuration common to both treatments and freeze each checkpoint's normalization for cross-version evaluation.

The excluded 512-step seed-99 smoke run passed implementation checks before the main run. Source/model/protocol hashes and runtime versions are in manifest.json; both policy.zip and normalization.pkl are required for reproducible prediction. Raw episodes, probe records and checkpoint hashes accompany this report. Regenerate with `PYTHONPATH=external/gymnasium:src .venv/bin/python -m sim_policy_effects.report_humanoid_normalized` from the project root.
'''
    (OUT/'report.md').write_text(report)
    print(json.dumps(s,indent=2));print(json.dumps(a,indent=2))

if __name__=='__main__':main()
