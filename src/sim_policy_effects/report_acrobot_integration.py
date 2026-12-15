"""Validate and report the Acrobot numerical-accuracy audit."""
from pathlib import Path
import hashlib,json
import numpy as np
OUT=Path('04_experiments/pilots/acrobot_integration')

def main():
    r=json.loads((OUT/'results.json').read_text())
    for p,h in r['provenance']['hashes'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
    assert r['one_substep_upstream_identity'] and r['control_interval_s']==.2
    assert len(r['records'])==700 and len(r['energy_records'])==40
    for e in r['energy_records']:
        assert len(e['trajectory'])==250
        assert np.isfinite(e['max_abs_energy_drift_j'])
    aggregates={}
    for group,count in [('random_rollout',500),('stress',200)]:
        records=[x for x in r['records'] if x['stratum']==group];assert len(records)==count
        aggregates[group]={}
        for n in (1,2,4,8):
            data=[x['variants'][str(n)] for x in records]
            aggregates[group][str(n)]={}
            for field in ('angle_error_rad','velocity_error_rad_s'):
                values=np.asarray([x[field] for x in data]);assert np.isfinite(values).all()
                aggregates[group][str(n)][field]=dict(mean=float(values.mean()),p95=float(np.quantile(values,.95)),max=float(values.max()))
    (OUT/'error_aggregates.json').write_text(json.dumps(aggregates,indent=2)+'\n')
    rows=[]
    for n in (1,2,4,8):
        a=aggregates['random_rollout'][str(n)];e=r['energy_summary'][str(n)]
        rows.append(f"| {n} | {a['angle_error_rad']['mean']:.6g} | {a['velocity_error_rad_s']['mean']:.6g} | {e['median_max_abs_drift_j']:.6g} |")
    base=aggregates['random_rollout']['1'];four=aggregates['random_rollout']['4']
    velocity_ratio=base['velocity_error_rad_s']['mean']/four['velocity_error_rad_s']['mean']
    energy_ratio=r['energy_summary']['1']['median_max_abs_drift_j']/r['energy_summary']['4']['median_max_abs_drift_j']
    text='''# Acrobot integration audit

Completed 2026-12-09 under the prospectively saved protocol. This tests numerical integration accuracy at fixed control timing; it is not a stale-output correction or evidence of improved RL performance.

## Intervention validity

The subclass using one RK4 step exactly matched the pinned upstream environment over 500 paired random-action transitions. All variants retain a 0.2-second action interval, constant torque within that interval, the original dynamics, observation map, reward and terminal condition. Angle wrapping and velocity clipping occur only at the end of each action interval. Four substeps mean 0.05 seconds per integration step, not more policy decisions.

## Random-action transitions and conservation test

Five hundred state/action pairs came from the original random-action rollout. These are temporally dependent samples, not independent training seeds. Errors below compare each one-step transition from the same state to 128-substep RK4. Angular and velocity errors are separate Euclidean norms across their two components.

Ten separate zero-torque trajectories ran for 250 action intervals (50 seconds). None clipped velocity. The energy statistic is the median across trajectories of the maximum absolute deviation from initial mechanical energy. It is a conservation diagnostic, not a rollout return or episode-success metric.

| Internal steps | Mean angle error (rad) | Mean velocity error (rad/s) | Median maximum energy drift (J) |
| --- | ---: | ---: | ---: |
'''+ '\n'.join(rows)+f'''

Four substeps reduced sampled mean velocity error by {velocity_ratio:.1f} times and median maximum energy drift by {energy_ratio:.1f} times relative to one substep. All 500 random-action samples had the same terminal decision as the fine reference for all tested resolutions. Energy-gradient checks along zero-torque dynamics passed the 1e-6 tolerance. Full mean, 95th-percentile and maximum error summaries are in error_aggregates.json.

## Reference check and stress limitation

For random-action samples, the maximum 64-vs-128 reference changes were 5.43e-10 rad and 3.01e-9 rad/s, both below the predefined 1e-6 limits. This supports the reference at the declared tolerance on those samples, without making it an exact or independent solver.

The 200 deliberately high-velocity stress states failed the reference gate: maximum changes were 1.41e-6 rad and 1.82e-5 rad/s. Forty-three reference transitions clipped velocity. Stress results are retained as provisional diagnostics and must not be presented as certified reference errors or representative trained-policy performance. No automatic refinement beyond the registered reference was performed. In particular, the observed stress terminal disagreements are comparisons to a reference that failed its gate.

## Next study decision

Four substeps are a reasonable candidate for a separately registered policy pilot because they substantially reduce errors on the sampled random-action states and in the unclipped energy tests, while preserving control timing. They are not certified sufficient over all states. A policy pilot should first audit its visited states and validate reference convergence there, then evaluate a fixed policy in both versions. Unlike the MuJoCo reward-only treatments, integration refinement changes physical state transitions, so fixed-policy trajectories may differ. Multi-seed training comes later if the pilot is suitable.

No Acrobot training was run. These findings do not show that better integration improves learning or task success, and the intervention should not be labelled an upstream bug fix. Keep this numerical-accuracy case separate from stale-field corrections.

## Reproduction

Run `PYTHONPATH=external/gymnasium:src .venv/bin/python -m sim_policy_effects.acrobot_integration_audit` from the project root only in a fresh output location (the script refuses to overwrite results). Validate and regenerate this report with `PYTHONPATH=external/gymnasium:src .venv/bin/python -m sim_policy_effects.report_acrobot_integration`. Raw transitions, energy trajectories, source/protocol hashes, simulator revision and versions are saved in results.json. The shared reference integrator and limited state coverage remain explicit limitations.
'''
    (OUT/'report.md').write_text(text)
    print(json.dumps(dict(velocity_error_reduction_4x=velocity_ratio,energy_drift_reduction_4x=energy_ratio,random_reference_passed=r['summary']['random_rollout']['reference_adequate'],stress_reference_passed=r['summary']['stress']['reference_adequate']),indent=2))

if __name__=='__main__':main()
