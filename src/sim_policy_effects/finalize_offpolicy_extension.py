"""Finish the active experiment batch once workers exit; no new runs are launched."""
import csv,json,os,subprocess,time
from pathlib import Path
ROOT=Path('04_experiments/main_runs/offpolicy_extension')
def status(value):
    p=ROOT/'finalization_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def main():
    start=time.monotonic();status(dict(stage='waiting_for_workers'))
    while not (ROOT/'execution_summary.json').exists():
        if time.monotonic()-start>6*60*60:raise TimeoutError('Worker completion marker not received within six hours; inspect training progress.')
        time.sleep(10)
    execution=json.loads((ROOT/'execution_summary.json').read_text())
    if execution['failures']:raise RuntimeError(f"Training worker failures: {execution['failures']}")
    status(dict(stage='validating_and_reporting'))
    with (ROOT/'final_analysis.log').open('w') as log:
        subprocess.run(['.venv/bin/python','-m','sim_policy_effects.report_offpolicy_extension'],check=True,stdout=log,stderr=subprocess.STDOUT)
    analysis=json.loads((ROOT/'analysis.json').read_text())
    path=Path('02_study_design/experiment_registry.csv')
    with path.open(newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
    for algorithm,ident in [('sac','C-ANT-SAC-001'),('dqn','C-ACR-DQN-001')]:
        item=analysis[algorithm]
        for row in rows:
            if row['experiment_id']!=ident:continue
            if not item['pilot_gate_passed']:
                row.update(status='pilot_gate_failed_comparison_not_run',prerequisites='Fixed pilot learning criterion failed; retained results; no automatic tuning or extension')
            else:
                metric='mean_displacement' if algorithm=='sac' else 'mean_length'
                e=item['effects'][metric]['training_effect_changed_eval'];ci=e['seed_bootstrap_95ci']
                row.update(status='five_pair_exploratory_complete',prerequisites=f"Changed-evaluation training effect {e['mean']:+.6f} {metric}; five-seed interval [{ci[0]:.6f},{ci[1]:.6f}]; checks passed={item['all_checks_passed']}; see offpolicy_extension/report.md")
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,quoting=csv.QUOTE_ALL);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)
    for algorithm,envname in [('sac','ant'),('dqn','acrobot')]:
        item=analysis[algorithm];path=Path(f'03_environment_audits/{envname}/audit.md');heading=f'## Finalized {algorithm.upper()} extension (2026-12-10)'
        current=path.read_text()
        if heading in current:continue
        if item['pilot_gate_passed']:
            metric='mean_displacement' if algorithm=='sac' else 'mean_length';e=item['effects'][metric]['training_effect_changed_eval'];ci=e['seed_bootstrap_95ci']
            message=f"All five paired seeds completed. Primary changed-training minus original-training effect under changed evaluation: {e['mean']:+.6f} {metric}, exploratory seed-bootstrap interval [{ci[0]:.6f},{ci[1]:.6f}]. Per-seed effects: {e['per_seed']}. Mechanism/reference checks passed: {item['all_checks_passed']}. Read the full cell table and success/survival outcomes alongside this primary metric. No universal benefit/harm or equivalence claim follows."
        else:message='The learning gate failed; comparative training was not run. Pilot results are retained.'
        path.write_text(current+'\n'+heading+'\n\n'+message+' See `04_experiments/main_runs/offpolicy_extension/report.md` and `analysis.json`. Pilot seed 0 is excluded from main estimates; all planned main outcomes are retained.\n')
    status(dict(stage='complete',report=str((ROOT/'report.md').resolve()),analysis=str((ROOT/'analysis.json').resolve()),gates=execution['gates']))
    print('Validated reports and registry updates complete.',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as exc:
        status(dict(stage='failed',error=repr(exc)));raise
