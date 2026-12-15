"""Bounded, restartable queue for all prespecified learning-history runs."""
from pathlib import Path
import concurrent.futures, fcntl, json, os, subprocess, sys, threading, time, shutil
from .learning_history import ROOT, BASE, STUDIES, now, save, digest, expected_source

LOCK=threading.Lock()
STATUS={}
def environment(study,treatment):
    env=os.environ.copy()
    env.update(PYTHONPATH=str(expected_source(study,treatment))+os.pathsep+str(BASE/'frozen_src'),
        SIM_POLICY_ROOT=str(ROOT),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    return env

def command(mode,job,treatment=None):
    return [str(ROOT/'.venv/bin/python'),'-m','sim_policy_effects.learning_history',mode,
        '--study',job['study'],'--seed',str(job['seed']),'--treatment',treatment or job['treatment'],
        '--output',str(BASE/job['id']),'--episodes','50']

def state(job,stage,**extra):
    with LOCK:
        STATUS[job['id']]={'stage':stage,'updated':now(),**extra}
        counts={k:sum(x['stage']==k for x in STATUS.values()) for k in sorted({x['stage'] for x in STATUS.values()})}
        save(BASE/'queue_status.json',dict(updated=now(),pid=os.getpid(),counts=counts,runs=STATUS))

def worker(job,hashes):
    out=BASE/job['id'];out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():state(job,'complete',reused=True);return True
    try:
        for path,h in hashes.items():
            if digest(path)!=h:raise RuntimeError('Frozen source changed: '+path)
        if shutil.disk_usage(BASE).free < 4*2**30: raise RuntimeError('Disk reserve: not starting a new run')
        stages=[] if (out/'training_complete.json').exists() else [('train',job['treatment'])]
        stages += [('evaluate','original'),('evaluate','changed'),('validate',job['treatment'])]
        for mode,treatment in stages:
            state(job,mode,evaluation_treatment=treatment if mode=='evaluate' else None)
            with (out/f'{mode}_{treatment}.log').open('a') as log:
                result=subprocess.run(command(mode,job,treatment),cwd=ROOT,env=environment(job['study'],treatment),stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{mode}/{treatment} exited {result.returncode}; see {out}/{mode}_{treatment}.log')
        state(job,'complete');return True
    except Exception as exc:
        state(job,'failed',error=str(exc));print(str(exc),flush=True);return False

def main():
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'queue.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=json.loads((BASE/'queue_plan.json').read_text())
        jobs=plan['jobs'];STATUS.update({j['id']:{'stage':'queued'} for j in jobs})
        failures=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            it=iter(jobs);pending={}
            for _ in range(3):
                j=next(it);pending[pool.submit(worker,j,plan['source_hashes'])]=j
            while pending:
                done,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
                for f in done:
                    j=pending.pop(f)
                    if not f.result():failures.append(j['id'])
                    if shutil.disk_usage(BASE).free < 4*2**30:
                        for remaining in it:state(remaining,'not_started',error='Disk reserve reached')
                        continue
                    next_job=next(it,None)
                    if next_job:pending[pool.submit(worker,next_job,plan['source_hashes'])]=next_job
        all_complete=all(x['stage']=='complete' for x in STATUS.values())
        summary=dict(finished=now(),all_complete=all_complete,failures=failures,
            completed=sum(x['stage']=='complete' for x in STATUS.values()),planned=len(jobs))
        save(BASE/'queue_summary.json',summary)
        if all_complete:
            env=environment('ant_ppo','original')
            result=subprocess.run(['/usr/bin/python3',str(BASE/'frozen_src/sim_policy_effects/plot_learning_history.py')],cwd=ROOT,env=env)
            summary['plot_exit_code']=result.returncode;save(BASE/'queue_summary.json',summary)
        print(json.dumps(summary),flush=True)
        if not all_complete:sys.exit(1)
if __name__=='__main__':main()
