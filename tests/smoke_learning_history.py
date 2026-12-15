"""End-to-end smoke checks for every study and both training/evaluation treatments."""
import concurrent.futures,json,os,subprocess,time
from pathlib import Path
from sim_policy_effects.learning_history import ROOT,BASE,STUDIES,expected_source,save
OUT=BASE/('smoke_'+str(time.time_ns()));OUT.mkdir()
def run(study,treatment):
    out=OUT/f'{study}_{treatment}';out.mkdir()
    def call(mode,version):
        env=os.environ.copy();env.update(PYTHONPATH=str(expected_source(study,version))+':'+str(ROOT/'src'),
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        cmd=[str(ROOT/'.venv/bin/python'),'-m','sim_policy_effects.learning_history',mode,'--study',study,
            '--treatment',version,'--seed','99','--output',str(out),'--episodes','2','--smoke']
        with (out/f'{mode}_{version}.log').open('w') as f:
            proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if proc.returncode:raise RuntimeError(f'{study}/{treatment}/{mode}/{version}: '+(out/f'{mode}_{version}.log').read_text()[-1500:])
    call('train',treatment)
    for version in ['original','changed']:call('evaluate',version)
    call('validate',treatment)
    return dict(study=study,treatment=treatment,passed=True,path=str(out))
results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    futures=[pool.submit(run,s,t) for s in STUDIES for t in ['original','changed']]
    for f in concurrent.futures.as_completed(futures):
        r=f.result();results.append(r);print(json.dumps(r),flush=True)
save(BASE/'smoke_validation.json',dict(passed=len(results)==12,runs=results))
print('All 12 smoke configurations passed',flush=True)
