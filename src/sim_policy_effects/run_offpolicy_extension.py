import concurrent.futures,json,os,subprocess
from pathlib import Path
root=Path('/home/hadush/Documents/Projects/sim-policy-effects');base=root/'04_experiments/main_runs/offpolicy_extension';env=os.environ.copy();env['PYTHONPATH']='external/gymnasium:src'
def run(algorithm,seed,treatment):
    out=base/algorithm/('pilot0_original' if seed==0 else f'seed{seed}_{treatment}');out.mkdir(parents=True,exist_ok=True)
    with (out/'training.log').open('w') as log:
        result=subprocess.run([str(root/'.venv/bin/python'),'-m','sim_policy_effects.offpolicy_extension','--algorithm',algorithm,'--seed',str(seed),'--treatment',treatment],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    print(f'{algorithm} seed {seed} {treatment}: exit {result.returncode}',flush=True)
    return algorithm,seed,treatment,result.returncode
failures=[];gates={}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    pending={pool.submit(run,a,0,'original') for a in ('sac','dqn')}
    while pending:
        done,pending=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
        for future in done:
            a,seed,treatment,code=future.result()
            if code:
                failures.append((a,seed,treatment,code));continue
            if seed==0:
                result=json.loads((base/a/'pilot0_original/results.json').read_text());gates[a]=result['pilot_gate_passed']
                print(f'{a} pilot gate: {gates[a]}',flush=True)
                if gates[a]:
                    for s in range(1,6):
                        for t in ('original','changed'):pending.add(pool.submit(run,a,s,t))
(base/'execution_summary.json').write_text(json.dumps(dict(gates=gates,failures=failures),indent=2)+'\n')
assert not failures,failures
