"""Refined-trained counterparts for the exploratory Acrobot 2x2 study."""
import argparse,hashlib,inspect,json,subprocess
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from . import acrobot_policy_pilot as p
ROOT=Path('04_experiments/main_runs/acrobot_training_2x2')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,choices=range(1,6),required=True);args=parser.parse_args()
    torch.set_num_threads(1)
    p.OUT=ROOT/f'seed{args.seed}';p.OUT.mkdir(parents=True,exist_ok=True)
    if (p.OUT/'manifest.json').exists():raise RuntimeError('Refusing overwrite')
    previous=json.loads(Path('04_experiments/pilots/acrobot_fixed_policy/manifest.json').read_text())
    for name,h in previous['hashes'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
    config={**previous['config'],'seed':args.seed}
    sources=[Path(__file__),Path(inspect.getfile(p)),Path(inspect.getfile(p.integrate)),Path(inspect.getfile(p.AcrobotEnv)),ROOT/'protocol.md']
    p.save('manifest.json',dict(training_substeps=4,config=config,target=204800,gymnasium=p.gym.__version__,numpy=np.__version__,torch=torch.__version__,stable_baselines3=p.stable_baselines3.__version__,
        source_revision=subprocess.check_output(['git','-C','external/gymnasium','rev-parse','HEAD'],text=True).strip(),hashes={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources}))
    env=p.make(4)
    try:
        model=PPO('MlpPolicy',env,verbose=0,**config);model.learn(total_timesteps=204800,callback=p.Progress());assert model.num_timesteps==204800;model.save(p.OUT/'policy')
    finally:env.close()
    p.save('progress.json',dict(status='evaluating',steps=model.num_timesteps,target=204800))
    original=p.evaluate(model,1);refined=p.evaluate(model,4);pairs=[]
    for a,b in zip(original,refined):
        assert a['seed']==b['seed'];common=list(zip(a['trajectory'],b['trajectory']))
        pairs.append(dict(seed=a['seed'],length_delta=b['length']-a['length'],success_delta=int(b['success'])-int(a['success']),return_delta=b['return_value']-a['return_value'],
            action_disagreements=sum(x['action']!=y['action'] for x,y in common),common_steps=len(common)))
    numerical=dict(original_visited=p.audit(model,original),refined_visited=p.audit(model,refined));p.save('numerical_audit.json',numerical)
    p.save('evaluation.json',dict(training_seed=args.seed,original=original,refined=refined,pairs=pairs,checkpoint_sha256=hashlib.sha256((p.OUT/'policy.zip').read_bytes()).hexdigest()))
    p.save('progress.json',dict(status='complete',steps=model.num_timesteps,target=204800))
    print(json.dumps(dict(seed=args.seed,mean_length_delta=float(np.mean([r['length_delta'] for r in pairs])))),flush=True)

if __name__=='__main__':main()
