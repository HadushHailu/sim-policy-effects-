"""Verify history recording does not perturb optimizer or replay-buffer results."""
from pathlib import Path
import json,tempfile
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure
from sim_policy_effects.learning_history import make_env,config,RECORDED,PLAIN,History

def main():
    torch.set_num_threads(1);results=[]
    for study in ['reacher_ppo','ant_sac','acrobot_dqn']:
        algo=study.split('_')[-1];target=2048 if algo=='ppo' else 128;interval=1024 if algo=='ppo' else 64
        folder=Path(tempfile.mkdtemp(prefix='history-invariance-'))
        models=[]
        for recording in [False,True]:
            out=folder/str(recording);out.mkdir()
            env=Monitor(make_env(study,'original'),filename=str(out/'episodes.monitor.csv'))
            cls=RECORDED[algo] if recording else PLAIN[algo]
            model=cls('MlpPolicy',env,**config(study,99,True))
            model.set_logger(configure(str(out/'logger'),['csv']))
            if recording:
                h=History(out,target,interval);model.history=h;h.checkpoint(model)
            model.learn(total_timesteps=target,log_interval=1)
            if recording:h.handle.close()
            models.append(model);env.close();model.logger.close()
        a,b=models
        assert a.policy.state_dict().keys()==b.policy.state_dict().keys()
        for k,v in a.policy.state_dict().items():assert torch.equal(v,b.policy.state_dict()[k]),(study,k)
        assert np.array_equal(a._last_obs,b._last_obs)
        if algo!='ppo':
            for key in ['observations','next_observations','actions','rewards','dones']:
                assert np.array_equal(getattr(a.replay_buffer,key),getattr(b.replay_buffer,key)),(study,key)
        index=json.loads((folder/'True/checkpoints.json').read_text())
        assert [i['step'] for i in index]==[0,interval,target]
        for item in index:
            loaded=PLAIN[algo].load(folder/'True'/item['path'],device='cpu')
            assert loaded.num_timesteps==item['step']
        c=PLAIN[algo].load(folder/'True'/index[-1]['path'],device='cpu')
        assert np.array_equal(b.predict(b._last_obs,deterministic=True)[0],c.predict(b._last_obs,deterministic=True)[0])
        results.append(dict(study=study,recording_preserves_policy_and_rng=True,reload_verified=True))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
