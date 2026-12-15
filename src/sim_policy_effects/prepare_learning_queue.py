"""Freeze code and construct the complete queue before launching any full run."""
from pathlib import Path
import shutil
from .learning_history import ROOT,BASE,STUDIES,save,digest,now

def main():
    if (BASE/'queue_plan.json').exists():raise RuntimeError('Queue plan already exists; do not overwrite')
    frozen=BASE/'frozen_src/sim_policy_effects';frozen.mkdir(parents=True,exist_ok=True)
    for source in (ROOT/'src/sim_policy_effects').glob('*.py'):shutil.copy2(source,frozen/source.name)
    jobs=[]
    for i in range(10):
        for study,spec in STUDIES.items():
            if i>=len(spec['seeds']):continue
            seed=spec['seeds'][i]
            for treatment in ['original','changed']:
                jobs.append(dict(id=f'{study}/seed{seed}_{treatment}',study=study,seed=seed,treatment=treatment))
    assert len(jobs)==70
    files=list(frozen.glob('*.py'))+[BASE/'protocol.md']
    for folder in [ROOT/'external/gymnasium']+list((ROOT/'external/worktrees').iterdir()):
        if not folder.is_dir():continue
        files+=list((folder/'gymnasium').rglob('*.py'))
        files+=list((folder/'gymnasium/envs/mujoco/assets').rglob('*.xml'))
    hashes={str(p.resolve()):digest(p) for p in files}
    save(BASE/'queue_plan.json',dict(created=now(),studies=STUDIES,jobs=jobs,workers=3,
        evaluation_episodes=50,checkpoint_count_per_run=21,source_hashes=hashes,
        final_replay_buffers=True,disk_reserve_GiB=3))
    print(f'Frozen {len(hashes)} source files; queued {len(jobs)} runs.')
if __name__=='__main__':main()
