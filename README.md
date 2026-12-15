# Simulator Fidelity and Policy Performance in Reinforcement Learning

Research code for studying how simulator consistency corrections and numerical integration refinement affect reinforcement learning policies. The experiments separate changes in reported rewards, fixed-policy behavior, and outcomes after retraining.

## Paper

[Simulator Fidelity and Policy Performance in Reinforcement Learning](https://www.researchgate.net/publication/419356030_Simulator_Fidelity_and_Policy_Performance_in_Reinforcement_Learning) — available on ResearchGate.

## Experiments

| Environment | Intervention or comparison | Learners |
|---|---|---|
| Reacher | Synchronize position-derived observations and rewards | PPO |
| Pusher | Synchronize position-derived observations and rewards | PPO |
| Ant | Synchronize reward timing; check fixed-policy trajectory agreement | PPO, SAC |
| Acrobot | Replace one RK4 step with four substeps per unchanged action interval | PPO, DQN |
| InvertedDoublePendulum | Compare one-ULP perturbations under shared actions and independent feedback | Fixed PPO policies |

The intervention studies cross original/modified training with original/modified evaluation. Physical outcomes accompany reported returns: reconstructed physical return for Reacher, object progress for Pusher, displacement and survival for Ant, and capped episode length and success for Acrobot.

InvertedDoublePendulum is a separate sensitivity experiment, not a correction comparison. Humanoid scripts are retained from discontinued pilot work and do not contribute a main comparative result.

The continuous-training extension covers 70 runs, with 21 checkpoints per run and 50 matched evaluation resets per checkpoint and evaluation version. Its seed identifiers overlap earlier stages; the reruns should not be pooled with those stages as additional independent seeds.

## Repository contents

- `src/sim_policy_effects/`: intervention implementations, training, evaluation, analysis, and reporting scripts.
- `tests/test_learning_history.py`: verifies that history recording preserves policies, observations, and replay contents, and that checkpoints reload correctly.
- `tests/smoke_learning_history.py`: training-history smoke checks.
- `09_reproducibility/environments/pilot-requirements.txt`: captured dependency versions from the research environment.

The repository contains source code and this README. The manuscript, figures, study documents, datasets, trained checkpoints, execution logs, virtual environment, and external simulator checkouts are excluded. Analysis and reporting scripts expect locally generated experiment outputs; those outputs are not bundled.

## Setup

The original execution environment used Python 3.12 on Linux. Run commands from the repository root. There is no installation package configuration; expose `src` through `PYTHONPATH`.

```bash
git clone git@github.com:HadushHailu/sim-policy-effects-.git
cd sim-policy-effects-
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r 09_reproducibility/environments/pilot-requirements.txt
export SIM_POLICY_ROOT="$PWD"
```

The requirements file is an environment snapshot, not a tested portable lockfile. Some versions, including the CPU-specific PyTorch build, may require the package index used by the original environment. Installation from a fresh machine has not been validated.

### Pinned simulator sources

A normal `pip install gymnasium` is insufficient for the comparative runs: scripts use specific source checkouts and, in some cases, verify their locations. Prepare the following trees from the upstream repository:

```bash
mkdir -p external/worktrees
git clone https://github.com/Farama-Foundation/Gymnasium.git external/gymnasium
git -C external/gymnasium checkout --detach 87e6a07ddda432501f58c50c830cd0c6bb68f19b

git -C external/gymnasium worktree add --detach ../worktrees/reacher-stale 50e9f44950ec7bee21e9c1213543a861a4a7839c
git -C external/gymnasium worktree add --detach ../worktrees/reacher-corrected 50e9f44950ec7bee21e9c1213543a861a4a7839c
git -C external/worktrees/reacher-corrected restore --source=45647474f0248d249657fa02c95ffafa478164ae -- gymnasium/envs/mujoco/reacher_v4.py gymnasium/envs/mujoco/reacher_v5.py

git -C external/gymnasium worktree add --detach ../worktrees/pusher-stale e6be96abfb0a9df36da5e7884522c4f1f2432e53
git -C external/gymnasium worktree add --detach ../worktrees/pusher-corrected e6be96abfb0a9df36da5e7884522c4f1f2432e53
git -C external/worktrees/pusher-corrected restore --source=e572570e20510fc6632b1e41d41a95f5271d2ae2 -- gymnasium/envs/mujoco/pusher_v5.py
```

Only the listed environment files are restored into the corrected trees. In particular, the Reacher correction commit includes an unrelated action-wrapper change that is excluded from this comparison. The corrected trees intentionally have uncommitted environment-file changes.

Ant synchronization and Acrobot refinement are implemented in the project code. Simulator revisions above identify the study configuration; they are not recommendations to use an outdated simulator for unrelated work.

## Verification

After installing dependencies and preparing the simulator trees:

```bash
export PYTHONPATH="$PWD/external/worktrees/reacher-stale:$PWD/src"
python tests/test_learning_history.py
```

This short check exercises PPO, SAC, and DQN with and without history recording, compares resulting policies and replay buffers, and checks checkpoint reloads. It writes temporary files under the system temporary directory. It does not reproduce the full experiments. These checks passed in the existing research environment before the initial code push.

## Running and analyzing experiments

Use module entry points from the repository root. For example, inspect the training-history interface with:

```bash
PYTHONPATH="$PWD/external/worktrees/reacher-stale:$PWD/src" \
  python -m sim_policy_effects.learning_history --help
```

`learning_history` exposes `train`, `evaluate`, and `validate` modes. Choose the matching simulator source on `PYTHONPATH`: Reacher/Pusher use their respective stale or corrected worktree, and Ant/Acrobot use `external/gymnasium`. Treatment identifiers in this module are `original` and `changed`.

Important entry points:

| Module | Purpose |
|---|---|
| `learning_history` | Continuous training and checkpoint evaluation |
| `prepare_learning_queue` | Freeze source files and construct the 70-run queue |
| `run_learning_history` | Execute the saved queue |
| `plot_learning_history` | Visualize saved training and evaluation histories |
| `ant_sync_study` | Ant synchronization implementation and mechanism probes |
| `acrobot_integration_audit` | Acrobot integration accuracy checks |
| `offpolicy_extension` | SAC/DQN configurations and extension utilities |
| `analyze_reacher_2x2`, `analyze_pusher_2x2` | Crossed evaluation analyses |
| `analyze_idp_multiseed` | Multi-policy perturbation analysis |

The full queue is not a one-command reproduction release. In addition to simulator sources and dependencies, `prepare_learning_queue` requires a local `04_experiments/main_runs/learning_curves/protocol.md`, which is intentionally excluded from this repository. Full analyses also require their corresponding experiment artifacts. Do not substitute an empty protocol merely to bypass this requirement.

Some earlier scripts retain assumptions about the original directory layout. `SIM_POLICY_ROOT` is supported by the history workflow but is not a universal override for every module. Inspect the relevant entry point before launching a long run.

## Interpretation

A simulator correction and a policy-performance improvement are distinct claims. Compare training treatments under a common evaluator, retain unsuccessful episodes, and report success or survival alongside task metrics. Training seeds—not evaluation episodes—are the independent units for the reported training-effect uncertainty. Checkpoint bootstrap intervals are exploratory and pointwise; an interval containing zero does not establish equivalence.
