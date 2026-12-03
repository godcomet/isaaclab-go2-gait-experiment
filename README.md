# Go2 feet_air_time reward experiment (Isaac Lab 3.0)

How does the weight of the `feet_air_time` reward change the gait of a Unitree Go2 trained with PPO
in Isaac Lab? This repository holds the scripts, raw results and videos of that experiment. The
training itself uses Isaac Lab's built-in task `Isaac-Velocity-Flat-UnitreeGo2`; everything here is
code I wrote around it (experiment runs, a gait evaluation script, video recording).

![comparison: B w=0.0, baseline w=0.25, A w=1.0 walking at 1.0 m/s](media/go2_feet_air_time_compare_preview.png)

Videos: [side by side](media/go2_feet_air_time_compare.mp4), [0.5x speed](media/go2_feet_air_time_compare_slow.mp4). Green arrow = command, blue arrow = actual velocity.

## Setup

| | |
|---|---|
| Hardware | NVIDIA DGX Spark (GB10, aarch64), Ubuntu 24.04, driver 580.178.04, CUDA 13.0 |
| Isaac Sim | 6.2.0, built from source (`isaac-sim/IsaacSim` tag `v6.2.0`) |
| Isaac Lab | `release/3.0.0` at commit `4b081ff69`, installed into Isaac Sim's Python |
| RL | rsl_rl PPO, 4096 envs, 300 iterations, seed 42, PhysX (`physics=isaacsim_physx`) |

Setup followed NVIDIA's DGX Spark Isaac playbook (https://build.nvidia.com/spark/isaac).
On aarch64 every Isaac command needs `LD_PRELOAD=...:/lib/aarch64-linux-gnu/libgomp.so.1`
(the scripts set it in `scripts/common.sh`).

## Experiment

`feet_air_time` rewards each touchdown with `(air time - 0.5 s)`, so short steps are penalized.
The baseline policy (weight 0.25) logged a negative value for the whole run, i.e. a quick shuffling
gait. Only this weight was changed, with a Hydra override and no code edits:

```bash
./isaaclab.sh train --rl_library rsl_rl --task Isaac-Velocity-Flat-UnitreeGo2 --seed 42 \
  physics=isaacsim_physx --viz none env.rewards.feet_air_time.weight=1.0
```

| Run | weight |
|---|---|
| B | 0.0 |
| baseline | 0.25 (task default) |
| A | 1.0 |

### Why the training curves were not enough

- `Train/mean_reward` is not comparable across runs: changing a weight changes the reward itself
  (B scored highest only because one penalty term was gone).
- `Episode_Reward/*` is logged after multiplying by the weight, and a term with weight 0 is not
  computed at all (`isaaclab/managers/reward_manager.py`), so B's gait was invisible in the logs.

So `eval_gait.py` measures the gait directly from the contact sensor and robot state.

## Results

256 envs x 20 s per policy and condition, play config (no observation noise, no pushes).
Raw data: `results/gait.jsonl`.

| Condition | Metric | B (0.0) | baseline (0.25) | A (1.0) |
|---|---|---|---|---|
| 1.0 m/s straight | mean air time (s) | 0.062 | 0.077 | **0.115** |
| 1.0 m/s straight | forward speed (m/s) | 0.78 | 0.84 | **1.04** |
| 1.0 m/s straight | mean joint torque (N m) | 3.87 | 3.91 | **3.44** |
| 1.0 m/s straight | falls | 29 | 197 | **1** |
| 0.5 m/s straight | falls | 419 | 2146 | **75** |
| random commands | mean air time (s) | 0.065 | 0.070 | **0.119** |
| random commands | falls | 24 | 76 | **11** |

- Air time rises with the weight in every condition (0.0 < 0.25 < 1.0); even A stays far below 0.5 s.
- I expected a trade-off against velocity tracking. Instead A tracked best, used less torque and
  fell least.
- The baseline reported ~5 % falls in training, but fell about every 2 s (median 104 steps) when
  commanded 0.5 m/s straight. Falls were not a reset artifact (none within 25 steps of a reset) and
  not robot-robot collisions (same result with 10 m env spacing).
- **Limitation:** one seed per weight. The air-time ordering is consistent across conditions; the
  fall counts may include seed variance and need more seeds to confirm.

## Files

```
eval_gait.py              gait evaluation (reuses Isaac Lab's rsl_rl play backend)
scripts/common.sh         paths, task name, LD_PRELOAD, run directories
scripts/train_airtime.sh  train with given feet_air_time weights
scripts/eval_all.sh       evaluate runs x {random, 1.0, 0.5 m/s} -> results/gait.jsonl
scripts/record_videos.sh  side-view clips at 1.0 m/s + side-by-side comparison
scripts/summarize.py      print results/gait.jsonl as a table
results/gait.jsonl        raw evaluation results
media/                    per-policy clips and comparison videos (normal and 0.5x)
```

Checkpoints and TensorBoard logs are not in this repository; they stay in
`IsaacLab/logs/rsl_rl/unitree_go2_flat/<run>/`.

## Reproduce

```bash
scripts/train_airtime.sh 0.25 1.0 0.0     # ~5 min per run on DGX Spark
# set DEFAULT_RUNS in scripts/common.sh to the new run directories, then
scripts/eval_all.sh
scripts/record_videos.sh                  # needs moviepy>=1.0.3,<2 in Isaac Sim's Python
```
