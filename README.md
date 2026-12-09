# quadruped-rl: Unitree Go1 velocity tracking with MuJoCo and a from-scratch PPO

A Go1 quadruped (MuJoCo Menagerie model) learns a joystick-style task: track a commanded
body velocity (vx, vy) and yaw rate. Everything is native MuJoCo on CPU plus a small
PyTorch PPO (asymmetric actor-critic, KL-adaptive learning rate) written for this repo.

| walk (vx 0.8) | turn (wz 1.0) | push recovery |
|---|---|---|
| ![walk](docs/media/walk.gif) | ![turn](docs/media/turn.gif) | ![push](docs/media/push.gif) |

`docs/media/early_iter10.gif` is the iter-10 policy for comparison (it stands without
having learned to walk), `docs/media/reward_curve.png` the training curves,
`docs/media/eval.png` the evaluation plot and `docs/media/bench.png` the throughput benchmark.

## Training status (read this first)

Training was **stopped at about 3.8M env steps (iter 1238, ~1500 s of wall time) by a process
restart**, not by convergence. The planned run was 150 minutes. The policy was still improving
slowly, so all numbers below are for a partially trained policy (`checkpoints/main/final.pt`, a
copy of `latest.pt` at iter 1238). Training ran on CPU (about 2,500 env steps/s with 8 workers);
the CUDA path crashed with an unknown CUDA error on the dev laptop, and CPU rollouts were faster
than GPU anyway for this small network.

Final training-log values: fall rate 3.5%, linear-velocity error 0.098 m/s, yaw error 0.122 rad/s.

## Task and design

- Control at 50 Hz (10 physics substeps at 500 Hz); the policy outputs joint-position offsets
  (scale 0.25) around the standing pose, tracked by a PD controller, torque-limited.
- Observation (actor): proprioception + command + last action, with noise. The critic also sees
  privileged state (`PRIV_DIM`). Domain randomisation: friction, mass, PD gains, pushes.
- Reward terms (all in `src/qrl/env.py`): linear and yaw velocity tracking, minus penalties
  on z-velocity, roll/pitch rate, orientation, torque, action rate, plus feet air time, hip
  pose and a termination penalty.
- **All environment, observation and reward definitions live in one module,
  `src/qrl/env.py`** so they can be ported to JAX/MJX without touching training code.

## Results

Evaluation: 50 seeded episodes (500 control steps = 10 s each) per scenario,
`qrl eval --ckpt checkpoints/main/final.pt --episodes 50 --tag eval_final`
(raw numbers in `results/eval_final.csv`). RMSE in m/s (linear) and rad/s (yaw).

| scenario | cmd | lin RMSE | yaw RMSE | fall rate |
|---|---|---|---|---|
| stand | (0, 0, 0) | 0.005 | 0.009 | 0% |
| forward 0.5 | (0.5, 0, 0) | 0.037 | 0.033 | 0% |
| forward 1.0 | (1.0, 0, 0) | 0.075 | 0.064 | 0% |
| backward | (-0.4, 0, 0) | 0.058 | 0.049 | 0% |
| lateral | (0, 0.3, 0) | 0.117 | 0.044 | 0% |
| turn | (0, 0, 1.0) | 0.014 | 0.047 | 0% |
| arc | (0.5, 0, 0.5) | 0.055 | 0.031 | 0% |

Robustness at command (0.5, 0, 0):

| condition | lin RMSE | fall rate |
|---|---|---|
| friction 0.8 (nominal) | 0.037 | 0% |
| friction 0.3 / 0.2 (below train range 0.4+) | 0.043 / 0.023 | 0% / 0% |
| friction 1.6 / 2.0 (above train range 1.25) | 0.468 / 0.902 | 100% / 100% |
| push 0.5 m/s every 2 s | 0.115 | 0% |
| push 1.0 m/s every 2 s | 0.332 | 60% |
| push 1.5 m/s every 2 s | 0.620 | 98% |
| training randomisation + noise + pushes | 0.086 | 2% |

Honest caveats: the policy fails on high-friction floors outside the training range (it falls
within about 1.7 s), and large pushes (1.0 m/s and above) knock it over often. Both are
consistent with an under-trained policy and a narrow friction range; neither was tuned further
because the run was cut short.

## Throughput (`qrl bench`, CPU, this laptop)

| setup | env steps/s |
|---|---|
| 1 env, 1 process | 1,995 |
| 8 envs / 1 worker | 788 |
| 16 envs / 2 workers | 2,924 |
| 32 envs / 4 workers | 5,347 |
| 64 envs / 8 workers | 7,671 |

The benchmark machine was shared with other load; training itself ran at ~2,500 steps/s
including policy inference and PPO updates. Per-iteration PPO update time was 0.024 s on CPU
vs 0.013 s on CUDA, but CUDA rollouts were slower (0.165 s vs 0.074 s), so CPU won overall.

## Usage

```bash
uv sync                                   # installs the CUDA 12.8 torch wheels (see Linux)
scripts/fetch_assets.sh                   # or scripts\fetch_assets.ps1 on Windows
uv run qrl train --run main --minutes 150 --device cpu
uv run qrl eval --ckpt checkpoints/main/latest.pt --episodes 50
uv run qrl render --ckpt checkpoints/main/latest.pt --cmd 0.8 0 0 --out docs/media/walk.gif
uv run qrl bench && uv run qrl plot
uv run pytest
```

`scripts/train_supervised.sh <run> <minutes>` relaunches training from `latest.pt` if the
process dies (this was needed on a memory-starved machine).

## Linux (Ubuntu 24.04)

- Paths are `pathlib`-based (set `QRL_ROOT` to relocate the data directory); nothing is
  Windows-specific. `scripts/fetch_assets.sh` mirrors the PowerShell script.
- `MUJOCO_GL` is left to the environment: use `MUJOCO_GL=egl` headless (or `osmesa`), `glfw` with
  a display. Rendering needs it only for `qrl render`.
- The torch CUDA index (`https://download.pytorch.org/whl/cu128`) serves Linux wheels too, so
  `uv sync` works unchanged; for CPU-only use another index in `pyproject.toml`.
- Multiprocessing uses the `spawn` context everywhere, which behaves the same on Linux.
- For a MuJoCo MJX / Playground port, reuse `src/qrl/env.py` (config, observation and reward
  definitions); `vec_env.py`, `train.py` and `ppo.py` are the CPU-specific parts.
