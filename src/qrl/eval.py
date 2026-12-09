"""Seeded evaluation: tracking RMSE, fall rate, episode length, robustness."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .assets import RESULTS
from .env import Go1VelocityEnv, make_cfg
from .ppo import load_checkpoint

EVAL_STEPS = 500  # 10 s
WARMUP = 50  # ignore first 1 s for RMSE
NOMINAL = dict(randomize=False, obs_noise=False, push=False, episode_len=EVAL_STEPS)

TRACKING = {
    "stand (0,0,0)": (0.0, 0.0, 0.0),
    "fwd 0.5": (0.5, 0.0, 0.0),
    "fwd 1.0": (1.0, 0.0, 0.0),
    "back -0.4": (-0.4, 0.0, 0.0),
    "lateral 0.3": (0.0, 0.3, 0.0),
    "turn 1.0 rad/s": (0.0, 0.0, 1.0),
    "arc (0.5,0,0.5)": (0.5, 0.0, 0.5),
}
FWD = (0.5, 0.0, 0.0)
ROBUST = {
    "friction 0.8 (nominal)": dict(friction=0.8),
    "friction 0.3 (< train 0.4)": dict(friction=0.3),
    "friction 0.2 (< train 0.4)": dict(friction=0.2),
    "friction 1.6 (> train 1.25)": dict(friction=1.6),
    "friction 2.0 (> train 1.25)": dict(friction=2.0),
    "push 0.5 m/s every 2 s": dict(push_vel=0.5),
    "push 1.0 m/s every 2 s": dict(push_vel=1.0),
    "push 1.5 m/s every 2 s": dict(push_vel=1.5),
    "train DR+noise+pushes": dict(full_dr=True),
}

_model = None


def _init(ckpt):
    global _model
    torch.set_num_threads(1)
    _model, _ = load_checkpoint(ckpt, "cpu")


def run_episode(model, cmd, seed, env_over=None, friction=None, steps=EVAL_STEPS, env=None):
    over = {**NOMINAL, **(env_over or {}), "fixed_cmd": cmd}
    env = env or Go1VelocityEnv(make_cfg(**over))
    opts = {"command": cmd}
    if friction is not None:
        opts["friction"] = friction
    obs, _ = env.reset(seed=seed, options=opts)
    errs, vels, terminated, n = [], [], False, 0
    for n in range(1, steps + 1):  # noqa: B007
        with torch.no_grad():
            a = model.act(torch.as_tensor(obs).unsqueeze(0))[0].numpy()
        obs, _, terminated, truncated, info = env.step(a)
        vx, vy, wz = info["vel"]
        vels.append((vx, vy, wz))
        errs.append(((cmd[0] - vx) ** 2 + (cmd[1] - vy) ** 2, (cmd[2] - wz) ** 2))
        if terminated or truncated:
            break
    errs, vels = np.array(errs), np.array(vels)
    s = errs[WARMUP:] if len(errs) > WARMUP else errs
    return {
        "lin_rmse": float(np.sqrt(s[:, 0].mean())), "yaw_rmse": float(np.sqrt(s[:, 1].mean())),
        "fell": bool(terminated), "ep_len": n, "mean_vx": float(vels[:, 0].mean()),
        "mean_wz": float(vels[:, 2].mean()),
    }  # fmt: skip


def _task(args):
    cmd, seed, env_over, friction = args
    return run_episode(_model, cmd, seed, env_over, friction)


def evaluate(ckpt: str, episodes: int = 50, workers: int = 8, seed0: int = 1000, tag: str = "eval"):
    ctx = mp.get_context("spawn")
    tasks, meta = [], []
    for name, cmd in TRACKING.items():
        for i in range(episodes):
            tasks.append((cmd, seed0 + i, {}, None))
            meta.append(("tracking", name, cmd, i))
    for name, o in ROBUST.items():
        env_over, fr = {}, None
        if "friction" in o:
            fr = o["friction"]
        if "push_vel" in o:
            env_over = dict(push=True, push_radial=True, push_vel=o["push_vel"], push_interval=(100, 100))  # fmt: skip
        if o.get("full_dr"):
            env_over = dict(randomize=True, obs_noise=True, push=True)
        for i in range(episodes):
            tasks.append((FWD, seed0 + i, env_over, fr))
            meta.append(("robustness", name, FWD, i))
    with ctx.Pool(workers, initializer=_init, initargs=(ckpt,)) as pool:
        res = pool.map(_task, tasks, chunksize=4)
    ep = pd.DataFrame(res)
    ep["group"] = [m[0] for m in meta]
    ep["scenario"] = [m[1] for m in meta]
    ep["cmd"] = [str(m[2]) for m in meta]
    ep["episode"] = [m[3] for m in meta]
    agg = (
        ep.groupby(["group", "scenario", "cmd"], sort=False)
        .agg(lin_rmse=("lin_rmse", "mean"), yaw_rmse=("yaw_rmse", "mean"),
             fall_rate=("fell", "mean"), mean_ep_len=("ep_len", "mean"),
             mean_vx=("mean_vx", "mean"), mean_wz=("mean_wz", "mean"))
        .reset_index()
    )  # fmt: skip
    agg["episodes"] = episodes
    RESULTS.mkdir(exist_ok=True)
    ep.to_csv(RESULTS / f"{tag}_episodes.csv", index=False)
    agg.to_csv(RESULTS / f"{tag}.csv", index=False)
    return agg


def print_table(agg: pd.DataFrame):
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(agg.round(3).to_string(index=False))


def default_ckpt() -> Path:
    from .assets import CKPTS

    for p in (CKPTS / "final.pt", CKPTS / "main" / "latest.pt"):
        if p.exists():
            return p
    raise FileNotFoundError("no checkpoint found; run `qrl train` first")
