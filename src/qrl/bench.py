"""Throughput benchmarks: env steps/s vs workers, CPU vs GPU learner."""

from __future__ import annotations

import csv
import time

import numpy as np
import torch

from .assets import RESULTS
from .env import ACT_DIM, OBS_DIM, PRIV_DIM, Go1VelocityEnv, make_cfg
from .plots import plot_bench
from .ppo import PPO, ActorCritic, compute_gae
from .vec_env import SubprocVecEnv


def bench_single_env(n=2000):
    env = Go1VelocityEnv()
    env.reset(seed=0)
    t = time.perf_counter()
    for _ in range(n):
        _, _, te, tr, _ = env.step(np.zeros(12))
        if te or tr:
            env.reset()
    return n / (time.perf_counter() - t)


def bench_workers(worker_counts=(1, 2, 4, 8), envs_per_worker=8, steps=60):
    rows = []
    for w in worker_counts:
        v = SubprocVecEnv(make_cfg(), w, envs_per_worker)
        v.reset()
        a = np.zeros((v.num_envs, 12), np.float32)
        for _ in range(5):
            v.step(a)
        t = time.perf_counter()
        for _ in range(steps):
            v.step(a)
        dt = time.perf_counter() - t
        v.close()
        rows.append(
            {"workers": w, "envs": v.num_envs, "steps_per_s": round(steps * v.num_envs / dt)}
        )
        print(rows[-1], flush=True)
    return rows


def bench_devices(N=64, T=48, reps=3):
    rows = []
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devs:
        torch.set_num_threads(2)
        m = ActorCritic(OBS_DIM, PRIV_DIM, ACT_DIM).to(dev)
        ppo = PPO(m, dev)
        ro, up = [], []
        for r in range(reps + 1):
            obs = torch.randn(N, OBS_DIM, device=dev)
            priv = torch.randn(N, PRIV_DIM, device=dev)
            t = time.perf_counter()
            for _ in range(T):  # rollout inference incl. host transfer of the action
                with torch.no_grad():
                    d = m.dist(obs)
                    a = d.sample()
                    d.log_prob(a).sum(-1)
                    m.value(priv)
                a.cpu().numpy()
                torch.as_tensor(np.zeros((N, OBS_DIM), np.float32), device=dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_ro = time.perf_counter() - t
            B = N * T
            o, p = torch.randn(B, OBS_DIM, device=dev), torch.randn(B, PRIV_DIM, device=dev)
            act = torch.randn(B, ACT_DIM, device=dev)
            lp, mu = torch.randn(B, device=dev), torch.randn(B, ACT_DIM, device=dev)
            sg = torch.full((B, ACT_DIM), 0.5, device=dev)
            adv, ret = compute_gae(torch.randn(T, N, device=dev), torch.randn(T, N, device=dev),
                                   torch.zeros(T, N, device=dev), torch.randn(N, device=dev))  # fmt: skip
            t = time.perf_counter()
            ppo.update(o, p, act, lp, adv.reshape(-1), ret.reshape(-1), mu, sg)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_up = time.perf_counter() - t
            if r > 0:
                ro.append(t_ro)
                up.append(t_up)
        rows.append({"device": dev, "rollout_s": round(float(np.mean(ro)), 4),
                     "update_s": round(float(np.mean(up)), 4),
                     "total_s": round(float(np.mean(ro) + np.mean(up)), 4)})  # fmt: skip
        print(rows[-1], flush=True)
    return rows


def run_bench():
    RESULTS.mkdir(exist_ok=True)
    single = bench_single_env()
    print(f"single env, one process: {single:.0f} steps/s", flush=True)
    rows = bench_workers()
    for r in rows:
        r["single_env_sps"] = round(single)
    with open(RESULTS / "bench_env.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    drows = bench_devices()
    with open(RESULTS / "bench_device.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(drows[0]))
        w.writeheader()
        w.writerows(drows)
    plot_bench(RESULTS / "bench_env.csv", RESULTS / "bench_device.csv", RESULTS / "bench.png")
