"""Minimal multi-process vector env: each worker process owns several envs and steps them
in a loop, returning batched arrays (far less IPC overhead than one-env-per-process)."""

from __future__ import annotations

import multiprocessing as mp
import os

import numpy as np

from .env import OBS_DIM, PRIV_DIM, Go1VelocityEnv


def _worker(conn, cfg, n_envs, seed):
    envs = [Go1VelocityEnv(cfg) for _ in range(n_envs)]
    obs = np.zeros((n_envs, OBS_DIM), np.float32)
    priv = np.zeros((n_envs, PRIV_DIM), np.float32)
    for i, e in enumerate(envs):
        obs[i], _ = e.reset(seed=seed + i)
        priv[i] = e.privileged_obs()
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                conn.send((obs.copy(), priv.copy()))
            elif cmd == "step":
                rew = np.zeros(n_envs, np.float32)
                term = np.zeros(n_envs, bool)
                trunc = np.zeros(n_envs, bool)
                final_priv = np.zeros_like(priv)
                eps = []
                for i, e in enumerate(envs):
                    o, r, te, tr, info = e.step(data[i])
                    rew[i], term[i], trunc[i] = r, te, tr
                    if te or tr:
                        final_priv[i] = e.privileged_obs()
                        eps.append(info["episode"])
                        o, _ = e.reset()
                    obs[i], priv[i] = o, e.privileged_obs()
                conn.send((obs.copy(), priv.copy(), rew, term, trunc, final_priv, eps))
            elif cmd == "stats":
                conn.send([e.friction for e in envs])
            elif cmd == "close":
                break
    finally:
        conn.close()


class SubprocVecEnv:
    def __init__(self, cfg: dict | None = None, num_workers: int = 8, envs_per_worker: int = 8,
                 seed: int = 0):  # fmt: skip
        # keep per-worker virtual memory small (OpenBLAS/OMP pre-reserve per-thread buffers)
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"
        ctx = mp.get_context("spawn")
        self.num_workers, self.k = num_workers, envs_per_worker
        self.num_envs = num_workers * envs_per_worker
        self.conns, self.procs = [], []
        for w in range(num_workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_worker,
                args=(child, cfg, envs_per_worker, seed + w * 1000),
                daemon=True,
            )
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        res = [c.recv() for c in self.conns]
        return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])

    def step(self, actions: np.ndarray):
        for w, c in enumerate(self.conns):
            c.send(("step", actions[w * self.k : (w + 1) * self.k]))
        res = [c.recv() for c in self.conns]
        cat = lambda i: np.concatenate([r[i] for r in res])  # noqa: E731
        eps = [e for r in res for e in r[6]]
        return cat(0), cat(1), cat(2), cat(3), cat(4), cat(5), eps

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
