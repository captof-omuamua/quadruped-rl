"""PPO training loop -> checkpoints + CSV log."""

from __future__ import annotations

import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .assets import CKPTS, RESULTS
from .env import ACT_DIM, OBS_DIM, PRIV_DIM, TERMS, make_cfg
from .ppo import PPO, ActorCritic, compute_gae, load_checkpoint, save_checkpoint
from .vec_env import SubprocVecEnv

LOG_FIELDS = (
    ["iter", "env_steps", "wall_s", "sps", "ep_return", "ep_len", "fall_rate", "lin_err", "ang_err"]
    + [f"r_{t}" for t in TERMS]
    + [
        "lr",
        "kl",
        "std",
        "value_loss",
        "policy_loss",
        "n_episodes",
        "t_env",
        "t_policy",
        "t_update",
    ]
)


def train(run: str = "main", iters: int = 100000, minutes: float | None = None, num_workers: int = 8,
          envs_per_worker: int = 8, horizon: int = 48, device: str = "auto", seed: int = 0,
          save_every: int = 50, resume: str | None = None, cfg_overrides: dict | None = None,
          ppo_kwargs: dict | None = None, log_every: int = 10, quiet: bool = False):  # fmt: skip
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    run_dir = CKPTS / run
    run_dir.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    log_path = RESULTS / f"train_{run}.csv"
    cfg = make_cfg(**(cfg_overrides or {}))
    venv = SubprocVecEnv(cfg, num_workers, envs_per_worker, seed=seed)
    N, T = venv.num_envs, horizon
    model = ActorCritic(OBS_DIM, PRIV_DIM, ACT_DIM).to(device)
    ppo = PPO(model, device, **(ppo_kwargs or {}))
    it0, steps0, wall0 = 0, 0, 0.0
    if resume:
        m2, blob = load_checkpoint(resume, device)
        model.load_state_dict(m2.state_dict())
        if "opt" in blob:
            ppo.opt.load_state_dict(blob["opt"])
        it0, steps0 = blob["extra"].get("iter", 0), blob["extra"].get("env_steps", 0)
        wall0 = blob["extra"].get("wall_s", 0.0)
    obs, priv = venv.reset()
    obs_t = torch.as_tensor(obs, device=device)
    priv_t = torch.as_tensor(priv, device=device)
    buf = {
        "obs": torch.zeros(T, N, OBS_DIM, device=device),
        "priv": torch.zeros(T, N, PRIV_DIM, device=device),
        "act": torch.zeros(T, N, ACT_DIM, device=device),
        "logp": torch.zeros(T, N, device=device),
        "val": torch.zeros(T, N, device=device),
        "rew": torch.zeros(T, N, device=device),
        "done": torch.zeros(T, N, device=device),
        "mu": torch.zeros(T, N, ACT_DIM, device=device),
        "sigma": torch.zeros(T, N, ACT_DIM, device=device),
    }
    recent = deque(maxlen=200)
    t_start = time.time() - wall0  # cumulative wall-clock across resumes
    steps = steps0
    f = open(log_path, "a" if resume else "w", newline="")
    writer = csv.DictWriter(f, LOG_FIELDS)
    if not resume:
        writer.writeheader()
    gamma = ppo.gamma
    last_it = it0
    try:
        for it in range(it0 + 1, it0 + iters + 1):
            last_it = it
            t_env = 0.0
            t_it = time.perf_counter()
            for t in range(T):
                with torch.no_grad():
                    d = model.dist(obs_t)
                    a = d.sample()
                    logp = d.log_prob(a).sum(-1)
                    v = model.value(priv_t)
                buf["obs"][t], buf["priv"][t], buf["act"][t] = obs_t, priv_t, a
                buf["logp"][t], buf["val"][t] = logp, v
                buf["mu"][t], buf["sigma"][t] = d.mean, d.stddev
                an = a.cpu().numpy()
                t0 = time.perf_counter()
                obs, priv, rew, term, trunc, final_priv, eps = venv.step(an)
                t_env += time.perf_counter() - t0
                rew_t = torch.as_tensor(rew, device=device)
                if trunc.any():  # time-limit: bootstrap from the value of the true final state
                    with torch.no_grad():
                        fv = model.value(torch.as_tensor(final_priv, device=device))
                    rew_t = rew_t + gamma * fv * torch.as_tensor(trunc, device=device)
                buf["rew"][t] = rew_t
                buf["done"][t] = torch.as_tensor(term | trunc, device=device).float()
                obs_t = torch.as_tensor(obs, device=device)
                priv_t = torch.as_tensor(priv, device=device)
                recent.extend(eps)
            steps += T * N
            with torch.no_grad():
                last_v = model.value(priv_t)
            t_roll = time.perf_counter() - t_it
            adv, ret = compute_gae(buf["rew"], buf["val"], buf["done"], last_v, gamma, ppo.lam)
            flat = lambda x: x.reshape(T * N, *x.shape[2:])  # noqa: E731
            st = ppo.update(
                flat(buf["obs"]), flat(buf["priv"]), flat(buf["act"]), flat(buf["logp"]),
                flat(adv), flat(ret), flat(buf["mu"]), flat(buf["sigma"]),
            )  # fmt: skip
            with torch.no_grad():  # normaliser frozen during rollout+update, refreshed after
                model.obs_norm.update(flat(buf["obs"]))
                model.priv_norm.update(flat(buf["priv"]))
            wall = time.time() - t_start
            row = {
                "iter": it, "env_steps": steps, "wall_s": round(wall, 1),
                "sps": round((steps - steps0) / max(wall - wall0, 1e-6)),
                "lr": ppo.lr, "kl": st["kl"], "std": model.log_std.exp().mean().item(),
                "value_loss": st["vl"], "policy_loss": st["pl"], "n_episodes": len(recent),
                "t_env": round(t_env, 3), "t_policy": round(t_roll - t_env, 3),
                "t_update": round(time.perf_counter() - t_it - t_roll, 3),
            }  # fmt: skip
            if recent:
                mean = lambda k: float(np.mean([e[k] for e in recent]))  # noqa: E731
                row.update(
                    ep_return=mean("ret"), ep_len=mean("len"), lin_err=mean("lin_err"),
                    ang_err=mean("ang_err"), fall_rate=mean("terminated"),
                    **{f"r_{t}": mean(f"r_{t}") for t in TERMS},
                )  # fmt: skip
            writer.writerow(row)
            f.flush()
            if not quiet and (it % log_every == 0 or it == it0 + 1):
                print(
                    f"it {it:5d} steps {steps / 1e6:6.2f}M sps {row['sps']:6d} "
                    f"ret {row.get('ep_return', float('nan')):7.2f} len {row.get('ep_len', 0):6.0f} "
                    f"fall {row.get('fall_rate', 0):.2f} lin_err {row.get('lin_err', 0):.3f} "
                    f"ang_err {row.get('ang_err', 0):.3f} std {row['std']:.2f} lr {ppo.lr:.1e} "
                    f"[{wall / 60:5.1f} min]",
                    flush=True,
                )
            extra = {"iter": it, "env_steps": steps, "wall_s": wall, "cfg": cfg}
            if it % 10 == 0:
                save_checkpoint(run_dir / "latest.pt", model, extra, ppo.opt)
            if it % save_every == 0 or it == 10:
                save_checkpoint(run_dir / f"iter_{it:05d}.pt", model, extra, ppo.opt)
                save_checkpoint(run_dir / "latest.pt", model, extra, ppo.opt)
            if minutes is not None and wall > minutes * 60:
                break
    finally:
        extra = {"iter": last_it, "env_steps": steps, "wall_s": time.time() - t_start, "cfg": cfg}
        save_checkpoint(run_dir / "latest.pt", model, extra, ppo.opt)
        f.close()
        venv.close()
    return Path(run_dir / "latest.pt")
