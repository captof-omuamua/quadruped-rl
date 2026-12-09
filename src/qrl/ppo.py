"""Clean PPO (clipped surrogate, GAE, adaptive-KL learning rate) in plain PyTorch.

Why custom instead of SB3: we need asymmetric actor/critic observations, a batched
multi-env-per-process vector env, KL-adaptive LR and obs normalisation baked into the
checkpoint; ~150 lines is easier to control (and faster: no per-env Python wrappers).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """GAE over a rollout.

    rewards, values, dones: arrays (T, N); dones[t] = 1 if the episode ended after step t
    (so no bootstrapping across it). last_value: (N,) value of the state after step T-1.
    Returns (advantages, returns), both (T, N). Works on numpy arrays or torch tensors.
    """
    T = rewards.shape[0]
    adv = rewards * 0
    last = rewards[0] * 0
    for t in reversed(range(T)):
        nxt = last_value if t == T - 1 else values[t + 1]
        nonterm = 1.0 - dones[t]
        delta = rewards[t] + gamma * nxt * nonterm - values[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + values


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var.copy_((self.var * self.count + bv * bc + d**2 * self.count * bc / tot) / tot)
        self.count.fill_(tot)

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


def mlp(i, hidden, o, last_gain=1.0):
    layers, d = [], i
    for h in hidden:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.ELU()]
        d = h
    out = nn.Linear(d, o)
    nn.init.orthogonal_(out.weight, last_gain)
    nn.init.zeros_(out.bias)
    return nn.Sequential(*layers, out)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, priv_dim, act_dim, hidden=(256, 128, 128), init_std=0.6):
        super().__init__()
        self.obs_dim, self.priv_dim, self.act_dim, self.hidden = obs_dim, priv_dim, act_dim, hidden
        self.actor = mlp(obs_dim, hidden, act_dim, 0.01)
        self.critic = mlp(priv_dim, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))
        self.obs_norm = RunningNorm(obs_dim)
        self.priv_norm = RunningNorm(priv_dim)

    def dist(self, obs):
        mu = self.actor(self.obs_norm(obs))
        return torch.distributions.Normal(mu, self.log_std.clamp(-5, 1).exp())

    def value(self, priv):
        return self.critic(self.priv_norm(priv)).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        d = self.dist(obs)
        return d.mean if deterministic else d.sample()

    def config(self):
        return dict(obs_dim=self.obs_dim, priv_dim=self.priv_dim, act_dim=self.act_dim,
                    hidden=list(self.hidden))  # fmt: skip


def save_checkpoint(path, model: ActorCritic, extra: dict | None = None, opt=None):
    blob = {"config": model.config(), "model": model.state_dict(), "extra": extra or {}}
    if opt is not None:
        blob["opt"] = opt.state_dict()
    torch.save(blob, path)


def load_checkpoint(path, device="cpu"):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = blob["config"]
    model = ActorCritic(cfg["obs_dim"], cfg["priv_dim"], cfg["act_dim"], tuple(cfg["hidden"]))
    model.load_state_dict(blob["model"])
    return model.to(device), blob


class PPO:
    def __init__(self, model: ActorCritic, device, lr=5e-4, clip=0.2, epochs=5, minibatches=4,
                 gamma=0.99, lam=0.95, desired_kl=0.01, ent_coef=0.0, vf_coef=1.0,
                 max_grad_norm=1.0):  # fmt: skip
        self.m, self.device = model, device
        self.lr, self.clip, self.epochs, self.mb = lr, clip, epochs, minibatches
        self.gamma, self.lam, self.desired_kl = gamma, lam, desired_kl
        self.ent_coef, self.vf_coef, self.max_grad_norm = ent_coef, vf_coef, max_grad_norm
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)

    def update(self, obs, priv, act, logp_old, adv, ret, old_mu, old_sigma):
        """All tensors flattened to (B, ...). Returns dict of mean losses."""
        B = obs.shape[0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = dict(pl=0.0, vl=0.0, ent=0.0, kl=0.0)
        n = 0
        stop = False
        for _ in range(self.epochs):
            if stop:
                break
            perm = torch.randperm(B, device=self.device)
            for idx in perm.chunk(self.mb):
                d = self.m.dist(obs[idx])
                logp = d.log_prob(act[idx]).sum(-1)
                ratio = (logp - logp_old[idx]).exp()
                a = adv[idx]
                pl = -torch.min(ratio * a, ratio.clamp(1 - self.clip, 1 + self.clip) * a).mean()
                v = self.m.value(priv[idx])
                vl = (ret[idx] - v).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pl + self.vf_coef * vl - self.ent_coef * ent
                with torch.no_grad():
                    kl = torch.sum(
                        torch.log(d.stddev / old_sigma[idx] + 1e-5)
                        + (old_sigma[idx] ** 2 + (old_mu[idx] - d.mean) ** 2) / (2.0 * d.stddev**2)
                        - 0.5,
                        -1,
                    ).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.m.parameters(), self.max_grad_norm)
                self.opt.step()
                stats["pl"] += pl.item()
                stats["vl"] += vl.item()
                stats["ent"] += ent.item()
                stats["kl"] += kl.item()
                n += 1
                if self.desired_kl and kl.item() > 3.0 * self.desired_kl:
                    stop = True  # policy already moved far enough this iteration
                    break
        # KL-adaptive learning rate, adjusted once per iteration on the mean KL
        mkl = stats["kl"] / n
        if self.desired_kl:
            if mkl > 2.0 * self.desired_kl:
                self.lr = max(1e-5, self.lr / 1.3)
            elif mkl < 0.5 * self.desired_kl:
                self.lr = min(3e-3, self.lr * 1.3)
            for g in self.opt.param_groups:
                g["lr"] = self.lr
        return {k: v / n for k, v in stats.items()}
