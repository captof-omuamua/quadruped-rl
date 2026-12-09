"""Matplotlib plots in the project palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .assets import PALETTE as P  # noqa: E402


def style():
    plt.rcParams.update(
        {
            "figure.facecolor": P["paper"], "axes.facecolor": P["paper"],
            "savefig.facecolor": P["paper"], "axes.edgecolor": P["slate"],
            "axes.labelcolor": P["ink"], "xtick.color": P["ink"], "ytick.color": P["ink"],
            "text.color": P["ink"], "axes.grid": True, "grid.color": P["line"],
            "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
            "font.size": 10, "axes.titleweight": "bold", "legend.frameon": False,
        }
    )  # fmt: skip


def _smooth(s, w=15):
    return s.rolling(w, min_periods=1, center=True).mean()


def plot_training(csv: str | Path, out: str | Path):
    style()
    df = pd.read_csv(csv)
    x = df["env_steps"] / 1e6
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(x, df["ep_return"], color=P["sand"], lw=1)
    ax[0].plot(x, _smooth(df["ep_return"]), color=P["navy"], lw=2)
    ax[0].set(title="Episode return", xlabel="env steps (M)")
    ax[1].plot(x, _smooth(df["lin_err"]), color=P["navy"], lw=2, label="linear (xy)")
    ax[1].plot(x, _smooth(df["ang_err"]), color=P["ember"], lw=2, label="yaw rate")
    ax[1].set(title="Mean tracking error (train, with DR+noise+pushes)", xlabel="env steps (M)",
              ylabel="|cmd - actual| (m/s, rad/s)")  # fmt: skip
    ax[1].legend()
    ax[2].plot(x, _smooth(df["ep_len"]) / 50, color=P["navy"], lw=2, label="episode length (s)")
    ax2 = ax[2].twinx()
    ax2.plot(x, _smooth(df["fall_rate"]) * 100, color=P["ember"], lw=2)
    ax2.set_ylabel("fall rate (%)", color=P["ember"])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax[2].set(title="Survival", xlabel="env steps (M)", ylabel="seconds (max 20)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_eval(csv: str | Path, out: str | Path):
    style()
    df = pd.read_csv(csv)
    trk = df[df["group"] == "tracking"]
    rob = df[df["group"] == "robustness"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    w = 0.38
    xs = range(len(trk))
    ax[0].bar(
        [i - w / 2 for i in xs], trk["lin_rmse"], w, color=P["navy"], label="linear RMSE (m/s)"
    )
    ax[0].bar([i + w / 2 for i in xs], trk["yaw_rmse"], w, color=P["sand"], label="yaw-rate RMSE (rad/s)")  # fmt: skip
    ax[0].set_xticks(list(xs), trk["scenario"], rotation=30, ha="right")
    ax[0].set(title="Velocity-tracking RMSE (50 episodes each, nominal sim)")
    ax[0].legend()
    xs = range(len(rob))
    ax[1].bar(xs, rob["fall_rate"] * 100, color=[P["ember"] if v > 0.2 else P["slate"] for v in rob["fall_rate"]])  # fmt: skip
    ax[1].set_xticks(list(xs), rob["scenario"], rotation=30, ha="right")
    ax[1].set(title="Fall rate under perturbation / OOD friction (50 episodes, cmd 0.5 0 0)",
              ylabel="% episodes with a fall")  # fmt: skip
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_bench(env_csv: str | Path, dev_csv: str | Path, out: str | Path):
    style()
    e, d = pd.read_csv(env_csv), pd.read_csv(dev_csv)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(e["workers"], e["steps_per_s"], "-o", color=P["navy"], lw=2)
    ax[0].set(title="Env throughput vs worker processes", xlabel="workers", ylabel="env steps / s")
    ax[0].set_ylim(0)
    lab = list(d["device"])
    ax[1].bar(lab, d["rollout_s"], color=P["sand"], label="rollout inference (T steps)")
    ax[1].bar(lab, d["update_s"], bottom=d["rollout_s"], color=P["navy"], label="PPO update")
    ax[1].set(title="Learner time per iteration (excl. env wait)", ylabel="seconds")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
