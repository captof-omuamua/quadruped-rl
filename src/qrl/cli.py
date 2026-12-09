"""`qrl` command line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qrl", description="Go1 velocity-tracking RL")
    sub = ap.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train PPO")
    t.add_argument("--run", default="main")
    t.add_argument("--iters", type=int, default=100000)
    t.add_argument("--minutes", type=float, default=None, help="wall-clock budget")
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--envs-per-worker", type=int, default=8)
    t.add_argument("--horizon", type=int, default=48)
    t.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--save-every", type=int, default=50)
    t.add_argument("--resume", default=None)
    t.add_argument("--cfg", default="{}", help="JSON env-config overrides, e.g. '{\"kp\": 25}'")
    t.add_argument("--ppo", default="{}", help="JSON PPO kwargs overrides")

    e = sub.add_parser("eval", help="seeded evaluation")
    e.add_argument("--ckpt", default=None)
    e.add_argument("--episodes", type=int, default=50)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--tag", default="eval")

    r = sub.add_parser("render", help="render a rollout to GIF")
    r.add_argument("--ckpt", default=None)
    r.add_argument("--cmd", type=float, nargs=3, default=[0.5, 0.0, 0.0])
    r.add_argument("--out", default="docs/media/walk.gif")
    r.add_argument("--seconds", type=float, default=6.0)
    r.add_argument("--push-at", type=float, default=None)
    r.add_argument("--push", type=float, nargs=2, default=[0.0, 0.0])
    r.add_argument("--label", default=None)
    r.add_argument("--width", type=int, default=400)
    r.add_argument("--height", type=int, default=272)
    r.add_argument("--fps", type=int, default=20)
    r.add_argument("--seed", type=int, default=3)

    sub.add_parser("bench", help="throughput benchmarks -> results/bench_*.csv + plot")

    p = sub.add_parser("plot", help="plot a training log")
    p.add_argument("--log", default="results/train_main.csv")
    p.add_argument("--out", default="docs/media/reward_curve.png")

    a = ap.parse_args(argv)
    if a.command == "train":
        from .train import train

        train(run=a.run, iters=a.iters, minutes=a.minutes, num_workers=a.workers,
              envs_per_worker=a.envs_per_worker, horizon=a.horizon, device=a.device,
              seed=a.seed, save_every=a.save_every, resume=a.resume,
              cfg_overrides=json.loads(a.cfg), ppo_kwargs=json.loads(a.ppo))  # fmt: skip
    elif a.command == "eval":
        from .eval import default_ckpt, evaluate, print_table
        from .plots import plot_eval

        ck = a.ckpt or default_ckpt()
        agg = evaluate(str(ck), a.episodes, a.workers, tag=a.tag)
        print_table(agg)
        from .assets import MEDIA, RESULTS

        MEDIA.mkdir(parents=True, exist_ok=True)
        plot_eval(RESULTS / f"{a.tag}.csv", MEDIA / "eval.png")
    elif a.command == "render":
        from .eval import default_ckpt
        from .render import render_rollout

        out, fell = render_rollout(
            a.ckpt or default_ckpt(), tuple(a.cmd), a.out, a.seconds, a.push_at,
            tuple(a.push), a.seed, a.width, a.height, a.fps, a.label,
        )  # fmt: skip
        print(f"wrote {out} ({Path(out).stat().st_size / 1e6:.2f} MB), fell={fell}")
    elif a.command == "bench":
        from .bench import run_bench

        run_bench()
    elif a.command == "plot":
        from .plots import plot_training

        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        plot_training(a.log, a.out)
        print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
