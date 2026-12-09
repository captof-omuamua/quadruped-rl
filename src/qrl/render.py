"""Offscreen rendering with a tracking camera -> GIF.

GL backend: on Windows ``mujoco.Renderer`` works out of the box (GLFW).  If it fails, set
``MUJOCO_GL=glfw`` (or ``wgl``) before running.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from .assets import PALETTE as P
from .env import Go1VelocityEnv, make_cfg
from .ppo import load_checkpoint


def render_rollout(ckpt, cmd, out, seconds=6.0, push_at=None, push_vel=(0.0, 0.0), seed=3,
                   width=400, height=272, fps=20, label=None, hold_after_fall=1.5,
                   deterministic=True, azimuth=140.0):  # fmt: skip
    model, blob = load_checkpoint(ckpt, "cpu")
    env = Go1VelocityEnv(
        make_cfg(randomize=False, obs_noise=False, push=False, fixed_cmd=tuple(cmd),
                 episode_len=10**6)
    )  # fmt: skip
    obs, _ = env.reset(seed=seed, options={"command": cmd, "friction": 0.8})
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = env.trunk_id
    cam.distance, cam.azimuth, cam.elevation = 1.9, azimuth, -18.0
    cam.lookat[:] = [0, 0, 0.1]
    frames, every = [], int(round(1 / (env.dt * fps)))
    n_steps = int(seconds / env.dt)
    fell_at = None
    push_flash = 0
    title = label or f"cmd vx={cmd[0]:.1f} vy={cmd[1]:.1f} wz={cmd[2]:.1f}"
    for k in range(n_steps):
        if push_at is not None and k == int(push_at / env.dt):
            env.push(push_vel)
            push_flash = int(0.8 / env.dt)
        with torch.no_grad():
            a = model.act(torch.as_tensor(obs).unsqueeze(0), deterministic=deterministic)[0].numpy()
        obs, _, term, _, info = env.step(a)
        if term and fell_at is None:
            fell_at = k
        if k % every == 0:
            renderer.update_scene(env.data, camera=cam)
            img = Image.fromarray(renderer.render())
            d = ImageDraw.Draw(img)
            vx, vy, wz = info["vel"]
            d.rectangle([0, 0, width, 30], fill=P["ink"])
            d.text((8, 3), title, fill=P["paper"])
            d.text((8, 16), f"t={k * env.dt:4.1f}s  actual vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f}",
                   fill=P["sand"])  # fmt: skip
            if push_flash > 0:
                d.rectangle([0, height - 24, width, height], fill=P["ember"])
                d.text((8, height - 18), f"PUSH  dv=({push_vel[0]:+.1f},{push_vel[1]:+.1f}) m/s",
                       fill=P["paper"])  # fmt: skip
            if fell_at is not None:
                d.rectangle([0, height - 24, width, height], fill=P["ember"])
                d.text((8, height - 18), "FELL (terminated)", fill=P["paper"])
            frames.append(np.asarray(img))
        push_flash = max(0, push_flash - 1)
        if fell_at is not None and (k - fell_at) * env.dt > hold_after_fall:
            break
    renderer.close()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = Image.fromarray(frames[len(frames) // 2]).quantize(
        colors=64, method=Image.Quantize.MEDIANCUT
    )
    q = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(
        out, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True
    )
    return out, fell_at is not None
