"""Go1 joystick velocity-tracking environment (native MuJoCo, CPU).

Control: the policy outputs a joint-position offset (scaled by ``action_scale``) from the
default standing pose; a PD controller (MuJoCo position actuators with kp/kd, evaluated at
every physics substep, torque-limited to the Go1 limits) tracks it.  Control runs at
1/(sim_dt*substeps) = 50 Hz; physics at 500 Hz.
"""

from __future__ import annotations

import copy

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .assets import scene_path

DEFAULT_CFG: dict = {
    "sim_dt": 0.002,  # 500 Hz physics
    "substeps": 10,  # -> 50 Hz control
    "kp": 30.0,
    "kd": 0.7,
    "action_scale": 0.25,
    "action_clip": 3.0,
    "episode_len": 1000,  # 20 s
    # command sampling (per episode)
    "cmd_vx": (-0.5, 1.0),
    "cmd_vy": (-0.4, 0.4),
    "cmd_wz": (-1.0, 1.0),
    "p_zero_cmd": 0.1,
    "cmd_deadband": 0.1,
    "fixed_cmd": None,  # (vx, vy, wz) overrides sampling
    # domain randomization (applied at reset)
    "randomize": True,
    "friction_range": (0.4, 1.25),  # absolute mu for floor + feet
    "mass_delta": (-1.0, 1.5),  # kg added to trunk (5.2 kg nominal)
    "motor_strength": (0.85, 1.15),  # scale on kp/kd per joint
    "push": True,
    "push_vel": 0.5,  # m/s velocity kick (uniform box per axis, or radial magnitude)
    "push_radial": False,
    "push_interval": (200, 400),  # control steps (4-8 s)
    "obs_noise": True,
    # termination
    "min_height": 0.15,
    "min_upright": 0.5,  # -projected_gravity_z must exceed this (tilt < 60 deg)
    # reward weights
    "rew": {
        "track_lin": 1.0,
        "track_ang": 0.5,
        "lin_vel_z": -2.0,
        "ang_vel_xy": -0.05,
        "orientation": -1.0,
        "torques": -2e-4,
        "action_rate": -0.01,
        "feet_air_time": 1.0,
        "hip_pose": -0.2,
        "termination": -2.0,
    },
    "track_sigma": 0.25,
    "air_time_target": 0.3,
}

TERMS = [
    "track_lin", "track_ang", "lin_vel_z", "ang_vel_xy", "orientation",
    "torques", "action_rate", "feet_air_time", "hip_pose", "termination",
]  # fmt: skip
OBS_DIM = 45
PRIV_DIM = OBS_DIM + 3 + 4
ACT_DIM = 12


def make_cfg(**overrides) -> dict:
    cfg = copy.deepcopy(DEFAULT_CFG)
    for k, v in overrides.items():
        if k == "rew":
            cfg["rew"].update(v)
        else:
            cfg[k] = v
    return cfg


class Go1VelocityEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: dict | None = None, **overrides):
        super().__init__()
        self.cfg = make_cfg(**{**(cfg or {}), **overrides})
        c = self.cfg
        self.model = mujoco.MjModel.from_xml_path(str(scene_path()))
        m = self.model
        m.opt.timestep = c["sim_dt"]
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.dof_damping[6:] = 0.1  # damping comes from the PD kd term
        self.data = mujoco.MjData(m)
        self.dt = c["sim_dt"] * c["substeps"]

        name = mujoco.mj_name2id
        self.trunk_id = name(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self.floor_id = name(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.foot_ids = np.array(
            [name(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("FR", "FL", "RR", "RL")]
        )
        self.foot_radius = float(m.geom_size[self.foot_ids[0], 0])

        # PD gains through MuJoCo position actuators (force = kp*(ctrl-q) - kd*qd)
        self.nominal_gain = np.stack([np.full(12, c["kp"]), np.full(12, c["kd"])], 1)
        self._set_gains(np.ones(12))
        k = m.key("home")
        self.q0 = m.key_qpos[k.id][7:].copy()
        self.init_qpos = m.key_qpos[k.id].copy()
        self.hip_idx = np.array([0, 3, 6, 9])  # abduction joints
        self.nominal_mass = float(m.body_mass[self.trunk_id])
        self.nominal_foot_fric = m.geom_friction[self.foot_ids].copy()
        self.nominal_floor_fric = m.geom_friction[self.floor_id].copy()
        # settle height: lowest foot touches ground at the default pose
        self.data.qpos[:] = self.init_qpos
        mujoco.mj_forward(m, self.data)
        low = (self.data.geom_xpos[self.foot_ids, 2] - self.foot_radius).min()
        self.init_qpos[2] -= low

        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32)
        self.command = np.zeros(3)
        self.last_action = np.zeros(12)
        self.air_time = np.zeros(4)
        self.step_count = 0
        self._ep = self._new_ep()
        self._clean_obs = np.zeros(OBS_DIM, np.float32)
        self._lin_vel_b = np.zeros(3)
        self._contact = np.zeros(4)
        self.next_push = 10**9
        self.friction = 1.0

    # -- helpers ---------------------------------------------------------------------------
    def _set_gains(self, scale: np.ndarray):
        m = self.model
        kp = self.nominal_gain[:, 0] * scale
        kd = self.nominal_gain[:, 1] * scale
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.actuator_biasprm[:, 2] = -kd

    def _new_ep(self):
        return {"ret": 0.0, "len": 0, "lin_err": 0.0, "ang_err": 0.0, **{t: 0.0 for t in TERMS}}

    def _sample_command(self) -> np.ndarray:
        c = self.cfg
        if c["fixed_cmd"] is not None:
            return np.asarray(c["fixed_cmd"], dtype=np.float64)
        r = self.np_random
        cmd = np.array([r.uniform(*c["cmd_vx"]), r.uniform(*c["cmd_vy"]), r.uniform(*c["cmd_wz"])])
        if r.random() < c["p_zero_cmd"]:
            cmd[:] = 0.0
        cmd[np.abs(cmd) < c["cmd_deadband"]] = 0.0
        return cmd

    def _kinematics(self):
        d = self.data
        R = d.xmat[self.trunk_id].reshape(3, 3)
        self._R = R
        self.proj_g = R.T @ np.array([0.0, 0.0, -1.0])
        self.ang_vel_b = d.qvel[3:6].copy()  # free-joint angular velocity is in body frame
        self._lin_vel_b = R.T @ d.qvel[0:3]
        yaw = np.arctan2(R[1, 0], R[0, 0])
        cy, sy = np.cos(yaw), np.sin(yaw)
        vx, vy = d.qvel[0], d.qvel[1]
        self.v_yaw = np.array([cy * vx + sy * vy, -sy * vx + cy * vy])
        self.wz_world = float((R @ self.ang_vel_b)[2])

    def _observe(self) -> np.ndarray:
        d = self.data
        c = self.cfg
        qj = d.qpos[7:] - self.q0
        qd = d.qvel[6:]
        clean = np.concatenate(
            [
                self.ang_vel_b * 0.25,
                self.proj_g,
                self.command * np.array([2.0, 2.0, 0.25]),
                qj,
                qd * 0.05,
                self.last_action,
            ]
        ).astype(np.float32)
        self._clean_obs = clean
        if c["obs_noise"]:
            n = np.concatenate(
                [
                    np.full(3, 0.2 * 0.25),
                    np.full(3, 0.05),
                    np.zeros(3),
                    np.full(12, 0.01),
                    np.full(12, 0.5 * 0.05),
                    np.zeros(12),
                ]
            )
            clean = clean + (self.np_random.uniform(-1, 1, OBS_DIM) * n).astype(np.float32)
        return clean

    def privileged_obs(self) -> np.ndarray:
        """Critic observation: noise-free actor obs + base linear velocity + foot contacts."""
        return np.concatenate([self._clean_obs, self._lin_vel_b, self._contact]).astype(np.float32)

    # -- gym API -------------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c, m, d, r = self.cfg, self.model, self.data, self.np_random
        options = options or {}
        mujoco.mj_resetData(m, d)
        qpos = self.init_qpos.copy()
        qpos[7:] += r.uniform(-0.1, 0.1, 12) if c["randomize"] else 0.0
        yaw = r.uniform(-np.pi, np.pi) if c["randomize"] else 0.0
        qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qpos[:] = qpos
        # domain randomization
        mu, dm, ms = 1.0, 0.0, np.ones(12)
        if c["randomize"]:
            mu = r.uniform(*c["friction_range"])
            dm = r.uniform(*c["mass_delta"])
            ms = r.uniform(*c["motor_strength"], size=12)
        else:
            mu = 0.8
        if "friction" in options:
            mu = float(options["friction"])
        self.friction = mu
        m.geom_friction[self.floor_id, 0] = mu
        m.geom_friction[self.foot_ids, 0] = mu
        m.body_mass[self.trunk_id] = self.nominal_mass + dm
        self._set_gains(ms)
        mujoco.mj_forward(m, d)
        self.command = (
            np.asarray(options["command"], dtype=np.float64)
            if "command" in options
            else self._sample_command()
        )
        self.last_action = np.zeros(12)
        self.air_time = np.zeros(4)
        self.step_count = 0
        self._ep = self._new_ep()
        lo, hi = c["push_interval"]
        self.next_push = int(r.integers(lo, hi + 1)) if c["push"] else 10**9
        self._kinematics()
        self._contact = (d.geom_xpos[self.foot_ids, 2] < self.foot_radius + 0.007).astype(float)
        return self._observe(), {}

    def push(self, vel_xy):
        self.data.qvel[0:2] += np.asarray(vel_xy)

    def step(self, action):
        c, m, d, r = self.cfg, self.model, self.data, self.np_random
        a = np.clip(np.asarray(action, dtype=np.float64), -c["action_clip"], c["action_clip"])
        d.ctrl[:] = self.q0 + c["action_scale"] * a
        if self.step_count == self.next_push:
            if c["push_radial"]:
                th = r.uniform(0, 2 * np.pi)
                self.push(c["push_vel"] * np.array([np.cos(th), np.sin(th)]))
            else:
                self.push(r.uniform(-c["push_vel"], c["push_vel"], 2))
            lo, hi = c["push_interval"]
            self.next_push += int(r.integers(lo, hi + 1))
        mujoco.mj_step(m, d, nstep=c["substeps"])
        self.step_count += 1
        self._kinematics()

        contact = d.geom_xpos[self.foot_ids, 2] < self.foot_radius + 0.007
        first_contact = contact & (self.air_time > 0.0)
        self.air_time += self.dt
        air_rew = float(np.sum((self.air_time - c["air_time_target"]) * first_contact))
        if np.linalg.norm(self.command[:2]) < 0.1:
            air_rew = 0.0
        self.air_time[contact] = 0.0
        self._contact = contact.astype(float)

        # --- reward terms (unweighted) ---
        lin_err = float(np.sum((self.command[:2] - self.v_yaw) ** 2))
        ang_err = float((self.command[2] - self.wz_world) ** 2)
        s = c["track_sigma"]
        qj = d.qpos[7:] - self.q0
        terms = {
            "track_lin": float(np.exp(-lin_err / s)),
            "track_ang": float(np.exp(-ang_err / s)),
            "lin_vel_z": float(self._lin_vel_b[2] ** 2),
            "ang_vel_xy": float(np.sum(self.ang_vel_b[:2] ** 2)),
            "orientation": float(np.sum(self.proj_g[:2] ** 2)),
            "torques": float(np.sum(d.actuator_force**2)),
            "action_rate": float(np.sum((a - self.last_action) ** 2)),
            "feet_air_time": air_rew,
            "hip_pose": float(np.sum(qj[self.hip_idx] ** 2)),
        }
        height = float(d.qpos[2])
        terminated = bool(height < c["min_height"] or -self.proj_g[2] < c["min_upright"])
        terms["termination"] = float(terminated)
        w = c["rew"]
        reward = sum(w[k] * v for k, v in terms.items())
        self.last_action = a
        truncated = (not terminated) and self.step_count >= c["episode_len"]

        ep = self._ep
        ep["ret"] += reward
        ep["len"] += 1
        ep["lin_err"] += np.sqrt(lin_err)
        ep["ang_err"] += np.sqrt(ang_err)
        for k, v in terms.items():
            ep[k] += w[k] * v
        info = {"terms": terms, "vel": (self.v_yaw[0], self.v_yaw[1], self.wz_world)}
        if terminated or truncated:
            n = ep["len"]
            info["episode"] = {
                **{k: ep[k] for k in ("ret", "len")},
                "lin_err": ep["lin_err"] / n,
                "ang_err": ep["ang_err"] / n,
                **{f"r_{t}": ep[t] / n for t in TERMS},
                "terminated": terminated,
            }
        obs = self._observe()
        if not np.isfinite(obs).all() or not np.isfinite(reward):
            terminated, reward = True, -c["rew"]["termination"] * 0 - 2.0
            obs = np.nan_to_num(obs)
        return obs, float(reward), terminated, bool(truncated), info
