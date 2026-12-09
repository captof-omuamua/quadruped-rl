import numpy as np
import pytest

from qrl.env import ACT_DIM, OBS_DIM, PRIV_DIM, TERMS, Go1VelocityEnv

pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def env():
    return Go1VelocityEnv()


def test_reset_step_shapes(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert env.privileged_obs().shape == (PRIV_DIM,)
    obs, r, term, trunc, info = env.step(np.zeros(ACT_DIM))
    assert obs.shape == (OBS_DIM,)
    assert isinstance(r, float) and isinstance(term, bool) and isinstance(trunc, bool)
    assert env.action_space.shape == (ACT_DIM,)


def test_seeding_determinism():
    def rollout(seed):
        e = Go1VelocityEnv()
        o, _ = e.reset(seed=seed)
        rng = np.random.default_rng(0)
        out = [o]
        for _ in range(20):
            o, r, *_ = e.step(rng.uniform(-1, 1, ACT_DIM))
            out.append(np.append(o, r))
        return np.concatenate(out)

    assert np.array_equal(rollout(7), rollout(7))
    assert not np.array_equal(rollout(7), rollout(8))


def test_reward_terms_finite(env):
    env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(30):
        _, r, term, trunc, info = env.step(rng.uniform(-1, 1, ACT_DIM))
        assert np.isfinite(r)
        assert set(info["terms"]) == set(TERMS)
        assert all(np.isfinite(v) for v in info["terms"].values())
        if term or trunc:
            break


def test_pd_holds_stand_pose_2s():
    e = Go1VelocityEnv(randomize=False, obs_noise=False, push=False, fixed_cmd=(0.0, 0.0, 0.0))
    e.reset(seed=0)
    for _ in range(int(2.0 / e.dt)):
        _, _, term, trunc, _ = e.step(np.zeros(ACT_DIM))
        assert not term and not trunc
    assert e.data.qpos[2] > 0.18  # still standing
    assert -e.proj_g[2] > 0.95  # upright
    assert np.abs(e.data.qpos[7:] - e.q0).max() < 0.5  # joints near default (gravity sag only)
