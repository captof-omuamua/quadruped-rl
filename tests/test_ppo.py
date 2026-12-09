import numpy as np
import torch

from qrl.ppo import ActorCritic, compute_gae, load_checkpoint, save_checkpoint


def test_gae_hand_computed():
    # T=3, N=1, gamma=0.9, lam=0.8; episode ends after step 2.
    r = np.array([[1.0], [1.0], [1.0]])
    v = np.array([[0.5], [0.4], [0.3]])
    d = np.array([[0.0], [0.0], [1.0]])
    adv, ret = compute_gae(r, v, d, np.array([0.9]), gamma=0.9, lam=0.8)
    a2 = 1.0 - 0.3  # done: no bootstrap
    a1 = (1.0 + 0.9 * 0.3 - 0.4) + 0.9 * 0.8 * a2
    a0 = (1.0 + 0.9 * 0.4 - 0.5) + 0.9 * 0.8 * a1
    np.testing.assert_allclose(adv[:, 0], [a0, a1, a2])
    np.testing.assert_allclose(adv[:, 0], [1.84928, 1.374, 0.7])
    np.testing.assert_allclose(ret[:, 0], adv[:, 0] + v[:, 0])


def test_gae_bootstrap_last_value():
    adv, _ = compute_gae(np.array([[1.0]]), np.array([[0.5]]), np.array([[0.0]]),
                         np.array([2.0]), gamma=0.5, lam=0.95)  # fmt: skip
    np.testing.assert_allclose(adv[0, 0], 1.0 + 0.5 * 2.0 - 0.5)


def test_checkpoint_roundtrip(tmp_path):
    m = ActorCritic(45, 52, 12)
    m.obs_norm.update(torch.randn(100, 45) * 3 + 1)
    m.log_std.data += 0.3
    p = tmp_path / "ck.pt"
    save_checkpoint(p, m, {"iter": 5})
    m2, blob = load_checkpoint(p)
    assert blob["extra"]["iter"] == 5
    x = torch.randn(4, 45)
    assert torch.equal(m.act(x), m2.act(x))
    assert torch.equal(m.log_std, m2.log_std)
    assert torch.equal(m.obs_norm.mean, m2.obs_norm.mean)
