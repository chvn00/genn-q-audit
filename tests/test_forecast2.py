"""Checks of the revision's forecasting experiment: quadratic features, independent trajectories, and the multiplicative controls."""
import numpy as np
import torch


def test_quadratic_features_have_expected_size_and_products():
    from forecast2 import quad
    X = np.random.default_rng(0).normal(size=(5, 12))
    Q = quad(X)
    assert Q.shape == (5, 12 + 12 * 13 // 2)  # 12 linear + 78 quadratic = 90 inputs, as reported for Mackey-Glass
    assert np.allclose(Q[:, 12], X[:, 0] * X[:, 0]) and np.allclose(Q[:, 13], X[:, 0] * X[:, 1])
    X2 = np.random.default_rng(1).normal(size=(3, 24))
    assert quad(X2).shape[1] == 24 + 24 * 25 // 2  # 324 inputs on NARMA10


def test_seeds_give_different_trajectories_and_are_reproducible():
    from forecast2 import build
    a, b = build("lorenz", 1), build("lorenz", 2)
    assert not np.allclose(a["s"][:50], b["s"][:50])
    assert np.allclose(build("lorenz", 1)["s"], a["s"])
    assert "indep" in a["sets"] and "shift" in a["sets"]
    assert "shift" not in build("narma10", 1)["sets"]


def test_multiplicative_controls_match_their_definitions():
    from activations import activation
    z = torch.linspace(-2, 2, 12).reshape(1, 2, 6)
    phi, beta = torch.tensor([0.3]), torch.tensor([1.7])
    t = torch.tanh(1.7 * z + 0.3)
    out = activation("prodtanh3", z, phi, beta)
    assert torch.allclose(out[..., :3], torch.cumprod(t[..., :3], -1)) and torch.allclose(out[..., 3:], torch.cumprod(t[..., 3:], -1))
    c = torch.cos(2 * 0.3 + 1.7 * z)
    s = activation("sumcos3", z, phi, beta)
    assert torch.allclose(s[..., 2], c[..., :3].mean(-1), atol=1e-6)
    assert out.abs().max() <= 1 and s.abs().max() <= 1


def test_nvar_features_are_aligned_causal_and_chronological():
    """The NARMA10 NVAR result (MSE near 1e-20) must not come from leakage: the target is the next value, a window row depends only on
    the past, partitions follow time, and the same pipeline fails when the target is one step further or the inputs are shuffled."""
    import numpy as np
    from forecast2 import build, split, nvar_feats, ridge, windows, W_
    B = build("narma10", 3); s, u, X, y = B["s"], B["u"], B["X"], B["y"]; tr, va, te = B["idx"]
    assert np.allclose(X[:, W_ - 1], s[W_ - 1:-1]) and np.allclose(y, s[W_:]) and np.allclose(X[:, 2 * W_ - 1], u[W_ - 1:-1])
    s2, u2 = s.copy(), u.copy(); s2[100 + W_:] += 1.; u2[100 + W_:] += 1.; assert np.allclose(windows(s2, u2)[0][100], X[100])
    assert tr.max() < va.min() and va.max() < te.min()
    fit = lambda Xa, ya, Xt, yt: float(np.mean((nvar_feats(Xt, 12, True) @ ridge(nvar_feats(Xa, 12, True), ya, 1e-9) - yt) ** 2))
    good = fit(X[tr], y[tr], X[te], y[te]); assert good < 1e-15
    y2 = s[W_ + 1:]; n = len(y2); m = lambda a: a[a < n]
    assert fit(X[m(tr)], y2[m(tr)], X[m(te)], y2[m(te)]) > 1e-4
    Xs = X.copy(); Xs[:, W_:] = Xs[np.random.default_rng(0).permutation(len(Xs))][:, W_:]; assert fit(Xs[tr], y[tr], Xs[te], y[te]) > 1e-4


def test_masked_unit_still_feeds_later_units_of_its_block():
    """The mask acts on the output, so the incoming weight of a masked unit reaches later units of a cumulative block."""
    from common import activation
    from active_params import feeding
    z = torch.zeros(1, 1, 3); phi = torch.tensor([.3]); beta = torch.tensor([1.]); m = torch.tensor([0., 0., 1.])
    z2 = z.clone(); z2[..., 0] = 1.0  # change only the pre-activation of the first (masked) unit
    for act in ("entangled3", "prodtanh3", "sumcos3"):
        assert not torch.allclose(activation(act, z, phi, beta) * m, activation(act, z2, phi, beta) * m)
    assert torch.allclose(activation("tanh", z, phi, beta) * m, activation("tanh", z2, phi, beta) * m)
    assert feeding([0, 0, 1], 3) == 3 and feeding([1, 0, 0], 3) == 1 and feeding([0, 1, 0, 1], 2) == 4 and feeding([0, 0, 1], 1) == 1
