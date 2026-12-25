"""Defect D1 must not come back: the gradient-trained VQC has to move its parameters, and only the corrected optimizer does."""
import numpy as np


def test_vqc_parameters_move_only_with_corrected_optimizer():
    import torch, vqc_factorial as f
    torch.set_default_dtype(torch.float64)  # the VQC code runs in double precision
    rows = {(r["encoding"], r["optimizer"]): r for r in f.run(3)}
    for enc in ("original", "scaled"):
        assert rows[enc, "original"]["max_abs_update"] == 0.0
        assert rows[enc, "corrected"]["mean_abs_update"] > 0.1


def test_reparameterisation_is_exact_under_adam():
    """Proposition 2(iii): f(beta z + phi) with genes equals fixed f with scaled init and learning rate."""
    import torch
    from common import TASKS, data, train_rec
    dims = TASKS["mg"]; parts = data("mg", 0); mask = [1] * dims[1]
    a = train_rec("ptanh", dims, parts, .4, 2.3, mask, 5, torch.Generator().manual_seed(7), rec=False)
    b = train_rec("tanh", dims, parts, .4, 2.3, mask, 5, torch.Generator().manual_seed(7), w1s=2.3, b1s=2.3, b1add=.4, lr1=2.3e-3, rec=False)
    assert np.abs(np.array(a["test"]) - np.array(b["test"])).max() < 1e-6


def test_reparameterisation_exact_for_negative_gain_and_epsilon_rescaling():
    """Proposition 2(iii), exact form: learning rate |beta| eta and epsilon/|beta| on (W1, b1), for beta of either sign; a large epsilon
    left unscaled breaks the equivalence, which shows that the rescaled constant is needed."""
    import torch
    from common import TASKS, data, train_rec
    dims = TASKS["mg"]; parts = data("mg", 0); mask = [1] * dims[1]; eps = 1e-3
    for beta in (-2.3, 2.3):
        ab = abs(beta); g = lambda: torch.Generator().manual_seed(7)
        a = np.array(train_rec("ptanh", dims, parts, .4, beta, mask, 4, g(), rec=False, eps=eps)["test"])
        b = np.array(train_rec("tanh", dims, parts, .4, beta, mask, 4, g(), w1s=beta, b1s=beta, b1add=.4, lr1=1e-3 * ab, eps=eps, eps1=eps / ab, rec=False)["test"])
        c = np.array(train_rec("tanh", dims, parts, .4, beta, mask, 4, g(), w1s=beta, b1s=beta, b1add=.4, lr1=1e-3 * ab, eps=eps, rec=False)["test"])
        assert np.abs(a - b).max() < 1e-6 and np.abs(a - c).max() > 1e-5
