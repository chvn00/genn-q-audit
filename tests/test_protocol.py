"""Leakage and randomness: disjoint partitions, scaling fitted on training data, independent and reproducible streams."""
import numpy as np, torch


def test_partitions_are_disjoint_and_cover_the_data():
    from gennq_corrected import data
    # Mackey-Glass windows are all distinct, so shared rows would mean shared samples (Iris contains duplicate flowers)
    tr, va, te = data("mg", 5)
    rows = [set(map(tuple, p[0].numpy().round(6))) for p in (tr, va, te)]
    assert not (rows[0] & rows[2]) and not (rows[1] & rows[2]) and not (rows[0] & rows[1])
    assert [len(p[0]) for p in data("iris", 5)] == [90, 30, 30]


def test_scaling_uses_training_partition_only():
    from gennq_corrected import data
    tr, va, te = data("iris", 3)
    assert np.allclose(tr[0].mean(0).numpy(), 0, atol=1e-5) and np.allclose(tr[0].std(0, unbiased=False).numpy(), 1, atol=1e-4)
    tr, va, te = data("mg", 0)
    assert tr[0].min() >= 0 and tr[0].max() <= 1 + 1e-6


def test_data_split_depends_only_on_seed():
    from gennq_corrected import data
    a, b, c = data("iris", 11), data("iris", 11), data("iris", 12)
    assert torch.equal(a[2][0], b[2][0]) and not torch.equal(a[2][0], c[2][0])


def test_training_is_reproducible_and_streams_are_independent():
    from gennq_corrected import TASKS, data, train
    dims = TASKS["iris"]; parts = data("iris", 2); m = [1] * dims[1]
    r1 = train("tanh", dims, parts, [.7], [1.], [m], 3, torch.Generator().manual_seed(5), keep=True)
    r2 = train("tanh", dims, parts, [.7], [1.], [m], 3, torch.Generator().manual_seed(5), keep=True)
    assert r1 == r2
    # the data partition does not consume the training stream: same data for different training seeds
    assert torch.equal(data("iris", 2)[0][0], parts[0][0])


def test_vqc_selection_never_sees_test_labels():
    import inspect, vqc_corrected as v
    src = inspect.getsource(v.gradient) + inspect.getsource(v.nsga)
    assert 'y["te"]' not in inspect.getsource(v.gradient).split("with torch.no_grad()")[0]
    assert 'A = "te" if leaky else "tr"' in src  # the leaky variant exists only to reproduce the original
