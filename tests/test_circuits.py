"""Closed forms of the circuit-defined activations (Proposition 1) against Qiskit, and the VQC simulator against PennyLane."""
import numpy as np, pytest


def test_entangled_closed_form_matches_qiskit():
    pytest.importorskip("qiskit")
    from activations import check_against_qiskit
    worst = max(r[3] for r in check_against_qiskit(trials=5))
    assert worst < 1e-12


def test_entangled_closed_form_matches_statevector_large_blocks():
    from timing import statevector
    rng = np.random.default_rng(1)
    for G in (1, 2, 3, 4, 8):
        th = rng.uniform(-4, 4, (16, 24)); c = np.cos(th)
        closed = np.concatenate([np.cumprod(c[:, s:s + G], 1) for s in range(0, 24, G)], 1)
        assert np.abs(closed - statevector(th, G)).max() < 1e-12


def test_vqc_simulator_matches_pennylane():
    pytest.importorskip("pennylane")
    import vqc_corrected as v
    assert max(v.check_circuits(trials=3)) < 1e-12
