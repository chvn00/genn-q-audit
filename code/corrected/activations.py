"""Closed forms of every hidden-layer activation used in the paper, plus the
Qiskit check that ties the two circuit activations to an actual circuit.

  classical  : cos^2(phi) tanh(x) + sin^2(phi) sin(beta x)
  single     : <Z> after RY(2 phi + beta x)|0>            = cos(theta)
  entangled  : block of G qubits, RY(theta_i) on each, then CNOT(0,1), CNOT(1,2), ...
               <Z_i> = prod_{j<=i} cos(theta_j)   (exact, any G)
  relu / tanh / gelu : fixed, parameter-free
  sine / ptanh / pgelu : controls with the same two genes, f(beta x + phi), f = sin, tanh, GELU
"""
import numpy as np
import torch


def activation(name, z, phi, beta):
    """z: (K, B, H); phi, beta: (K,) one pair per network."""
    p, b = phi.view(-1, 1, 1), beta.view(-1, 1, 1)
    if name == "classical":
        return torch.cos(p) ** 2 * torch.tanh(z) + torch.sin(p) ** 2 * torch.sin(b * z)
    if name == "single":
        return torch.cos(2 * p + b * z)
    if name.startswith("entangled"):
        G, c = int(name[-1]), torch.cos(2 * p + b * z)
        return torch.cat([torch.cumprod(blk, -1) for blk in torch.split(c, G, -1)], -1)
    if name == "prodtanh3":  # control: product within blocks of three, but of tanh terms (product form, not periodic)
        c = torch.tanh(b * z + p)
        return torch.cat([torch.cumprod(blk, -1) for blk in torch.split(c, 3, -1)], -1)
    if name == "sumcos3":  # control: the same cosine terms and blocks of three, added and averaged (periodic, not a product)
        c = torch.cos(2 * p + b * z)
        return torch.cat([torch.cumsum(blk, -1) / torch.arange(1, blk.shape[-1] + 1, dtype=blk.dtype) for blk in torch.split(c, 3, -1)], -1)
    if name in ("sine", "ptanh", "pgelu"):
        return {"sine": torch.sin, "ptanh": torch.tanh, "pgelu": torch.nn.functional.gelu}[name](b * z + p)
    return {"relu": torch.relu, "tanh": torch.tanh,
            "gelu": torch.nn.functional.gelu}[name](z)


def check_against_qiskit(trials=20, seed=0):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Pauli, Statevector
    rng, rows = np.random.default_rng(seed), []
    for H in (16, 32, 24):
        for G in (1, 2, 3):
            worst = 0.0
            for _ in range(trials):
                x, phi, beta = rng.uniform(-2, 2, H), rng.uniform(0, np.pi / 2), rng.uniform(.2, 3)
                th, ref = 2 * phi + beta * x, []
                for s in range(0, H, G):
                    t = th[s:s + G]; g = len(t); qc = QuantumCircuit(g)
                    for q in range(g):
                        qc.ry(t[q], q)
                    for q in range(g - 1):
                        qc.cx(q, q + 1)
                    sv = Statevector(qc)
                    ref += [sv.expectation_value(Pauli("I" * (g - 1 - q) + "Z" + "I" * q)).real
                            for q in range(g)]
                out = activation("single" if G == 1 else f"entangled{G}",
                                 torch.tensor(x).view(1, 1, -1), torch.tensor([phi], dtype=torch.float64),
                                 torch.tensor([beta], dtype=torch.float64)).flatten().numpy()
                worst = max(worst, np.abs(out - ref).max())
            rows.append((H, G, trials, worst))
    return rows


if __name__ == "__main__":
    print("hidden,G,trials,max_abs_diff")
    for r in check_against_qiskit():
        print("%d,%d,%d,%.2e" % r)
