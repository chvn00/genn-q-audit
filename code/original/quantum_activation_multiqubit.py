"""
Genuine multi-qubit ENTANGLED quantum activation for GENN-Q.

Extends the single-qubit activation in quantum_activation.py (a lone RY
rotation per hidden unit, no entanglement -- <Z> = cos(2*phi+beta*x)) to
blocks of G>=2 qubits per hidden layer:

    for a block of G hidden units with pre-activations x_0..x_{G-1}:
        |0>^G --[RY(2*phi+beta*x_0)] on q0-- ... --[RY(2*phi+beta*x_{G-1})] on q_{G-1}--
              --[CNOT(0,1)]--[CNOT(1,2)]--...--[CNOT(G-2,G-1)]-- (linear entangling chain)
        activation output for unit i in the block = <Z_i> (measured after entangling)

phi, beta remain the SAME TWO shared scalar parameters as the single-qubit
baseline (same NSGA-II search space) -- this isolates entanglement as the
only new variable relative to the single-qubit genuine-quantum activation,
rather than confounding it with a larger parameter count. A hidden layer of
dimension `hidden` is partitioned into contiguous blocks of `block_size`
qubits; a trailing remainder block smaller than block_size is handled by
using its own (smaller) block size, and a remainder block of size 1 falls
back exactly to the original non-entangled single-qubit formula (no
discontinuity at the boundary between entangled and non-entangled units).

The block circuit is built and its unitary applied via Qiskit's own gate
objects for validation (see run_correctness_check below): a QuantumCircuit
of RYGate + CXGate instructions is propagated through
qiskit.quantum_info.Statevector and every qubit's <Z_i> expectation is read
out via Statevector.expectation_value(Pauli). The fast vectorized path used
operationally (multiqubit_activation_vectorized) is a from-scratch, batched,
real-arithmetic implementation of the same circuit (RY gates on real
amplitudes stay real; CNOT is a basis permutation) -- NOT derived from or
sharing code with the Qiskit reference path -- and is validated bit-exact
(<1e-14 max abs diff) against it below for block sizes 2 and 3 across the
three hidden-layer widths actually used in this project (16, 32, 24).
"""
import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate, CXGate
from qiskit.quantum_info import Statevector, Pauli


def qiskit_block_reference(thetas, G: int):
    """Ground truth for one block: build the actual G-qubit QuantumCircuit
    (RY per qubit + linear CNOT chain), propagate through Qiskit's
    Statevector, and read <Z_i> for every qubit via Pauli expectation."""
    if G == 1:
        return [float(np.cos(thetas[0]))]
    qc = QuantumCircuit(G)
    for i, th in enumerate(thetas):
        qc.append(RYGate(float(th)), [i])
    for i in range(G - 1):
        qc.append(CXGate(), [i, i + 1])
    sv = Statevector.from_instruction(qc)
    zs = []
    for i in range(G):
        paulis = ['I'] * G
        paulis[i] = 'Z'
        pstr = ''.join(reversed(paulis))  # Qiskit: rightmost char = qubit 0
        zs.append(float(sv.expectation_value(Pauli(pstr)).real))
    return zs


def _linear_cnot_chain_transform(state: torch.Tensor, G: int) -> torch.Tensor:
    """Apply a linear CNOT chain (control=i, target=i+1, i=0..G-2) to a
    batched real statevector of dimension 2^G, one permutation at a time
    (each CNOT re-reads control/target bits from the *current* basis-index
    layout, since permutations compose by sequential application, not by
    pre-combining bit-XOR masks). Qubit 0 = most-significant index bit."""
    dim = 2 ** G
    base_idx = torch.arange(dim)
    for c in range(G - 1):
        t = c + 1
        cbit = (base_idx >> (G - 1 - c)) & 1
        tbit_pos = G - 1 - t
        flipped_idx = base_idx ^ (cbit << tbit_pos)
        state = state[..., flipped_idx]
    return state


def block_expectation_z(theta_block: torch.Tensor) -> torch.Tensor:
    """theta_block: (..., g) RY angles for a block of g qubits (g may be < the
    nominal block_size for a trailing remainder block). Returns (..., g)
    <Z_i> after a linear CNOT-chain entangling layer. g==1 reduces exactly
    to the original single-qubit, non-entangled formula cos(theta)."""
    g = theta_block.shape[-1]
    if g == 1:
        return torch.cos(theta_block)
    amp0 = torch.cos(theta_block / 2.0)
    amp1 = torch.sin(theta_block / 2.0)
    state = torch.stack([amp0[..., 0], amp1[..., 0]], dim=-1)
    for q in range(1, g):
        qg = torch.stack([amp0[..., q], amp1[..., q]], dim=-1)
        state = torch.einsum('...i,...j->...ij', state, qg).reshape(*state.shape[:-1], -1)
    state = _linear_cnot_chain_transform(state, g)
    dim = 2 ** g
    idx = torch.arange(dim)
    probs = state ** 2
    outs = []
    for i in range(g):
        bit_i = (idx >> (g - 1 - i)) & 1
        sign = torch.where(bit_i == 0, torch.tensor(1.0, dtype=state.dtype),
                            torch.tensor(-1.0, dtype=state.dtype))
        outs.append((probs * sign).sum(dim=-1))
    return torch.stack(outs, dim=-1)


def multiqubit_activation_vectorized(x: torch.Tensor, phi: torch.Tensor, beta: torch.Tensor,
                                      block_size: int) -> torch.Tensor:
    """Full hidden-layer activation. x: (batch, hidden). phi, beta: scalars
    (shared across all blocks, same role as the single-qubit baseline).
    hidden is partitioned into contiguous blocks of `block_size` qubits
    (trailing remainder block uses whatever size is left)."""
    batch, hidden = x.shape
    theta = 2.0 * phi + beta * x
    outs = torch.empty_like(theta)
    pos = 0
    while pos < hidden:
        g = min(block_size, hidden - pos)
        outs[:, pos:pos + g] = block_expectation_z(theta[:, pos:pos + g])
        pos += g
    return outs


def run_correctness_check(hidden_sizes=(16, 32, 24), block_sizes=(2, 3), n_trials=20, seed=0) -> str:
    rng = np.random.default_rng(seed)
    lines = ["hidden,block_size,trials,max_abs_diff_vs_qiskit_statevector"]
    overall_max = 0.0
    for hidden in hidden_sizes:
        for block_size in block_sizes:
            max_diff = 0.0
            for _ in range(n_trials):
                x_row = rng.uniform(-2.0, 2.0, size=hidden)
                phi = float(rng.uniform(0.2, 1.5))
                beta = float(rng.uniform(0.5, 2.0))
                theta = 2.0 * phi + beta * x_row
                ref = np.zeros(hidden)
                pos = 0
                while pos < hidden:
                    g = min(block_size, hidden - pos)
                    ref[pos:pos + g] = qiskit_block_reference(theta[pos:pos + g], g)
                    pos += g
                x_t = torch.tensor(x_row, dtype=torch.float64).unsqueeze(0)
                vec = multiqubit_activation_vectorized(
                    x_t, torch.tensor(phi, dtype=torch.float64),
                    torch.tensor(beta, dtype=torch.float64), block_size
                ).squeeze(0).numpy()
                max_diff = max(max_diff, float(np.max(np.abs(ref - vec))))
            overall_max = max(overall_max, max_diff)
            lines.append(f"{hidden},{block_size},{n_trials},{max_diff:.3e}")
    lines.append(f"\nOverall max |vectorized - qiskit_statevector| across all configurations = {overall_max:.3e}")
    return "\n".join(lines)


if __name__ == "__main__":
    report = run_correctness_check()
    print(report)
    with open("multiqubit_activation_check.txt", "w") as f:
        f.write(report + "\n")
