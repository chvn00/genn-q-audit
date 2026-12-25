"""
GENN-Q with a genuine MULTI-QUBIT ENTANGLED quantum activation (Qiskit-backed).

Faithful port of gennq_true_quantum.py with ONE substantive change:
QuantumActivation (a lone, non-entangled RY rotation per hidden unit) is
replaced by MultiQubitActivation, which partitions each hidden layer into
blocks of BLOCK_SIZE qubits, applies RY(2*phi+beta*x_i) per qubit in the
block, then a linear CNOT entangling chain across the block, and reads out
each qubit's <Z_i> as that unit's activation -- see
quantum_activation_multiqubit.py for the bit-exact correctness proof
against qiskit.quantum_info.Statevector. phi, beta remain the SAME shared
scalar parameters (same NSGA-II search space) as the single-qubit run, so
entanglement is the only new variable relative to gennq_true_quantum.py.
Architecture sizes, gene-expression mask, NSGA-II toolbox/hyperparameters,
SEED, and datasets are otherwise unchanged, so results are directly
comparable to both the quantum-inspired and single-qubit genuine-quantum
runs. FINAL_EVAL_EPOCHS is exposed as a module-level constant (default 20,
matching the prior two runs) so an extended-budget re-run (addressing the
under-training risk noted for Iris, which had not plateaued by epoch 15-20)
can be produced by overriding it, and is reported as a separate, explicitly
labeled ablation rather than silently replacing the matched-budget comparison.
"""
import torch

def get_device():
    if torch.backends.mps.is_available():
        print(">> Device: Apple Silicon GPU (mps)")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print(">> Device: CUDA GPU")
        return torch.device("cuda")
    else:
        print(">> Device: CPU")
        return torch.device("cpu")

device = get_device()

# ================================
# GENN-Q: Genetic Expression Neural Network with a genuine Qiskit quantum
# activation. 3 benchmarks: Iris, Mackey-Glass, CartPole imitation.
# ================================

import math
import random
import time
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn import datasets
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from deap import base, creator, tools
import gymnasium as gym

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from quantum_activation_multiqubit import multiqubit_activation_vectorized, qiskit_block_reference

BLOCK_SIZE = 2
FINAL_EVAL_EPOCHS = 60

# ================================
# NEURAL ACTIVITY / GENE EXPRESSION VISUALIZATION (English)
# ================================

def visualize_neural_activity(model, data_loader, device, task_name, phi, beta, sparsity, outdir="."):
    activations = []
    def hook_fn(module, input, output):
        activations.append(output.detach().cpu().numpy())

    model.eval()
    handle = model.mask1.register_forward_hook(hook_fn)

    with torch.no_grad():
        for xb, yb in data_loader:
            xb = xb.to(device)
            _ = model(xb)

    handle.remove()

    all_activations = np.concatenate(activations, axis=0)
    mask = model.mask1.mask.cpu().numpy()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    activations_norm = (all_activations - all_activations.mean(axis=0)) / (all_activations.std(axis=0) + 1e-8)
    sns.heatmap(activations_norm, cmap='RdBu_r', center=0, ax=axes[0], cbar_kws={'label': 'Activation (norm.)'})
    axes[0].set_title(f'Neural Activity - Hidden Layer [{task_name}]\nphi={phi:.3f}, beta={beta:.3f} (multi-qubit entangled activation)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Neurons (red = highly active, blue = low activity)')
    axes[0].set_ylabel('Validation samples')

    mean_activation = all_activations.mean(axis=0)
    std_activation = all_activations.std(axis=0)
    neuron_idx = np.arange(len(mask))

    colors = ['green' if m > 0.5 else 'red' for m in mask]

    axes[1].bar(neuron_idx, mean_activation, yerr=std_activation, alpha=0.7, color=colors, capsize=2)
    axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[1].set_title(f'Mean Activation +/- Std. Dev. per Neuron (Sparsity: {sparsity:.1%})', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Neuron index (green = active, red = silenced)')
    axes[1].set_ylabel('Mean activation')
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(f'{outdir}/neural_activity_{task_name}_multiqubit_ep60.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved figure: neural_activity_{task_name}_multiqubit_ep60.png")


def visualize_gene_expression(model, task_name, phi, beta, outdir="."):
    mask = model.mask1.mask.cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    n_neurons = len(mask)
    grid_size = int(np.ceil(np.sqrt(n_neurons)))
    mask_grid = np.zeros((grid_size, grid_size))
    mask_grid.flat[:n_neurons] = mask

    im = axes[0].imshow(mask_grid, cmap='RdYlGn', vmin=0, vmax=1)
    axes[0].set_title(f'Gene Expression Mask\n{task_name}: phi={phi:.3f}, beta={beta:.3f} (multi-qubit entangled activation)', fontweight='bold')
    axes[0].set_xlabel('Neuron X')
    axes[0].set_ylabel('Neuron Y')
    fig.colorbar(im, ax=axes[0], label='Expression (0=silenced, 1=active)')

    active = np.sum(mask > 0.5)
    inactive = len(mask) - active
    axes[1].bar(['Active neurons', 'Silenced neurons'], [active, inactive],
                color=['green', 'red'], alpha=0.7, edgecolor='black', linewidth=2)
    axes[1].set_ylabel('Count')
    axes[1].set_title(f'Gene Expression Distribution\nSparsity: {1.0 - mask.mean():.1%}')
    for i, v in enumerate([active, inactive]):
        axes[1].text(i, v + 0.5, str(v), ha='center', fontweight='bold')

    plt.tight_layout()
    fig.savefig(f'{outdir}/gene_expression_{task_name}_multiqubit_ep60.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved figure: gene_expression_{task_name}_multiqubit_ep60.png")

# -----------------------------
# 0) Seeds and device
# -----------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ================================
# 1) GENN-Q core, with the genuine quantum activation
# ================================

class MultiQubitActivation(nn.Module):
    """
    Genuine multi-qubit ENTANGLED quantum activation.

    Hidden units are partitioned into blocks of BLOCK_SIZE qubits; within
    each block, qubit i is prepared as RY(2*phi+beta*x_i)|0>, then a linear
    CNOT chain entangles the block, and each qubit's <Z_i> becomes the
    corresponding unit's activation (see quantum_activation_multiqubit.py
    for the bit-exact correctness proof against qiskit.quantum_info.Statevector).

    phi, beta play the same evolvable-parameter role, and use the same
    shared-scalar search space, as the single-qubit baseline -- entanglement
    is the only new variable introduced relative to gennq_true_quantum.py.
    """
    def __init__(self, phi: float = 0.7, beta: float = 1.0, block_size: int = BLOCK_SIZE):
        super().__init__()
        self.register_buffer('phi', torch.tensor(phi, dtype=torch.float32))
        self.register_buffer('beta', torch.tensor(beta, dtype=torch.float32))
        self.block_size = block_size

    def forward(self, x):
        return multiqubit_activation_vectorized(x, self.phi, self.beta, self.block_size)

    def set_params(self, phi: float, beta: float):
        self.phi = torch.tensor(phi, dtype=torch.float32, device=self.phi.device)
        self.beta = torch.tensor(beta, dtype=torch.float32, device=self.beta.device)


class GeneMask(nn.Module):
    def __init__(self, size: int, mask: np.ndarray = None):
        super().__init__()
        if mask is None:
            mask = (np.random.rand(size) > 0.3).astype(np.float32)
        self.register_buffer('mask', torch.tensor(mask, dtype=torch.float32))

    def forward(self, x):
        return x * self.mask

    def set_mask(self, mask: np.ndarray):
        self.mask = torch.tensor(mask.astype(np.float32),
                                 dtype=torch.float32,
                                 device=self.mask.device)

    def sparsity(self) -> float:
        return 1.0 - float(self.mask.sum().item()) / float(self.mask.numel())


class GENNQNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, task: str = "classification"):
        super().__init__()
        self.task = task
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act_q = MultiQubitActivation()
        self.mask1 = GeneMask(hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.use_out_mask = False
        if self.use_out_mask:
            self.mask2 = GeneMask(out_dim)

    def forward(self, x):
        z = self.fc1(x)
        z = self.act_q(z)
        z = self.mask1(z)
        z = self.fc2(z)
        if self.use_out_mask:
            z = self.mask2(z)
        return z

    def set_gene_mask_hidden(self, mask: np.ndarray):
        self.mask1.set_mask(mask)

    def set_quantum_params(self, phi: float, beta: float):
        self.act_q.set_params(phi, beta)

    def total_sparsity(self) -> float:
        return self.mask1.sparsity()


# ================================
# 2) Training / validation
# ================================

def train_model(model, train_loader, val_loader, task="classification",
                epochs=20, lr=1e-3, weight_decay=0.0, verbose=False):
    model = model.to(device)
    if task == "classification":
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = None
    best_state = None

    for ep in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            y_true, y_pred = [], []
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                if task == "classification":
                    y_true.extend(yb.cpu().numpy())
                    y_pred.extend(torch.argmax(pred, dim=1).cpu().numpy())
                else:
                    y_true.extend(yb.cpu().numpy().reshape(-1))
                    y_pred.extend(pred.cpu().numpy().reshape(-1))

            if task == "classification":
                metric = accuracy_score(y_true, y_pred)
                score = metric
            else:
                metric = mean_squared_error(y_true, y_pred)
                score = -metric

            if (best_val is None) or (score > best_val):
                best_val = score
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}

        if verbose and ep % 5 == 0:
            if task == "classification":
                print(f"[{task}] Epoch {ep:03d} | Val Acc = {metric:.4f}")
            else:
                print(f"[{task}] Epoch {ep:03d} | Val MSE = {metric:.6f}")

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return model, best_val


# ================================
# 3) Evolution (NSGA-II with DEAP)
# ================================

def make_toolbox(model_fn, data_fn, task: str,
                 in_dim: int, hidden: int, out_dim: int,
                 train_epochs=15, pop_size=12, cxpb=0.8, mutpb=0.2, ngen=6, batch=64):

    if pop_size % 4 != 0:
        pop_size = (pop_size // 4 + 1) * 4
        print(f"Adjusted pop_size to {pop_size} (multiple of 4).")

    Xtr, ytr, Xval, yval = data_fn()
    if task == "classification":
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yval_t = torch.tensor(yval, dtype=torch.long)
    else:
        ytr_t = torch.tensor(ytr, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)
        yval_t = torch.tensor(yval, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)

    tr_loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xval_t, yval_t), batch_size=batch, shuffle=False)

    try:
        creator.FitnessMin
    except AttributeError:
        creator.create("FitnessMin", base.Fitness, weights=(-1.0, +1.0))
    try:
        creator.Individual
    except AttributeError:
        creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()

    PHI_MIN, PHI_MAX = 0.0, math.pi / 2
    BETA_MIN, BETA_MAX = 0.2, 3.0

    def init_individual():
        phi = random.uniform(PHI_MIN, PHI_MAX)
        beta = random.uniform(BETA_MIN, BETA_MAX)
        mask = (np.random.rand(hidden) > 0.2).astype(np.int8)
        return creator.Individual([phi, beta] + mask.tolist())

    toolbox.register("individual", init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def eval_ind(individual):
        phi = float(individual[0])
        beta = float(individual[1])
        mask_bits = np.array(individual[2:], dtype=np.float32)

        model = model_fn(in_dim, hidden, out_dim, task).to(device)
        model.set_quantum_params(phi, beta)
        model.set_gene_mask_hidden(mask_bits)

        model, best_val = train_model(model, tr_loader, val_loader,
                                      task=task, epochs=train_epochs,
                                      lr=1e-3, weight_decay=0.0, verbose=False)

        perf = -float(best_val)
        sparsity = model.total_sparsity()
        return perf, sparsity

    toolbox.register("evaluate", eval_ind)

    def mate(ind1, ind2):
        for i in [0, 1]:
            if random.random() < 0.5:
                a = (ind1[i] + ind2[i]) / 2.0
            else:
                a = 0.5 * ind1[i] + 0.5 * ind2[i] + random.uniform(-0.05, 0.05)
            if i == 0:
                ind1[i] = max(PHI_MIN, min(PHI_MAX, a))
            else:
                ind1[i] = max(BETA_MIN, min(BETA_MAX, a))
        point = random.randint(2, len(ind1) - 1)
        tail1, tail2 = ind1[point:], ind2[point:]
        ind1[point:], ind2[point:] = tail2, tail1
        return ind1, ind2

    def mutate(ind):
        if random.random() < 0.7:
            ind[0] = max(PHI_MIN, min(PHI_MAX, ind[0] + random.uniform(-0.1, 0.1)))
        if random.random() < 0.7:
            ind[1] = max(BETA_MIN, min(BETA_MAX, ind[1] + random.uniform(-0.2, 0.2)))
        for i in range(2, len(ind)):
            if random.random() < 0.05:
                ind[i] = 1 - ind[i]
        return (ind,)

    toolbox.register("mate", mate)
    toolbox.register("mutate", mutate)
    toolbox.register("select", tools.selNSGA2)

    toolbox.data = (tr_loader, val_loader)
    toolbox.config = dict(pop_size=pop_size, cxpb=cxpb, mutpb=mutpb, ngen=ngen)
    return toolbox


def run_evolution(toolbox):
    pop = toolbox.population(n=toolbox.config["pop_size"])
    hof = tools.ParetoFront()
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean, axis=0)
    stats.register("std", np.std, axis=0)
    stats.register("min", np.min, axis=0)
    stats.register("max", np.max, axis=0)

    pop = tools.selNSGA2(pop, len(pop))
    print("Initial population evaluation...")
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)

    print("\nStarting evolution...")
    for gen in range(1, toolbox.config["ngen"] + 1):
        print(f"-- Generation {gen} --")
        offspring = tools.selTournamentDCD(pop, len(pop))
        offspring = [toolbox.clone(ind) for ind in offspring]

        for ind1, ind2 in zip(offspring[::2], offspring[1::2]):
            if random.random() <= toolbox.config["cxpb"]:
                toolbox.mate(ind1, ind2)
            toolbox.mutate(ind1)
            del ind1.fitness.values, ind2.fitness.values

        invalid = [ind for ind in offspring if not ind.fitness.valid]
        print(f"Evaluating {len(invalid)} invalid individuals...")
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)

        pop = tools.selNSGA2(pop + offspring, len(pop))
        hof.update(pop)

        record = stats.compile(pop)
        print(f"Gen {gen:02d} | Avg Fit: {record['avg']} | "
              f"Std Dev Fit: {record['std']} | Min Fit: {record['min']} | Max Fit: {record['max']}")

    print("\nEvolution finished.")
    return pop, hof


# ================================
# 4) Datasets
# ================================

def load_iris():
    iris = datasets.load_iris()
    X = iris.data.astype(np.float32)
    y = iris.target.astype(np.int64)
    X = StandardScaler().fit_transform(X)
    n = len(X)
    ntr = int(0.8 * n)
    idx = np.random.permutation(n)
    tr, val = idx[:ntr], idx[ntr:]
    return X[tr], y[tr], X[val], y[val]


def mackey_glass(T=1200, tau=17, delta_t=1, beta=0.2, gamma=0.1, n=10, x0=1.2):
    T = int(T)
    x = np.zeros(T + tau + 1, dtype=np.float64)
    x[:tau + 1] = x0
    for t in range(tau, T + tau):
        x[t + 1] = x[t] + delta_t * (
            beta * x[t - tau] / (1 + x[t - tau] ** n) - gamma * x[t]
        )
    return x[tau + 1:]


def make_mg_supervised(series, lag=10, horizon=1):
    X, y = [], []
    for i in range(len(series) - lag - horizon + 1):
        X.append(series[i:i + lag])
        y.append(series[i + lag + horizon - 1])
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return X, y


def load_mg():
    s = mackey_glass(T=1500)
    scaler = MinMaxScaler()
    s = scaler.fit_transform(s.reshape(-1, 1)).reshape(-1)
    X, y = make_mg_supervised(s, lag=12, horizon=1)
    n = len(X)
    ntr = int(0.8 * n)
    return X[:ntr], y[:ntr], X[ntr:], y[ntr:]


def collect_cartpole_dataset(n_episodes=60, max_steps=200):
    env = gym.make("CartPole-v1")
    X, y = [], []
    for _ in range(n_episodes):
        s, _ = env.reset(seed=random.randint(0, 10000))
        for _ in range(max_steps):
            x, x_dot, theta, theta_dot = s
            a = 1 if (theta + 0.5 * theta_dot) > 0 else 0
            X.append(np.array([x, x_dot, theta, theta_dot], dtype=np.float32))
            y.append(a)
            s, r, done, trunc, _ = env.step(a)
            if done or trunc:
                break
    env.close()
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)
    X = StandardScaler().fit_transform(X)
    n = len(X)
    ntr = int(0.8 * n)
    return X[:ntr], y[:ntr], X[ntr:], y[ntr:]


def get_data_by_task(task_name):
    if task_name == "iris":
        return load_iris()
    elif task_name == "mg":
        return load_mg()
    elif task_name == "cartpole_bc":
        return collect_cartpole_dataset()
    else:
        raise ValueError("invalid task_name")


def final_eval(task_name, phi, beta, mask,
               in_dim, hidden, out_dim, task, epochs=FINAL_EVAL_EPOCHS):
    Xtr, ytr, Xval, yval = get_data_by_task(task_name)

    if task == "classification":
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yval_t = torch.tensor(yval, dtype=torch.long)
    else:
        ytr_t = torch.tensor(ytr, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)
        yval_t = torch.tensor(yval, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)

    tr_loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xval_t, yval_t), batch_size=64, shuffle=False)

    model = GENNQNet(in_dim, hidden, out_dim, task).to(device)
    model.set_quantum_params(phi, beta)
    model.set_gene_mask_hidden(mask)
    model, best_val = train_model(model, tr_loader, val_loader,
                                  task=task, epochs=epochs,
                                  lr=1e-3, weight_decay=0.0, verbose=True)

    # --- Runtime correctness spot-check: confirm the trained model's own
    # activation values agree with an independent Qiskit circuit execution
    # for a handful of real pre-activations from this exact run.
    model.eval()
    with torch.no_grad():
        xb, _ = next(iter(val_loader))
        xb = xb.to(device)
        pre_act = model.fc1(xb)
        model_act = model.act_q(pre_act).cpu().numpy()
        pre_act_np = pre_act.cpu().numpy()
        n_rows_check = min(3, pre_act_np.shape[0])
        max_diff = 0.0
        n_checked = 0
        for r in range(n_rows_check):
            row = pre_act_np[r]
            pos = 0
            while pos < len(row):
                g = min(BLOCK_SIZE, len(row) - pos)
                thetas = 2.0 * float(phi) + float(beta) * row[pos:pos + g]
                ref = qiskit_block_reference(thetas, g)
                for k in range(g):
                    max_diff = max(max_diff, abs(ref[k] - float(model_act[r, pos + k])))
                    n_checked += 1
                pos += g
        print(f"[Qiskit spot-check] max|model_activation - qiskit_statevector_expectation| "
              f"over {n_checked} live block outputs = {max_diff:.2e}")

    model.eval()
    with torch.no_grad():
        preds, trues = [], []
        for xb, yb in val_loader:
            xb = xb.to(device)
            out = model(xb)
            if task == "classification":
                preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                trues.extend(yb.numpy())
            else:
                preds.extend(out.cpu().numpy().reshape(-1))
                trues.extend(yb.numpy().reshape(-1))

    if task == "classification":
        acc = accuracy_score(trues, preds)
        sparsity = 1.0 - mask.mean()
        print(f"[FINAL] Val Accuracy: {acc:.4f} | "
              f"Hidden sparsity: {sparsity:.3f} | "
              f"phi={phi:.3f} beta={beta:.3f}")
        return "Classification", acc, sparsity, phi, beta, model, val_loader
    else:
        mse = mean_squared_error(trues, preds)
        sparsity = 1.0 - mask.mean()
        print(f"[FINAL] Val MSE: {mse:.6f} | "
              f"Hidden sparsity: {sparsity:.3f} | "
              f"phi={phi:.3f} beta={beta:.3f}")
        return "Regression", mse, sparsity, phi, beta, model, val_loader


def run_benchmark(task_name, outdir="."):
    t0 = time.time()
    if task_name == "iris":
        in_dim, hidden, out_dim = 4, 16, 3
        task = "classification"
    elif task_name == "mg":
        in_dim, hidden, out_dim = 12, 32, 1
        task = "regression"
    elif task_name == "cartpole_bc":
        in_dim, hidden, out_dim = 4, 24, 2
        task = "classification"
    else:
        raise ValueError()

    def model_fn(i, h, o, t):
        return GENNQNet(i, h, o, t)

    def data_fn():
        Xtr, ytr, Xval, yval = get_data_by_task(task_name)
        return Xtr, ytr, Xval, yval

    tb = make_toolbox(model_fn, data_fn, task,
                      in_dim, hidden, out_dim,
                      train_epochs=10,
                      pop_size=10, cxpb=0.8, mutpb=0.25, ngen=5, batch=64)
    pop, hof = run_evolution(tb)

    best = min(pop, key=lambda ind: ind.fitness.values[0])
    phi, beta = best[0], best[1]
    mask = np.array(best[2:], dtype=np.float32)
    print(f"Chosen phi={phi:.3f}, beta={beta:.3f}, "
          f"sparsity={1.0 - mask.mean():.3f}")

    task_type, metric_value, sparsity, final_phi, final_beta, model, val_loader = final_eval(
        task_name, phi, beta, mask, in_dim, hidden, out_dim, task, epochs=FINAL_EVAL_EPOCHS
    )

    print(f"\n>>> Generating neural-activity visualizations for {task_name}...")
    visualize_gene_expression(model, task_name, final_phi, final_beta, outdir=outdir)
    visualize_neural_activity(model, val_loader, device, task_name, final_phi, final_beta, sparsity, outdir=outdir)

    elapsed = time.time() - t0
    return task_name, task_type, metric_value, sparsity, final_phi, final_beta, elapsed


def main(outdir="."):
    results = []

    print("\n--- Running Iris Benchmark (multi-qubit entangled activation) ---")
    results.append(run_benchmark("iris", outdir=outdir))

    print("\n--- Running Mackey-Glass Benchmark (multi-qubit entangled activation) ---")
    results.append(run_benchmark("mg", outdir=outdir))

    print("\n--- Running CartPole Imitation Benchmark (multi-qubit entangled activation) ---")
    results.append(run_benchmark("cartpole_bc", outdir=outdir))

    results_df = pd.DataFrame(results,
                              columns=['Task Name', 'Task Type',
                                       'Metric Value', 'Sparsity',
                                       'Phi', 'Beta', 'Wall_Time_s'])

    print("\nBenchmark results (multi-qubit entangled activation):")
    print(results_df)
    results_df.to_csv(f"{outdir}/results_gennq_multiqubit_ep60.csv", index=False)
    print(f"\nSaved results_gennq_multiqubit_ep60.csv")


if __name__ == "__main__":
    main()
