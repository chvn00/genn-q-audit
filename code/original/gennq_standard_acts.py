"""
GENN-Q with a standard (fixed, parameter-free) neural activation in place of
the quantum-inspired / genuine-quantum nonlinearity.

Same architecture as gennq_benchmarks_mac.py / gennq_true_quantum.py /
gennq_multiqubit.py: a 2-layer MLP with a co-evolved binary gene mask on the
hidden layer, searched by NSGA-II over (validation performance, sparsity).
The only change is the nonlinearity between fc1 and fc2: instead of a
phi/beta-parameterized quantum-inspired or genuine-quantum activation, this
module uses a fixed nn.ReLU() / nn.Tanh() / nn.GELU(), selected at model
construction time. Because these activations carry no free parameters, the
NSGA-II individual here encodes ONLY the hidden-layer mask bits (no
phi/beta genes); crossover/mutation operate on the mask exactly as in the
original scripts. GA search budget (pop_size, cxpb, mutpb, ngen, batch,
train_epochs) and the final-retraining budget (epochs=20) are kept
byte-identical to gennq_benchmarks_mac.py so the comparison is apples-to-
apples: same architecture, same mask co-evolution protocol, same training
budget, only the activation function differs.
"""

import math
import random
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


def get_device():
    if torch.backends.mps.is_available():
        print(">> Usando dispositivo: Apple Silicon GPU (mps)")
        return torch.device("mps")
    elif torch.cuda.is_available():
        print(">> Usando dispositivo: CUDA GPU")
        return torch.device("cuda")
    else:
        print(">> Usando dispositivo: CPU")
        return torch.device("cpu")


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = get_device()

STANDARD_ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
}

TASK_SPECS = {
    "iris": (4, 16, 3, "classification"),
    "mg": (12, 32, 1, "regression"),
    "cartpole_bc": (4, 24, 2, "classification"),
}


# ================================
# 1) Núcleo GENN-Q (activación estándar, sin parámetros libres)
# ================================

class GeneMask(nn.Module):
    """
    Máscara de expresión génica por neurona (binaria) aplicada a la salida de una capa.
    Idéntica a la de gennq_benchmarks_mac.py.
    """
    def __init__(self, size: int, mask: np.ndarray = None):
        super().__init__()
        if mask is None:
            mask = (np.random.rand(size) > 0.3).astype(np.float32)  # ~70 % activas
        self.register_buffer('mask', torch.tensor(mask, dtype=torch.float32))

    def forward(self, x):
        return x * self.mask

    def set_mask(self, mask: np.ndarray):
        self.mask = torch.tensor(mask.astype(np.float32),
                                 dtype=torch.float32,
                                 device=self.mask.device)

    def sparsity(self) -> float:
        return 1.0 - float(self.mask.sum().item()) / float(self.mask.numel())


class GENNQNetStandard(nn.Module):
    """
    MLP 2 capas con:
    - activación estándar fija (ReLU/Tanh/GELU) entre capas, sin parámetros evolutivos
    - máscaras génicas en capa oculta (co-evolucionadas por NSGA-II, igual que en las
      variantes cuántico-inspirada / single-qubit / multi-qubit)
    """
    def __init__(self, in_dim: int, hidden: int, out_dim: int, task: str = "classification",
                 activation: str = "relu"):
        super().__init__()
        if activation not in STANDARD_ACTIVATIONS:
            raise ValueError(f"activation debe ser una de {list(STANDARD_ACTIVATIONS)}")
        self.task = task
        self.activation_name = activation
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = STANDARD_ACTIVATIONS[activation]()
        self.mask1 = GeneMask(hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.use_out_mask = False
        if self.use_out_mask:
            self.mask2 = GeneMask(out_dim)

    def forward(self, x):
        z = self.fc1(x)
        z = self.act(z)
        z = self.mask1(z)
        z = self.fc2(z)
        if self.use_out_mask:
            z = self.mask2(z)
        return z

    # --- Helpers para la evolución ---
    def set_gene_mask_hidden(self, mask: np.ndarray):
        self.mask1.set_mask(mask)

    def total_sparsity(self) -> float:
        return self.mask1.sparsity()


# ================================
# 2) Entrenamiento/validación (idéntico a gennq_benchmarks_mac.py)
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
# 3) Evolución (NSGA-II con DEAP) — individuo = solo bits de máscara
# ================================

def make_toolbox(model_fn, data_fn, task: str,
                 in_dim: int, hidden: int, out_dim: int,
                 train_epochs=15, pop_size=12, cxpb=0.8, mutpb=0.2, ngen=6, batch=64):

    if pop_size % 4 != 0:
        pop_size = (pop_size // 4 + 1) * 4
        print(f"Adjusted pop_size to {pop_size} (múltiplo de 4).")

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
        creator.create("FitnessMin", base.Fitness, weights=(-1.0, +1.0))  # -perf, +sparsity
    try:
        creator.Individual
    except AttributeError:
        creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()

    def init_individual():
        mask = (np.random.rand(hidden) > 0.2).astype(np.int8)  # 80 % activas
        return creator.Individual(mask.tolist())

    toolbox.register("individual", init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def eval_ind(individual):
        mask_bits = np.array(individual[:], dtype=np.float32)

        model = model_fn(in_dim, hidden, out_dim, task).to(device)
        model.set_gene_mask_hidden(mask_bits)

        model, best_val = train_model(model, tr_loader, val_loader,
                                      task=task, epochs=train_epochs,
                                      lr=1e-3, weight_decay=0.0, verbose=False)

        perf = -float(best_val)
        sparsity = model.total_sparsity()
        return perf, sparsity

    toolbox.register("evaluate", eval_ind)

    def mate(ind1, ind2):
        # Un solo punto de cruce sobre los bits de máscara (sin genes phi/beta que promediar).
        point = random.randint(1, len(ind1) - 1)
        tail1, tail2 = ind1[point:], ind2[point:]
        ind1[point:], ind2[point:] = tail2, tail1
        return ind1, ind2

    def mutate(ind):
        for i in range(len(ind)):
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
        print(f"Individual fitness: {ind.fitness.values}")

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
            print(f"Individual fitness: {ind.fitness.values}")

        pop = tools.selNSGA2(pop + offspring, len(pop))
        hof.update(pop)

        record = stats.compile(pop)
        print(f"Gen {gen:02d} | Avg Fit: {record['avg']} | "
              f"Std Dev Fit: {record['std']} | Min Fit: {record['min']} | Max Fit: {record['max']}")

    print("\nEvolution finished.")
    return pop, hof


# ================================
# 4) Datasets (idénticos a gennq_benchmarks_mac.py)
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
        raise ValueError("task_name inválido")


# ================================
# 5) Evaluación final
# ================================

def final_eval(task_name, mask, in_dim, hidden, out_dim, task, activation, epochs=20):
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

    model = GENNQNetStandard(in_dim, hidden, out_dim, task, activation=activation).to(device)
    model.set_gene_mask_hidden(mask)
    model, best_val = train_model(model, tr_loader, val_loader,
                                  task=task, epochs=epochs,
                                  lr=1e-3, weight_decay=0.0, verbose=True)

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
        print(f"[FINAL] Val Accuracy: {acc:.4f} | Sparsidad oculta: {sparsity:.3f} | activation={activation}")
        return "Classification", acc, sparsity, model, val_loader
    else:
        mse = mean_squared_error(trues, preds)
        sparsity = 1.0 - mask.mean()
        print(f"[FINAL] Val MSE: {mse:.6f} | Sparsidad oculta: {sparsity:.3f} | activation={activation}")
        return "Regression", mse, sparsity, model, val_loader


def run_benchmark(task_name, activation, outdir="."):
    in_dim, hidden, out_dim, task = TASK_SPECS[task_name]

    def model_fn(i, h, o, t):
        return GENNQNetStandard(i, h, o, t, activation=activation)

    def data_fn():
        return get_data_by_task(task_name)

    tb = make_toolbox(model_fn, data_fn, task,
                      in_dim, hidden, out_dim,
                      train_epochs=10,
                      pop_size=10, cxpb=0.8, mutpb=0.25, ngen=5, batch=64)
    pop, hof = run_evolution(tb)

    best = min(pop, key=lambda ind: ind.fitness.values[0])
    mask = np.array(best[:], dtype=np.float32)
    print(f"Elegido activation={activation}, sparsidad={1.0 - mask.mean():.3f}")

    task_type, metric_value, sparsity, model, val_loader = final_eval(
        task_name, mask, in_dim, hidden, out_dim, task, activation, epochs=20
    )

    return task_name, task_type, metric_value, sparsity, activation


def main(activation, outdir="."):
    results = []
    for task_name in ("iris", "mg", "cartpole_bc"):
        print(f"\n--- Running {task_name} Benchmark ({activation}) ---")
        results.append(run_benchmark(task_name, activation, outdir=outdir))

    results_df = pd.DataFrame(results,
                              columns=['Task Name', 'Task Type', 'Metric Value',
                                       'Sparsity', 'Activation'])
    print("\nResultados de los benchmarks:")
    print(results_df)
    outfile = f"{outdir}/results_gennq_{activation}.csv"
    results_df.to_csv(outfile, index=False)
    print(f"Saved {outfile}")
    return results_df


if __name__ == "__main__":
    import sys
    act = sys.argv[1] if len(sys.argv) > 1 else "relu"
    main(act)
