import torch

def get_device():
    # Primero intentamos MPS (GPU Apple Silicon)
    if torch.backends.mps.is_available():
        print(">> Usando dispositivo: Apple Silicon GPU (mps)")
        return torch.device("mps")
    # Si hubiera una GPU CUDA (no es tu caso, pero lo dejamos genérico)
    elif torch.cuda.is_available():
        print(">> Usando dispositivo: CUDA GPU")
        return torch.device("cuda")
    else:
        print(">> Usando dispositivo: CPU")
        return torch.device("cpu")

device = get_device()

# ================================
# GENN-Q: Genetic Expression Neural Network with Quantum-Inspired Activation
# Comparación CPU vs Apple Silicon GPU (MPS)
# Mac mini M4 Pro — 3 Benchmarks (Iris, Mackey-Glass, CartPole Imitation)
# Nota: ANE no se usa directamente en PyTorch para entrenamiento.
# ================================

import math
import random
import time
import os
from typing import List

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

# -----------------------------
# 0) Semillas base y configuración CPU
# -----------------------------

SEED = 42

def reseed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

reseed_all(SEED)

# Permitir que PyTorch use todos los núcleos de CPU
torch.set_num_threads(os.cpu_count())
NUM_WORKERS = max(1, os.cpu_count() // 2)

# Dispositivo global (se ajusta en cada experimento)
device = torch.device("cpu")

def set_device(device_str: str):
    """
    Fija el dispositivo global: 'cpu' o 'mps'.
    Si se pide 'mps' y no está disponible, cae a CPU.
    """
    global device
    if device_str == "mps":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            print(">> Usando dispositivo: Apple Silicon GPU (mps)")
        else:
            device = torch.device("cpu")
            print(">> MPS no disponible. Usando CPU.")
    else:
        device = torch.device("cpu")
        print(">> Usando dispositivo: CPU")

# ================================
# 1) Núcleo GENN-Q
# ================================

class QuantumActivation(nn.Module):
    """
    Activación cuántico-inspirada:
    y = cos^2(phi) * tanh(x) + sin^2(phi) * sin(beta * x)
    donde phi, beta son parámetros (optimizable por evolución).
    """
    def __init__(self, phi: float = 0.7, beta: float = 1.0):
        super().__init__()
        self.register_buffer('phi', torch.tensor([phi], dtype=torch.float32))
        self.register_buffer('beta', torch.tensor([beta], dtype=torch.float32))

    def forward(self, x):
        c2 = torch.cos(self.phi) ** 2
        s2 = torch.sin(self.phi) ** 2
        return c2 * torch.tanh(x) + s2 * torch.sin(self.beta * x)

    def set_params(self, phi: float, beta: float):
        self.phi = torch.tensor([phi], dtype=torch.float32, device=self.phi.device)
        self.beta = torch.tensor([beta], dtype=torch.float32, device=self.beta.device)


class GeneMask(nn.Module):
    """
    Máscara de expresión génica por neurona (binaria) aplicada a la salida de una capa.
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
        # proporción de neuronas apagadas
        return 1.0 - float(self.mask.sum().item()) / float(self.mask.numel())


class GENNQNet(nn.Module):
    """
    MLP 2 capas con:
    - activación cuántico-inspirada entre capas
    - máscaras génicas en capa oculta
    """
    def __init__(self, in_dim: int, hidden: int, out_dim: int, task: str = "classification"):
        super().__init__()
        self.task = task
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act_q = QuantumActivation()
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

    # Helpers para evolución
    def set_gene_mask_hidden(self, mask: np.ndarray):
        self.mask1.set_mask(mask)

    def set_quantum_params(self, phi: float, beta: float):
        self.act_q.set_params(phi, beta)

    def total_sparsity(self) -> float:
        return self.mask1.sparsity()


# ================================
# 2) Entrenamiento / Validación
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

        # Validación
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
                score = -metric  # menor MSE = mejor score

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
# 3) Evolución (NSGA-II con DEAP)
# ================================

def make_toolbox(model_fn, data_fn, task: str,
                 in_dim: int, hidden: int, out_dim: int,
                 train_epochs=15, pop_size=12, cxpb=0.8, mutpb=0.2, ngen=6, batch=64):

    # Ajuste para selTournamentDCD
    if pop_size % 4 != 0:
        pop_size = (pop_size // 4 + 1) * 4
        print(f"Adjusted pop_size to {pop_size} (múltiplo de 4).")

    # Datos
    Xtr, ytr, Xval, yval = data_fn()
    if task == "classification":
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yval_t = torch.tensor(yval, dtype=torch.long)
    else:
        ytr_t = torch.tensor(ytr, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)
        yval_t = torch.tensor(yval, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)

    tr_loader = DataLoader(TensorDataset(Xtr_t, ytr_t),
                           batch_size=batch,
                           shuffle=True,
                           num_workers=NUM_WORKERS)
    val_loader = DataLoader(TensorDataset(Xval_t, yval_t),
                            batch_size=batch,
                            shuffle=False,
                            num_workers=NUM_WORKERS)

    # DEAP setup (protegido si se reimporta)
    try:
        creator.FitnessMin
    except AttributeError:
        creator.create("FitnessMin", base.Fitness, weights=(-1.0, +1.0))  # -perf, +sparsity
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
        mask = (np.random.rand(hidden) > 0.2).astype(np.int8)  # 80 % activas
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
    toolbox.register("mate", mate_factory(PHI_MIN, PHI_MAX, BETA_MIN, BETA_MAX))
    toolbox.register("mutate", mutate_factory(PHI_MIN, PHI_MAX, BETA_MIN, BETA_MAX))
    toolbox.register("select", tools.selNSGA2)

    toolbox.data = (tr_loader, val_loader)
    toolbox.config = dict(pop_size=pop_size, cxpb=cxpb, mutpb=mutpb, ngen=ngen)
    return toolbox


def mate_factory(PHI_MIN, PHI_MAX, BETA_MIN, BETA_MAX):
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
    return mate


def mutate_factory(PHI_MIN, PHI_MAX, BETA_MIN, BETA_MAX):
    def mutate(ind):
        if random.random() < 0.7:
            ind[0] = max(PHI_MIN, min(PHI_MAX, ind[0] + random.uniform(-0.1, 0.1)))
        if random.random() < 0.7:
            ind[1] = max(BETA_MIN, min(BETA_MAX, ind[1] + random.uniform(-0.2, 0.2)))
        for i in range(2, len(ind)):
            if random.random() < 0.05:
                ind[i] = 1 - ind[i]
        return (ind,)
    return mutate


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
        raise ValueError("task_name inválido")


# ================================
# 5) Evaluación final por tarea
# ================================

def final_eval(task_name, phi, beta, mask,
               in_dim, hidden, out_dim, task, epochs=20):
    Xtr, ytr, Xval, yval = get_data_by_task(task_name)

    if task == "classification":
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yval_t = torch.tensor(yval, dtype=torch.long)
    else:
        ytr_t = torch.tensor(ytr, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)
        yval_t = torch.tensor(yval, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)

    tr_loader = DataLoader(TensorDataset(Xtr_t, ytr_t),
                           batch_size=64,
                           shuffle=True,
                           num_workers=NUM_WORKERS)
    val_loader = DataLoader(TensorDataset(Xval_t, yval_t),
                            batch_size=64,
                            shuffle=False,
                            num_workers=NUM_WORKERS)

    model = GENNQNet(in_dim, hidden, out_dim, task).to(device)
    model.set_quantum_params(phi, beta)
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
        print(f"[FINAL] Val Accuracy: {acc:.4f} | "
              f"Sparsidad oculta: {1.0 - mask.mean():.3f} | "
              f"phi={phi:.3f} beta={beta:.3f}")
        return "Classification", acc, 1.0 - mask.mean(), phi, beta
    else:
        mse = mean_squared_error(trues, preds)
        print(f"[FINAL] Val MSE: {mse:.6f} | "
              f"Sparsidad oculta: {1.0 - mask.mean():.3f} | "
              f"phi={phi:.3f} beta={beta:.3f}")
        return "Regression", mse, 1.0 - mask.mean(), phi, beta


def run_benchmark(task_name):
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
    print(f"Elegido phi={phi:.3f}, beta={beta:.3f}, "
          f"sparsidad={1.0 - mask.mean():.3f}")

    task_type, metric_value, sparsity, final_phi, final_beta = final_eval(
        task_name, phi, beta, mask, in_dim, hidden, out_dim, task, epochs=20
    )
    return task_name, task_type, metric_value, sparsity, final_phi, final_beta


def run_all_benchmarks() -> pd.DataFrame:
    results = []

    print("\n--- Running Iris Benchmark ---")
    results.append(run_benchmark("iris"))

    print("\n--- Running Mackey-Glass Benchmark ---")
    results.append(run_benchmark("mg"))

    print("\n--- Running CartPole Imitation Benchmark ---")
    results.append(run_benchmark("cartpole_bc"))

    df = pd.DataFrame(results,
                      columns=['Task Name', 'Task Type',
                               'Metric Value', 'Sparsity',
                               'Phi', 'Beta'])
    print("\nResultados de los benchmarks:")
    print(df)
    return df


# ================================
# 6) Main: comparación CPU vs MPS
# ================================

def main():
    all_runs = []

    # Lista de dispositivos a probar
    devices_to_test = ["cpu", "mps"]

    for dev in devices_to_test:
        print("\n====================================")
        print(f"   CORRIENDO EXPERIMENTO EN: {dev.upper()}")
        print("====================================")

        # Re-seed para comparación justa
        reseed_all(SEED)
        set_device(dev)

        start = time.time()
        df_results = run_all_benchmarks()
        elapsed = time.time() - start

        df_results["Device"] = device.type  # 'cpu' o 'mps'
        df_results["Total_Time_s"] = elapsed

        print(f"\n>>> Tiempo total en {device.type}: {elapsed:.2f} s")
        all_runs.append(df_results)

    if not all_runs:
        print("No se ejecutó ningún experimento.")
        return

    summary_df = pd.concat(all_runs, ignore_index=True)
    print("\n==================== RESUMEN GLOBAL ====================")
    print(summary_df)

    # Resumen de tiempo medio por dispositivo
    time_summary = summary_df.groupby("Device")["Total_Time_s"].mean().reset_index()
    print("\nTiempo promedio por dispositivo (s):")
    print(time_summary)

    # Gráfico sencillo de tiempos
    plt.figure(figsize=(6, 4))
    sns.barplot(x="Device", y="Total_Time_s", data=time_summary)
    plt.title("Tiempo total promedio por dispositivo")
    plt.ylabel("Tiempo (s)")
    plt.show()


if __name__ == "__main__":
    main()
