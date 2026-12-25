# ================================
# GENN-Q + NSGA-II
# Evaluación de individuos en paralelo (multiprocessing)
# Mac mini M4 Pro — Iris, Mackey-Glass, CartPole Imitation
# ================================

import math
import random
import time
import os
from typing import List, Tuple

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
import multiprocessing as mp

# ================================
# 0) Configuración global
# ================================

SEED = 42

# Parámetros de la evolución
POP_SIZE = 10
NGEN = 5
TRAIN_EPOCHS = 10
BATCH_SIZE = 64

# Paralelismo: número de procesos para evaluar individuos
N_PROCESSES = max(1, os.cpu_count() // 2)

# Dispositivo usado dentro de los WORKERS:
# Recomendado: "cpu" para paralelismo estable
# Opcional (experimental): "mps" si quieres probar GPU en cada proceso
WORKER_DEVICE_STR = "cpu"

# -----------------------------
# Semillas
# -----------------------------

def reseed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

reseed_all(SEED)

# ================================
# 1) Núcleo GENN-Q
# ================================

class QuantumActivation(nn.Module):
    """
    Activación cuántico-inspirada:
    y = cos^2(phi) * tanh(x) + sin^2(phi) * sin(beta * x)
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
    - activación cuántico-inspirada
    - máscara génica en capa oculta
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

    def set_gene_mask_hidden(self, mask: np.ndarray):
        self.mask1.set_mask(mask)

    def set_quantum_params(self, phi: float, beta: float):
        self.act_q.set_params(phi, beta)

    def total_sparsity(self) -> float:
        return self.mask1.sparsity()


# ================================
# 2) Entrenamiento / validación
# ================================

def train_model(model: nn.Module,
                train_loader: DataLoader,
                val_loader: DataLoader,
                task: str,
                epochs: int,
                lr: float,
                weight_decay: float,
                device: torch.device,
                verbose: bool = False):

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
                score = -metric  # menor MSE = mejor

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
# 3) Datasets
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


def get_data_by_task(task_name: str):
    if task_name == "iris":
        return load_iris()
    elif task_name == "mg":
        return load_mg()
    elif task_name == "cartpole_bc":
        return collect_cartpole_dataset()
    else:
        raise ValueError("task_name inválido")


# ================================
# 4) Globals para los workers
# ================================

GLOBAL_TR_LOADER = None
GLOBAL_VAL_LOADER = None
GLOBAL_SETTINGS = {}
GLOBAL_DEVICE = torch.device("cpu")


def init_worker(data, settings):
    """
    Inicializador de cada proceso worker.
    Crea DataLoaders locales y fija el dispositivo.
    """
    global GLOBAL_TR_LOADER, GLOBAL_VAL_LOADER, GLOBAL_SETTINGS, GLOBAL_DEVICE

    Xtr, ytr, Xval, yval = data
    GLOBAL_SETTINGS = settings

    if settings["device"] == "mps" and torch.backends.mps.is_available():
        GLOBAL_DEVICE = torch.device("mps")
    else:
        GLOBAL_DEVICE = torch.device("cpu")

    # Convertir a tensores
    if settings["task"] == "classification":
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yval_t = torch.tensor(yval, dtype=torch.long)
    else:
        out_dim = settings["out_dim"]
        ytr_t = torch.tensor(ytr, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)
        yval_t = torch.tensor(yval, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)

    # DataLoaders por worker: num_workers=0 (evitar nested multiprocessing)
    GLOBAL_TR_LOADER = DataLoader(
        TensorDataset(Xtr_t, ytr_t),
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=0
    )
    GLOBAL_VAL_LOADER = DataLoader(
        TensorDataset(Xval_t, yval_t),
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=0
    )


def evaluate_individual_worker(individual):
    """
    Función que corre en cada proceso:
    entrena un GENN-Q y devuelve (perf, sparsity).
    """
    global GLOBAL_TR_LOADER, GLOBAL_VAL_LOADER, GLOBAL_SETTINGS, GLOBAL_DEVICE

    phi = float(individual[0])
    beta = float(individual[1])
    mask_bits = np.array(individual[2:], dtype=np.float32)

    cfg = GLOBAL_SETTINGS

    model = GENNQNet(cfg["in_dim"], cfg["hidden"], cfg["out_dim"], cfg["task"])
    model.set_quantum_params(phi, beta)
    model.set_gene_mask_hidden(mask_bits)

    model, best_val = train_model(
        model,
        GLOBAL_TR_LOADER,
        GLOBAL_VAL_LOADER,
        task=cfg["task"],
        epochs=cfg["train_epochs"],
        lr=1e-3,
        weight_decay=0.0,
        device=GLOBAL_DEVICE,
        verbose=False
    )

    perf = -float(best_val)          # minimizar
    sparsity = model.total_sparsity()  # maximizar (se maneja en fitness)
    return (perf, sparsity)


def parallel_evaluate(population, data, settings, n_processes: int):
    """
    Evalúa una lista de individuos en paralelo
    usando multiprocessing.Pool.
    """
    with mp.Pool(processes=n_processes,
                 initializer=init_worker,
                 initargs=(data, settings)) as pool:
        fitnesses = pool.map(evaluate_individual_worker, population)

    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit


# ================================
# 5) NSGA-II paralelo
# ================================

def create_deap_types():
    try:
        creator.FitnessMin
    except AttributeError:
        # (-perf, +sparsity) = minimizar el primero, maximizar el segundo
        creator.create("FitnessMin", base.Fitness, weights=(-1.0, +1.0))
    try:
        creator.Individual
    except AttributeError:
        creator.create("Individual", list, fitness=creator.FitnessMin)


def init_population(hidden: int, pop_size: int) -> List:
    PHI_MIN, PHI_MAX = 0.0, math.pi / 2
    BETA_MIN, BETA_MAX = 0.2, 3.0

    def init_individual():
        phi = random.uniform(PHI_MIN, PHI_MAX)
        beta = random.uniform(BETA_MIN, BETA_MAX)
        mask = (np.random.rand(hidden) > 0.2).astype(np.int8)  # 80% activas
        return creator.Individual([phi, beta] + mask.tolist())

    pop = [init_individual() for _ in range(pop_size)]
    return pop


def mate(ind1, ind2):
    PHI_MIN, PHI_MAX = 0.0, math.pi / 2
    BETA_MIN, BETA_MAX = 0.2, 3.0

    # Mezcla phi/beta
    for i in [0, 1]:
        if random.random() < 0.5:
            a = (ind1[i] + ind2[i]) / 2.0
        else:
            a = 0.5 * ind1[i] + 0.5 * ind2[i] + random.uniform(-0.05, 0.05)
        if i == 0:
            ind1[i] = max(PHI_MIN, min(PHI_MAX, a))
        else:
            ind1[i] = max(BETA_MIN, min(BETA_MAX, a))

    # Crossover 1 punto en la máscara
    point = random.randint(2, len(ind1) - 1)
    tail1, tail2 = ind1[point:], ind2[point:]
    ind1[point:], ind2[point:] = tail2, tail1
    return ind1, ind2


def mutate(ind):
    PHI_MIN, PHI_MAX = 0.0, math.pi / 2
    BETA_MIN, BETA_MAX = 0.2, 3.0

    if random.random() < 0.7:
        ind[0] = max(PHI_MIN, min(PHI_MAX, ind[0] + random.uniform(-0.1, 0.1)))
    if random.random() < 0.7:
        ind[1] = max(BETA_MIN, min(BETA_MAX, ind[1] + random.uniform(-0.2, 0.2)))
    for i in range(2, len(ind)):
        if random.random() < 0.05:
            ind[i] = 1 - ind[i]
    return (ind,)


def run_evolution_parallel(task_name: str,
                           in_dim: int,
                           hidden: int,
                           out_dim: int,
                           task_type: str,
                           pop_size: int,
                           ngen: int,
                           train_epochs: int,
                           batch_size: int,
                           n_processes: int):

    create_deap_types()

    # Asegurar múltiplo de 4 para selTournamentDCD
    if pop_size % 4 != 0:
        pop_size = (pop_size // 4 + 1) * 4
        print(f"Adjusted pop_size to {pop_size} (múltiplo de 4).")

    # Datos en numpy
    Xtr, ytr, Xval, yval = get_data_by_task(task_name)
    data = (Xtr, ytr, Xval, yval)

    settings = dict(
        in_dim=in_dim,
        hidden=hidden,
        out_dim=out_dim,
        task=task_type,
        train_epochs=train_epochs,
        batch_size=batch_size,
        device=WORKER_DEVICE_STR
    )

    # Población inicial
    pop = init_population(hidden, pop_size)

    # Evaluación inicial
    print("Evaluando población inicial en paralelo...")
    parallel_evaluate(pop, data, settings, n_processes)
    pop = tools.selNSGA2(pop, len(pop))

    # Evolución
    for gen in range(1, ngen + 1):
        print(f"\n-- Generación {gen} --")
        offspring = tools.selTournamentDCD(pop, len(pop))
        offspring = [toolbox_clone(ind) for ind in offspring]

        # Cruce y mutación
        for ind1, ind2 in zip(offspring[::2], offspring[1::2]):
            if random.random() <= 0.8:  # cxpb fija
                mate(ind1, ind2)
            mutate(ind1)
            mutate(ind2)
            if "values" in dir(ind1.fitness):
                del ind1.fitness.values
            if "values" in dir(ind2.fitness):
                del ind2.fitness.values

        # Evaluar solo individuos inválidos
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        print(f"Evaluando {len(invalid)} individuos inválidos en paralelo...")
        parallel_evaluate(invalid, data, settings, n_processes)

        pop = tools.selNSGA2(pop + offspring, len(pop))

        # Estadísticas simples
        fits = np.array([ind.fitness.values for ind in pop])
        avg = fits.mean(axis=0)
        std = fits.std(axis=0)
        minf = fits.min(axis=0)
        maxf = fits.max(axis=0)
        print(f"Gen {gen:02d} | Avg Fit: {avg} | Std: {std} | Min: {minf} | Max: {maxf}")

    # Devolvemos la población final
    return pop


def toolbox_clone(individual):
    """Clon simple para individuos de DEAP."""
    clone = creator.Individual(individual)
    clone.fitness.values = individual.fitness.values
    return clone


# ================================
# 6) Evaluación final con mejor individuo
# ================================

def final_eval(task_name: str,
               best_ind,
               in_dim: int,
               hidden: int,
               out_dim: int,
               task_type: str,
               epochs: int,
               device_str: str = "cpu"):

    Xtr, ytr, Xval, yval = get_data_by_task(task_name)

    if task_type == "classification":
        ytr_t = torch.tensor(ytr, dtype=torch.long)
        yval_t = torch.tensor(yval, dtype=torch.long)
    else:
        ytr_t = torch.tensor(ytr, dtype=torch.float32).view(-1, out_dim)
        yval_t = torch.tensor(yval, dtype=torch.float32).view(-1, out_dim)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    Xval_t = torch.tensor(Xval, dtype=torch.float32)

    device = torch.device(device_str) if device_str != "mps" or torch.backends.mps.is_available() else torch.device("cpu")

    tr_loader = DataLoader(TensorDataset(Xtr_t, ytr_t),
                           batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(TensorDataset(Xval_t, yval_t),
                           batch_size=64, shuffle=False, num_workers=0)

    phi = float(best_ind[0])
    beta = float(best_ind[1])
    mask = np.array(best_ind[2:], dtype=np.float32)

    model = GENNQNet(in_dim, hidden, out_dim, task_type)
    model.set_quantum_params(phi, beta)
    model.set_gene_mask_hidden(mask)

    print("\n--- Entrenamiento final con mejor individuo ---")
    model, best_val = train_model(
        model,
        tr_loader,
        val_loader,
        task=task_type,
        epochs=epochs,
        lr=1e-3,
        weight_decay=0.0,
        device=device,
        verbose=True
    )

    # Métrica final clara
    model.eval()
    with torch.no_grad():
        preds, trues = [], []
        for xb, yb in val_loader:
            xb = xb.to(device)
            out = model(xb)
            if task_type == "classification":
                preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                trues.extend(yb.numpy())
            else:
                preds.extend(out.cpu().numpy().reshape(-1))
                trues.extend(yb.numpy().reshape(-1))

    if task_type == "classification":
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


# ================================
# 7) Wrapper por benchmark
# ================================

def run_benchmark_parallel(task_name: str) -> Tuple:
    if task_name == "iris":
        in_dim, hidden, out_dim = 4, 16, 3
        task_type = "classification"
    elif task_name == "mg":
        in_dim, hidden, out_dim = 12, 32, 1
        task_type = "regression"
    elif task_name == "cartpole_bc":
        in_dim, hidden, out_dim = 4, 24, 2
        task_type = "classification"
    else:
        raise ValueError("task_name inválido")

    print(f"\n=== Benchmark: {task_name} (paralelo) ===")

    start = time.time()
    pop = run_evolution_parallel(
        task_name=task_name,
        in_dim=in_dim,
        hidden=hidden,
        out_dim=out_dim,
        task_type=task_type,
        pop_size=POP_SIZE,
        ngen=NGEN,
        train_epochs=TRAIN_EPOCHS,
        batch_size=BATCH_SIZE,
        n_processes=N_PROCESSES
    )
    evo_time = time.time() - start
    print(f"Tiempo evolución (paralelo) para {task_name}: {evo_time:.2f} s")

    # Elegimos mejor por performance (mínima perf)
    best = min(pop, key=lambda ind: ind.fitness.values[0])
    phi, beta = best[0], best[1]
    mask = np.array(best[2:], dtype=np.float32)
    print(f"Mejor individuo: phi={phi:.3f}, beta={beta:.3f}, "
          f"sparsidad={1.0 - mask.mean():.3f}, fitness={best.fitness.values}")

    # Evaluación final secuencial (no pesa tanto comparado con la evolución)
    task_type_out, metric_value, sparsity, final_phi, final_beta = final_eval(
        task_name,
        best,
        in_dim,
        hidden,
        out_dim,
        task_type,
        epochs=20,
        device_str="cpu"  # aquí puedes usar "mps" si quieres
    )

    return (task_name, task_type_out, metric_value, sparsity,
            final_phi, final_beta, evo_time)


# ================================
# 8) Main
# ================================

def main():
    print(f"Paralelizando evaluación NSGA-II con {N_PROCESSES} procesos "
          f"en dispositivo '{WORKER_DEVICE_STR}' dentro de cada worker.\n")

    results = []

    for task_name in ["iris", "mg", "cartpole_bc"]:
        res = run_benchmark_parallel(task_name)
        results.append(res)

    df = pd.DataFrame(
        results,
        columns=["Task", "TaskType", "Metric", "Sparsity",
                 "Phi", "Beta", "EvoTime_s"]
    )

    print("\n===== RESULTADOS FINALES (NSGA-II paralelo) =====")
    print(df)


if __name__ == "__main__":
    # En macOS es importante usar 'spawn' con multiprocessing
    mp.set_start_method("spawn", force=True)
    main()
