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
# Prototipo local — 3 Benchmarks (Iris, Mackey-Glass, CartPole Imitation)
# Versión para Mac mini M4 Pro (CPU + GPU MPS)
# ================================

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
import matplotlib.pyplot as plt
import seaborn as sns

# ================================
# FUNCIONES DE VISUALIZACIÓN NEURAL
# ================================

def visualize_neural_activity(model, data_loader, device, task_name, phi, beta, sparsity, outdir="."):
    """
    Visualiza la actividad neural en la capa oculta del modelo entrenado.
    Genera dos gráficos:
    1. Heatmap de activaciones por muestra
    2. Estadísticas de activación por neurona
    """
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
    
    # Concatenar todas las activaciones
    all_activations = np.concatenate(activations, axis=0)  # shape: (n_samples, n_hidden)
    mask = model.mask1.mask.cpu().numpy()  # shape: (n_hidden,)
    
    # Gráfico 1: Heatmap de activaciones
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Heatmap normalizado
    activations_norm = (all_activations - all_activations.mean(axis=0)) / (all_activations.std(axis=0) + 1e-8)
    sns.heatmap(activations_norm, cmap='RdBu_r', center=0, ax=axes[0], cbar_kws={'label': 'Activación (norm.)'})
    axes[0].set_title(f'Actividad Neural - Capa Oculta [{task_name}]\nphi={phi:.3f}, beta={beta:.3f}', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Neuronas (rojo=muy activas, azul=poco activas)')
    axes[0].set_ylabel('Muestras de validación')
    
    # Gráfico 2: Estadísticas por neurona
    mean_activation = all_activations.mean(axis=0)
    std_activation = all_activations.std(axis=0)
    neuron_idx = np.arange(len(mask))
    
    # Colorear por estado (activa/apagada)
    colors = ['green' if m > 0.5 else 'red' for m in mask]
    
    axes[1].bar(neuron_idx, mean_activation, yerr=std_activation, alpha=0.7, color=colors, capsize=2)
    axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    axes[1].set_title(f'Activación Media ± Desv. Est. por Neurona (Sparsidad: {sparsity:.1%})', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Índice Neurona (verde=encendida, roja=apagada)')
    axes[1].set_ylabel('Activación media')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{outdir}/neural_activity_{task_name}_classical_ep60.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Gráfico guardado: neural_activity_{task_name}.png")
    plt.show()


def visualize_gene_expression(model, task_name, phi, beta, outdir="."):
    """
    Visualiza la máscara génica: qué neuronas están "encendidas" (expresadas).
    """
    mask = model.mask1.mask.cpu().numpy()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Gráfico 1: Máscara como grid
    n_neurons = len(mask)
    grid_size = int(np.ceil(np.sqrt(n_neurons)))
    mask_grid = np.zeros((grid_size, grid_size))
    mask_grid.flat[:n_neurons] = mask
    
    im = axes[0].imshow(mask_grid, cmap='RdYlGn', vmin=0, vmax=1)
    axes[0].set_title(f'Expresión Génica (Máscara)\n{task_name}: phi={phi:.3f}, beta={beta:.3f}', fontweight='bold')
    axes[0].set_xlabel('Neurona X')
    axes[0].set_ylabel('Neurona Y')
    plt.colorbar(im, ax=axes[0], label='Expresión (0=apagada, 1=activa)')
    
    # Gráfico 2: Barras de activación
    active = np.sum(mask > 0.5)
    inactive = len(mask) - active
    axes[1].bar(['Neuronas Activas', 'Neuronas Apagadas'], [active, inactive], 
                color=['green', 'red'], alpha=0.7, edgecolor='black', linewidth=2)
    axes[1].set_ylabel('Cantidad')
    axes[1].set_title(f'Distribución de Expresión Génica\nSparsidad: {1.0 - mask.mean():.1%}')
    for i, v in enumerate([active, inactive]):
        axes[1].text(i, v + 0.5, str(v), ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{outdir}/gene_expression_{task_name}_classical_ep60.png', dpi=150, bbox_inches='tight')
    print(f"✓ Gráfico guardado: gene_expression_{task_name}.png")
    plt.show()

# -----------------------------
# 0) Semillas y dispositivo
# -----------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def get_device():
    # GPU Apple Silicon vía Metal (MPS)
    if torch.backends.mps.is_available():
        print(">> Usando dispositivo: Apple Silicon GPU (mps)")
        return torch.device("mps")
    # En caso de otra GPU con CUDA (no aplica al M4, pero lo dejamos genérico)
    elif torch.cuda.is_available():
        print(">> Usando dispositivo: CUDA GPU")
        return torch.device("cuda")
    else:
        print(">> Usando dispositivo: CPU")
        return torch.device("cpu")

device = get_device()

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

    # --- Helpers para la evolución ---
    def set_gene_mask_hidden(self, mask: np.ndarray):
        self.mask1.set_mask(mask)

    def set_quantum_params(self, phi: float, beta: float):
        self.act_q.set_params(phi, beta)

    def total_sparsity(self) -> float:
        return self.mask1.sparsity()


# ================================
# 2) Entrenamiento/validación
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

    tr_loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xval_t, yval_t), batch_size=batch, shuffle=False)

    # DEAP setup (protegemos por si se re-ejecuta el script en el mismo intérprete)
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

    tr_loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xval_t, yval_t), batch_size=64, shuffle=False)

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
        sparsity = 1.0 - mask.mean()
        print(f"[FINAL] Val Accuracy: {acc:.4f} | "
              f"Sparsidad oculta: {sparsity:.3f} | "
              f"phi={phi:.3f} beta={beta:.3f}")
        return "Classification", acc, sparsity, phi, beta, model, val_loader
    else:
        mse = mean_squared_error(trues, preds)
        sparsity = 1.0 - mask.mean()
        print(f"[FINAL] Val MSE: {mse:.6f} | "
              f"Sparsidad oculta: {sparsity:.3f} | "
              f"phi={phi:.3f} beta={beta:.3f}")
        return "Regression", mse, sparsity, phi, beta, model, val_loader


def run_benchmark(task_name, outdir="."):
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

    task_type, metric_value, sparsity, final_phi, final_beta, model, val_loader = final_eval(
        task_name, phi, beta, mask, in_dim, hidden, out_dim, task, epochs=60
    )
    
    # Visualizar actividad neural y expresión génica
    print(f"\n>>> Generando visualizaciones de actividad neural para {task_name}...")
    visualize_gene_expression(model, task_name, final_phi, final_beta, outdir=outdir)
    visualize_neural_activity(model, val_loader, device, task_name, final_phi, final_beta, sparsity, outdir=outdir)
    
    return task_name, task_type, metric_value, sparsity, final_phi, final_beta


# ================================
# 7) Main + visualización
# ================================

def main(outdir="."):
    results = []

    print("\n--- Running Iris Benchmark ---")
    results.append(run_benchmark("iris", outdir=outdir))

    print("\n--- Running Mackey-Glass Benchmark ---")
    results.append(run_benchmark("mg", outdir=outdir))

    print("\n--- Running CartPole Imitation Benchmark ---")
    results.append(run_benchmark("cartpole_bc", outdir=outdir))

    print("\n>>> Listo. Ajusta pop_size/ngen/epochs para estudios más profundos y añade validación estadística externa si deseas.")

    results_df = pd.DataFrame(results,
                              columns=['Task Name', 'Task Type',
                                       'Metric Value', 'Sparsity',
                                       'Phi', 'Beta'])

    print("\nResultados de los benchmarks:")
    print(results_df)
    results_df.to_csv(f"{outdir}/results_gennq_classical_ep60.csv", index=False)
    print("Saved results_gennq_classical_ep60.csv")

    classification_results = results_df[results_df['Task Type'] == 'Classification']
    regression_results = results_df[results_df['Task Type'] == 'Regression']

    plt.figure(figsize=(10, 5))
    if not classification_results.empty:
        sns.barplot(x='Task Name', y='Metric Value', data=classification_results)
        plt.ylabel('Accuracy')
        plt.title('Rendimiento (Accuracy) por Tarea de Clasificación')
        plt.ylim(0, 1)
        plt.show()

    if not regression_results.empty:
        plt.figure(figsize=(6, 5))
        sns.barplot(x='Task Name', y='Metric Value', data=regression_results)
        plt.ylabel('MSE')
        plt.title('Rendimiento (MSE) por Tarea de Regresión')
        plt.show()

    plt.figure(figsize=(10, 5))
    sns.barplot(x='Task Name', y='Sparsity', data=results_df)
    plt.ylabel('Sparsidad Oculta')
    plt.title('Sparsidad de la Capa Oculta por Tarea')
    plt.ylim(0, 1)
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    sns.barplot(x='Task Name', y='Phi', data=results_df)
    plt.ylabel('Phi')
    plt.title('Valor de Phi por Tarea')
    plt.subplot(1, 2, 2)
    sns.barplot(x='Task Name', y='Beta', data=results_df)
    plt.ylabel('Beta')
    plt.title('Valor de Beta por Tarea')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
