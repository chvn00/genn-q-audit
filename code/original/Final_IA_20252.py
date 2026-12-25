#!/usr/bin/env python3
"""
Final_IA_20252.py

Experimento: NSGA-II con inspiración cuántica para optimizar parámetros
de un VQC (Variational Quantum Circuit) sobre el dataset Breast Cancer.

Objetivos multi-objetivo:
- minimizar (1 - accuracy_val)  -> maximizar accuracy
- minimizar L1 norm of parameters  -> promover soluciones simples

Se genera un gráfico del frente de Pareto y se guardan métricas.
"""
import os
import time
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

try:
    import pennylane as qml
except Exception as e:
    qml = None
    print('WARNING: PennyLane no disponible:', e)

try:
    from deap import base, creator, tools
except Exception as e:
    raise RuntimeError('Necesitas instalar deap: pip install deap') from e

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


def build_vqc(n_qubits=2, n_layers=2):
    """Return a qnode function that maps input x to probs over 2^n states."""
    if qml is None:
        # fallback deterministic surrogate
        def dummy_circuit(x, params):
            p = np.tanh(np.sum(params) * 0.01 + np.sum(x) * 0.1)
            p1 = (1.0 + p) / 2.0
            # return probs vector length 2^n_qubits
            vec = np.zeros(2 ** n_qubits)
            vec[0] = 1.0 - p1
            vec[-1] = p1
            return vec

        return dummy_circuit

    # choose lightning if available
    try:
        import pennylane_lightning  # noqa: F401
        dev = qml.device('lightning.qubit', wires=n_qubits)
    except Exception:
        dev = qml.device('default.qubit', wires=n_qubits)

    @qml.qnode(dev, interface='autograd')
    def circuit(x, flat_weights):
        weights = flat_weights.reshape((n_layers, n_qubits, 3))
        # data embedding: RX on each qubit with scaled features
        xv = np.zeros(n_qubits)
        xv[:min(len(x), n_qubits)] = x[:min(len(x), n_qubits)]
        for i in range(n_qubits):
            qml.RX(xv[i] * math.pi, wires=i)
        for l in range(n_layers):
            for i in range(n_qubits):
                qml.RX(weights[l, i, 0], wires=i)
                qml.RY(weights[l, i, 1], wires=i)
                qml.RZ(weights[l, i, 2], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        return qml.probs(wires=list(range(n_qubits)))

    return circuit


def evaluate_params_on_validation(circuit_fn, params, X_val, y_val):
    # compute quantum features (full probs) and train a quick LR
    feats = np.vstack([np.array(circuit_fn(x, params)).reshape(-1) for x in X_val])
    clf = LogisticRegression(max_iter=200, solver='liblinear')
    clf.fit(feats, y_val)
    y_pred = clf.predict(feats)
    acc = accuracy_score(y_val, y_pred)
    return acc


def nsga2_optimize(circuit_fn, n_params, X_train, y_train, X_val, y_val,
                   pop_size=30, n_gen=12, cxpb=0.8, mutpb=0.3):
    """Run a simple NSGA-II optimizing (1-acc, L1_norm).
    Individual is a vector of n_params floats.
    We'll add quantum-inspired mutation: small 2D rotations between param pairs.
    """
    creator.create('FitnessMin', base.Fitness, weights=(-1.0, -1.0))  # minimize both
    creator.create('Individual', list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    # attribute: uniform in [-pi, pi]
    toolbox.register('attr_float', random.uniform, -math.pi, math.pi)
    toolbox.register('individual', tools.initRepeat, creator.Individual, toolbox.attr_float, n=n_params)
    toolbox.register('population', tools.initRepeat, list, toolbox.individual)

    def eval_ind(individual):
        params = np.array(individual, dtype=float)
        acc = evaluate_params_on_validation(circuit_fn, params, X_val, y_val)
        # objectives: (1-acc) and L1 norm scaled
        return (1.0 - acc, float(np.sum(np.abs(params))))

    def quantum_mutation(individual, sigma=0.1):
        # choose two indices and rotate the 2D vector by small angle
        ind = individual
        i = random.randrange(len(ind))
        j = random.randrange(len(ind))
        theta = random.gauss(0, sigma)
        a, b = ind[i], ind[j]
        ind[i] = math.cos(theta) * a - math.sin(theta) * b
        ind[j] = math.sin(theta) * a + math.cos(theta) * b
        # small gaussian on a neighbor
        k = random.randrange(len(ind))
        ind[k] += random.gauss(0, sigma * 0.5)
        return ind,

    toolbox.register('evaluate', eval_ind)
    toolbox.register('mate', tools.cxTwoPoint)
    toolbox.register('mutate', quantum_mutation)
    toolbox.register('select', tools.selNSGA2)

    pop = toolbox.population(n=pop_size)
    # evaluate initial
    invalid = [ind for ind in pop]
    fitnesses = list(map(toolbox.evaluate, invalid))
    for ind, fit in zip(invalid, fitnesses):
        ind.fitness.values = fit

    stats = {'best': [], 'mean': []}
    pareto_front = tools.ParetoFront()

    for gen in range(1, n_gen + 1):
        offspring = tools.selTournamentDCD(pop, len(pop))
        offspring = [toolbox.clone(ind) for ind in offspring]

        # apply crossover and mutation
        for i in range(0, len(offspring), 2):
            if random.random() < cxpb and i + 1 < len(offspring):
                toolbox.mate(offspring[i], offspring[i + 1])
                del offspring[i].fitness.values
                del offspring[i + 1].fitness.values
        for i in range(len(offspring)):
            if random.random() < mutpb:
                toolbox.mutate(offspring[i])
                del offspring[i].fitness.values

        # evaluate invalid
        invalid = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = map(toolbox.evaluate, invalid)
        for ind, fit in zip(invalid, fitnesses):
            ind.fitness.values = fit

        pop = toolbox.select(pop + offspring, pop_size)
        pareto_front.update(pop)

        fits = [ind.fitness.values[0] for ind in pop]
        stats['best'].append(min(fits))
        stats['mean'].append(float(np.mean(fits)))
        print(f'Gen {gen}/{n_gen} - best (1-acc): {stats["best"][-1]:.4f} mean: {stats["mean"][-1]:.4f} pareto_size: {len(pareto_front)}')

    return pop, pareto_front, stats


def run_benchmark():
    start = time.time()
    # dataset
    data = load_breast_cancer()
    X = data.data
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=RANDOM_SEED, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    # PCA to reduce to n_qubits features
    n_qubits = 2
    pca = PCA(n_components=n_qubits)
    X_train_p = pca.fit_transform(X_train)
    X_test_p = pca.transform(X_test)

    n_layers = 2
    n_params = n_layers * n_qubits * 3

    circuit = build_vqc(n_qubits=n_qubits, n_layers=n_layers)

    pop, pareto, stats = nsga2_optimize(circuit, n_params, X_train_p, y_train, X_test_p, y_test,
                                       pop_size=24, n_gen=10, cxpb=0.7, mutpb=0.4)

    # evaluate Pareto solutions on test set
    results = []
    for ind in pareto:
        params = np.array(ind, dtype=float)
        feats_test = np.vstack([np.array(circuit(x, params)).reshape(-1) for x in X_test_p])
        clf = LogisticRegression(max_iter=300, solver='liblinear')
        # Train readout on train set
        feats_train = np.vstack([np.array(circuit(x, params)).reshape(-1) for x in X_train_p])
        clf.fit(feats_train, y_train)
        y_pred = clf.predict(feats_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        l1 = float(np.sum(np.abs(params)))
        results.append({'params': params, 'acc': acc, 'f1': f1, 'l1': l1})

    # save Pareto front plot
    pareto_x = [1 - r['acc'] for r in results]
    pareto_y = [r['l1'] for r in results]
    plt.figure()
    plt.scatter(pareto_x, pareto_y)
    plt.xlabel('1 - Accuracy (test)')
    plt.ylabel('L1 norm params')
    plt.title('Pareto front (evaluated on test set)')
    plt.grid(True)
    plt.savefig('pareto_final.png', dpi=150)

    # Print results
    print('\nFinal Pareto solutions (test set evaluation):')
    for i, r in enumerate(results):
        print(f'#{i+1}: acc={r["acc"]:.4f} f1={r["f1"]:.4f} l1={r["l1"]:.4f}')

    # Save confusion matrix for best accuracy
    if results:
        best = max(results, key=lambda x: x['acc'])
        params = best['params']
        feats_test = np.vstack([np.array(circuit(x, params)).reshape(-1) for x in X_test_p])
        clf = LogisticRegression(max_iter=300, solver='liblinear')
        feats_train = np.vstack([np.array(circuit(x, params)).reshape(-1) for x in X_train_p])
        clf.fit(feats_train, y_train)
        y_pred = clf.predict(feats_test)
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(4,3))
        plt.imshow(cm, cmap='Blues')
        plt.colorbar()
        plt.xlabel('Pred')
        plt.ylabel('True')
        plt.title('Confusion best Pareto')
        plt.tight_layout()
        plt.savefig('confusion_best_pareto.png', dpi=150)

    elapsed = time.time() - start
    print(f'Benchmark finished in {elapsed:.1f}s. Pareto size: {len(results)}')


if __name__ == '__main__':
    run_benchmark()
