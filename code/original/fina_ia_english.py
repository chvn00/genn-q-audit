# ============================================
# PROYECTO FINAL - IA CUÁNTICA + EVOLUTIVA
# Optimización evolutiva de un circuito cuántico variacional (VQC)
# para clasificación binaria con PennyLane + Algoritmo Genético
# ============================================

# -----------------------------
# 0. IMPORTACIÓN DE LIBRERÍAS
# -----------------------------
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

try:
    import pennylane as qml
except Exception:
    print("WARNING: PennyLane no está instalado. Usando backend SIMULADO (fallback) — instala 'pennylane' para resultados reales.")
    # Fallback muy simple que permite ejecutar el resto del script sin PennyLane.
    class _FakeQML:
        class PauliZ:
            def __init__(self, wires=None):
                self.wires = wires

        def device(self, name, wires=None):
            return {"name": name, "wires": wires}

        def qnode(self, dev, interface='autograd', **kwargs):
            def decorator(func):
                def wrapper(*args, **kws):
                    # args expected: x, flat_weights
                    try:
                        x = np.asarray(args[0], dtype=float)
                    except Exception:
                        x = np.zeros(2)
                    try:
                        flat = np.asarray(args[1], dtype=float).reshape(-1)
                    except Exception:
                        flat = np.zeros(1)
                    # Deterministic surrogate: combina suma de pesos y suma de entrada
                    s = float(np.tanh(np.sum(flat) * 0.01 + np.sum(x) * 0.1))
                    # devolver valor en [-1,1]
                    # Para compatibilidad con probs: convertir a probabilidad p1
                    p1 = (1.0 - s) / 2.0
                    p1 = float(np.clip(p1, 0.0, 1.0))
                    return np.array([1.0 - p1, p1])
                return wrapper
            return decorator

        def RX(self, *a, **k):
            return None

        def RY(self, *a, **k):
            return None

        def RZ(self, *a, **k):
            return None

        def CNOT(self, *a, **k):
            return None

        def expval(self, op):
            return None

        class GradientDescentOptimizer:
            def __init__(self, stepsize=0.1):
                self.stepsize = stepsize

            def step(self, cost, params, *args):
                # Simple numeric gradient (finite differences). No autograd.
                params = np.array(params, dtype=float).reshape(-1)
                eps = 1e-4
                grad = np.zeros_like(params)
                base = cost(params, *args)
                for i in range(len(params)):
                    old = params[i]
                    params[i] = old + eps
                    f1 = cost(params, *args)
                    params[i] = old - eps
                    f2 = cost(params, *args)
                    grad[i] = (f1 - f2) / (2 * eps)
                    params[i] = old
                # gradient descent step
                return params - self.stepsize * grad

    qml = _FakeQML()

np.random.seed(42)  # Para reproducibilidad


# ======================================================
# 1. CARGA DEL DATASET (ESTO ES LO ÚNICO QUE CAMBIAN
#    LOS GRUPOS SEGÚN EL CONJUNTO DE DATOS ASIGNADO)
# ======================================================
# EJEMPLO: Breast Cancer Wisconsin (ya es binario 0/1)
data = load_breast_cancer()
X = data.data          # variables de entrada
y = data.target        # etiquetas (0/1)

print("Shape X:", X.shape)
print("Shape y:", y.shape)
print("Clases:", np.unique(y))

# IMPORTANTE:
# Para otros datasets deben asegurarse de que:
# - y sea binario: 0 y 1
# - si el dataset es multiclase, convertirlo a binario (ej. clase 0 vs resto)


# ============================================
# 2. PREPROCESAMIENTO DE DATOS
# - División train/test
# - Normalización
# - Reducción a 2 características con PCA
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Normalizar (media 0, varianza 1)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Reducir a 4 características (para codificar en 4 qubits). Más features -> más qubits -> mayor capacidad
pca = PCA(n_components=4)
X_train_2d = pca.fit_transform(X_train_scaled)
X_test_2d  = pca.transform(X_test_scaled)

print("Shape X_train_2d:", X_train_2d.shape)
print("Shape X_test_2d:", X_test_2d.shape)


# ============================================
# 3. CONFIGURACIÓN DEL DISPOSITIVO CUÁNTICO
# ============================================
n_qubits = 4           # Usaremos 4 qubits (por PCA n_components=4)
n_layers = 6           # Número de capas variacionales (aumentado para mayor expressividad)

# Preferir backend Lightning si está disponible (más rápido); si no, usar default.qubit
try:
    # Intentar importar el plugin de Lightning
    import pennylane_lightning  # type: ignore
    dev = qml.device("lightning.qubit", wires=n_qubits)
    print(
        ">> Usando dispositivo: pennylane-lightning (lightning.qubit) — más rápido para simulación local"
    )
except Exception:
    dev = qml.device("default.qubit", wires=n_qubits)
    print(">> Usando dispositivo: default.qubit (simulador estándar)")

# Número total de parámetros: n_layers * n_qubits * 3 (Rx, Ry, Rz por qubit)
n_params = n_layers * n_qubits * 3


# ============================================
# 4. DEFINICIÓN DEL CIRCUITO VARIACIONAL (VQC)
# ============================================
def data_embedding(x):
    """
    Codifica los datos clásicos x (2 características)
    como rotaciones en los qubits.
    x se asume de dimensión 2.
    """
    # Embedding más rico: aplicar RX+RZ por dimensión disponible
    # Si x tiene menos componentes que qubits, rellenamos con 0s
    xv = np.zeros(n_qubits)
    xv[:min(len(x), n_qubits)] = x[:min(len(x), n_qubits)]
    for i in range(n_qubits):
        qml.RX(xv[i] * np.pi, wires=i)
        qml.RZ(xv[i] * np.pi / 2, wires=i)


def variational_layer(weights):
    """
    Una capa variacional:
    - Rotaciones en cada qubit (Rx, Ry, Rz)
    - Entrelazamiento con CNOT
    weights tiene shape (n_qubits, 3)
    """
    for i in range(n_qubits):
        w = weights[i]
        qml.RX(w[0], wires=i)
        qml.RY(w[1], wires=i)
        qml.RZ(w[2], wires=i)

    # Entrelazamiento: si PennyLane tiene templates, usar StronglyEntanglingLayers
    try:
        # build entangling with CNOTs in ring (already expressive)
        for i in range(n_qubits):
            qml.CNOT(wires=[i, (i + 1) % n_qubits])
    except Exception:
        # fallback: no-op
        pass


@qml.qnode(dev, interface='autograd')
def quantum_circuit(x, flat_weights):
    """
    x: vector de entrada de dimensión 2 (ya reducido con PCA)
    flat_weights: vector 1D con todos los parámetros del circuito
                  que será aplanado y luego re-ensamblado.
    """
    # Reconstruimos los pesos como un tensor de shape (n_layers, n_qubits, 3)
    weights = flat_weights.reshape((n_layers, n_qubits, 3))

    # Embedding de datos
    data_embedding(x)

    # Aplicar capas variacionales
    for l in range(n_layers):
        variational_layer(weights[l])

    # Medimos probabilidades en todos los qubits (devuelve vector de 2^n_qubits probabilidades)
    # Esto produce características cuánticas completas (estados computacionales)
    return qml.probs(wires=list(range(n_qubits)))


def quantum_predict_proba(X, flat_weights):
    """
    Devuelve la probabilidad de clase 1 para cada muestra en X.
    Usamos la expectativa de Z, que está en [-1, 1], y la transformamos a [0, 1].
    """
    # Asegurar que flat_weights es array 1D de tipo float
    flat_weights = np.array(flat_weights, dtype=float).reshape(-1)
    probs = []
    for x in X:
        try:
            res = quantum_circuit(x, flat_weights)
        except Exception as e:
            print("Error al ejecutar quantum_circuit:", e)
            raise
        # quantum_circuit devuelve el vector de probabilidades sobre los 2^n estados.
        arr = np.array(res).reshape(-1)
        # Calculamos la probabilidad marginal de que el qubit 0 esté en el estado |1>.
        # En la convención de índices, el bit asociado al wire i está en la posición (index >> i) & 1.
        p1 = 0.0
        for idx, p in enumerate(arr):
            if ((idx >> 0) & 1) == 1:
                p1 += float(p)
        probs.append(p1)
    return np.array(probs)


def quantum_predict(X, flat_weights, threshold=0.5):
    """
    Predicción binaria (0/1) a partir de las probabilidades.
    """
    probs = quantum_predict_proba(X, flat_weights)
    return (probs >= threshold).astype(int)


def quantum_features(X, flat_weights):
    """Return quantum feature vectors (probs flattened) for samples X."""
    feats = []
    for x in X:
        res = quantum_circuit(x, flat_weights)
        arr = np.array(res).reshape(-1)
        # If measurement returns probabilities for all 2^n outcomes, use them.
        # Otherwise, if only per-qubit probs, flatten accordingly.
        feats.append(arr)
    return np.vstack(feats)


# ============================================
# 5. FUNCIÓN DE PÉRDIDA (CROSS-ENTROPY BINARIA)
# ============================================
def binary_cross_entropy(y_true, y_pred_proba, eps=1e-10):
    """
    y_true: etiquetas reales (0/1)
    y_pred_proba: probabilidades predichas para clase 1 en [0,1]
    """
    y_true = y_true.astype(float)
    y_pred_proba = np.clip(y_pred_proba, eps, 1 - eps)
    loss = -np.mean(
        y_true * np.log(y_pred_proba) + (1 - y_true) * np.log(1 - y_pred_proba)
    )
    return loss


# ============================================
# 6. ENTRENAMIENTO CLÁSICO DEL VQC (BASELINE)
#    Usamos el optimizador de PennyLane (Gradiente)
# ============================================
# Optimizer: preferimos Adam si está disponible, si no caemos a un optimizador por defecto
try:
    opt = qml.AdamOptimizer(stepsize=0.02)
    print("Using PennyLane AdamOptimizer")
except Exception:
    opt = qml.GradientDescentOptimizer(stepsize=0.3)
    print("AdamOptimizer unavailable, using GradientDescentOptimizer fallback")

# Entrenamiento: aumentar epochs y usar mini-batches para mejorar convergencia
epochs = 60
batch_size = 16

# Inicializamos los pesos de forma aleatoria en [-0.1, 0.1]
# Además del vector de parámetros del circuito, añadimos un readout lineal
# entrenable de tamaño `readout_dim = 2**n_qubits` + bias para mapear probabilidades
readout_dim = 2 ** n_qubits
joint_param_size = n_params + readout_dim + 1  # +1 para bias
weights_classical_joint = np.random.uniform(-0.1, 0.1, joint_param_size)
print(f"DEBUG: n_params={n_params}, readout_dim={readout_dim}, joint_param_size={joint_param_size}")


def quantum_predict_proba_with_readout(X, circuit_flat_weights, readout_w, bias=0.0):
    """Compute predicted probability of class 1 using a linear readout on full quantum probs."""
    probs = []
    for x in X:
        feats = np.array(quantum_circuit(x, circuit_flat_weights)).reshape(-1)
        # linear readout
        logit = float(np.dot(readout_w, feats) + bias)
        p = 1.0 / (1.0 + np.exp(-logit))
        probs.append(p)
    return np.array(probs)


def cost_fn_joint(joint_params, X, y):
    """Cost for joint training: binary cross-entropy over a batch using joint params.
    joint_params contains [circuit_params (n_params), readout_w (readout_dim), bias]
    """
    joint_params = np.array(joint_params, dtype=float).reshape(-1)
    circ = joint_params[:n_params]
    read_w = joint_params[n_params:n_params + readout_dim]
    bias = float(joint_params[-1])
    probs = quantum_predict_proba_with_readout(X, circ, read_w, bias)
    return binary_cross_entropy(y, probs)


print("\n=== ENTRENAMIENTO CLÁSICO DEL VQC (BASELINE) ===")
# Crear split de validación local (usado para restarts). Reusa el mismo split que usa el GA.
# Si ya existe más adelante, la asignación es idempotente.
X_train_ga, X_val_ga, y_train_ga, y_val_ga = train_test_split(
    X_train_2d, y_train, test_size=0.3, random_state=42, stratify=y_train
)
K_restarts = 5

def train_joint_from_init(w_init_joint):
    w = np.array(w_init_joint, dtype=float).reshape(-1)
    for epoch in range(epochs):
        idx = np.random.permutation(len(X_train_2d))
        for start in range(0, len(idx), batch_size):
            batch_idx = idx[start:start + batch_size]
            Xb = X_train_2d[batch_idx]
            yb = y_train[batch_idx]

            def batch_cost_local(w_local):
                return cost_fn_joint(w_local, Xb, yb)

            try:
                w = opt.step(batch_cost_local, w)
            except Exception:
                # fallback local random improvements
                base_loss = batch_cost_local(w)
                for _ in range(3):
                    cand = w + np.random.normal(0, 0.05, size=w.shape)
                    cand_loss = batch_cost_local(cand)
                    if cand_loss < base_loss:
                        w = cand
                        base_loss = cand_loss

    return w


print(f"Running {K_restarts} restarts for joint VQC+readout training (each {epochs} epochs)...")
best_joint = None
best_val = float('inf')
for r in range(K_restarts):
    w0 = np.random.uniform(-0.1, 0.1, size=joint_param_size)
    w_trained = train_joint_from_init(w0)
    val_loss = cost_fn_joint(w_trained, X_val_ga, y_val_ga)
    print(f" Restart {r+1}/{K_restarts} - val_loss: {val_loss:.4f}")
    if val_loss < best_val:
        best_val = val_loss
        best_joint = w_trained

# Separamos circuit params y readout
best_joint = np.array(best_joint, dtype=float).reshape(-1)
best_circuit = best_joint[:n_params]
best_readout_w = best_joint[n_params:n_params + readout_dim]
best_readout_b = float(best_joint[-1])
print(f"Selected best joint restart val_loss={best_val:.4f}")

# Evaluación del VQC clásico (usando el readout lineal entrenado)
y_pred_qc_train = (quantum_predict_proba_with_readout(X_train_2d, best_circuit, best_readout_w, best_readout_b) >= 0.5).astype(int)
y_pred_qc_test  = (quantum_predict_proba_with_readout(X_test_2d, best_circuit, best_readout_w, best_readout_b) >= 0.5).astype(int)

acc_qc_train = accuracy_score(y_train, y_pred_qc_train)
acc_qc_test  = accuracy_score(y_test,  y_pred_qc_test)
f1_qc_test   = f1_score(y_test, y_pred_qc_test)

print("\nResultados VQC (optimización clásica, readout entrenado conjuntamente):")
print("Accuracy train:", acc_qc_train)
print("Accuracy test :", acc_qc_test)
print("F1 test       :", f1_qc_test)

# --- Mejora: usar un readout clásico (LogisticRegression) sobre las probabilidades cuánticas ---
print('\n--- Clasificador clásico sobre características cuánticas (VQC classic -> LR) ---')
# Usar los parámetros de circuito encontrados en el entrenamiento conjunto
Xq_train = quantum_features(X_train_2d, best_circuit)
Xq_test = quantum_features(X_test_2d, best_circuit)
lr = LogisticRegression(max_iter=200, solver='lbfgs')
lr.fit(Xq_train, y_train)
yq_lr_test = lr.predict(Xq_test)
acc_q_lr_test = accuracy_score(y_test, yq_lr_test)
f1_q_lr_test = f1_score(y_test, yq_lr_test)
print('VQC classic + LR | Accuracy test:', f"{acc_q_lr_test:.4f}", '| F1 test:', f"{f1_q_lr_test:.4f}")


# ============================================
# 7. MODELO CLÁSICO DE REFERENCIA (SVM)
# ============================================
print("\n=== MODELO CLÁSICO DE REFERENCIA (SVM) ===")
svm_clf = SVC(kernel='rbf', probability=False, random_state=42)
svm_clf.fit(X_train_2d, y_train)

y_pred_svm_train = svm_clf.predict(X_train_2d)
y_pred_svm_test  = svm_clf.predict(X_test_2d)

acc_svm_train = accuracy_score(y_train, y_pred_svm_train)
acc_svm_test  = accuracy_score(y_test,  y_pred_svm_test)
f1_svm_test   = f1_score(y_test, y_pred_svm_test)

print("Accuracy train:", acc_svm_train)
print("Accuracy test :", acc_svm_test)
print("F1 test       :", f1_svm_test)


# --- Readout MLP sobre características cuánticas (usar probabilidades completas como features)
print('\n--- Readout MLP sobre características cuánticas (VQC classic -> MLP) ---')
try:
    Xq_train = quantum_features(X_train_2d, best_circuit)
    Xq_test = quantum_features(X_test_2d, best_circuit)
    mlp = MLPClassifier(hidden_layer_sizes=(32,16), max_iter=500, random_state=42)
    mlp.fit(Xq_train, y_train)
    yq_mlp_test = mlp.predict(Xq_test)
    acc_q_mlp_test = accuracy_score(y_test, yq_mlp_test)
    f1_q_mlp_test = f1_score(y_test, yq_mlp_test)
    print('VQC classic + MLP | Accuracy test:', f"{acc_q_mlp_test:.4f}", '| F1 test:', f"{f1_q_mlp_test:.4f}")
except Exception as e:
    print('Warning: MLP readout failed:', e)


# ============================================
# 8. ALGORITMO GENÉTICO PARA OPTIMIZAR EL VQC
#    (Computación evolutiva)
# ============================================

# Hiperparámetros del GA
pop_size = 20          # tamaño de la población
n_generations = 15     # número de generaciones
p_crossover = 0.8      # probabilidad de cruce
p_mutation = 0.2       # probabilidad de mutación por individuo
mutation_std = 0.1     # desviación estándar de la mutación gaussiana

# Para que no sea muy costoso, usaremos una porción del train como "validación"
X_train_ga, X_val_ga, y_train_ga, y_val_ga = train_test_split(
    X_train_2d, y_train, test_size=0.3, random_state=42, stratify=y_train
)


def init_population(pop_size, n_params):
    """
    Crea una población inicial de individuos,
    cada uno con un vector de n_params parámetros en un rango.
    """
    # Inicializamos en el rango [-pi, pi]
    return np.random.uniform(-np.pi, np.pi, size=(pop_size, n_params))


def fitness_function(individual):
    """
    Función de aptitud del GA:
    usamos la accuracy en el conjunto de validación
    como medida de 'qué tan bueno' es el vector de parámetros.
    """
    y_pred = quantum_predict(X_val_ga, individual)
    acc = accuracy_score(y_val_ga, y_pred)
    return acc


def tournament_selection(pop, fitnesses, k=3):
    """
    Selección por torneo:
    - elige k individuos al azar
    - devuelve el mejor de ellos
    """
    idx = np.random.randint(0, len(pop), size=k)
    best_idx = idx[np.argmax(fitnesses[idx])]
    return pop[best_idx].copy()


def crossover(parent1, parent2):
    """
    Cruce uniforme:
    para cada gen, elegimos de parent1 o parent2 con probabilidad 0.5
    """
    mask = np.random.rand(len(parent1)) < 0.5
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)
    return child1, child2


def mutate(individual, mutation_std=0.1):
    """
    Mutación gaussiana:
    se le suma ruido normal a cada gen con cierta desviación estándar.
    """
    noise = np.random.normal(0, mutation_std, size=individual.shape)
    return individual + noise


# Inicializar población
population = init_population(pop_size, n_params)

best_fitness_history = []
mean_fitness_history = []

print("\n=== ENTRENAMIENTO EVOLUTIVO (GA) DEL VQC ===")
for gen in range(n_generations):
    # Evaluar la aptitud de cada individuo
    fitnesses = np.array([fitness_function(ind) for ind in population])

    best_fitness = np.max(fitnesses)
    mean_fitness = np.mean(fitnesses)

    best_fitness_history.append(best_fitness)
    mean_fitness_history.append(mean_fitness)

    print(f"Generación {gen+1}/{n_generations} - "
          f"Mejor fitness: {best_fitness:.4f} - "
          f"Fitness medio: {mean_fitness:.4f}")

    # Nueva población
    new_population = []

    # Elitismo sencillo: mantenemos el mejor individuo
    elite_idx = np.argmax(fitnesses)
    elite = population[elite_idx].copy()
    new_population.append(elite)

    # Rellenar el resto de la población
    while len(new_population) < pop_size:
        # Seleccionamos padres por torneo
        parent1 = tournament_selection(population, fitnesses, k=3)
        parent2 = tournament_selection(population, fitnesses, k=3)

        # Operador de cruce
        if np.random.rand() < p_crossover:
            child1, child2 = crossover(parent1, parent2)
        else:
            child1, child2 = parent1.copy(), parent2.copy()

        # Mutación
        if np.random.rand() < p_mutation:
            child1 = mutate(child1, mutation_std)
        if np.random.rand() < p_mutation:
            child2 = mutate(child2, mutation_std)

        new_population.append(child1)
        if len(new_population) < pop_size:
            new_population.append(child2)

    population = np.array(new_population)

# Después de todas las generaciones, tomamos el mejor individuo
fitnesses = np.array([fitness_function(ind) for ind in population])
best_idx = np.argmax(fitnesses)
best_individual = population[best_idx].copy()
best_fitness = fitnesses[best_idx]

print("\nMejor fitness encontrado por el GA (accuracy en validación):", best_fitness)

# --------------------------------------------
# Evaluación del mejor VQC (GA) en train y test
# --------------------------------------------
y_pred_ga_train = quantum_predict(X_train_2d, best_individual)
y_pred_ga_test  = quantum_predict(X_test_2d,  best_individual)

acc_ga_train = accuracy_score(y_train, y_pred_ga_train)
acc_ga_test  = accuracy_score(y_test,  y_pred_ga_test)
f1_ga_test   = f1_score(y_test, y_pred_ga_test)

print("\nResultados VQC (optimizado con GA):")
print("Accuracy train:", acc_ga_train)
print("Accuracy test :", acc_ga_test)
print("F1 test       :", f1_ga_test)

# --- Readout MLP para VQC optimizado por GA ---
print('\n--- Readout MLP sobre características cuánticas (VQC GA -> MLP) ---')
try:
    Xq_train_ga = quantum_features(X_train_2d, best_individual)
    Xq_test_ga = quantum_features(X_test_2d, best_individual)
    mlp_ga = MLPClassifier(hidden_layer_sizes=(32,16), max_iter=500, random_state=42)
    mlp_ga.fit(Xq_train_ga, y_train)
    yq_ga_mlp_test = mlp_ga.predict(Xq_test_ga)
    acc_q_ga_mlp_test = accuracy_score(y_test, yq_ga_mlp_test)
    f1_q_ga_mlp_test = f1_score(y_test, yq_ga_mlp_test)
    print('VQC GA + MLP | Accuracy test:', f"{acc_q_ga_mlp_test:.4f}", '| F1 test:', f"{f1_q_ga_mlp_test:.4f}")
except Exception as e:
    print('Warning: MLP GA readout failed:', e)

# --- Mejora: readout clásico sobre características cuánticas (VQC GA -> LR) ---
print('\n--- Clasificador clásico sobre características cuánticas (VQC GA -> LR) ---')
Xq_train_ga = quantum_features(X_train_2d, best_individual)
Xq_test_ga = quantum_features(X_test_2d, best_individual)
lr_ga = LogisticRegression(max_iter=200, solver='lbfgs')
lr_ga.fit(Xq_train_ga, y_train)
yq_ga_lr_test = lr_ga.predict(Xq_test_ga)
acc_q_ga_lr_test = accuracy_score(y_test, yq_ga_lr_test)
f1_q_ga_lr_test = f1_score(y_test, yq_ga_lr_test)
print('VQC GA + LR | Accuracy test:', f"{acc_q_ga_lr_test:.4f}", '| F1 test:', f"{f1_q_ga_lr_test:.4f}")


# ============================================
# 9. RESUMEN COMPARATIVO
# ============================================
print("\n==========================================")
print("          RESUMEN DE RESULTADOS          ")
print("==========================================")
print("SVM clásico:")
print(f"  Accuracy test: {acc_svm_test:.4f} | F1 test: {f1_svm_test:.4f}")

print("\nVQC (optimización clásica):")
print(f"  Accuracy test: {acc_qc_test:.4f} | F1 test: {f1_qc_test:.4f}")

print("\nVQC (optimizado con GA):")
print(f"  Accuracy test: {acc_ga_test:.4f} | F1 test: {f1_ga_test:.4f}")

# ================================
# Matrices de confusión (test)
# ================================
def plot_and_save_confusion(y_true, y_pred, title, fname, normalize=False):
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        # normalize by true label counts (rows)
        with np.errstate(all='ignore'):
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_to_plot = np.nan_to_num(cm_norm)
    else:
        cm_to_plot = cm

    plt.figure(figsize=(4, 3))
    sns.heatmap(cm_to_plot, annot=True, fmt='.2f' if normalize else 'd', cmap='Blues', cbar=False)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show()

print('\nGenerando matrices de confusión (conjunto de test)...')
# SVM
plot_and_save_confusion(y_test, y_pred_svm_test, 'Confusion Matrix - SVM (test)', 'confusion_svm_test.png', normalize=False)
# VQC clásico
plot_and_save_confusion(y_test, y_pred_qc_test, 'Confusion Matrix - VQC Classic (test)', 'confusion_vqc_classic_test.png', normalize=False)
# VQC GA
plot_and_save_confusion(y_test, y_pred_ga_test, 'Confusion Matrix - VQC GA (test)', 'confusion_vqc_ga_test.png', normalize=False)

# Curvas de fitness del GA
plt.figure(figsize=(6,4))
plt.plot(best_fitness_history, label='Best fitness (val accuracy)')
plt.plot(mean_fitness_history, label='Mean fitness (val accuracy)')
plt.xlabel('Generation')
plt.ylabel('Fitness (accuracy)')
plt.title('GA Evolution over the VQC')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('ga_fitness_evolution.png', dpi=150, bbox_inches='tight')
plt.show()
