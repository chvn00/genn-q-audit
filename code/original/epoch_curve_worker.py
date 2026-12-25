"""
Post-hoc learning-curve reconstruction for the 60-epoch matched-budget
ablation (Section 4.9 / Table fig:epoch-ablation of the manuscript).

Design goal: reproduce the *exact* already-published ep60 final numbers
bit-for-bit (same evolved phi/beta/mask, same final accuracy/MSE), while
additionally recovering per-epoch train/validation curves, WITHOUT
perturbing the RNG stream that the original run consumed.

Safety argument:
  - Validation-metric-per-epoch is already computed for free inside the
    unmodified training loop (used for best-checkpoint selection); we only
    append it to a list. Zero extra tensor ops, zero extra RNG draws.
  - Per-epoch model state is captured via state_dict() tensor .clone(),
    a pure memory copy with no RNG cost.
  - The only *extra* forward passes (needed for train-set metrics, which
    the original loop never computes) are deferred until AFTER all three
    tasks (iris, mg, cartpole_bc) have completed their real, RNG-sensitive
    evolution + retraining in the original sequence -- exactly mirroring
    modname.main(). Because nothing downstream in the script depends on
    the RNG state after that point, this deferred pass cannot change any
    already-published number.

Usage:
    python3 epoch_curve_worker.py <tag> <modname> <outfile.json>
tag      : "classical" | "single_qubit" | "multiqubit_g2"
modname  : "gennq_classical_ep60" | "gennq_true_quantum_ep60" | "gennq_multiqubit_ep60"
"""
import sys
import json
import importlib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

TASK_SPECS = {
    "iris": (4, 16, 3, "classification"),
    "mg": (12, 32, 1, "regression"),
    "cartpole_bc": (4, 24, 2, "classification"),
}


def main():
    tag, modname, outfile = sys.argv[1:4]
    mod = importlib.import_module(modname)  # runs the module's own top-level SEED=42 lines

    CAPTURED_DATA = {}
    orig_get_data = mod.get_data_by_task

    def get_data_capture(task_name):
        result = orig_get_data(task_name)
        CAPTURED_DATA[task_name] = result
        return result
    mod.get_data_by_task = get_data_capture

    VAL_CURVES = {}
    STATE_SNAPSHOTS = {}
    CURRENT_TASK = {"name": None}

    def train_model_capture(model, train_loader, val_loader, task="classification",
                             epochs=20, lr=1e-3, weight_decay=0.0, verbose=False):
        device = mod.device
        nn = mod.nn
        optim = mod.optim
        accuracy_score = mod.accuracy_score
        mean_squared_error = mod.mean_squared_error

        model = model.to(device)
        criterion = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
        opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_val = None
        best_state = None
        task_name = CURRENT_TASK["name"]
        val_curve = []
        state_snaps = []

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
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            # --- instrumentation only: no RNG draws, no extra tensor math ---
            val_curve.append((ep, float(metric)))
            state_snaps.append((ep, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}))

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        if task_name is not None:
            VAL_CURVES[task_name] = val_curve
            STATE_SNAPSHOTS[task_name] = state_snaps

        return model, best_val

    mod.train_model = train_model_capture

    official_results = []
    for task_name in ["iris", "mg", "cartpole_bc"]:
        CURRENT_TASK["name"] = task_name
        res = mod.run_benchmark(task_name, outdir="/tmp/epoch_curves_out")
        official_results.append(res)

    # ---- all RNG-sensitive training for all 3 tasks is now finished ----
    train_curves = {}
    for task_name, (in_dim, hidden, out_dim, task) in TASK_SPECS.items():
        Xtr, ytr, Xval, yval = CAPTURED_DATA[task_name]
        Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
        if task == "classification":
            ytr_t = torch.tensor(ytr, dtype=torch.long)
        else:
            ytr_t = torch.tensor(ytr, dtype=torch.float32).view(-1, 1 if out_dim == 1 else out_dim)

        eval_tr_loader = mod.DataLoader(mod.TensorDataset(Xtr_t, ytr_t), batch_size=64, shuffle=False)

        curve = []
        for ep, state in STATE_SNAPSHOTS[task_name]:
            scratch = mod.GENNQNet(in_dim, hidden, out_dim, task).to(mod.device)
            scratch.load_state_dict({k: v.to(mod.device) for k, v in state.items()})
            scratch.eval()
            with torch.no_grad():
                y_true, y_pred = [], []
                for xb, yb in eval_tr_loader:
                    xb = xb.to(mod.device)
                    pred = scratch(xb)
                    if task == "classification":
                        y_true.extend(yb.numpy())
                        y_pred.extend(torch.argmax(pred, dim=1).cpu().numpy())
                    else:
                        y_true.extend(yb.numpy().reshape(-1))
                        y_pred.extend(pred.cpu().numpy().reshape(-1))
                if task == "classification":
                    tm = mod.accuracy_score(y_true, y_pred)
                else:
                    tm = mod.mean_squared_error(y_true, y_pred)
            curve.append((ep, float(tm)))
        train_curves[task_name] = curve

    out = {
        "tag": tag,
        "modname": modname,
        "official_results": [
            dict(task_name=r[0], task_type=r[1], metric_value=float(r[2]),
                 sparsity=float(r[3]), phi=float(r[4]), beta=float(r[5]),
                 elapsed_s=(float(r[6]) if len(r) > 6 else None))
            for r in official_results
        ],
        "val_curves": VAL_CURVES,
        "train_curves": train_curves,
    }
    with open(outfile, "w") as f:
        json.dump(out, f)
    print(f"wrote {outfile}")


if __name__ == "__main__":
    main()
