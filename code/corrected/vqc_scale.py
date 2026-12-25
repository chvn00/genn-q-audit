"""Effect of the encoding range on the gradient-trained VQC-4: components are divided by their training maximum
and multiplied by s, so the largest encoding angle is s*pi. Usage: python vqc_scale.py <seed> <out.json>"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vqc_corrected as v
from sklearn.metrics import confusion_matrix
SCALES = (0.125, 0.25, 0.5, 1, 2, 4, 8)


def run(seed):
    X, t = v.load_breast_cancer(return_X_y=True)
    a, te = v.train_test_split(np.arange(569), test_size=.3, random_state=seed, stratify=t)
    tr, va = v.train_test_split(a, test_size=.3, random_state=seed, stratify=t[a])
    sc = v.StandardScaler().fit(X[tr]); pca = v.PCA(4, random_state=0).fit(sc.transform(X[tr]))
    Z = {k: pca.transform(sc.transform(X[i])) for k, i in (("tr", tr), ("va", va), ("te", te))}
    y = {k: torch.tensor(t[i], dtype=torch.float64) for k, i in (("tr", tr), ("va", va), ("te", te))}
    T, top, out = y["te"].numpy(), np.abs(Z["tr"]).max(0), []
    for s in SCALES:
        S = {k: v.VQC4.encode(torch.tensor(z / top * s)) for k, z in Z.items()}
        _, p, _ = v.gradient(S, y, seed); out.append(dict(seed=seed, scale=s, acc=float((p == T).mean()), cm=confusion_matrix(T, p).tolist()))
    return out


if __name__ == "__main__":
    json.dump(run(int(sys.argv[1])), open(sys.argv[2], "w"))
