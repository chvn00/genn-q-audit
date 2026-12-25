"""Formal equivalence (TOST) for the forecasting comparisons where the text had read a non-significant difference as equality.
Paired seeds, log of the independent-trajectory MSE (only seeds where both values are finite), margin on the ratio 1.10 (the
margin used for Mackey-Glass in Section 3.9) and 1.25 as a looser reading; Holm over the three contrasts for each margin.
Exploratory: the contrasts and the margin were chosen after seeing the data. Writes data/rev_fc2_equiv.csv."""
import numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
R = Path(__file__).resolve().parents[2]; d = pd.read_csv(R / "data" / "rev_fc2_raw.csv")
C = [("narma10", "entangled3", "prodtanh3"), ("narma10", "entangled3", "sumcos3"), ("lorenz", "entangled3", "qmlp")]; rows = []
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); m = 0
    for r, i in enumerate(o): m = max(m, min(1, (len(p) - r) * p[i])); q[i] = m
    return q
for mar in (1.10, 1.25):
    out = []
    for t, a, b in C:
        x = d[(d.task == t) & (d.arm == a)].set_index("seed").indep_mse; y = d[(d.task == t) & (d.arm == b)].set_index("seed").indep_mse
        z = pd.concat([x, y], axis=1, keys=["a", "b"]).dropna(); z = z[np.isfinite(z).all(1)]; l = np.log(z.a / z.b); n = len(l); m, s = l.mean(), l.std(ddof=1); se = s / np.sqrt(n)
        D = np.log(mar); p1 = stats.t.sf((m + D) / se, n - 1); p2 = stats.t.cdf((m - D) / se, n - 1); ci = stats.t.ppf(.95, n - 1)
        out.append(dict(system=t, contrast=f"{a} / {b}", n=n, ratio=np.exp(m), lo90=np.exp(m - ci * se), hi90=np.exp(m + ci * se), margin=mar, p_tost=max(p1, p2)))
    ph = holm(np.array([o["p_tost"] for o in out]))
    for o, p in zip(out, ph): o["p_holm"] = p; o["equivalent"] = bool(p < .05); rows.append(o)
df = pd.DataFrame(rows).round(4); df.to_csv(R / "data" / "rev_fc2_equiv.csv", index=False); print(df.to_string())
