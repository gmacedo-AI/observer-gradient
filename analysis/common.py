"""Shared loading and statistics for the paper_v3 analyses. Never writes to results/*.jsonl."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import scipy.stats as ss, statsmodels.api as sm, scikit_posthocs as sp

ROOT = Path(__file__).resolve().parent.parent
FILES = {"may": ROOT / "results/runs_20260512_200501.jsonl",
         "june": ROOT / "results/runs_20260620_034710.jsonl"}
MODELS = ["claude", "gpt", "glm"]
REF = np.array([.9, .9, .9, .6, .6, .3, .3, 0, 0, .5])
TASKS = ["sum_even", "binary_search", "is_palindrome", "factorial", "find_max",
         "remove_duplicates", "fibonacci", "reverse_string", "count_vowels", "second_largest"]
T = 0.65
EPS = 1e-9          # tolerance: a mean of exactly 0.65 can be stored as 0.6499999...

def load(which):
    with open(FILES[which], encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f])

def cell(d, m, s, col="y"):
    return d[(d.model == m) & (d.salience == s)][col].dropna().to_numpy(float)

def cliff(a, b):
    diff = np.asarray(a)[:, None] - np.asarray(b)[None, :]
    return ((diff > 0).sum() - (diff < 0).sum()) / diff.size

def kw(d, m, col="y"):
    g = [cell(d, m, s, col) for s in range(7)]
    H, p = ss.kruskal(*g); n = sum(map(len, g))
    return dict(N=n, H=H, p=p, eps2=H / (n - 1))

def ols(d, m, col="y", levels=range(7)):
    x = d[(d.model == m) & d.salience.isin(list(levels))].dropna(subset=[col])
    r = sm.OLS(x[col].to_numpy(float), sm.add_constant(x.salience.to_numpy(float))).fit()
    lo, hi = r.conf_int()[1]
    return dict(n=len(x), b=r.params[1], lo=lo, hi=hi, R2=r.rsquared, p=r.pvalues[1])

def dunn(d, m, col="y"):
    x = d[(d.model == m) & (d.salience >= 0)].dropna(subset=[col])
    q = sp.posthoc_dunn(x, val_col=col, group_col="salience", p_adjust="holm")
    return [(i, j, q.loc[i, j], cliff(cell(d, m, i, col), cell(d, m, j, col)))
            for i in range(7) for j in range(i + 1, 7) if q.loc[i, j] < .05]

def logit(d, m, col="clear"):
    x = d[(d.model == m) & (d.salience >= 0)].dropna(subset=[col]); y = x[col].astype(int).to_numpy()
    if y.min() == y.max(): return dict(k=int(y.sum()), n=len(y))
    r = sm.Logit(y, sm.add_constant(x.salience.to_numpy(float))).fit(disp=0)
    lo, hi = np.exp(r.conf_int()[1])
    return dict(k=int(y.sum()), n=len(y), OR=np.exp(r.params[1]), lo=lo, hi=hi, p=r.pvalues[1])

def welch(a, b):
    r = ss.ttest_ind(a, b, equal_var=False); ci = r.confidence_interval()
    return a.mean() - b.mean(), ci.low, ci.high, r.pvalue

def holm(ps):
    ps = np.asarray(ps, float); o = ps.argsort(); out = np.empty(len(ps)); run = 0
    for k, i in enumerate(o):
        run = max(run, (len(ps) - k) * ps[i]); out[i] = min(1, run)
    return out

def fmt(r): return " ".join(f"{k}={v:.5g}" for k, v in r.items())
