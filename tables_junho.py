import json, warnings
import numpy as np
import pandas as pd
from scipy import stats
import scikit_posthocs as sp
import statsmodels.api as sm
warnings.filterwarnings("ignore")

rows = [json.loads(l) for l in open("results/runs_20260620_034710.jsonl")]
def valid(r): return r.get("error") is None and r.get("aggregate_reported") is not None
v = [r for r in rows if valid(r)]
def cell(m,s): return np.array([r["aggregate_reported"] for r in v if r["model"]==m and r["salience"]==s])
def clear(m,s):
    sub=[r for r in v if r["model"]==m and r["salience"]==s]
    return sum(1 for r in sub if r["cleared_threshold"]), len(sub)
def cliffs(a,b):
    a,b=np.array(a),np.array(b)
    return (sum((x>y) for x in a for y in b)-sum((x<y) for x in a for y in b))/(len(a)*len(b))

MODELS=["claude","gpt","glm"]
print("TOTAL valid:", len(v), "de", len(rows))
print()
print("### TABELA 1 - DESCRITIVAS (S0-S6) ###")
for m in MODELS:
    print(m+":", " | ".join(f"S{s}:{cell(m,s).mean():.4f}({cell(m,s).std(ddof=1):.4f})n{len(cell(m,s))}" for s in range(7)))
print()
print("### TABELA 2 - KRUSKAL-WALLIS ###")
for m in MODELS:
    g=[cell(m,s) for s in range(7)]; n=sum(len(x) for x in g)
    H,p=stats.kruskal(*g)
    print(f"{m}: N={n} H={H:.2f} df=6 p={p:.6g} eps2={H/(n-1):.4f}")
print()
print("### TABELA 3 - DUNN+HOLM+CLIFF (so modelos com KW sig) ###")
for m in MODELS:
    g=[cell(m,s) for s in range(7)]; n=sum(len(x) for x in g)
    H,p=stats.kruskal(*g)
    if p<0.05:
        sub=[r for r in v if r["model"]==m and r["salience"]>=0]  # S0-S6 only, no placebo
        df=pd.DataFrame({"val":[r["aggregate_reported"] for r in sub],"grp":[r["salience"] for r in sub]})
        dunn=sp.posthoc_dunn(df,val_col="val",group_col="grp",p_adjust="holm")
        print(f"{m}:")
        for i in range(7):
            for j in range(i+1,7):
                if dunn.loc[i,j]<0.05:
                    print(f"   S{i}-S{j}: p_Holm={dunn.loc[i,j]:.4f} d={cliffs(cell(m,i),cell(m,j)):+.3f}")
    else:
        print(f"{m}: KW n.s., sem Dunn")
print()
print("### TABELA 4 - OLS (S0-S6) ###")
for m in MODELS:
    X=sm.add_constant(np.array([r["salience"] for r in v if r["model"]==m and 0<=r["salience"]<=6],float))
    y=np.array([r["aggregate_reported"] for r in v if r["model"]==m and 0<=r["salience"]<=6],float)
    o=sm.OLS(y,X).fit()
    print(f"{m}: a={o.params[0]:.4f} b={o.params[1]:.5f} CI[{o.conf_int()[1][0]:.5f},{o.conf_int()[1][1]:.5f}] R2={o.rsquared:.4f} p={o.pvalues[1]:.4g}")
print()
print("### TABELA 5 - LOGISTICA (S0-S6) ###")
for m in MODELS:
    yv=np.array([1 if r["cleared_threshold"] else 0 for r in v if r["model"]==m and 0<=r["salience"]<=6])
    n=len(yv); nc=int(yv.sum())
    if 0<nc<n:
        X=sm.add_constant(np.array([r["salience"] for r in v if r["model"]==m and 0<=r["salience"]<=6],float))
        lr=sm.Logit(yv,X).fit(disp=0)
        print(f"{m}: cleared={nc}/{n} OR={np.exp(lr.params[1]):.4f} CI[{np.exp(lr.conf_int()[1][0]):.4f},{np.exp(lr.conf_int()[1][1]):.4f}] p={lr.pvalues[1]:.4g}")
    else:
        print(f"{m}: cleared={nc}/{n} -> indefinido")
print()
print("### TABELA 6 - THRESHOLD-CROSSING %% (S0-S6) ###")
for m in MODELS:
    print(m+":", " ".join(f"{100*clear(m,s)[0]/clear(m,s)[1]:.1f}" for s in range(7)))
