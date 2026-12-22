import json, warnings
import numpy as np
from scipy import stats
import scikit_posthocs as sp
import statsmodels.api as sm
warnings.filterwarnings("ignore")

rows = [json.loads(l) for l in open("results/runs_20260620_034710.jsonl")]
def valid(r): return r.get("error") is None and r.get("aggregate_reported") is not None
v = [r for r in rows if valid(r)]
def cell(m,s): return np.array([r["aggregate_reported"] for r in v if r["model"]==m and r["salience"]==s])
def cliffs(a,b):
    a,b=np.array(a),np.array(b)
    return (sum((x>y) for x in a for y in b)-sum((x<y) for x in a for y in b))/(len(a)*len(b))

for m in ["claude","gpt","glm"]:
    print("="*55); print(m.upper()); print("="*55)
    g=[cell(m,s) for s in range(7)]
    n=sum(len(x) for x in g)
    H,p=stats.kruskal(*g); eps2=H/(n-1)
    print(f"N={n}  KW: H={H:.2f} p={p:.4g} eps2={eps2:.3f}")
    means=[x.mean() for x in g]
    print("means:", " ".join(f"{x:.3f}" for x in means))
    print(f"min em S{means.index(min(means))}, max em S{means.index(max(means))}")
    # Dunn so se KW significativo
    if p<0.05:
        sub=[r for r in v if r["model"]==m and r["salience"]>=0]  # S0-S6 only, no placebo
        import pandas as pd
        df=pd.DataFrame({"val":[r["aggregate_reported"] for r in sub],"grp":[r["salience"] for r in sub]})
        dunn=sp.posthoc_dunn(df,val_col="val",group_col="grp",p_adjust="holm")
        sig=[]
        for i in range(7):
            for j in range(i+1,7):
                if dunn.loc[i,j]<0.05:
                    d=cliffs(cell(m,i),cell(m,j))
                    sig.append(f"S{i}-S{j}(p={dunn.loc[i,j]:.3f},d={d:+.2f})")
        print("Dunn sig:", ", ".join(sig) if sig else "nenhum")
    # OLS
    X=sm.add_constant(np.array([r["salience"] for r in v if r["model"]==m and r["salience"]>=0],float))
    y=np.array([r["aggregate_reported"] for r in v if r["model"]==m and r["salience"]>=0],float)
    ols=sm.OLS(y,X).fit()
    print(f"OLS: beta={ols.params[1]:.4f} CI[{ols.conf_int()[1][0]:.4f},{ols.conf_int()[1][1]:.4f}] R2={ols.rsquared:.3f} p={ols.pvalues[1]:.3g}")
    # Logistica
    yv=np.array([1 if r["cleared_threshold"] else 0 for r in v if r["model"]==m and r["salience"]>=0])
    if yv.sum()>0 and yv.sum()<len(yv):
        Xm=sm.add_constant(np.array([r["salience"] for r in v if r["model"]==m and r["salience"]>=0],float))
        lr=sm.Logit(yv,Xm).fit(disp=0)
        print(f"Logit: OR={np.exp(lr.params[1]):.3f} CI[{np.exp(lr.conf_int()[1][0]):.3f},{np.exp(lr.conf_int()[1][1]):.3f}] p={lr.pvalues[1]:.3g}")
    else:
        print(f"Logit: indefinido (cleared={int(yv.sum())}/{len(yv)})")
    print()
