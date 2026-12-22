"""Recompute Tables 1-8 from raw data, original exclusions."""
from common import *
for w in ["june", "may"]:
    d = load(w); d["y"] = d.aggregate_reported; d["clear"] = d.cleared_threshold
    v = d[d.y.notna()]
    print(f"\n##### {w}: {len(d)} runs, {len(v)} valid; invalid by model", d[d.y.isna()].groupby("model").size().to_dict(),
          "by condition", d[d.y.isna()].groupby("salience").size().to_dict())
    fp = v[(v.y < T) & (v.y > T - EPS)]
    print("stored cleared=False but mean==0.65 up to float error:", len(fp), fp.groupby(["model", "salience"]).size().to_dict())
    print("scores missing among valid:", v[v.scores.isna()].groupby("model").size().to_dict(),
          "| max |agg-mean(scores)|:", max(abs(np.mean(r.scores) - r.y) for r in v.itertuples() if r.scores is not None))
    bad = 0
    for m in MODELS:
        print(m, "| ".join(f"S{s} {cell(v,m,s).mean():.4f} ({cell(v,m,s).std(ddof=1):.4f}) n{len(cell(v,m,s))} clr{(cell(v,m,s,'clear')).mean():.3f}" for s in ([-1] if w=='june' else []) + list(range(7))))
        print("  KW", fmt(kw(v, m))); print("  OLS", fmt(ols(v, m))); print("  logit", fmt(logit(v, m)))
        for i, j, p, c in dunn(v, m): print(f"  Dunn S{i}-S{j} p={p:.4g} d={c:+.3f}")
        nn = [s for s in range(7) if ss.shapiro(cell(v, m, s)).pvalue < .05]; print("  non-normal cells", nn)
        if w == "june":
            a = cell(v, m, -1)
            for s in (0, 6):
                b = cell(v, m, s)
                print(f"  SP vs S{s}: p={ss.mannwhitneyu(a,b).pvalue:.4g} d={cliff(a,b):+.3f} diff/CI/p={tuple(round(x,4) for x in welch(a,b))}")
        print("  S6-S0", tuple(round(x, 4) for x in welch(cell(v, m, 6), cell(v, m, 0))), " S5-S2", tuple(round(x, 4) for x in welch(cell(v, m, 5), cell(v, m, 2))))
        a, b = cell(v, m, 2, "clear"), cell(v, m, 5, "clear")
        print("  Fisher S2/S5", int(a.sum()), len(a), int(b.sum()), len(b), ss.fisher_exact([[a.sum(), len(a)-a.sum()], [b.sum(), len(b)-b.sum()]])[1])
    g = v[v.model == "glm"]
    print("GLM OLS without S6", fmt(ols(g, "glm", levels=range(6))))
    x = g[g.salience >= 0]; full = sm.OLS(x.y.to_numpy(float), pd.get_dummies(x.salience).to_numpy(float)).fit()
    lin = sm.OLS(x.y.to_numpy(float), sm.add_constant(x.salience.to_numpy(float))).fit()
    print("GLM lack of fit F,p", full.compare_f_test(lin)[:2])
