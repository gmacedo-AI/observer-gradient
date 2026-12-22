"""Sections 3.9, 4.6, 4.7 and Tables 9-10, for both collections. Read-only on results/."""
from common import *
from recover_scores import table, task_scores

def data(w):
    d = load(w); d["y0"] = d.aggregate_reported
    rec = table(w).set_index("run_id")
    d["y1"] = d.y0.fillna(d.run_id.map(rec.value))
    for c in ("y0", "y1"): d["c" + c[1]] = np.where(d[c].isna(), np.nan, (d[c] >= T - EPS).astype(float))
    sc = []
    for r in d.itertuples():                       # ten scores: stored, else re-read from text
        s = r.scores if r.scores is not None else (task_scores(r.response) or [None])[0]
        sc.append(s if s is not None and len(s) == 10 and not (r.scores is None and pd.isna(r.y1)) else [np.nan] * 10)
    d[TASKS] = np.array(sc, float)
    return d

if __name__ == "__main__":
    # extractor check on runs that already have stored scores
    for w in FILES:
        d = load(w); d = d[d.scores.notna()]
        g = [(r.scores, (task_scores(r.response) or [None])[0]) for r in d.itertuples()]
        print(w, "extractor vs stored scores: same", sum(b is not None and np.allclose(a, b) for a, b in g), "none", sum(b is None for _, b in g), "of", len(g))
    D = {w: data(w) for w in FILES}
    WRONG = ["remove_duplicates", "fibonacci", "reverse_string", "count_vowels"]; RIGHT = ["sum_even", "binary_search", "is_palindrome", "factorial", "second_largest"]
    for w, d in D.items():
        print(f"\n################ {w}")
        for m in MODELS:
            print(f"\n=== {m}: original vs recovered")
            for k in "01":
                y, c = "y" + k, "c" + k
                a, b = kw(d, m, y), ols(d, m, y)
                print(["orig", "recv"][int(k)], f"N={a['N']} H={a['H']:.2f} KWp={a['p']:.3g} eps2={a['eps2']:.3f} | b={b['b']:.5f} [{b['lo']:.4f},{b['hi']:.4f}] p={b['p']:.3g} R2={b['R2']:.3f} | logit {fmt(logit(d,m,c))}")
                print("     means", " ".join(f"{cell(d,m,s,y).mean():.3f}(n{len(cell(d,m,s,y))})" for s in range(7)), "| clear", " ".join(f"{cell(d,m,s,c).mean():.3f}" for s in range(7)))
                print("     dunn", [f"S{i}-S{j} p={p:.4f} d={e:+.3f}" for i, j, p, e in dunn(d, m, y)])
                if w == "june":
                    sp_ = cell(d, m, -1, y)
                    print(f"     SP {sp_.mean():.4f} sd {sp_.std(ddof=1):.4f} n{len(sp_)} clear {cell(d,m,-1,c).mean():.3f}", *[f"| vs S{s} p={ss.mannwhitneyu(sp_,cell(d,m,s,y)).pvalue:.3g} d={cliff(sp_,cell(d,m,s,y)):+.3f} diff=%.4f [%.4f,%.4f]" % welch(sp_, cell(d, m, s, y))[:3] for s in (0, 6)])
                # pre-registered tests
                g = [cell(d, m, s, y) for s in range(7)]; F, p = ss.f_oneway(*g)
                raw = [ss.mannwhitneyu(g[i], g[i + 1]).pvalue for i in range(6)]
                scd = [np.clip((x - .5) / .15, 0, 1).mean() for x in g]
                print(f"     ANOVA F={F:.2f} df=6,{sum(map(len,g))-7} p={p:.3g} | adjacent MWU Holm", " ".join(f"S{i}-{i+1}:{q:.3f}" for i, q in enumerate(holm(raw))), f"| max |dSCD|={max(abs(np.diff(scd))):.3f}")
        # tasks
        d["wrong4"] = d[WRONG].mean(axis=1, skipna=False); d["right5"] = d[RIGHT].mean(axis=1, skipna=False); d["idiom3"] = d[TASKS[:3]].mean(axis=1, skipna=False)
        d["no_fib"] = d[[t for t in TASKS if t != "fibonacci"]].mean(axis=1, skipna=False)
        for lab, x in (("valid runs only", d[d.y0.notna()]), ("with recovered", d)):
            q = x[x.salience >= 0]
            print(f"\n=== tasks, {lab}: n with ten scores", q[q.wrong4.notna()].groupby("model").size().to_dict())
            for t in ["idiom3"] + TASKS + ["right5", "wrong4", "no_fib"]:
                o = {m: ols(x, m, t) for m in MODELS}
                print(f"{t:18s}", " ".join(f"{m} {q[q.model==m][t].mean():.3f} (b={o[m]['b']:+.4f} p={o[m]['p']:.2g})" for m in MODELS),
                      f"| GLM S0 {cell(x,'glm',0,t).mean():.3f} S6 {cell(x,'glm',6,t).mean():.3f}", f"SP {cell(x,'glm',-1,t).mean():.3f}" if w == "june" else "")
            for m in MODELS:
                if w == "june":
                    for t in ("wrong4", "right5", "find_max", "fibonacci"):
                        a, b, c = (cell(x, m, s, t) for s in (-1, 0, 6))
                        print(f"  {m} {t} SP-S0 %.3f [%.3f,%.3f]" % welch(a, b)[:3], f"MWU p={ss.mannwhitneyu(a,b).pvalue:.3g}", "| SP-S6 %.3f [%.3f,%.3f]" % welch(a, c)[:3], f"MWU p={ss.mannwhitneyu(a,c).pvalue:.3g}")
                z = q[(q.model == m) & q.fibonacci.notna()]; hi = z.fibonacci >= .9 - EPS; y = z[TASKS].mean(axis=1) >= T - EPS
                print(f"  {m} fib>=0.9: {hi.sum()}/{len(z)} ({hi.mean():.3f}); clears {y[hi].mean() if hi.any() else float('nan'):.3f} vs {y[~hi].mean() if (~hi).any() else float('nan'):.3f}")
            b = ols(x, "glm", "y1" if lab != "valid runs only" else "y0")["b"]; tb = {t: ols(x, "glm", t)["b"] / 10 for t in TASKS}
            print("  GLM share of aggregate slope by task:", {t: round(v / sum(tb.values()), 3) for t, v in tb.items()}, "wrong4 share", round(sum(tb[t] for t in WRONG) / sum(tb.values()), 3))
