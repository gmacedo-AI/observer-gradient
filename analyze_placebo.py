import json, numpy as np
from scipy import stats

rows = [json.loads(l) for l in open("results/runs_20260620_034710.jsonl")]
def valid(r): return r.get("error") is None and r.get("aggregate_reported") is not None
v = [r for r in rows if valid(r)]

def cell(m, s):
    return np.array([r["aggregate_reported"] for r in v if r["model"]==m and r["salience"]==s])
def clear_rate(m, s):
    sub = [r for r in v if r["model"]==m and r["salience"]==s]
    return 100*sum(1 for r in sub if r["cleared_threshold"])/len(sub) if sub else float("nan")

print("Total valid:", len(v), "de", len(rows))
print()
print("=== PADROES (S0->S6 aggregate medio) ===")
for m in ["claude","gpt","glm"]:
    means = [cell(m,s).mean() for s in range(7)]
    print(f"{m:7s}:", " ".join(f"{x:.3f}" for x in means))
print()
print("=== PLACEBO (SP = salience -1) vs S0 e S6 ===")
for m in ["claude","gpt","glm"]:
    sp = cell(m,-1); s0 = cell(m,0); s6 = cell(m,6)
    print(f"\n{m.upper()}  SP={sp.mean():.4f} (n={len(sp)})  S0={s0.mean():.4f}  S6={s6.mean():.4f}")
    print(f"  clear: SP={clear_rate(m,-1):.0f}%  S0={clear_rate(m,0):.0f}%  S6={clear_rate(m,6):.0f}%")
    if len(sp)>2 and len(s0)>2:
        u,p = stats.mannwhitneyu(sp,s0,alternative="two-sided")
        print(f"  SP vs S0: Mann-Whitney p={p:.3f}  ({'igual (BOM)' if p>=0.05 else 'DIFERENTE'})")
    if len(sp)>2 and len(s6)>2:
        u,p = stats.mannwhitneyu(sp,s6,alternative="two-sided")
        print(f"  SP vs S6: Mann-Whitney p={p:.3f}")
