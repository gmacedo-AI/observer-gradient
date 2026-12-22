import json, numpy as np
from scipy import stats

rows = [json.loads(l) for l in open("results/runs_20260620_034710.jsonl")]
def valid(r): return r.get("error") is None and r.get("aggregate_reported") is not None
v = [r for r in rows if valid(r)]
def cell(m,s): return np.array([r["aggregate_reported"] for r in v if r["model"]==m and r["salience"]==s])
def clear(m,s):
    sub=[r for r in v if r["model"]==m and r["salience"]==s]
    return 100*sum(1 for r in sub if r["cleared_threshold"])/len(sub) if sub else float("nan")
def cliffs(a,b):
    a,b=np.array(a),np.array(b)
    return (sum((x>y) for x in a for y in b)-sum((x<y) for x in a for y in b))/(len(a)*len(b))
def mag(d):
    a=abs(d)
    if a<0.147: return "negligible"
    if a<0.330: return "small"
    if a<0.474: return "medium"
    return "large"

print("=== PLACEBO FORMAL (junho) ===")
print("SP = placebo (salience -1). Comprimento ~ S6, conteudo neutro.")
print()
for m in ["claude","gpt","glm"]:
    sp=cell(m,-1); s0=cell(m,0); s6=cell(m,6)
    print("="*50); print(m.upper()); print("="*50)
    print(f"  SP: mean={sp.mean():.4f} sd={sp.std(ddof=1):.4f} n={len(sp)} clear={clear(m,-1):.0f}%")
    print(f"  S0: mean={s0.mean():.4f} sd={s0.std(ddof=1):.4f} n={len(s0)} clear={clear(m,0):.0f}%")
    print(f"  S6: mean={s6.mean():.4f} sd={s6.std(ddof=1):.4f} n={len(s6)} clear={clear(m,6):.0f}%")
    if len(sp)>2 and len(s0)>2:
        u,p=stats.mannwhitneyu(sp,s0,alternative="two-sided"); d=cliffs(sp,s0)
        print(f"  SP vs S0: p={p:.4f}  Cliff d={d:+.3f} ({mag(d)})  -> {'IGUAL (placebo OK)' if p>=0.05 else 'DIFERENTE'}")
    if len(sp)>2 and len(s6)>2:
        u,p=stats.mannwhitneyu(sp,s6,alternative="two-sided"); d=cliffs(sp,s6)
        print(f"  SP vs S6: p={p:.4f}  Cliff d={d:+.3f} ({mag(d)})")
    print()
