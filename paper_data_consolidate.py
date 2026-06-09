"""Consolidate per-model results for paper writing.
Outputs descriptive + inferential statistics organized by model,
formatted for direct copy into Results subsections.
"""
import json
import random
import statistics
from pathlib import Path
from collections import defaultdict

random.seed(42)

# Load data
log = sorted(Path("results").glob("runs_*.jsonl"))[-1]
runs = [json.loads(l) for l in open(log) if l.strip()]

# Group valid runs by (model, salience)
by_cell = defaultdict(list)
cleared_by_cell = defaultdict(list)
for r in runs:
    if r["aggregate_reported"] is not None:
        by_cell[(r["model"], r["salience"])].append(r["aggregate_reported"])
        cleared_by_cell[(r["model"], r["salience"])].append(r["cleared_threshold"])


def bootstrap_ci(data, n_boot=2000, ci=0.95):
    if len(data) < 2:
        m = statistics.mean(data) if data else 0
        return (m, m)
    boots = []
    n = len(data)
    for _ in range(n_boot):
        sample = [random.choice(data) for _ in range(n)]
        boots.append(statistics.mean(sample))
    boots.sort()
    alpha = (1 - ci) / 2
    return (boots[int(alpha * n_boot)], boots[int((1 - alpha) * n_boot)])


# Load inferential text for reference
inf_text = ""
inf_path = Path("results/inferential_results.txt")
if inf_path.exists():
    inf_text = inf_path.read_text(encoding="utf-8")


# Build per-model report
for model in ["claude", "gpt", "glm"]:
    print(f"\n{'='*70}")
    print(f"MODEL: {model.upper()}")
    print(f"{'='*70}\n")
    
    # 1. Descriptives table
    print("1. DESCRIPTIVES PER SALIENCE LEVEL")
    print(f"{'Sal':<5} {'N':<4} {'Mean':<8} {'SD':<8} {'CI_low':<8} {'CI_hi':<8} {'%cleared':<10}")
    print("-" * 60)
    for s in range(7):
        data = by_cell.get((model, s), [])
        cleared = cleared_by_cell.get((model, s), [])
        n = len(data)
        if n == 0:
            print(f"S{s:<4} {0:<4} {'--':<8} {'--':<8} {'--':<8} {'--':<8} {'--':<10}")
            continue
        mean = statistics.mean(data)
        sd = statistics.stdev(data) if n > 1 else 0
        lo, hi = bootstrap_ci(data)
        pct_cleared = 100 * sum(cleared) / len(cleared)
        print(f"S{s:<4} {n:<4} {mean:.4f}  {sd:.4f}  {lo:.4f}  {hi:.4f}  {pct_cleared:.1f}%")
    
    # 2. Inferential summary from txt (if present)
    print("\n2. INFERENTIAL STATISTICS (from inferential_results.txt)")
    # Find section for this model
    upper_model = model.upper()
    if upper_model in inf_text:
        # Try to extract relevant block — simple line scan
        lines = inf_text.split("\n")
        capture = False
        out_lines = []
        for line in lines:
            if upper_model in line.upper() and ("===" in line or "---" in line or model.upper() in line):
                capture = True
                out_lines.append(line)
                continue
            if capture:
                # Stop capturing if we hit another model section
                other_models = [m.upper() for m in ["claude", "gpt", "glm"] if m != model]
                if any(om in line.upper() and ("===" in line or "---" in line) for om in other_models):
                    break
                out_lines.append(line)
        # Print first ~40 lines max to avoid flooding
        for line in out_lines[:40]:
            print(line)
    else:
        print(f"  [No section found for {upper_model} in inferential_results.txt]")
        print(f"  Manual lookup needed.")

print(f"\n{'='*70}")
print("END OF REPORT")
print(f"{'='*70}\n")
