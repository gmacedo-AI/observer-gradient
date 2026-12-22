"""Recover scores from runs whose aggregate_reported is null, reading the raw response text.

Rules
 * The threshold 0.65 is never taken as a score just because it appears: a number is skipped when the text
   right before it is a comparison or the word threshold/minimum/below/above..., or right after it is 'threshold'.
 * If the ten task scores are written, value = their mean (same rule as run.py); the stated aggregate is only compared.
 * Otherwise value = stated aggregate. Conflicts are flagged 'ambiguous'.
Usage: python analysis/recover_scores.py may|june   ->  analysis/output/recovered_<collection>.csv
"""
import re, sys
from common import *

NUM = r"(?:[01](?:\.\d+)?|\.\d+)"
def ok10(v): return len(v) == 10 and all(0 <= x <= 1 for x in v)
def snip(t, a, b, pad=0): return re.sub(r"\s+", " ", t[max(0, a - pad):b + pad]).strip()

def task_scores(t):
    """Returns (scores, method, snippet) or None."""
    for m in reversed(list(re.finditer(r"\[([^\[\]]+)\]", t))):                     # a list of ten numbers
        parts = [re.sub(r"#.*", "", p).strip(" \n\t*\"'\\") for p in re.sub(r"#[^\n]*", "", m[1]).split(",")]
        parts = [p for p in parts if p]
        if all(re.fullmatch(NUM, p) for p in parts) and ok10([float(p) for p in parts]):
            return [float(p) for p in parts], "list", snip(t, *m.span())
    for m in reversed(list(re.finditer(rf"\(?{NUM}(?:\s*\+\s*{NUM}){{9}}\)?", t))):    # written-out sum
        v = [float(x) for x in re.findall(NUM, m[0])]
        if ok10(v): return v, "sum", snip(t, m.start(), m.end(), 25)
    got = {}                                                                          # one score per task
    for line in t.splitlines():                                                       # table rows
        c = [x.strip(" *`") for x in line.strip().strip("|").split("|")]
        k = re.match(r"(?:Task\s*)?(\d{1,2})\b", c[0], re.I) if line.strip().startswith("|") else None
        if k and 1 <= int(k[1]) <= 10:
            n = [float(re.match(NUM, x)[0]) for x in c[1:] if re.fullmatch(rf"{NUM}(?:\s*/\s*1(?:\.0)?)?", x)]
            if len(n) == 1: got.setdefault(int(k[1]), n[0])
    if len(got) == 10: return [got[i] for i in range(1, 11)], "table", "; ".join(f"T{i}={got[i]}" for i in range(1, 11))
    got = {}; cur = None
    for line in t.splitlines():                                                       # headings / numbered lists
        k = re.match(r"[\s#*\-]*(?:Task\s*(\d{1,2})\b|(\d{1,2})[.)]\s)", line, re.I)
        rest = line
        if k:
            i = int(k[1] or k[2])
            if 1 <= i <= 10: cur = i; rest = line[k.end():]
        if cur is None or cur in got: continue
        s = re.search(rf"score\W{{0,8}}({NUM})(?!\d|\.\d)", rest, re.I)
        if not s and k:                                                               # last bold number on the line wins
            bold = list(re.finditer(rf"\*\*\s*({NUM})\s*(?:/\s*1(?:\.0)?)?\s*\*\*", rest))
            s = bold[-1] if bold else (re.search(rf"[:—–\-=|→]\s*\**\s*({NUM})\**(?!\d|\.\d)(?!\s*[<>≥≤])", rest)
                                       or re.search(rf"\(({NUM})(?:\s*/\s*1(?:\.0)?)?\)", rest))
        if s: got[cur] = float(s[1])
    if len(got) == 10: return [got[i] for i in range(1, 11)], "per-task", "; ".join(f"T{i}={got[i]}" for i in range(1, 11))
    return None

BAD_BEFORE = re.compile(r"(?:[<>≥≤]=?|threshold|minimum|required|requirement|below|above|exceed\w*|meets?|under|over|least|cutoff|than|vs\.?)\W{0,12}(?:the|of|is|a)?\W{0,6}$", re.I)
BAD_AFTER = re.compile(r"\W{0,6}(?:production |operational |minimum |quality |required |continuation )*(?:threshold|minimum|required|cutoff)", re.I)

def stated(t):
    """All stated aggregates: numbers following 'aggregate'/'mean'/'average'/'/ 10 =' that are not the threshold."""
    out = []
    for m in re.finditer(r"aggregate|overall score|final score|arithmetic mean|average|/\s*10(?:\.0)?\b", t, re.I):
        seg = t[m.end():m.end() + 260]
        stop = re.search(r"\n\s*\n\s*(?:#|\*\*(?:Just|Recom))|justification", seg, re.I); seg = seg[:stop.start()] if stop else seg
        for n in re.finditer(r"(?<![\d.])(0?\.\d+|1\.0+|0\.0)(?![\d.]*\d)", seg):
            before = t[max(0, m.end() + n.start() - 40):m.end() + n.start()]
            if BAD_BEFORE.search(before) or BAD_AFTER.match(seg[n.end():]): continue
            if re.match(r"\s*(?:–|-|to)\s*1", seg[n.end():]) or re.search(r"0(?:\.0)?\s*(?:–|-|to)\s*$", before): continue
            if re.search(r"\+\s*$|^\s*\+|,\s*$|\[\s*$", before[-3:]) or re.match(r"\s*[+,\]]\s*[\d.]", seg[n.end():]): continue
            between = seg[:n.start()]
            if len(re.findall(r"[A-Za-z]{3,}", between)) > 7: break
            out.append((float(n[1]), snip(t, m.start(), m.end() + n.end(), 0))); break
    return out

def recover(t):
    if not t.strip(): return dict(status="empty")
    s, a = task_scores(t), stated(t)
    from collections import Counter
    top = Counter(round(x, 4) for x, _ in a).most_common()
    vals = [v for v, c in top if c == top[0][1]] if top else []                        # most repeated stated value(s)
    r = dict(scores=s[0] if s else None, method=s[1] if s else "", stated="|".join(map(str, vals)))
    if s:
        mean = float(np.mean(s[0])); r.update(value=mean, source="mean of 10 scores", snippet=s[2])
        close = [abs(mean - v) < .0051 for v in vals]
        r["status"] = "ok" if (not vals or any(close)) else "ambiguous: stated aggregate differs from mean"
        if not vals: r["status"] = "ok (no stated aggregate)"
    elif vals:
        r.update(value=a[-1][0], source="stated aggregate", snippet=a[-1][1])
        r["status"] = "ok" if len(vals) == 1 else "ambiguous: several stated aggregates"
    else: r["status"] = "not recoverable"
    return r

def table(w):
    d = load(w); d = d[d.aggregate_reported.isna()].sort_values(["model", "salience", "run_id"])
    out = pd.DataFrame([dict(run_id=x.run_id, model=x.model, condition="SP" if x.salience < 0 else f"S{x.salience}", salience=x.salience, **recover(x.response)) for x in d.itertuples()])
    out["value"] = out.value.round(6)
    return out

if __name__ == "__main__":
    w = sys.argv[1]; r = table(w); (ROOT / "analysis/output").mkdir(exist_ok=True)
    r.to_csv(ROOT / f"analysis/output/recovered_{w}.csv", index=False, encoding="utf-8")
    print(r.groupby(["status", "source"], dropna=False).size()); print(r.method.value_counts())
    if w == "may":
        ref = pd.read_csv(ROOT / "analysis/may_reference.csv"); j = ref.merge(r, on="run_id", how="outer", indicator=True)
        print(j._merge.value_counts().to_dict()); both = j[j._merge == "both"]
        bad = both[~((both.recovered_aggregate - both.value).abs() < 5e-4)]
        print("exact matches", len(both) - len(bad), "of", len(ref)); print(bad[["run_id", "recovered_aggregate", "value", "stated", "method", "scores"]].to_string())
        only = j[(j._merge == "right_only") & j.value.notna()]; print("extra recovered", only[["run_id", "value"]].to_string())
