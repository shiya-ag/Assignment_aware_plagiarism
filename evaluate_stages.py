"""Ablation of Stages 1-4 on pairs.csv. Needs pipeline.py and data_codenet/ beside it.
Each problem folder is treated as one class."""
import pathlib, re, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from pipeline import fragments, jaccard, COHORT, V_LOW, V_HIGH

warnings.filterwarnings("ignore", category=SyntaxWarning)
DATA = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data_codenet")
cache = {}

def frags(src):
    if src not in cache:
        fixed = re.sub(r"\\\n(?:[ \t]*\n)+", r"\\\n", src)
        try:
            cache[src] = fragments(fixed)
        except (SyntaxError, ValueError):
            cache[src] = {}
    return cache[src]

def cohort_share(problem):
    """Share of the class (original solutions only) that has each fragment."""
    fs = [frags(p.read_text(encoding="utf-8")) for p in (DATA / problem).glob("*.py")]
    fs = [f for f in fs if f]
    if not fs:
        sys.exit(f"No solutions found in {DATA / problem}")
    count = {}
    for f in fs:
        for h in f:
            count[h] = count.get(h, 0) + 1
    return {h: c / len(fs) for h, c in count.items()}

VARIANTS = ["1 screener only", "2 + cohort removal", "3 complexity only", "4 full (cohort + complexity)"]

def score(a, b, share, variant):
    fa, fb = frags(a), frags(b)
    A, B = set(fa), set(fb)
    shared = A & B
    classwide = {h for h in shared if share.get(h, 0) >= COHORT}
    if variant == VARIANTS[0]:
        K = set()
    elif variant == VARIANTS[1]:
        K = classwide
    elif variant == VARIANTS[2]:
        K = {h for h in shared if fa[h] <= V_LOW}
    else:
        K = {h for h in classwide if fa[h] <= V_LOW}
    S, S2 = jaccard(A, B), jaccard(A - K, B - K)
    path_a = variant == VARIANTS[3] and any(fa[h] > V_HIGH for h in classwide)
    return S, S2, path_a

df = pd.read_csv("pairs.csv")
tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=int(sys.argv[2]) if len(sys.argv) > 2 else 0).split(df, groups=df["problem"]))
shares = {p: cohort_share(p) for p in df["problem"].unique()}
grid = np.arange(0.05, 1.0, 0.01)

def flags(S, S2, path_a, t):
    # screen on S, then flag if S' is still high, or directly on Path A
    return ((S >= t) & ((S2 >= t) | path_a)).astype(int)

def prf(y, pred):
    return precision_recall_fscore_support(y, pred, average="binary", zero_division=0)[:3]

for v in VARIANTS:
    vals = [score(a, b, shares[p], v) for a, b, p in zip(df.code_a, df.code_b, df.problem)]
    S, S2, path_a = (np.array(x) for x in zip(*vals))
    hard_tr = tr[df.kind.values[tr] == "hard_negative"]
    ok = [t for t in grid
          if flags(S[hard_tr], S2[hard_tr], path_a[hard_tr], t).mean() <= 0.01]
    best = min(ok) if ok else grid[-1]
    pred = flags(S[te], S2[te], path_a[te], best)
    p, r, f = prf(df.label.values[te], pred)
    fpr = pred[df.kind.values[te] == "hard_negative"].mean()
    print(f"{v:30s} t={best:.2f} FPR_hard={fpr:.4f} precision={p:.4f} recall={r:.4f} F1={f:.4f}")
    pos = te[df.kind.values[te] == "positive"]
    hard = te[df.kind.values[te] == "hard_negative"]
    for cap in [0.005, 0.01, 0.02]:
        recalls = [flags(S[pos], S2[pos], path_a[pos], t).mean() for t in grid
                   if flags(S[hard], S2[hard], path_a[hard], t).mean() <= cap]
        print(f"    at most {cap:.1%} false positives: recall={max(recalls, default=0):.4f}")

low = high = 0
for a, b, p in zip(df.code_a, df.code_b, df.problem):
    fa, fb = frags(a), frags(b)
    v = [fa[h] for h in set(fa) & set(fb) if shares[p].get(h, 0) >= COHORT]
    low += any(x > V_LOW for x in v)
    high += any(x > V_HIGH for x in v)
print(f"Pairs sharing class-wide code with V>{V_LOW}: {low}, with V>{V_HIGH}: {high}, of {len(df)}")