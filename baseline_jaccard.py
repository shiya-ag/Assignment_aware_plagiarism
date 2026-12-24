import warnings
import numpy as np, pandas as pd
import re
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from pipeline import fragments


warnings.filterwarnings("ignore", category=SyntaxWarning)

df = pd.read_csv("pairs.csv")
tr_i, te_i = next(GroupShuffleSplit(test_size=0.2, random_state=0).split(df, groups=df["problem"]))

cache = {}
failed = set()

def frags(src):
    if src not in cache:
        # remove blank lines that follow a "\" line continuation
        fixed = re.sub(r"\\\n(?:[ \t]*\n)+", r"\\\n", src)
        try:
            cache[src] = set(fragments(fixed))
        except SyntaxError:
            failed.add(src)
            cache[src] = set()
    return cache[src]

def jaccard(a, b):
    x, y = frags(a), frags(b)
    return len(x & y) / len(x | y) if x | y else 0.0

df["S"] = [jaccard(a, b) for a, b in zip(df.code_a, df.code_b)]
train, test = df.iloc[tr_i], df.iloc[te_i]

def report(name, t):
    pred = (test.S >= t).astype(int)
    p, r, f, _ = precision_recall_fscore_support(test.label, pred, average="binary", zero_division=0)
    fpr = pred[test.kind == "hard_negative"].mean()
    print(f"{name} t={t:.2f} FPR_hard={fpr:.5f} precision={p:.4f} recall={r:.4f} F1={f:.4f}")

# threshold is chosen on training problems only
grid = np.arange(0.05, 1.0, 0.05)
best = max(grid, key=lambda t: precision_recall_fscore_support(
    train.label, train.S >= t, average="binary", zero_division=0)[2])

report("fixed", 0.50)
report("tuned", best)

print("Programs that could not be parsed:", len(failed))