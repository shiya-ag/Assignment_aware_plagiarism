import ast, re
from pathlib import Path
import pandas as pd

df = pd.concat(pd.read_csv(f) for f in ["gcj2018.csv", "gcj2019.csv"])
df = df[df["file"].str.lower().str.endswith(".py", na=False)]
df = df.dropna(subset=["flines"])

def parses(src):
    try:
        ast.parse(src)
        return True
    except (SyntaxError, ValueError):   # drops most Python 2 code
        return False

df = df[df["flines"].map(parses)]
df = df.drop_duplicates(["year", "round", "task", "username"], keep="last")

clean = lambda s: re.sub(r"\W+", "_", str(s))

for (year, rnd, task), group in df.groupby(["year", "round", "task"]):
    if len(group) < 8:
        continue
    group = group.sample(min(len(group), 30), random_state=42)
    folder = Path("data") / clean(f"{year}_{rnd}_{task}")
    folder.mkdir(parents=True, exist_ok=True)
    for row in group.itertuples():
        (folder / f"{clean(row.username)}.py").write_text(row.flines, encoding="utf-8")

print(len(df), "usable solutions")