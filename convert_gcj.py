import ast, re
from pathlib import Path
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)

df = pd.concat(
    pd.read_csv(f, low_memory=False, dtype={"round": str})
    for f in ["gcj2018.csv", "gcj2019.csv"]
)
print("Rows loaded:", len(df))

ext = df["file"].astype(str).str.strip().str.rsplit(".", n=1).str[-1].str.lower()
print(ext.value_counts().head(25).to_string())
is_py = ext.str.match(r"(py|pypy)")
print("Python rows:", is_py.sum())

if not is_py.any():
    print(df[["file", "full_path"]].head(20).to_string())
    raise SystemExit("No .py files found")

df = df[is_py].dropna(subset=["flines"])

def parses(src):
    try:
        ast.parse(src)
        return True
    except (SyntaxError, ValueError):
        return False

df = df[df["flines"].map(parses).astype(bool)]
print("Rows that parse:", len(df))

if df.empty:
    raise SystemExit("No solutions parsed")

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