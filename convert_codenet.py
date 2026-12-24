from pathlib import Path
import pandas as pd

root = Path("Project_CodeNet")
problems = pd.read_csv(root / "metadata" / "problem_list.csv")
made = 0

for pid in problems.loc[problems["dataset"] == "AIZU", "id"]:
    meta = root / "metadata" / f"{pid}.csv"
    if not meta.exists():
        continue
    m = pd.read_csv(meta)
    m = m[(m.language == "Python") & (m.status == "Accepted")]
    m = m.drop_duplicates("user_id")
    if len(m) < 30:
        continue
    codes = {}
    for r in m.sample(30, random_state=42).itertuples():
        f = root / "data" / pid / "Python" / f"{r.submission_id}.py"
        if f.exists():
            codes[r.user_id] = f.read_text(encoding="utf-8", errors="ignore")
    if not codes:
        continue
    lines = pd.Series([len(c.strip().splitlines()) for c in codes.values()])
    if not 8 <= lines.median() <= 40:     # skip trivial and long problems
        continue
    out = Path("data_codenet") / pid
    out.mkdir(parents=True, exist_ok=True)
    for user, code in codes.items():
        (out / f"{user}.py").write_text(code.replace("\r\n", "\n"), encoding="utf-8")
    made += 1
    if made == 40:
        break

print(made, "problems saved")