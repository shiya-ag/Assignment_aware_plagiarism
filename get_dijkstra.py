"""Run in Colab (CPU) after downloading Project_CodeNet.tar.gz."""
import pathlib, shutil, subprocess
import pandas as pd

tar = "Project_CodeNet.tar.gz"
subprocess.run(["tar", "-xzf", tar, "--wildcards", "Project_CodeNet/metadata/*"], check=True)
root = pathlib.Path("Project_CodeNet")
p = pd.read_csv(root / "metadata/problem_list.csv")
p = p[(p.dataset == "AIZU") & p["name"].str.contains("single source shortest", case=False, na=False)]
print(p[["id", "name"]].to_string(index=False))
if p.empty:
    raise SystemExit("No matching problem found")

subs = {}
for pid in p.id:
    m = pd.read_csv(root / f"metadata/{pid}.csv")
    subs[pid] = m[(m.language == "Python") & (m.status == "Accepted")].drop_duplicates("user_id")
files = [f"Project_CodeNet/data/{pid}/Python/{s}.py" for pid, m in subs.items() for s in m.submission_id]
pathlib.Path("dj_files.txt").write_text("\n".join(files) + "\n")
subprocess.run(["tar", "-xzf", tar, "-T", "dj_files.txt"], check=True)

for pid, m in subs.items():
    out = pathlib.Path("data_dijkstra") / pid
    n = 0
    for r in m.itertuples():
        code = (root / f"data/{pid}/Python/{r.submission_id}.py").read_text(errors="ignore")
        if "heapq" in code or "PriorityQueue" in code:      # likely Dijkstra
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{r.user_id}.py").write_text(code.replace("\r\n", "\n"), encoding="utf-8")
            n += 1
    print(pid, n, "solutions saved")
shutil.make_archive("data_dijkstra", "zip", ".", "data_dijkstra")
