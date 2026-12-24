"""Are honest Dijkstra solutions flagged, and are disguised copies still caught?
Needs pipeline.py, make_pairs.py, harden.py and data_dijkstra/ in this folder."""
import itertools, pathlib, random
from pipeline import fragments, jaccard, COHORT
from make_pairs import load, rename_copy, reorder_copy
from harden import harden

random.seed(0)
for folder in sorted(pathlib.Path("data_dijkstra").iterdir()):
    srcs = [s for s in map(load, sorted(folder.glob("*.py"))) if s]
    if len(srcs) < 5:
        continue
    random.shuffle(srcs)
    reference, students = srcs[0], srcs[1:41]      # reference = teacher's solution
    F = [set(fragments(s)) for s in students]
    copies = [set(fragments(harden(reorder_copy(rename_copy(s)), seed=i)))
              for i, s in enumerate(students)]
    classwide = {h for h in set().union(*F) if sum(h in f for f in F) / len(F) >= COHORT}
    ref = set(fragments(reference))

    print(f"\n{folder.name}: {len(students)} students, {len(classwide)} class-wide statements")
    honest = list(itertools.combinations(F, 2))
    for name, K, t in [("screener only", set(), 0.39),
                       ("cohort removal", classwide, 0.34),
                       ("reference removal", ref, 0.34)]:
        flagged = lambda a, b: jaccard(a, b) >= 0.39 and jaccard(a - K, b - K) >= t
        fp = sum(flagged(a, b) for a, b in honest)
        tp = sum(flagged(a, c) for a, c in zip(F, copies))
        print(f"  {name:18s} honest flagged {fp}/{len(honest)} ({fp / len(honest):.1%})"
              f"   copies caught {tp}/{len(copies)} ({tp / len(copies):.1%})")
