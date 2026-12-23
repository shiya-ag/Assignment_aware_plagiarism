"""Build pairs.csv for Stage 0.  Folder layout:  data/<problem_id>/<student>.py
positive = a solution and a transformed copy of it
hard_negative = two different students' solutions to the SAME problem
standard_negative = solutions to DIFFERENT problems"""
import ast, builtins, csv, itertools, pathlib, random, sys

class Rename(ast.NodeTransformer):
    def __init__(self): self.m = {}
    def new(self, n): return self.m.setdefault(n, f"v{len(self.m)}")
    def visit_Name(self, n):
        if n.id not in dir(builtins): n.id = self.new(n.id)
        return n
    def visit_arg(self, n): n.arg = self.new(n.arg); return n
    def visit_FunctionDef(self, n): n.name = self.new(n.name); self.generic_visit(n); return n

def rename_copy(src): return ast.unparse(Rename().visit(ast.parse(src)))

def reorder_copy(src):
    """Swap the first two neighbouring assignments that do not touch the same names."""
    names = lambda n: {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}
    t = ast.parse(src); b = t.body
    for i in range(len(b) - 1):
        if isinstance(b[i], ast.Assign) and isinstance(b[i + 1], ast.Assign) and not names(b[i]) & names(b[i + 1]):
            b[i], b[i + 1] = b[i + 1], b[i]; break
    return ast.unparse(t)

def build(root, hard_per_problem=200, seed=0):
    random.seed(seed); rows = []; probs = {}
    for p in sorted(pathlib.Path(root).iterdir()):
        if p.is_dir(): probs[p.name] = [f.read_text() for f in sorted(p.glob("*.py"))]
    for pid, srcs in probs.items():
        for s in srcs:
            try: c = rename_copy(s); rows += [(s, c, 1, "positive", pid), (s, reorder_copy(c), 1, "positive", pid)]
            except SyntaxError: continue
        pairs = [(i, j) for i, j in itertools.combinations(range(len(srcs)), 2) if srcs[i] != srcs[j]]
        random.shuffle(pairs)
        rows += [(srcs[i], srcs[j], 0, "hard_negative", pid) for i, j in pairs[:hard_per_problem]]
    ids = list(probs)
    for _ in range(len(rows) // 3):
        p, q = random.sample(ids, 2)
        rows.append((random.choice(probs[p]), random.choice(probs[q]), 0, "standard_negative", p))
    return rows

if __name__ == "__main__":
    rows = build(sys.argv[1] if len(sys.argv) > 1 else "data")
    with open("pairs.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["code_a", "code_b", "label", "kind", "problem"]); w.writerows(rows)
    print(len(rows), "pairs written")
