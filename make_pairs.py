"""Build pairs.csv (harder copies) or pairs_simple.csv:  python make_pairs.py data [simple]"""
import ast, builtins, csv, itertools, pathlib, random, re, sys, warnings
from harden import harden

warnings.filterwarnings("ignore", category=SyntaxWarning)

def rename_copy(src):
    """Rename only names that the program itself defines."""
    tree = ast.parse(src)
    defined, keep = set(), set(dir(builtins))
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store): defined.add(n.id)
        elif isinstance(n, ast.arg): defined.add(n.arg)
        elif isinstance(n, ast.FunctionDef): defined.add(n.name)
        elif isinstance(n, ast.alias): keep.add((n.asname or n.name).split(".")[0])
        elif isinstance(n, ast.keyword) and n.arg: keep.add(n.arg)
        elif isinstance(n, (ast.Global, ast.Nonlocal)): keep.update(n.names)
        if isinstance(n, ast.ClassDef):
            for s in n.body:
                if isinstance(s, ast.FunctionDef): keep.add(s.name)
                keep.update(x.id for x in ast.walk(s) if isinstance(x, ast.Name))
    m = {name: f"var_{i}" for i, name in enumerate(sorted(defined - keep))}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name): n.id = m.get(n.id, n.id)
        elif isinstance(n, ast.arg): n.arg = m.get(n.arg, n.arg)
        elif isinstance(n, ast.FunctionDef): n.name = m.get(n.name, n.name)
    return ast.unparse(tree)

def reorder_copy(src):
    """Swap two neighbouring independent assignments that call no functions."""
    names = lambda n: {x.id for x in ast.walk(n) if isinstance(x, ast.Name)}
    safe = lambda n: isinstance(n, ast.Assign) and not any(isinstance(x, ast.Call) for x in ast.walk(n))
    t = ast.parse(src); b = t.body
    for i in range(len(b) - 1):
        if safe(b[i]) and safe(b[i + 1]) and not names(b[i]) & names(b[i + 1]):
            b[i], b[i + 1] = b[i + 1], b[i]; break
    return ast.unparse(t)

def load(path):
    src = path.read_text(encoding="utf-8")
    src = re.sub(r"\\\n(?:[ \t]*\n)+", r"\\\n", src)   # fix broken "\" lines
    try:
        return ast.unparse(ast.parse(src))              # same formatting for all
    except (SyntaxError, ValueError):
        return None

def maybe_disguise(code, simple):
    if random.random() > 0.8:
        return code
    code = rename_copy(code)
    if random.random() < 0.5:
        code = reorder_copy(code)
    return code if simple else harden(code, seed=random.randrange(10**6))

def build(root, simple=False, hard_per_problem=200, seed=0):
    random.seed(seed); rows = []; probs = {}
    for p in sorted(pathlib.Path(root).iterdir()):
        if p.is_dir():
            srcs = [s for s in map(load, sorted(p.glob("*.py"))) if s]
            if len(srcs) >= 2: probs[p.name] = srcs
    for pid, srcs in probs.items():
        rows += [(s, maybe_disguise(s, simple), 1, "positive", pid) for s in srcs for _ in range(2)]
        pairs = [(i, j) for i, j in itertools.combinations(range(len(srcs)), 2) if srcs[i] != srcs[j]]
        random.shuffle(pairs)
        rows += [(srcs[i], maybe_disguise(srcs[j], simple), 0, "hard_negative", pid)
                 for i, j in pairs[:hard_per_problem]]
    ids = list(probs)
    for _ in range(len(rows) // 3):
        p, q = random.sample(ids, 2)
        rows.append((random.choice(probs[p]),
                     maybe_disguise(random.choice(probs[q]), simple), 0, "standard_negative", p))
    return rows

if __name__ == "__main__":
    simple = "simple" in sys.argv[2:]
    rows = build(sys.argv[1] if len(sys.argv) > 1 else "data", simple)
    out = "pairs_simple.csv" if simple else "pairs.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["code_a", "code_b", "label", "kind", "problem"]); w.writerows(rows)
    print(len(rows), "pairs written to", out)