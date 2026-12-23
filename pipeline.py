"""Stages 2-4 of the framework (no GPU needed): cohort check, AST complexity,
boilerplate removal and recalculated similarity.  Python submissions only."""
import ast, builtins, hashlib, itertools

COHORT = 0.70   # a fragment is "class-wide" if this share of students has it
V_LOW  = 2      # cyclomatic complexity at or below this = simple boilerplate
V_HIGH = 5      # above this = complex shared code (Path A)
SCREEN = 0.50   # similarity at or above this = suspicious

class Normalise(ast.NodeTransformer):
    """Rename every identifier so that renaming a variable changes nothing."""
    def visit_Name(self, n):
        if n.id in dir(builtins): return n          # keep print, range, sum ...
        return ast.copy_location(ast.Name(id="_", ctx=n.ctx), n)
    def visit_arg(self, n):   n.arg = "_"; return n
    def visit_FunctionDef(self, n): n.name = "_"; self.generic_visit(n); return n

def complexity(node):
    """V = decision points + 1, which equals E - N + 2P for structured code."""
    v = 1
    for n in ast.walk(node):
        if isinstance(n, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.IfExp, ast.ExceptHandler)): v += 1
        elif isinstance(n, ast.BoolOp):       v += len(n.values) - 1
        elif isinstance(n, ast.comprehension): v += 1 + len(n.ifs)
    return v

def fragments(src):
    """Every statement (nested ones too) -> {hash: complexity V}."""
    tree = Normalise().visit(ast.parse(src))
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.stmt):
            h = hashlib.md5(ast.dump(n).encode()).hexdigest()[:12]
            out[h] = complexity(n)
    return out

def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0

def analyse_class(sources):
    """sources: {student: code}.  Returns per-student fragments and cohort share."""
    frags = {s: fragments(c) for s, c in sources.items()}
    share = {}
    for f in frags.values():
        for h in f: share[h] = share.get(h, 0) + 1
    n = len(frags)
    return frags, {h: c / n for h, c in share.items()}

def check_pair(a, b, frags, share):
    A, B = set(frags[a]), set(frags[b])
    S = jaccard(A, B)
    if S < SCREEN:
        return dict(pair=(a, b), S=S, S2=S, action="report score (low overlap)")
    shared = A & B
    classwide = {h for h in shared if share[h] >= COHORT}
    if any(frags[a][h] > V_HIGH for h in classwide):
        return dict(pair=(a, b), S=S, S2=S, action="FLAG: complex class-wide code (Path A)")
    K = {h for h in classwide if frags[a][h] <= V_LOW}          # simple boilerplate
    S2 = jaccard(A - K, B - K)
    action = "FLAG: still similar on unique code" if S2 >= SCREEN else "not flagged (boilerplate)"
    return dict(pair=(a, b), S=S, S2=S2, action=action, removed=len(K))

def check_all(sources):
    frags, share = analyse_class(sources)
    return [check_pair(a, b, frags, share) for a, b in itertools.combinations(sources, 2)]

if __name__ == "__main__":
    READ = "n = int(input())\nxs = []\nfor i in range(n):\n    xs.append(int(input()))\n"
    SORT = ("for i in range(len(xs)):\n    for j in range(len(xs) - 1 - i):\n"
            "        if xs[j] > xs[j + 1]:\n            xs[j], xs[j + 1] = xs[j + 1], xs[j]\n")
    demo = {
     "s1": READ + "print(sum(xs))\nprint(max(xs))\n",
     "s2": READ.replace("xs", "nums") + "t = 0\nfor x in nums:\n    t += x\nprint(t)\nprint(max(nums))\n",
     "s3": READ.replace("xs", "a") + "print(sum(a))\nm = a[0]\nfor v in a:\n    if v > m:\n        m = v\nprint(m)\n",
     "s4": READ + "print(sum([x for x in xs]))\nprint(sorted(xs)[-1])\n",
     "s5": READ + "i = 0\ns = 0\nwhile i < n:\n    s += xs[i]\n    i += 1\nprint(s)\nprint(max(xs))\n",
     "s6": READ + "xs.sort()\nprint(sum(xs))\nprint(xs[-1])\n",
     "s7": READ + SORT + "print(sum(xs))\nprint(xs[-1])\n",             # s7 and s8 share
     "s8": READ.replace("xs", "arr") + SORT.replace("xs", "arr") + "print(sum(arr))\nprint(arr[-1])\n",  # a complex block
    }
    for r in check_all(demo):
        if r["pair"] in {("s1","s2"),("s1","s3"),("s4","s5"),("s7","s8"),("s1","s7")}:
            print(f'{r["pair"][0]}-{r["pair"][1]}  S={r["S"]:.2f}  S\'={r["S2"]:.2f}  {r["action"]}')
