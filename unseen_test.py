"""Unseen-disguise test. Run in Colab (GPU) with pipeline.py uploaded and Drive mounted."""
import ast, re, warnings
import numpy as np, pandas as pd, torch
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pipeline import fragments, jaccard

warnings.filterwarnings("ignore", category=SyntaxWarning)
DRIVE = "/content/drive/MyDrive/"

class Unseen(ast.NodeTransformer):
    """Disguises that were NOT used in training."""
    def visit_AugAssign(self, n):        # x += 1  ->  x = x + 1
        if isinstance(n.target, ast.Name) and isinstance(n.value, ast.Constant) \
                and type(n.value.value) in (int, float):
            return ast.Assign(targets=[n.target], value=ast.BinOp(
                left=ast.Name(id=n.target.id, ctx=ast.Load()), op=n.op, right=n.value))
        return n

    def visit_Compare(self, n):          # a < b  ->  b > a
        self.generic_visit(n)
        swap = {ast.Lt: ast.Gt, ast.Gt: ast.Lt, ast.LtE: ast.GtE, ast.GtE: ast.LtE}
        if len(n.ops) == 1 and type(n.ops[0]) in swap:
            n.left, n.comparators = n.comparators[0], [n.left]
            n.ops = [swap[type(n.ops[0])]()]
        return n

def unseen(src):                         # also moves the program into a function
    tree = Unseen().visit(ast.parse(src))
    imports = [s for s in tree.body if isinstance(s, (ast.Import, ast.ImportFrom))]
    rest = [s for s in tree.body if s not in imports]
    if rest and not any(isinstance(n, ast.Global) for n in ast.walk(tree)):
        func, call = ast.parse("def _solve():\n    pass\n_solve()").body
        func.body = rest
        tree.body = imports + [func, call]
    return ast.unparse(ast.fix_missing_locations(tree))

def ast_score(a, b):
    try:
        return jaccard(set(fragments(a)), set(fragments(b)))
    except (SyntaxError, ValueError):
        return 0.0

if __name__ == "__main__":
    df = pd.read_csv(DRIVE + "pairs_fixed.csv")
    _, te = next(GroupShuffleSplit(test_size=0.2, random_state=0).split(df, groups=df.problem))
    test = df.iloc[te]
    originals = test[test.kind == "positive"].code_a.drop_duplicates().tolist()
    hard = test[test.kind == "hard_negative"]

    # the unseen disguise is applied to BOTH classes
    a = originals + hard.code_a.tolist()
    b = [unseen(s) for s in originals] + [unseen(s) for s in hard.code_b]
    y = np.array([1] * len(originals) + [0] * len(hard))

    tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    model = AutoModelForSequenceClassification.from_pretrained(
        DRIVE + "codebert-hardneg-fixed").cuda().eval()
    p = []
    for i in range(0, len(a), 32):
        x = tok(a[i:i+32], b[i:i+32], truncation=True, max_length=512,
                padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            p += model(**x).logits.softmax(-1)[:, 1].tolist()

    print("copies:", y.sum(), " honest pairs:", (y == 0).sum())
    for name, s in [("CodeBERT", np.array(p)), ("AST Jaccard", np.array(list(map(ast_score, a, b))))]:
        for cap in [0.005, 0.01, 0.02]:
            t = np.sort(s[y == 0])[::-1][int(cap * (y == 0).sum())]
            print(f"{name:12s} at most {cap:.1%} false positives: recall={(s[y == 1] > t).mean():.4f}")
