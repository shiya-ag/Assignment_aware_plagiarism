import ast, random

class Harden(ast.NodeTransformer):
    def __init__(self):
        self.n = 0

    def visit_For(self, node):          # for -> while
        self.generic_visit(node)
        if node.orelse:
            return node
        self.n += 1
        it = f"_it{self.n}"
        assign, loop = ast.parse(
            f"{it} = iter(None)\nwhile True:\n    try:\n        _x = next({it})\n"
            "    except StopIteration:\n        break").body
        assign.value.args = [node.iter]
        loop.body[0].body[0].targets = [node.target]
        loop.body += node.body
        return [assign, loop]

    def visit_If(self, node):           # swap if/else branches
        self.generic_visit(node)
        if node.orelse:
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
            node.body, node.orelse = node.orelse, node.body
        return node

def harden(src, seed=0):
    rng = random.Random(seed)
    tree = Harden().visit(ast.parse(src))
    blocks = [tree] + [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    for i, block in enumerate(blocks):  # add unused lines
        start = next((k for k, s in enumerate(block.body) if not isinstance(
            s, (ast.Import, ast.ImportFrom, ast.Expr))), len(block.body))
        line = ast.parse(f"_unused{i} = {rng.randint(0, 99)}").body[0]
        block.body.insert(rng.randint(start, len(block.body)), line)
    return ast.unparse(ast.fix_missing_locations(tree))