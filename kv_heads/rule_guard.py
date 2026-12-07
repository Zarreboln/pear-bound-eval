"""Static check of a generated rule file before it is executed anywhere (it is imported by eval_rule.py on a GPU node).

A rule may only define pure functions of tensors: imports of torch and math only; module level = docstring,
`import`, constant assignments (e.g. TEXT_WINDOW = 2) and function definitions; no access to files, processes,
the network, interpreter internals or dynamic code. Anything else rejects the file.

    rule_guard.py RULE.py [RULE.py ...]       exit 1 if any is rejected; prints the reason per file
"""
import ast
import sys

ALLOWED_IMPORTS = {"torch", "math"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals",
                "vars", "input", "breakpoint", "help", "memoryview", "exit", "quit", "print", "type", "object",
                "super", "classmethod", "staticmethod", "property", "os", "sys", "subprocess", "importlib", "builtins"}
# torch namespaces that reach files, processes, the network, compiled extensions or other devices
BANNED_TORCH = {"load", "save", "hub", "utils", "ops", "classes", "library", "jit", "compile", "cuda", "distributed",
                "multiprocessing", "backends", "package", "export", "onnx", "profiler", "serialization", "storage",
                "from_file", "set_default_device", "set_default_dtype", "manual_seed", "seed", "use_deterministic_algorithms",
                "set_num_threads", "fx", "func", "autograd", "testing", "overrides", "monitor", "mps", "xpu", "cpu"}
NODES_OK = (ast.Module, ast.Expr, ast.Constant, ast.Import, ast.ImportFrom, ast.alias, ast.Assign, ast.AugAssign,
            ast.AnnAssign, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.If, ast.IfExp, ast.For, ast.comprehension,
            ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.SetComp, ast.Name, ast.Load, ast.Store, ast.Del,
            ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.Dict, ast.Set, ast.Call, ast.keyword,
            ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
            ast.Mod, ast.Pow, ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert, ast.Not, ast.USub, ast.UAdd, ast.And,
            ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn,
            ast.LShift, ast.RShift, ast.MatMult, ast.Pass, ast.Break, ast.Continue, ast.Starred, ast.JoinedStr,
            ast.FormattedValue, ast.Assert, ast.Lambda)


def check_source(src):
    """None if the source is allowed, else the reason"""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return f"syntax error: {e}"
    for node in tree.body:
        if not isinstance(node, (ast.Expr, ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.FunctionDef)):
            return f"line {node.lineno}: module-level {type(node).__name__} not allowed"
        if isinstance(node, ast.Expr) and not isinstance(node.value, ast.Constant):
            return f"line {node.lineno}: module-level expressions not allowed (only a docstring)"
    torch_alias = {"torch"}
    for node in ast.walk(tree):
        if not isinstance(node, NODES_OK):
            return f"line {getattr(node, 'lineno', '?')}: {type(node).__name__} not allowed"
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS or "." in a.name:
                    return f"line {node.lineno}: import {a.name} not allowed"
                if a.name == "torch" and a.asname:
                    torch_alias.add(a.asname)
        if isinstance(node, ast.ImportFrom):
            return f"line {node.lineno}: 'from ... import' not allowed (use torch.xxx)"
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            return f"line {node.lineno}: decorators not allowed"
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"line {node.lineno}: name {node.id} not allowed"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return f"line {node.lineno}: name {node.id} not allowed"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return f"line {node.lineno}: attribute .{node.attr} not allowed"
            if isinstance(node.value, ast.Name) and node.value.id in torch_alias and node.attr in BANNED_TORCH:
                return f"line {node.lineno}: torch.{node.attr} not allowed"
            if node.attr in {"tofile", "numpy", "tolist_file", "save", "load", "cuda", "to_file", "share_memory_",
                             "storage", "untyped_storage", "data_ptr", "register_hook", "backward"}:
                return f"line {node.lineno}: .{node.attr} not allowed"
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            return f"line {node.lineno}: bytes literals not allowed"
    return None


def main():
    bad = 0
    for p in sys.argv[1:]:
        why = check_source(open(p).read())
        print(f"{p}: {'OK' if why is None else 'REJECTED: ' + why}")
        bad += why is not None
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
