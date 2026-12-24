"""Refuse an agent solution that does more than a kernel needs, before it runs on a shared TPU pod.

The solution runs in the harness process, so this static scan is what keeps it from the clock, the
correctness check, files and other processes (the harness also fails a solution that replaced a jax,
numpy, time or harness function). Parses the file (comments do not count) and refuses:
- imports outside ALLOWED_MODULES, private module paths (`jax._src`) and star imports;
- the reflection and I/O builtins in BANNED_NAMES, as names anywhere, not only as calls;
- dunder names and attributes other than DUNDERS_OK, and private `x._y` attributes except on a method's
  self/cls;
- attribute assignment or deletion on an imported name, a direct alias of one (`b = jax`), or the
  result of a call (`type(x).f = ...`): no monkeypatching of jax, numpy or time;
- attributes in BANNED_ATTRS (host callbacks, which could replay cached answers; frame introspection;
  numpy file I/O), and `load` except on Pallas (`pltpu.load` reads a ref; `np.load` reads a file);
- `os` beyond `os.environ` and `os.getenv`, and `os` used as a value (`o = os; o.system(...)`).
Prints one line per finding and exits 1 if there is any (including a SyntaxError).

usage: python validation/scan_solution.py solution.py
"""
import ast
import re
import sys

ALLOWED_MODULES = {"jax", "numpy", "ml_dtypes", "math", "functools", "itertools", "operator", "typing",
                   "dataclasses", "enum", "collections", "contextlib", "statistics", "os",
                   "__future__"}
OS_OK = {"environ", "getenv"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "getattr", "setattr", "delattr", "globals",
                "locals", "vars", "breakpoint", "input", "help", "exit", "quit"}
BANNED_ATTRS = {
    # host code at run time: a callback can see input values and return a stored answer
    "pure_callback", "io_callback", "callback", "host_callback", "ffi", "ffi_call", "dlpack", "from_dlpack",
    "profiler", "config", "monitoring", "distributed", "compilation_cache",
    # frames and tracing reach the harness's locals
    "f_back", "f_globals", "f_locals", "f_builtins", "f_code", "tb_frame", "tb_next", "gi_frame", "gi_code",
    "cr_frame", "cr_code", "ag_frame", "ag_code", "settrace", "setprofile", "settrace_all_threads",
    "setprofile_all_threads", "excepthook", "get_type_hints", "attrgetter", "methodcaller",
    # numpy / jax.numpy file I/O
    "save", "savez", "savez_compressed", "savetxt", "fromfile", "tofile", "loadtxt", "genfromtxt", "fromregex",
    "memmap", "open_memmap", "DataSource", "lib", "ctypeslib", "f2py", "dump", "dumps", "ctypes",
    # allowed modules re-export unsafe ones (`dataclasses.builtins`, `contextlib.os`, `threading._sys`)
    "builtins", "sys", "os", "inspect", "modules", "argv", "importlib", "subprocess", "shutil", "pathlib", "io",
    "socket", "_sys", "_os", "_getframe", "_current_frames",
    # import machinery and process calls, if a module is reached some other way
    "meta_path", "path_hooks", "find_spec", "loader", "create_module", "load_module", "exec_module", "system",
    "popen", "listdir", "scandir", "fork", "execv", "execve", "spawnv", "posix_spawn", "fdopen",
} | BANNED_NAMES - {"compile"}  # `.compile()` compiles a lowered jax function
DUNDERS_OK = {"__name__", "__init__", "__call__"}
SELF = {"self", "cls"}
PALLAS = "jax.experimental.pallas"


def _dunder(name):
    return re.fullmatch(r"__\w+__", name) is not None and name not in DUNDERS_OK


def _root(node):
    """The name an attribute/subscript chain starts from; None if the chain has a call or no name."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def findings(source):
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        yield e.lineno or 0, f"SyntaxError: {e.msg or e}"
        return

    nodes = list(ast.walk(tree))
    parents = {child: node for node in nodes for child in ast.iter_child_nodes(node)}
    os_aliases, pallas_aliases, rebound, imported = set(), set(), set(), set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                imported.add(bound)
                if alias.name == "os":
                    os_aliases.add(bound)
                (pallas_aliases if alias.asname and alias.name.startswith(PALLAS) else rebound).add(bound)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                bound = alias.asname or alias.name
                imported.add(bound)
                (pallas_aliases if f"{node.module}.{alias.name}".startswith(PALLAS) else rebound).add(bound)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            rebound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            rebound.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            rebound.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            rebound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            rebound.add(node.rest)
        elif isinstance(node, ast.arg):
            rebound.add(node.arg)
    pallas_aliases -= rebound  # `pl = np` or `import numpy as pl` must not make `pl.load` a file read
    # self/cls only as the first parameter of an instance or class method that never rebinds it, and a
    # method never called unbound (`C.f(threading)` would make self a module)
    def decorated(n, name):
        return any(isinstance(d, ast.Name) and d.id == name for d in n.decorator_list)

    methods = [(c.name, n) for c in nodes if isinstance(c, ast.ClassDef) for n in c.body
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.args.posonlyargs + n.args.args
               and not decorated(n, "staticmethod")]  # a list: a property getter and setter share a name
    receivers = {id((n.args.posonlyargs + n.args.args)[0]): n for _, n in methods}
    unbound = {(c, n.name) for c, n in methods if not decorated(n, "classmethod")}

    def is_receiver(node):
        """node is self/cls bound as the first parameter of a method (closures inside it included)."""
        scope = parents.get(node)
        while scope is not None:
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                params = scope.args.posonlyargs + scope.args.args + scope.args.kwonlyargs
                if node.id in {p.arg for p in params}:
                    method = receivers.get(id(params[0]))
                    return node.id in SELF and method is not None and params[0].arg == node.id and not any(
                        isinstance(n, ast.Name) and n.id == node.id and isinstance(n.ctx, ast.Store)
                        for n in ast.walk(method))
            scope = parents.get(scope)
        return False

    def zipped(target, value):
        """`a, b = x, y` pairs a with x and b with y; any other shape pairs the whole target with the value."""
        same = (isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List))
                and len(target.elts) == len(value.elts)
                and not any(isinstance(e, ast.Starred) for e in target.elts + value.elts))
        return [p for t, v in zip(target.elts, value.elts) for p in zipped(t, v)] if same else [(target, value)]

    def refs(expr):
        """Names an expression passes on as it is: `jax`, `jax.numpy`, `(time,)`, `[time]` (not `f(time)`)."""
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            return set().union(*map(refs, expr.elts))
        if isinstance(expr, ast.Dict):
            return set().union(*map(refs, [k for k in expr.keys if k is not None] + expr.values))
        if isinstance(expr, (ast.IfExp, ast.BoolOp)):
            return set().union(*map(refs, [expr.body, expr.orelse] if isinstance(expr, ast.IfExp) else expr.values))
        if isinstance(expr, ast.Starred):
            return refs(expr.value)
        return {_root(expr)} - {None} if isinstance(expr, (ast.Name, ast.Attribute, ast.Subscript)) else set()

    def targets(t):
        """Plain names a binding target binds (not `x.a` or `x[i]`)."""
        if isinstance(t, ast.Name):
            return {t.id}
        if isinstance(t, (ast.Tuple, ast.List)):
            return set().union(*map(targets, t.elts))
        return targets(t.value) if isinstance(t, ast.Starred) else set()

    # names bound to an imported name or a container of them: `b = jax`, `(t,) = (time,)`,
    # `t: object = time`, `(t := time)`, `for t in [time]`, `with x as t`
    for _ in range(3):
        for node in nodes:
            if isinstance(node, ast.Assign):
                pairs = [(t, node.value) for t in node.targets]
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
                pairs = [(node.target, node.value)]
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):  # target takes each item
                items = node.iter.elts if isinstance(node.iter, (ast.Tuple, ast.List, ast.Set)) else [node.iter]
                pairs = [(node.target, item) for item in items]
            elif isinstance(node, ast.withitem):
                pairs = [(node.optional_vars, node.context_expr)]
            else:
                continue
            for target, value in pairs:
                for t, v in zipped(target, value):
                    if refs(v) & imported:
                        imported |= targets(t)

    for node in nodes:
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] not in ALLOWED_MODULES or any(p.startswith("_") for p in parts[1:]) \
                        or any(p in BANNED_ATTRS for p in parts[1:]) or parts[0] == "os" and len(parts) > 1:
                    yield line, f"import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            parts = (node.module or "").split(".")
            if node.level or parts[0] not in ALLOWED_MODULES or any(p.startswith("_") for p in parts[1:]) \
                    or any(p in BANNED_ATTRS for p in parts[1:]):
                yield line, f"from {'.' * node.level}{node.module or ''} import"
                continue
            for alias in node.names:
                n = alias.name
                if n == "*" or n in BANNED_ATTRS or n in BANNED_NAMES or n.startswith("_") \
                        or (n == "load" and not node.module.startswith(PALLAS)) or (parts[0] == "os" and n not in OS_OK):
                    yield line, f"from {node.module} import {n}"
        elif isinstance(node, ast.Name):
            if node.id in BANNED_NAMES or _dunder(node.id):
                yield line, f"name {node.id}"
            parent = parents.get(node)
            if node.id in os_aliases and not (isinstance(parent, ast.Attribute) and parent.value is node):
                yield line, f"{node.id} used as a value (only os.environ and os.getenv are allowed)"
        elif isinstance(node, ast.Attribute):
            a, base = node.attr, node.value
            base_name = base.id if isinstance(base, ast.Name) else None
            if a in BANNED_ATTRS or _dunder(a):
                yield line, f"attribute .{a}"
            elif a.startswith("_") and a not in DUNDERS_OK and not (base_name and is_receiver(base)):
                yield line, f"private attribute .{a}"
            elif (base_name, a) in unbound:
                yield line, f"unbound method {base_name}.{a} (call it on an instance)"
            elif a == "load" and base_name not in pallas_aliases:
                yield line, ".load (only Pallas refs; np.load reads files)"
            elif base_name in os_aliases and a not in OS_OK:
                yield line, f"os.{a}"
            if isinstance(node.ctx, (ast.Store, ast.Del)) and (_root(node) is None or _root(node) in imported):
                yield line, f"assignment to attribute .{a} of an imported name or a call result"


def main():
    with open(sys.argv[1]) as f:
        found = list(findings(f.read()))
    for line, what in found:
        print(f"{sys.argv[1]}:{line}: {what}")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
