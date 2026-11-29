#!/usr/bin/env python3
"""Verify Python 3.9 syntax and runtime-API compatibility across package, tests, and scripts."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

_PY310_PLUS_TYPING_SYMBOLS: FrozenSet[str] = frozenset(
    {
        "TypeGuard",
        "ParamSpec",
        "ParamSpecArgs",
        "ParamSpecKwargs",
        "Concatenate",
        "TypeAlias",
        "is_typeddict",
        "Self",
        "Never",
        "LiteralString",
        "Required",
        "NotRequired",
        "TypeVarTuple",
        "Unpack",
        "assert_never",
        "assert_type",
        "clear_overloads",
        "get_overloads",
        "reveal_type",
        "dataclass_transform",
        "override",
        "TypeIs",
        "ReadOnly",
        "NoDefault",
    }
)

_PY310_PLUS_MODULES: FrozenSet[str] = frozenset({"tomllib"})

_PY310_PLUS_MODULE_ATTRS: Dict[str, FrozenSet[str]] = {
    "typing": _PY310_PLUS_TYPING_SYMBOLS,
    "itertools": frozenset({"pairwise", "batched"}),
    "contextlib": frozenset({"chdir", "aclosing"}),
    "sys": frozenset({"stdlib_module_names"}),
    "inspect": frozenset({"get_annotations"}),
    "types": frozenset({"UnionType", "NoneType", "EllipsisType", "NotImplementedType"}),
    "enum": frozenset({"StrEnum", "ReprEnum", "verify", "property"}),
    "datetime": frozenset({"UTC"}),
    "ast": frozenset(
        {
            "Match",
            "match_case",
            "MatchValue",
            "MatchSingleton",
            "MatchSequence",
            "MatchMapping",
            "MatchClass",
            "MatchStar",
            "MatchAs",
            "MatchOr",
            "TryStar",
            "TypeAlias",
            "TypeVar",
            "ParamSpec",
            "TypeVarTuple",
        }
    ),
}

_PY310_PLUS_BUILTINS: FrozenSet[str] = frozenset(
    {"aiter", "anext", "ExceptionGroup", "BaseExceptionGroup"}
)

_PY310_PLUS_BISECT_FUNCS: FrozenSet[str] = frozenset(
    {
        "bisect.bisect",
        "bisect.bisect_left",
        "bisect.bisect_right",
        "bisect.insort",
        "bisect.insort_left",
        "bisect.insort_right",
    }
)

_PY310_PLUS_DATACLASS_KWARGS: FrozenSet[str] = frozenset(
    {"slots", "kw_only", "match_args", "weakref_slot"}
)


def _extract_sys_version_target(node: ast.AST) -> Optional[bool]:
    """Returns False for sys.version_info, True for sys.version_info[:2], or None."""
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "version_info"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    ):
        return False
    if (
        isinstance(node, ast.Subscript)
        and _extract_sys_version_target(node.value) is False
        and isinstance(node.slice, ast.Slice)
        and node.slice.lower is None
        and node.slice.step is None
        and isinstance(node.slice.upper, ast.Constant)
        and isinstance(node.slice.upper.value, int)
        and not isinstance(node.slice.upper.value, bool)
        and node.slice.upper.value == 2
    ):
        return True
    return None


def _extract_version_tuple(node: ast.AST) -> Optional[Tuple[int, int]]:
    """Extracts a (major, minor) integer tuple from a tuple literal, rejecting booleans."""
    if not isinstance(node, ast.Tuple) or len(node.elts) < 2:
        return None
    vals: List[int] = []
    for elt in node.elts[:2]:
        if (
            isinstance(elt, ast.Constant)
            and isinstance(elt.value, int)
            and not isinstance(elt.value, bool)
        ):
            vals.append(elt.value)
        else:
            return None
    return (vals[0], vals[1])


def _is_version_guard_test(test: ast.AST) -> bool:
    """Returns True when test guarantees Python >= 3.10 in the `if` body."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        is_sliced_2 = _extract_sys_version_target(test.left)
        if is_sliced_2 is not None and isinstance(test.ops[0], (ast.GtE, ast.Gt)):
            ver = _extract_version_tuple(test.comparators[0])
            if ver is not None:
                if isinstance(test.ops[0], ast.GtE) and ver >= (3, 10):
                    return True
                if isinstance(test.ops[0], ast.Gt):
                    if is_sliced_2 and ver >= (3, 9):
                        return True
                    if not is_sliced_2 and ver >= (3, 10):
                        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_version_guard_test(v) for v in test.values)
    return False


def _is_inverse_version_guard_test(test: ast.AST) -> bool:
    """Returns True when test guarantees Python >= 3.10 in the `else` branch."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        is_sliced_2 = _extract_sys_version_target(test.left)
        if is_sliced_2 is not None and isinstance(test.ops[0], (ast.Lt, ast.LtE)):
            ver = _extract_version_tuple(test.comparators[0])
            if ver is not None:
                if isinstance(test.ops[0], ast.Lt) and ver >= (3, 10):
                    return True
                if isinstance(test.ops[0], ast.LtE):
                    if is_sliced_2 and ver >= (3, 9):
                        return True
                    if not is_sliced_2 and ver >= (3, 10):
                        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return any(_is_inverse_version_guard_test(v) for v in test.values)
    return False


def _extract_hasattr_guards(test: ast.AST) -> Set[Tuple[str, str]]:
    """Extracts (obj_name, attr_name) pairs guaranteed by hasattr(obj, 'attr') tests."""
    guards: Set[Tuple[str, str]] = set()
    if (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Name)
        and test.func.id == "hasattr"
        and len(test.args) == 2
        and isinstance(test.args[0], ast.Name)
        and isinstance(test.args[1], ast.Constant)
        and isinstance(test.args[1].value, str)
    ):
        guards.add((test.args[0].id, test.args[1].value))
    elif isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        for val in test.values:
            guards.update(_extract_hasattr_guards(val))
    return guards


def _extract_caught_exception_names(handler_type: Optional[ast.AST]) -> Optional[Set[str]]:
    """Returns caught exception class names for an ExceptHandler, or None for bare except."""
    if handler_type is None:
        return None
    names: Set[str] = set()
    nodes: List[ast.AST] = (
        list(handler_type.elts)
        if isinstance(handler_type, ast.Tuple)
        else [handler_type]
    )
    for node in nodes:
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


def _has_future_annotations(tree: ast.Module) -> bool:
    """Returns True when tree enables postponed annotations via __future__."""
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.ImportFrom)
            and stmt.level == 0
            and stmt.module == "__future__"
            and any(alias.name == "annotations" for alias in stmt.names)
        ):
            return True
    return False


def _collect_scope_bound_names(stmts: Sequence[ast.stmt]) -> Set[str]:
    """Collects names bound directly within a block without descending into nested scopes."""
    bound: Set[str] = set()
    stack: List[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name.split(".", 1)[0])
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and isinstance(node.name, str):
            bound.add(node.name)
        stack.extend(ast.iter_child_nodes(node))
    return bound


def _is_type_checking_test(test: ast.AST) -> bool:
    """Returns True when test is `TYPE_CHECKING` or `typing.TYPE_CHECKING`."""
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
    ):
        return True
    return False


def _expr_contains_bitor(node: ast.AST) -> bool:
    """Returns True when node contains a bitwise-OR (`|`) binary operator."""
    return any(
        isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)
        for sub in ast.walk(node)
    )


def _call_target_name(func: ast.AST) -> Optional[str]:
    """Extracts a dotted callee name when func is a simple Name or Attribute chain."""
    parts: List[str] = []
    curr: ast.AST = func
    while isinstance(curr, ast.Attribute):
        parts.append(curr.attr)
        curr = curr.value
    if isinstance(curr, ast.Name):
        parts.append(curr.id)
        return ".".join(reversed(parts))
    return None


class _Py39RuntimeVisitor(ast.NodeVisitor):
    """Detects Python 3.10+ runtime APIs and features that parse under 3.9 grammar."""

    def __init__(self, rel_path: str, *, has_future_annotations: bool = False) -> None:
        self.rel_path = rel_path
        self.errors: List[str] = []
        self._has_future_annotations = has_future_annotations
        self._guarded_depth = 0
        self._try_mod_import_depth = 0
        self._try_sym_import_depth = 0
        self._try_attr_depth = 0
        self._in_annotation = 0
        self._fn_depth = 0
        self._guarded_hasattrs: List[Set[Tuple[str, str]]] = []
        self._module_aliases: Dict[str, str] = {}
        self._symbol_aliases: Dict[str, str] = {}
        self._bound_scopes: List[Set[str]] = []

    def _report(self, node: ast.AST, msg: str) -> None:
        lineno = getattr(node, "lineno", 1) or 1
        self.errors.append(f"{self.rel_path}:{lineno}: {msg}")

    def _is_locally_bound(self, name: str) -> bool:
        return any(name in scope for scope in self._bound_scopes)

    def _is_attr_guarded_by_hasattr(self, local_obj: str, attr: str) -> bool:
        return any((local_obj, attr) in frame for frame in self._guarded_hasattrs)

    def _resolve_call_target(self, target: Optional[str]) -> Optional[str]:
        if target is None:
            return None
        if "." not in target:
            return self._symbol_aliases.get(target, target)
        root, rest = target.split(".", 1)
        resolved_root = self._module_aliases.get(root, root)
        return f"{resolved_root}.{rest}"

    def _visit_annotation(
        self, node: Optional[ast.AST], *, evaluated_at_runtime: bool
    ) -> None:
        if node is None:
            return
        if evaluated_at_runtime and not self._has_future_annotations:
            if self._guarded_depth == 0 and _expr_contains_bitor(node):
                self._report(
                    node,
                    "PEP 604 union syntax in runtime-evaluated annotation requires Python 3.10+ "
                    "or 'from __future__ import annotations'",
                )
            self.visit(node)
            return
        self._in_annotation += 1
        try:
            self.visit(node)
        finally:
            self._in_annotation -= 1

    def visit_Module(self, node: ast.Module) -> None:
        self._bound_scopes.append(_collect_scope_bound_names(node.body))
        try:
            self.generic_visit(node)
        finally:
            self._bound_scopes.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def _visit_func(self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        all_args = (
            list(getattr(node.args, "posonlyargs", []))
            + list(node.args.args)
            + list(node.args.kwonlyargs)
            + ([node.args.vararg] if node.args.vararg else [])
            + ([node.args.kwarg] if node.args.kwarg else [])
        )
        for arg in all_args:
            self._visit_annotation(arg.annotation, evaluated_at_runtime=True)
        for default in list(node.args.defaults) + [
            d for d in node.args.kw_defaults if d is not None
        ]:
            self.visit(default)
        self._visit_annotation(node.returns, evaluated_at_runtime=True)

        fn_bound = {arg.arg for arg in all_args} | _collect_scope_bound_names(node.body)
        is_skipif_guarded = any(
            isinstance(dec, ast.Call)
            and self._resolve_call_target(_call_target_name(dec.func))
            in ("skipif", "pytest.mark.skipif", "unittest.skipIf")
            and bool(dec.args)
            and _is_inverse_version_guard_test(dec.args[0])
            for dec in node.decorator_list
        )
        self._bound_scopes.append(fn_bound)
        self._fn_depth += 1
        if is_skipif_guarded:
            self._guarded_depth += 1
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            if is_skipif_guarded:
                self._guarded_depth -= 1
            self._fn_depth -= 1
            self._bound_scopes.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)
        self._bound_scopes.append(_collect_scope_bound_names(node.body))
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            self._bound_scopes.pop()

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in list(node.args.defaults) + [
            d for d in node.args.kw_defaults if d is not None
        ]:
            self.visit(default)
        all_args = (
            list(getattr(node.args, "posonlyargs", []))
            + list(node.args.args)
            + list(node.args.kwonlyargs)
            + ([node.args.vararg] if node.args.vararg else [])
            + ([node.args.kwarg] if node.args.kwarg else [])
        )
        self._bound_scopes.append({arg.arg for arg in all_args})
        try:
            self.visit(node.body)
        finally:
            self._bound_scopes.pop()

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self._visit_annotation(node.annotation, evaluated_at_runtime=(self._fn_depth == 0))
        if node.value is not None:
            self.visit(node.value)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        hasattr_guards = _extract_hasattr_guards(node.test)
        if _is_version_guard_test(node.test) or _is_type_checking_test(node.test):
            self._guarded_depth += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._guarded_depth -= 1
            for stmt in node.orelse:
                self.visit(stmt)
        elif _is_inverse_version_guard_test(node.test):
            for stmt in node.body:
                self.visit(stmt)
            self._guarded_depth += 1
            try:
                for stmt in node.orelse:
                    self.visit(stmt)
            finally:
                self._guarded_depth -= 1
        elif hasattr_guards:
            self._guarded_hasattrs.append(hasattr_guards)
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._guarded_hasattrs.pop()
            for stmt in node.orelse:
                self.visit(stmt)
        else:
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        hasattr_guards = _extract_hasattr_guards(node.test)
        if _is_version_guard_test(node.test) or _is_type_checking_test(node.test):
            self._guarded_depth += 1
            try:
                self.visit(node.body)
            finally:
                self._guarded_depth -= 1
            self.visit(node.orelse)
        elif _is_inverse_version_guard_test(node.test):
            self.visit(node.body)
            self._guarded_depth += 1
            try:
                self.visit(node.orelse)
            finally:
                self._guarded_depth -= 1
        elif hasattr_guards:
            self._guarded_hasattrs.append(hasattr_guards)
            try:
                self.visit(node.body)
            finally:
                self._guarded_hasattrs.pop()
            self.visit(node.orelse)
        else:
            self.visit(node.body)
            self.visit(node.orelse)

    def visit_Try(self, node: ast.Try) -> None:
        catches_mod_import = False
        catches_sym_import = False
        catches_attr = False
        for h in node.handlers:
            caught = _extract_caught_exception_names(h.type)
            if caught is None or "BaseException" in caught or "Exception" in caught:
                catches_mod_import = True
                catches_sym_import = True
                catches_attr = True
            else:
                if "ImportError" in caught or "ModuleNotFoundError" in caught:
                    catches_mod_import = True
                if "ImportError" in caught:
                    catches_sym_import = True
                if "AttributeError" in caught:
                    catches_attr = True
        if catches_mod_import:
            self._try_mod_import_depth += 1
        if catches_sym_import:
            self._try_sym_import_depth += 1
        if catches_attr:
            self._try_attr_depth += 1
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            if catches_mod_import:
                self._try_mod_import_depth -= 1
            if catches_sym_import:
                self._try_sym_import_depth -= 1
            if catches_attr:
                self._try_attr_depth -= 1
        for h in node.handlers:
            self.visit(h)
        for stmt in node.orelse:
            self.visit(stmt)
        for stmt in node.finalbody:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_mod = alias.name.split(".", 1)[0]
            local_name = alias.asname or root_mod
            self._module_aliases[local_name] = alias.name if alias.asname else root_mod
            if (
                self._guarded_depth == 0
                and self._try_mod_import_depth == 0
                and root_mod in _PY310_PLUS_MODULES
            ):
                self._report(
                    node,
                    f"Unguarded Python 3.10+ module import '{alias.name}'",
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0 or not node.module:
            return
        for alias in node.names:
            if alias.name != "*":
                local_name = alias.asname or alias.name
                self._symbol_aliases[local_name] = f"{node.module}.{alias.name}"
        if self._guarded_depth > 0:
            return
        root_mod = node.module.split(".", 1)[0]
        if root_mod in _PY310_PLUS_MODULES:
            if self._try_mod_import_depth == 0:
                self._report(
                    node,
                    f"Unguarded Python 3.10+ module import 'from {node.module} import ...'",
                )
            return
        forbidden = _PY310_PLUS_MODULE_ATTRS.get(node.module)
        if forbidden and self._try_sym_import_depth == 0:
            for alias in node.names:
                if alias.name in forbidden:
                    self._report(
                        node,
                        f"Unguarded Python 3.10+ symbol '{node.module}.{alias.name}'",
                    )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            self._guarded_depth == 0
            and self._try_attr_depth == 0
            and self._in_annotation == 0
            and isinstance(node.value, ast.Name)
            and not self._is_attr_guarded_by_hasattr(node.value.id, node.attr)
        ):
            resolved_mod = self._module_aliases.get(node.value.id, node.value.id)
            forbidden = _PY310_PLUS_MODULE_ATTRS.get(resolved_mod)
            if forbidden and node.attr in forbidden:
                self._report(
                    node,
                    f"Unguarded Python 3.10+ attribute '{resolved_mod}.{node.attr}'",
                )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if (
            self._guarded_depth == 0
            and self._in_annotation == 0
            and isinstance(node.ctx, ast.Load)
            and node.id in _PY310_PLUS_BUILTINS
            and not self._is_locally_bound(node.id)
        ):
            self._report(
                node,
                f"Unguarded Python 3.10+ builtin '{node.id}'",
            )

    def visit_Call(self, node: ast.Call) -> None:
        if self._guarded_depth == 0 and self._in_annotation == 0:
            target = self._resolve_call_target(_call_target_name(node.func))
            if target in ("isinstance", "issubclass") and len(node.args) >= 2:
                if _expr_contains_bitor(node.args[1]):
                    self._report(
                        node,
                        f"PEP 604 union syntax in {target}(..., A | B) requires Python 3.10+",
                    )
            elif target in ("cast", "typing.cast") and len(node.args) >= 1:
                if _expr_contains_bitor(node.args[0]):
                    self._report(
                        node,
                        "PEP 604 union syntax in typing.cast(A | B, ...) requires Python 3.10+",
                    )
            elif target == "zip":
                for kw in node.keywords:
                    if kw.arg == "strict":
                        self._report(node, "zip(..., strict=...) requires Python 3.10+")
            elif target in ("dataclass", "dataclasses.dataclass"):
                for kw in node.keywords:
                    if kw.arg in _PY310_PLUS_DATACLASS_KWARGS:
                        self._report(
                            node,
                            f"@dataclass({kw.arg}=...) requires Python 3.10+",
                        )
            elif target in ("field", "dataclasses.field"):
                for kw in node.keywords:
                    if kw.arg == "kw_only":
                        self._report(node, "dataclasses.field(kw_only=...) requires Python 3.10+")
            elif target in _PY310_PLUS_BISECT_FUNCS:
                for kw in node.keywords:
                    if kw.arg == "key":
                        self._report(node, f"{target}(..., key=...) requires Python 3.10+")
        self.generic_visit(node)


def check_paths(
    repo_root: Path,
    root_names: Sequence[str] = ("pydoppelgangerhunt", "tests", "scripts"),
) -> Tuple[List[str], List[str]]:
    """Checks all Python files under root_names for 3.9 syntax and runtime-API compatibility."""
    syntax_errors: List[str] = []
    runtime_errors: List[str] = []
    for root_name in root_names:
        root = repo_root / root_name
        if not root.is_dir():
            continue
        for py_path in sorted(root.rglob("*.py")):
            rel_str = str(py_path.relative_to(repo_root))
            text = py_path.read_text(encoding="utf-8")
            try:
                tree = ast.parse(text, filename=str(py_path), feature_version=(3, 9))
            except SyntaxError as exc:
                syntax_errors.append(f"{rel_str}:{exc.lineno}: {exc.msg}")
                continue
            visitor = _Py39RuntimeVisitor(
                rel_str, has_future_annotations=_has_future_annotations(tree)
            )
            visitor.visit(tree)
            runtime_errors.extend(visitor.errors)
    return syntax_errors, runtime_errors


def main() -> int:
    """Parse all Python sources under Python 3.9 grammar and scan for 3.10+ runtime APIs."""
    repo_root = Path(__file__).resolve().parent.parent
    syntax_errors, runtime_errors = check_paths(repo_root)
    if syntax_errors:
        for err in syntax_errors:
            print(f"PY39_SYNTAX_ERROR: {err}", file=sys.stderr)
    if runtime_errors:
        for err in runtime_errors:
            print(f"PY39_RUNTIME_ERROR: {err}", file=sys.stderr)
    if syntax_errors or runtime_errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
