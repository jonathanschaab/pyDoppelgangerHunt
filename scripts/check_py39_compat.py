#!/usr/bin/env python3
"""Verify Python 3.9 syntax and runtime-API compatibility across package, tests, and scripts."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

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
}

_PY310_PLUS_DATACLASS_KWARGS: FrozenSet[str] = frozenset(
    {"slots", "kw_only", "match_args", "weakref_slot"}
)


def _is_version_guard_test(test: ast.AST) -> bool:
    """Returns True when test checks sys.version_info >= (3, 10+) or > (3, 9+)."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        left = test.left
        if (
            isinstance(left, ast.Attribute)
            and left.attr == "version_info"
            and isinstance(left.value, ast.Name)
            and left.value.id == "sys"
            and isinstance(test.ops[0], (ast.GtE, ast.Gt))
        ):
            comp = test.comparators[0]
            if isinstance(comp, ast.Tuple) and len(comp.elts) >= 2:
                vals: List[int] = []
                for elt in comp.elts[:2]:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, int):
                        vals.append(elt.value)
                if len(vals) == 2:
                    if isinstance(test.ops[0], ast.GtE) and tuple(vals) >= (3, 10):
                        return True
                    if isinstance(test.ops[0], ast.Gt) and tuple(vals) >= (3, 9):
                        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_is_version_guard_test(v) for v in test.values)
    return False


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

    def __init__(self, rel_path: str) -> None:
        self.rel_path = rel_path
        self.errors: List[str] = []
        self._guarded_depth = 0
        self._try_import_depth = 0
        self._in_annotation = 0

    def _report(self, node: ast.AST, msg: str) -> None:
        lineno = getattr(node, "lineno", 1) or 1
        self.errors.append(f"{self.rel_path}:{lineno}: {msg}")

    def _visit_annotation(self, node: Optional[ast.AST]) -> None:
        if node is None:
            return
        self._in_annotation += 1
        try:
            self.visit(node)
        finally:
            self._in_annotation -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for arg in (
            list(getattr(node.args, "posonlyargs", []))
            + list(node.args.args)
            + list(node.args.kwonlyargs)
            + ([node.args.vararg] if node.args.vararg else [])
            + ([node.args.kwarg] if node.args.kwarg else [])
        ):
            self._visit_annotation(arg.annotation)
        for default in list(node.args.defaults) + [
            d for d in node.args.kw_defaults if d is not None
        ]:
            self.visit(default)
        self._visit_annotation(node.returns)
        for stmt in node.body:
            self.visit(stmt)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self._visit_annotation(node.annotation)
        if node.value is not None:
            self.visit(node.value)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        if _is_version_guard_test(node.test) or _is_type_checking_test(node.test):
            self._guarded_depth += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._guarded_depth -= 1
            for stmt in node.orelse:
                self.visit(stmt)
        else:
            for stmt in node.body:
                self.visit(stmt)
            for stmt in node.orelse:
                self.visit(stmt)

    def visit_Try(self, node: ast.Try) -> None:
        catches_import = any(
            h.type is None
            or any(
                isinstance(n, ast.Name)
                and n.id in ("ImportError", "ModuleNotFoundError", "AttributeError", "Exception")
                for n in ast.walk(h.type)
            )
            for h in node.handlers
        )
        if catches_import:
            self._try_import_depth += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._try_import_depth -= 1
        else:
            for stmt in node.body:
                self.visit(stmt)
        for h in node.handlers:
            self.visit(h)
        for stmt in node.orelse:
            self.visit(stmt)
        for stmt in node.finalbody:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        if self._guarded_depth > 0 or self._try_import_depth > 0:
            return
        for alias in node.names:
            root_mod = alias.name.split(".", 1)[0]
            if root_mod in _PY310_PLUS_MODULES:
                self._report(
                    node,
                    f"Unguarded Python 3.10+ module import '{alias.name}'",
                )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._guarded_depth > 0 or self._try_import_depth > 0 or not node.module:
            return
        root_mod = node.module.split(".", 1)[0]
        if root_mod in _PY310_PLUS_MODULES:
            self._report(
                node,
                f"Unguarded Python 3.10+ module import 'from {node.module} import ...'",
            )
            return
        forbidden = _PY310_PLUS_MODULE_ATTRS.get(node.module)
        if forbidden:
            for alias in node.names:
                if alias.name in forbidden:
                    self._report(
                        node,
                        f"Unguarded Python 3.10+ symbol '{node.module}.{alias.name}'",
                    )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if (
            self._guarded_depth == 0
            and self._try_import_depth == 0
            and self._in_annotation == 0
            and isinstance(node.value, ast.Name)
        ):
            forbidden = _PY310_PLUS_MODULE_ATTRS.get(node.value.id)
            if forbidden and node.attr in forbidden:
                self._report(
                    node,
                    f"Unguarded Python 3.10+ attribute '{node.value.id}.{node.attr}'",
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if self._guarded_depth == 0 and self._in_annotation == 0:
            target = _call_target_name(node.func)
            if target in ("isinstance", "issubclass") and len(node.args) >= 2:
                if _expr_contains_bitor(node.args[1]):
                    self._report(
                        node,
                        f"PEP 604 union syntax in {target}(..., A | B) requires Python 3.10+",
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
            visitor = _Py39RuntimeVisitor(rel_str)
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
