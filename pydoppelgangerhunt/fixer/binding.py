"""Enclosing class and method boundary inspection, receiver kind resolution, and binding."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from pydoppelgangerhunt.canonical_path import (
    _collapse_absolute_lexical_posix,
    _is_absolute_lexical_posix,
    parse_notebook_cell_anchor,
)
from pydoppelgangerhunt.config import canonical_path_key, normalize_path_string
from pydoppelgangerhunt.fixer._df_cache import (
    _extract_unit_end_col,
    _extract_unit_start_col,
    _get_or_parse_tree,
)
from pydoppelgangerhunt.fixer._df_closures import _get_tree_scope_intervals
from pydoppelgangerhunt.fixer._df_visitors import _is_ast_node_within_unit_bounds
from pydoppelgangerhunt.fixer.scope import (
    _normalize_receiver_kind,
    analyze_unit_variable_scope,
)
from pydoppelgangerhunt.fixer.source import (
    _find_innermost_enclosing_node,
    _load_unit_file_text,
    is_subroutine_unit,
    parse_unit_coord,
    split_source_lines,
)
from pydoppelgangerhunt.parser import (
    is_decorator_named,
    iter_nested_scope_header_nodes,
)
from pydoppelgangerhunt.unit_boundary import resolve_unit_kind

__all__ = [
    "find_enclosing_class",
    "find_enclosing_function",
]


def _inspect_enclosing_node(
    source_text: str,
    unit: Dict[str, Any],
    node_types: Tuple[type, ...],
    tree: Optional[ast.AST] = None,
) -> Optional[Dict[str, Any]]:
    """Locates and extracts metadata for the innermost enclosing AST node of matching types."""
    res = _find_innermost_enclosing_node(source_text, unit, node_types, tree=tree)
    if not res:
        return None
    matched_node, start, end = res
    decorators = list(getattr(matched_node, "decorator_list", []))
    return {
        "node": matched_node,
        "name": getattr(matched_node, "name", ""),
        "start": start,
        "def_start": getattr(matched_node, "lineno", start),
        "col_offset": getattr(matched_node, "col_offset", None),
        "end": end,
        "decorators": decorators,
    }


def _extract_child_indentation(
    lines: Sequence[str],
    line_numbers: Iterable[int],
    parent_indent: str,
) -> Optional[str]:
    """Finds the indentation of the first line from line_numbers that is more indented than parent_indent."""
    for line_num in line_numbers:
        if 1 <= line_num <= len(lines):
            line_str: str = str(lines[line_num - 1])
            ind: str = line_str[: len(line_str) - len(line_str.lstrip())]
            if ind.startswith(parent_indent) and len(ind) > len(parent_indent):
                return str(ind)
    return None


def find_enclosing_class(
    source_text: str,
    unit: Dict[str, Any],
    tree: Optional[ast.AST] = None,
) -> Optional[Dict[str, Any]]:
    """Locates the innermost enclosing ClassDef for an AST code unit.

    Args:
        source_text: The complete original Python source code.
        unit: AST unit dictionary with 1-indexed 'start' and 'end' line bounds.
        tree: Optional pre-parsed AST tree of source_text.

    Returns:
        A dictionary with class metadata ('name', 'start', 'end', 'indent', 'method_indent')
        if the unit is enclosed within a ClassDef; None otherwise.
    """
    meta = _inspect_enclosing_node(source_text, unit, (ast.ClassDef,), tree=tree)
    if not meta:
        return None

    lines = split_source_lines(source_text)
    c_start = meta["start"]
    cls_line = lines[c_start - 1] if 1 <= c_start <= len(lines) else ""
    indent = cls_line[: len(cls_line) - len(cls_line.lstrip())]
    meta["indent"] = indent

    node = meta.get("node")
    suite_indent = None
    def_start = meta.get("def_start", c_start)
    direct_methods: Set[Tuple[int, int]] = set()
    if isinstance(node, ast.ClassDef) and node.body:
        cand_lines: List[int] = []
        for stmt in node.body:
            stmt_lineno = int(getattr(stmt, "lineno", 0))
            earliest_line = stmt_lineno
            decorators = getattr(stmt, "decorator_list", [])
            if decorators:
                dec_lines = [
                    int(getattr(d, "lineno", None) or stmt_lineno) for d in decorators
                ]
                if dec_lines:
                    dec_start = min(dec_lines)
                    earliest_line = (
                        min(dec_start, earliest_line) if earliest_line > 0 else dec_start
                    )
            if earliest_line > def_start:
                cand_lines.append(earliest_line)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                end_l = int(getattr(stmt, "end_lineno", None) or stmt_lineno)
                direct_methods.add((earliest_line, end_l))
                direct_methods.add((stmt_lineno, end_l))
        suite_indent = _extract_child_indentation(lines, cand_lines, indent)

    meta["methods"] = direct_methods
    meta["method_indent"] = suite_indent if suite_indent is not None else (indent + "    ")
    meta.pop("node", None)
    meta.pop("decorators", None)
    meta.pop("def_start", None)
    return meta


_IMPLICIT_CLASS_METHODS: FrozenSet[str] = frozenset(
    {"__init_subclass__", "__class_getitem__", "__new__"}
)


def find_enclosing_function(
    source_text: str,
    unit: Dict[str, Any],
    tree: Optional[ast.AST] = None,
) -> Optional[Dict[str, Any]]:
    """Locates the innermost enclosing FunctionDef/AsyncFunctionDef for an AST code unit."""
    meta = _inspect_enclosing_node(
        source_text, unit, (ast.FunctionDef, ast.AsyncFunctionDef), tree=tree
    )
    if not meta:
        return None

    decs = meta.pop("decorators", [])
    node = meta.pop("node", None)
    meta["is_async"] = isinstance(node, ast.AsyncFunctionDef)
    meta["enclosing_is_async"] = meta["is_async"]
    meta["is_static"] = any(is_decorator_named(d, "staticmethod") for d in decs)
    meta["is_class_method"] = any(is_decorator_named(d, "classmethod") for d in decs)
    if (
        not meta["is_static"]
        and not meta["is_class_method"]
        and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in _IMPLICIT_CLASS_METHODS
    ):
        cls_meta = find_enclosing_class(source_text, unit, tree=tree)
        if _is_method_of_class(meta, cls_meta):
            meta["is_class_method"] = True
    receiver_param = None
    if not meta["is_static"] and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        all_pos = list(getattr(node.args, "posonlyargs", [])) + list(node.args.args)
        if all_pos:
            receiver_param = all_pos[0].arg
    meta["receiver_param"] = receiver_param
    return meta


def _resolve_binding_candidate_path(p: Path, root: Path) -> Path:
    """Resolves relative paths against repo root before falling back to CWD."""
    if p.is_absolute() or _is_absolute_lexical_posix(str(p).replace("\\", "/")):
        return p
    rooted = root / p
    if rooted.is_file() or rooted.is_symlink():
        return rooted
    if p.is_file() or p.is_symlink():
        return p
    return rooted


def _normalize_file_path(
    f_str: str,
    repo_root: Optional[str] = None,
) -> str:
    """Normalizes a file path string to a canonical resolved POSIX path."""
    norm = normalize_path_string(f_str)
    if not norm:
        return ""
    root = Path(repo_root or os.getcwd())
    try:
        p_full = _resolve_binding_candidate_path(Path(norm), root)
        return str(p_full.resolve()).replace("\\", "/")
    except (OSError, RuntimeError, ValueError):
        return norm


def _is_same_file_path(
    f1_str: str,
    f2_str: str,
    repo_root: Optional[str] = None,
) -> bool:
    """Checks whether two file path strings refer to the identical file (and notebook cell) on disk."""
    if not f1_str or not f2_str:
        return False
    nb1 = parse_notebook_cell_anchor(f1_str)
    nb2 = parse_notebook_cell_anchor(f2_str)
    if (nb1 is None) != (nb2 is None):
        return False
    if nb1 is not None and nb2 is not None and nb1[1] != nb2[1]:
        return False
    norm1 = normalize_path_string(f1_str)
    norm2 = normalize_path_string(f2_str)
    root = Path(repo_root or os.getcwd())
    try:
        p1_full = _resolve_binding_candidate_path(Path(norm1), root)
        p2_full = _resolve_binding_candidate_path(Path(norm2), root)
        if p1_full.is_symlink() or p2_full.is_symlink():
            return False
        if p1_full.is_file() and p2_full.is_file():
            return p1_full.resolve() == p2_full.resolve()
        def _lexical_key(p_obj: Path) -> str:
            raw_p = str(p_obj).replace("\\", "/")
            collapsed = (
                _collapse_absolute_lexical_posix(raw_p)
                if _is_absolute_lexical_posix(raw_p)
                else os.path.normpath(str(p_obj)).replace("\\", "/")
            )
            return canonical_path_key(collapsed, strip_anchor=False)

        return _lexical_key(p1_full) == _lexical_key(p2_full)
    except (OSError, RuntimeError, ValueError):
        return False


def _is_method_of_class(
    fn_meta: Optional[Dict[str, Any]],
    cls_meta: Optional[Dict[str, Any]],
) -> bool:
    """Returns True if the function is a direct method defined inside the enclosing class."""
    if not fn_meta or not cls_meta:
        return False
    methods = cls_meta.get("methods")
    if methods is not None:
        fn_span = (fn_meta["start"], fn_meta["end"])
        fn_def_span = (fn_meta.get("def_start", fn_meta["start"]), fn_meta["end"])
        return fn_span in methods or fn_def_span in methods
    return bool(
        cls_meta["start"] < fn_meta["start"]
        and fn_meta["end"] <= cls_meta["end"]
    )


def _has_receiver_reference(
    unit: Dict[str, Any],
    scope: Optional[Dict[str, Any]] = None,
    repo_root: Optional[str] = None,
) -> bool:
    """Checks if a unit actually references an instance or class receiver in its executable body."""
    target_scope = (
        scope if scope is not None else analyze_unit_variable_scope(unit, repo_root=repo_root)
    )
    return bool(
        target_scope.get("has_receiver_access")
        or target_scope.get("instance_attrs")
        or target_scope.get("class_attrs")
    )


def _prune_unshared_receivers(
    inputs: List[str],
    u1: Dict[str, Any],
    u2: Dict[str, Any],
    scope1: Dict[str, Any],
    scope2: Dict[str, Any],
    repo_root: Optional[str] = None,
) -> List[str]:
    """Removes receiver parameters from inputs when only one unit receives them and neither references them."""
    res = list(inputs)
    rec_candidates: Set[str] = {"self", "cls"}
    for u in (u1, u2):
        rec_p = u.get("receiver_param")
        if rec_p:
            rec_candidates.add(rec_p)
    for rec in sorted(rec_candidates):
        if (rec in scope1.get("inputs", [])) != (rec in scope2.get("inputs", [])):
            if not (
                _has_receiver_reference(u1, scope1, repo_root=repo_root)
                or _has_receiver_reference(u2, scope2, repo_root=repo_root)
            ):
                res = [v for v in res if v != rec]
    return res


def _get_enclosing_receiver_kind(fn_info: Optional[Dict[str, Any]]) -> str:
    """Returns the receiver kind for an enclosing function: static, class, instance, or none."""
    if not fn_info:
        return "none"
    if fn_info.get("is_static"):
        return "static"
    if fn_info.get("is_class_method"):
        return "class"
    return "instance"


def _find_innermost_ast_scope(
    tree: ast.AST,
    u_start: int,
    u_end: int,
    *,
    is_subroutine: bool = False,
    u_start_col: Optional[int] = None,
    u_end_col: Optional[int] = None,
) -> ast.AST:
    """Finds the innermost FunctionDef, AsyncFunctionDef, or ClassDef enclosing the unit bounds."""
    has_outer_fn = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and earliest_start <= u_start <= u_end <= n_end
        and not (
            u_start in (earliest_start, getattr(node, "lineno", earliest_start))
            and u_end == n_end
            and (
                u_start_col is None
                or u_start_col <= getattr(node, "col_offset", u_start_col)
            )
            and (
                u_end_col is None
                or getattr(node, "end_col_offset", None) is None
                or u_end_col >= getattr(node, "end_col_offset", u_end_col)
            )
        )
        for earliest_start, n_end, _, node in _get_tree_scope_intervals(tree)
    )
    lookup: Dict[str, Any] = {
        "start": u_start,
        "end": u_end,
        "is_subroutine": is_subroutine or has_outer_fn,
    }
    if u_start_col is not None:
        lookup["start_col"] = u_start_col
    if u_end_col is not None:
        lookup["end_col"] = u_end_col
    res = _find_innermost_enclosing_node(
        "",
        lookup,
        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        tree=tree,
    )
    return res[0] if res is not None else tree


def _unit_ast_has_async_or_yield(
    tree: ast.AST,
    u_start: int,
    u_end: int,
    *,
    is_subroutine: bool = False,
    u_start_col: Optional[int] = None,
    u_end_col: Optional[int] = None,
) -> Tuple[bool, bool]:
    """Detects whether AST statements within unit bounds contain yield or async operations."""
    has_yield = False
    has_await = False

    root_node = _find_innermost_ast_scope(
        tree,
        u_start,
        u_end,
        is_subroutine=is_subroutine,
        u_start_col=u_start_col,
        u_end_col=u_end_col,
    )
    stack: List[ast.AST] = [root_node]
    while stack:
        node = stack.pop()
        lineno = getattr(node, "lineno", None)
        end_lineno = getattr(node, "end_lineno", lineno)
        eff_start = (
            min(
                [lineno]
                + [
                    getattr(d, "lineno", lineno) or lineno
                    for d in getattr(node, "decorator_list", ())
                ]
            )
            if lineno is not None
            else None
        )
        if (
            eff_start is not None
            and end_lineno is not None
            and (end_lineno < u_start or eff_start > u_end)
            and node is not root_node
        ):
            continue

        if node is not root_node and isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            stack.extend(iter_nested_scope_header_nodes(node))
            continue

        if node is not root_node and isinstance(node, ast.GeneratorExp):
            if node.generators:
                stack.append(node.generators[0].iter)
            continue

        bound_node = node.target if isinstance(node, ast.comprehension) else node
        if _is_ast_node_within_unit_bounds(
            bound_node, u_start, u_end, u_end_col=u_end_col, u_start_col=u_start_col
        ):
            if isinstance(node, (ast.Yield, ast.YieldFrom)):
                has_yield = True
            elif isinstance(node, (ast.Await, ast.AsyncFor, ast.AsyncWith)):
                has_await = True
            elif isinstance(
                node, (ast.ListComp, ast.SetComp, ast.DictComp)
            ) and any(
                bool(getattr(g, "is_async", False))
                for g in getattr(node, "generators", [])
            ):
                has_await = True
            elif (
                isinstance(node, ast.comprehension)
                and bool(getattr(node, "is_async", False))
            ):
                has_await = True

        if has_yield and has_await:
            break

        stack.extend(ast.iter_child_nodes(node))

    return has_yield, has_await


def _populate_unit_receiver_metadata(
    unit: Dict[str, Any],
    repo_root: Optional[str] = None,
    source_text: Optional[str] = None,
    tree: Optional[ast.AST] = None,
) -> None:
    """Populates receiver_kind, enclosing_class, and is_static on a unit from AST if absent."""
    unit_kind = resolve_unit_kind(unit)
    is_expr_unit = unit_kind in ("comprehension", "complex_expr")
    has_blank_rk = False
    if unit.get("receiver_kind") is not None:
        norm_existing_rk = _normalize_receiver_kind(unit.get("receiver_kind"))
        if norm_existing_rk is not None:
            unit["receiver_kind"] = norm_existing_rk
            if norm_existing_rk == "static":
                unit["is_static"] = True
        else:
            has_blank_rk = True
    if (
        (
            "receiver_kind" in unit
            and not has_blank_rk
            and (unit.get("receiver_kind") is not None or not is_expr_unit)
        )
        and unit.get("enclosing_class") is not None
        and unit.get("enclosing_class_start") is not None
        and ("receiver_param" in unit and (unit.get("receiver_param") is not None or not is_expr_unit))
        and "is_async" in unit
        and "enclosing_is_async" in unit
    ):
        return
    source = (
        source_text
        if source_text is not None
        else _load_unit_file_text(unit, repo_root=repo_root)
    )
    if source is None:
        return
    is_sub = is_subroutine_unit(unit, source_text=source, tree=tree) or unit_kind in (
        "comprehension",
        "complex_expr",
        "class",
        "data_table",
    )
    lookup_unit = (
        dict(unit, is_subroutine=True)
        if (is_sub and unit_kind != "class")
        else unit
    )
    fn_meta = find_enclosing_function(source, lookup_unit, tree=tree)
    cls_meta = find_enclosing_class(source, lookup_unit, tree=tree)
    if cls_meta:
        if unit.get("enclosing_class") is None:
            unit["enclosing_class"] = cls_meta["name"]
        if unit.get("enclosing_class_start") is None:
            unit["enclosing_class_start"] = cls_meta["start"]
    is_lambda_closure = False
    if unit_kind == "closure" and fn_meta is not None:
        u_start_c = parse_unit_coord(unit, "start", default=0)
        u_end_c = parse_unit_coord(unit, "end", default=u_start_c)
        fn_start_c = int(fn_meta.get("start", 0) or 0)
        fn_def_start_c = int(fn_meta.get("def_start", fn_start_c) or fn_start_c)
        fn_end_c = int(fn_meta.get("end", 0) or 0)
        u_s_col_c = _extract_unit_start_col(unit)
        fn_s_col_c = fn_meta.get("col_offset")
        if (
            u_start_c > 0
            and (
                u_start_c not in (fn_start_c, fn_def_start_c)
                or u_end_c != fn_end_c
                or (
                    u_s_col_c is not None
                    and isinstance(fn_s_col_c, int)
                    and u_s_col_c > fn_s_col_c
                )
            )
        ):
            is_lambda_closure = True
    is_method = False if is_lambda_closure else _is_method_of_class(fn_meta, cls_meta)
    if (
        "receiver_kind" not in unit
        or has_blank_rk
        or (is_expr_unit and unit.get("receiver_kind") is None)
    ):
        if is_method:
            rec_k = _get_enclosing_receiver_kind(fn_meta)
            unit["receiver_kind"] = rec_k
            if rec_k == "static":
                unit["is_static"] = True
        else:
            unit["receiver_kind"] = None
    norm_rk = _normalize_receiver_kind(unit.get("receiver_kind"))
    if "receiver_param" not in unit or (is_expr_unit and unit.get("receiver_param") is None):
        if is_method and norm_rk in ("instance", "class"):
            unit["receiver_param"] = fn_meta.get("receiver_param") if fn_meta else None
        else:
            unit["receiver_param"] = None
    fn_is_async = bool(fn_meta.get("is_async")) if fn_meta else False
    if "enclosing_is_async" not in unit:
        unit["enclosing_is_async"] = fn_is_async
    if "is_async" not in unit:
        if is_lambda_closure:
            unit["is_async"] = False
        elif is_sub:
            has_yield = bool(unit.get("has_yield"))
            has_await = bool(unit.get("has_await"))
            if not (has_yield or has_await) and source is not None:
                parsed_tree = tree if tree is not None else _get_or_parse_tree(source)
                if parsed_tree is not None:
                    u_start = parse_unit_coord(unit, "start", default=1)
                    u_end = parse_unit_coord(unit, "end", default=u_start)
                    u_start_col = _extract_unit_start_col(unit)
                    u_end_col = _extract_unit_end_col(unit)
                    has_yield, has_await = _unit_ast_has_async_or_yield(
                        parsed_tree,
                        u_start,
                        u_end,
                        is_subroutine=True,
                        u_start_col=u_start_col,
                        u_end_col=u_end_col,
                    )
            unit["is_async"] = (
                True if has_await else (fn_is_async if has_yield else False)
            )
        else:
            unit["is_async"] = fn_is_async


def _base_unit_name(u: Dict[str, Any]) -> str:
    """Extracts base function or method name from unit dictionary for helper synthesis."""
    name = str(u.get("name") or "")
    if resolve_unit_kind(u) == "closure" and ":" in name:
        base = name.rsplit(":", maxsplit=1)[-1].strip("_")
    else:
        base = name.split(":", maxsplit=1)[0].strip("_")
    if "." in base:
        base = base.rsplit(".", maxsplit=1)[-1].strip("_")
    base = re.sub(r"[^a-zA-Z0-9_]", "_", base).strip("_")
    return base or "helper"



def _is_pair_in_method(
    u1: Dict[str, Any],
    u2: Dict[str, Any],
    *,
    method_binding: str = "auto",
    has_super: bool = False,
    has_mangled: bool = False,
    has_method_context: bool = True,
) -> bool:
    """Returns True if a clone pair resides in a method context eligible for method binding."""
    disallow_kinds = (
        ("closure", "class")
        if (method_binding == "method" or has_super or has_mangled)
        else ("comprehension", "complex_expr", "closure", "class")
    )
    return bool(
        has_method_context
        and resolve_unit_kind(u1) not in disallow_kinds
        and resolve_unit_kind(u2) not in disallow_kinds
    )


def _resolve_effective_binding(
    method_binding: str,
    is_same_class: bool,
    is_static: bool = False,
    receiver_kinds_differ: bool = False,
    is_in_method: bool = True,
    receiver_kind: Optional[str] = None,
) -> str:
    """Resolve the effective helper binding mode ('method' vs 'module')."""
    if method_binding == "module":
        return "module"

    # Method binding is only viable if both units share the same class,
    # have compatible receiver kinds, and reside within methods (not class body).
    if not is_same_class or receiver_kinds_differ or not is_in_method:
        return "module"

    if method_binding == "method":
        return "method"

    # auto mode
    if is_static or receiver_kind in ("none", None):
        return "module"
    return "method"
