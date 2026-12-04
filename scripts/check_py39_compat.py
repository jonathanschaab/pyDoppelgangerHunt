#!/usr/bin/env python3
"""Verify Python 3.9 syntax and runtime-API compatibility across package, tests, and scripts."""

from __future__ import annotations

import ast
import io
from pathlib import Path
import re
import sys
import tokenize
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

_PY310_PLUS_TYPING_SYMBOLS: FrozenSet[str] = frozenset(
    {
        "TypeGuard",
        "ParamSpec",
        "ParamSpecArgs",
        "ParamSpecKwargs",
        "Concatenate",
        "TypeAlias",
        "TypeAliasType",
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

_PY310_PLUS_BUILTINS: FrozenSet[str] = frozenset(
    {"aiter", "anext", "ExceptionGroup", "BaseExceptionGroup"}
)

_PY310_PLUS_MODULES: FrozenSet[str] = frozenset({"tomllib"})

_PY310_PLUS_MODULE_ATTRS: Dict[str, FrozenSet[str]] = {
    "typing": _PY310_PLUS_TYPING_SYMBOLS,
    "builtins": _PY310_PLUS_BUILTINS,
    "dataclasses": frozenset({"KW_ONLY"}),
    "asyncio": frozenset({"TaskGroup", "timeout", "timeout_at", "Runner", "Barrier"}),
    "tokenize": frozenset(
        {
            "FSTRING_START",
            "FSTRING_MIDDLE",
            "FSTRING_END",
            "TSTRING_START",
            "TSTRING_MIDDLE",
            "TSTRING_END",
        }
    ),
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

_PY39_BUILTIN_TYPE_NAMES: FrozenSet[str] = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "memoryview",
        "object",
        "range",
        "set",
        "slice",
        "str",
        "tuple",
        "type",
        "BaseException",
        "Exception",
    }
)

_TYPING_NON_TYPE_CALLABLES: FrozenSet[str] = frozenset(
    {
        "cast",
        "assert_never",
        "assert_type",
        "clear_overloads",
        "dataclass_transform",
        "final",
        "get_args",
        "get_origin",
        "get_overloads",
        "get_type_hints",
        "is_typeddict",
        "no_type_check",
        "no_type_check_decorator",
        "overload",
        "override",
        "reveal_type",
        "runtime_checkable",
        "NewType",
        "TypeVar",
        "ParamSpec",
        "TypeVarTuple",
        "TYPE_CHECKING",
    }
)

_KNOWN_SUBSCRIPTABLE_TYPE_NAMES: FrozenSet[str] = frozenset(
    {
        "AbstractSet",
        "Annotated",
        "AsyncGenerator",
        "AsyncIterable",
        "AsyncIterator",
        "Awaitable",
        "Callable",
        "ChainMap",
        "ClassVar",
        "Collection",
        "Container",
        "ContextManager",
        "Coroutine",
        "Counter",
        "DefaultDict",
        "Deque",
        "Dict",
        "Final",
        "FrozenSet",
        "Generator",
        "Generic",
        "ItemsView",
        "Iterable",
        "Iterator",
        "KeysView",
        "List",
        "Mapping",
        "MappingView",
        "Match",
        "MutableMapping",
        "MutableSequence",
        "MutableSet",
        "Optional",
        "OrderedDict",
        "Pattern",
        "Reversible",
        "Sequence",
        "Set",
        "Tuple",
        "Type",
        "Union",
        "ValuesView",
        "dict",
        "frozenset",
        "list",
        "set",
        "tuple",
        "type",
    }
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


_COMPREHENSION_NODES = (
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _extract_target_names(target: ast.AST) -> Set[str]:
    """Extracts bound identifier names from an assignment/comprehension target."""
    return {
        sub.id
        for sub in ast.walk(target)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store)
    }


def _collect_scope_bound_names(
    stmts: Sequence[ast.stmt], *, include_bare_annassign: bool = True
) -> Tuple[Set[str], Set[str]]:
    """Collects (all_bound, non_import_bound) names directly within a block.

    Does not descend into nested callable/class scopes or treat comprehension
    loop targets as bound in the enclosing scope (while preserving PEP 572
    walrus ``:=`` bindings inside comprehensions).
    """
    all_bound: Set[str] = set()
    non_import_bound: Set[str] = set()
    stack: List[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            all_bound.add(node.name)
            non_import_bound.add(node.name)
            continue
        if isinstance(node, ast.Lambda):
            continue
        if isinstance(node, _COMPREHENSION_NODES):
            comp_stack: List[ast.AST] = list(ast.iter_child_nodes(node))
            while comp_stack:
                c_node = comp_stack.pop()
                if isinstance(
                    c_node,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
                ):
                    continue
                if isinstance(c_node, ast.NamedExpr) and isinstance(
                    c_node.target, ast.Name
                ):
                    all_bound.add(c_node.target.id)
                    non_import_bound.add(c_node.target.id)
                comp_stack.extend(ast.iter_child_nodes(c_node))
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    all_bound.add(alias.asname or alias.name.split(".", 1)[0])
            continue
        if (
            not include_bare_annassign
            and isinstance(node, ast.AnnAssign)
            and node.value is None
            and isinstance(node.target, ast.Name)
        ):
            stack.append(node.annotation)
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            all_bound.add(node.id)
            non_import_bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and isinstance(node.name, str):
            all_bound.add(node.name)
            non_import_bound.add(node.name)
        stack.extend(ast.iter_child_nodes(node))
    return all_bound, non_import_bound


_IGNORED_TOKEN_TYPES: FrozenSet[int] = frozenset(
    {
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.COMMENT,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
    }
)


def _find_py310_parenthesized_with_errors(text: str, rel_path: str) -> List[str]:
    """Detects Python 3.10+ parenthesized multi-item or `as`-bound `with (...)` syntax."""
    if "with" not in text:
        return []
    sig_tokens: List[Tuple[int, str, int]] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type not in _IGNORED_TOKEN_TYPES:
                sig_tokens.append((tok.type, tok.string, tok.start[0]))
    except (tokenize.TokenError, IndentationError):
        return []

    errors: List[str] = []
    total = len(sig_tokens)
    for idx, (tok_type, tok_str, line_no) in enumerate(sig_tokens):
        if tok_type != tokenize.NAME or tok_str != "with":
            continue
        if idx > 0 and sig_tokens[idx - 1][0] == tokenize.OP and sig_tokens[idx - 1][1] == ".":
            continue
        if idx + 1 >= total:
            continue
        next_type, next_str, _ = sig_tokens[idx + 1]
        if next_type != tokenize.OP or next_str != "(":
            continue
        depth = 1
        saw_multi_or_as = False
        j = idx + 2
        while j < total and depth > 0:
            t_type, t_str, _ = sig_tokens[j]
            if t_type == tokenize.OP and t_str in ("(", "[", "{"):
                depth += 1
            elif t_type == tokenize.OP and t_str in (")", "]", "}"):
                depth -= 1
            elif depth == 1 and (
                (t_type == tokenize.OP and t_str == ",")
                or (t_type == tokenize.NAME and t_str == "as")
            ):
                saw_multi_or_as = True
            j += 1
        if (
            depth == 0
            and saw_multi_or_as
            and j < total
            and sig_tokens[j][0] == tokenize.OP
            and sig_tokens[j][1] == ":"
        ):
            errors.append(
                f"{rel_path}:{line_no}: Parenthesized 'with (...)' context managers require Python 3.10+"
            )
    return errors


def _extract_string_quote_delim(raw_token: str) -> str:
    """Extracts the opening quote delimiter (`\"`, `'`, `\"\"\"`, or `'''`) from a string/f-string token."""
    body = raw_token.lstrip("fFrRuUbB")
    if body.startswith(('"""', "'''")):
        return body[:3]
    return body[:1]


def _find_py312_pep701_fstring_errors(text: str, rel_path: str) -> List[str]:
    """Detects Python 3.12+ PEP 701 f-string syntax (quote reuse, backslashes, comments, newlines)."""
    fstart_tok = getattr(tokenize, "FSTRING_START", None)
    fmiddle_tok = getattr(tokenize, "FSTRING_MIDDLE", None)
    fend_tok = getattr(tokenize, "FSTRING_END", None)
    if fstart_tok is None or fend_tok is None:
        return []
    if "f" not in text and "F" not in text:
        return []
    errors: List[str] = []
    f_stack: List[Tuple[str, int]] = []
    reported_lines: Set[Tuple[int, str]] = set()
    prev_had_active_expr = False
    prev_end_line: Optional[int] = None
    prev_tok_type: Optional[int] = None

    def _add_err(line_no: int, kind: str, msg: str) -> None:
        key = (line_no, kind)
        if key not in reported_lines:
            reported_lines.add(key)
            errors.append(f"{rel_path}:{line_no}: {msg}")

    try:
        tok_iter = tokenize.generate_tokens(io.StringIO(text).readline)
        for tok in tok_iter:
            tok_type = tok.type
            tok_str = tok.string
            line_no = tok.start[0]
            if (
                prev_had_active_expr
                and prev_end_line is not None
                and prev_tok_type != fmiddle_tok
                and (
                    line_no > prev_end_line + 1
                    if prev_tok_type == tokenize.NL
                    else line_no > prev_end_line
                )
                and tok_type not in (tokenize.ENDMARKER, tokenize.NEWLINE)
            ):
                _add_err(
                    prev_end_line + 1 if prev_tok_type == tokenize.NL else prev_end_line,
                    "backslash",
                    "PEP 701 backslash inside f-string '{...}' expression requires Python 3.12+",
                )
            if tok_type == fstart_tok:
                delim = _extract_string_quote_delim(tok_str)
                active_outer_qs = [q for q, depth in f_stack if depth > 0]
                if active_outer_qs and any(oq in tok_str for oq in active_outer_qs):
                    _add_err(
                        line_no,
                        "quote",
                        "PEP 701 f-string quote reuse inside '{...}' requires Python 3.12+",
                    )
                f_stack.append((delim, 0))
            elif tok_type == fend_tok:
                if f_stack:
                    f_stack.pop()
            elif f_stack:
                if tok_type == tokenize.OP and tok_str == "{":
                    outer_q, depth = f_stack[-1]
                    f_stack[-1] = (outer_q, depth + 1)
                elif tok_type == tokenize.OP and tok_str == "}":
                    outer_q, depth = f_stack[-1]
                    f_stack[-1] = (outer_q, max(0, depth - 1))
                else:
                    frames_to_check = (
                        f_stack[:-1] if tok_type == fmiddle_tok else f_stack
                    )
                    active_outer_qs = [q for q, depth in frames_to_check if depth > 0]
                    if active_outer_qs:
                        if tok_type in (tokenize.STRING, fmiddle_tok) and any(
                            oq in tok_str for oq in active_outer_qs
                        ):
                            _add_err(
                                line_no,
                                "quote",
                                "PEP 701 f-string quote reuse inside '{...}' requires Python 3.12+",
                            )
                        if "\\" in tok_str:
                            _add_err(
                                line_no,
                                "backslash",
                                "PEP 701 backslash inside f-string '{...}' expression requires Python 3.12+",
                            )
                        elif tok_type == tokenize.COMMENT:
                            _add_err(
                                line_no,
                                "comment",
                                "PEP 701 comment inside f-string '{...}' expression requires Python 3.12+",
                            )
                        if (
                            tok_type == tokenize.NL
                            or "\n" in tok_str
                            or "\r" in tok_str
                        ) and any(len(oq) == 1 for oq in active_outer_qs):
                            _add_err(
                                line_no,
                                "newline",
                                "PEP 701 multiline expression inside single-quoted f-string requires Python 3.12+",
                            )
            prev_had_active_expr = any(depth > 0 for _, depth in f_stack)
            prev_end_line = tok.end[0]
            prev_tok_type = tok_type
    except (tokenize.TokenError, IndentationError):
        return errors
    return errors


def _slice_utf8_source_span(
    line_bytes: Sequence[bytes],
    start_line: int,
    start_col: int,
    end_line: int,
    end_col: int,
) -> Optional[str]:
    """Extracts the UTF-8 source slice between 1-based AST (line, byte_col) coordinates."""
    if (
        start_line < 1
        or end_line < start_line
        or end_line > len(line_bytes)
        or start_col < 0
        or end_col < 0
    ):
        return None
    if start_line == end_line:
        chunk = line_bytes[start_line - 1][start_col:end_col]
    else:
        parts = [
            line_bytes[start_line - 1][start_col:],
            *line_bytes[start_line : end_line - 1],
            line_bytes[end_line - 1][:end_col],
        ]
        chunk = b"".join(parts)
    return chunk.decode("utf-8", errors="replace")


def _is_unparenthesized_starred_tuple_slice(
    slc: ast.Tuple, line_bytes: Sequence[bytes]
) -> bool:
    """Returns True when an ast.Tuple subscript slice has a direct ast.Starred outside parentheses."""
    first_star = next((elt for elt in slc.elts if isinstance(elt, ast.Starred)), None)
    if first_star is None:
        return False
    s_line = getattr(slc, "lineno", None)
    s_col = getattr(slc, "col_offset", None)
    e_line = getattr(first_star, "lineno", None)
    e_col = getattr(first_star, "col_offset", None)
    if not (
        isinstance(s_line, int)
        and isinstance(s_col, int)
        and isinstance(e_line, int)
        and isinstance(e_col, int)
    ):
        return True
    prefix = _slice_utf8_source_span(line_bytes, s_line, s_col, e_line, e_col)
    if prefix is None:
        return True
    if not prefix.strip():
        return True
    depth = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(prefix).readline):
            if tok.type == tokenize.OP:
                if tok.string in ("(", "[", "{"):
                    depth += 1
                elif tok.string in (")", "]", "}"):
                    depth = max(0, depth - 1)
    except (tokenize.TokenError, IndentationError):
        return depth == 0
    return depth == 0


def _find_py311_starred_subscript_errors(
    tree: ast.AST, rel_path: str, text: str = ""
) -> List[str]:
    """Detects Python 3.11+ PEP 646 starred expressions inside subscript slices."""
    errors: List[str] = []
    line_bytes: Optional[List[bytes]] = None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        slc = node.slice
        if isinstance(slc, ast.Starred):
            has_starred = True
        elif isinstance(slc, ast.Tuple) and any(
            isinstance(elt, ast.Starred) for elt in slc.elts
        ):
            if text:
                if line_bytes is None:
                    line_bytes = [
                        m.group(0).encode("utf-8")
                        for m in re.finditer(r"[^\r\n]*(?:\r\n|\r|\n|$)", text)
                        if m.group(0)
                    ]
                has_starred = _is_unparenthesized_starred_tuple_slice(slc, line_bytes)
            else:
                has_starred = True
        else:
            has_starred = False
        if has_starred:
            lineno = getattr(node, "lineno", 1) or 1
            errors.append(
                f"{rel_path}:{lineno}: Starred expression in subscript (PEP 646) requires Python 3.11+"
            )
    return errors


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


def _expr_contains_bitor(
    node: ast.AST, *, allow_arbitrary_subscript: bool = False
) -> bool:
    """Returns True when a type expression contains a PEP 604 union pipe (`|`), ignoring value expressions."""
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.BitOr):
            return True
        return _expr_contains_bitor(
            node.left, allow_arbitrary_subscript=allow_arbitrary_subscript
        ) or _expr_contains_bitor(
            node.right, allow_arbitrary_subscript=allow_arbitrary_subscript
        )
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(
            _expr_contains_bitor(elt, allow_arbitrary_subscript=allow_arbitrary_subscript)
            for elt in node.elts
        )
    if isinstance(node, ast.Subscript):
        base_name = _call_target_name(node.value)
        leaf = base_name.rsplit(".", 1)[-1] if base_name is not None else ""
        if leaf == "Annotated":
            if isinstance(node.slice, ast.Tuple) and node.slice.elts:
                return _expr_contains_bitor(
                    node.slice.elts[0], allow_arbitrary_subscript=True
                )
            return False
        if leaf == "Literal":
            return False
        if allow_arbitrary_subscript or leaf in _KNOWN_SUBSCRIPTABLE_TYPE_NAMES:
            return _expr_contains_bitor(
                node.slice, allow_arbitrary_subscript=allow_arbitrary_subscript
            )
        return False
    return False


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
        self._scope_kinds: List[str] = []
        self._guarded_hasattrs: List[Set[Tuple[str, str]]] = []
        self._module_aliases: List[Dict[str, str]] = []
        self._symbol_aliases: List[Dict[str, str]] = []
        self._bound_scopes: List[Set[str]] = []
        self._non_import_locals: List[Set[str]] = []

    def _report(self, node: ast.AST, msg: str) -> None:
        lineno = getattr(node, "lineno", 1) or 1
        self.errors.append(f"{self.rel_path}:{lineno}: {msg}")

    def _push_scope(
        self,
        kind: str,
        all_bound: Set[str],
        non_import_bound: Set[str],
    ) -> None:
        self._scope_kinds.append(kind)
        self._bound_scopes.append(all_bound)
        self._non_import_locals.append(non_import_bound)
        self._module_aliases.append({})
        self._symbol_aliases.append({})

    def _pop_scope(self) -> None:
        self._scope_kinds.pop()
        self._bound_scopes.pop()
        self._non_import_locals.pop()
        self._module_aliases.pop()
        self._symbol_aliases.pop()

    def _iter_visible_scope_indices(self) -> List[int]:
        """Returns scope indices visible from the current lexical scope under PEP 227."""
        top = len(self._scope_kinds) - 1
        return [
            idx
            for idx in range(top, -1, -1)
            if idx == top or self._scope_kinds[idx] != "class"
        ]

    def _is_locally_bound(self, name: str) -> bool:
        return any(
            name in self._bound_scopes[idx]
            for idx in self._iter_visible_scope_indices()
        )

    def _is_attr_guarded_by_hasattr(self, local_obj: str, attr: str) -> bool:
        return any((local_obj, attr) in frame for frame in self._guarded_hasattrs)

    def _resolve_module_name(self, name: str) -> Optional[str]:
        for idx in self._iter_visible_scope_indices():
            if name in self._module_aliases[idx]:
                return self._module_aliases[idx][name]
            if name in self._symbol_aliases[idx]:
                return self._symbol_aliases[idx][name]
            if name in self._non_import_locals[idx]:
                return None
        return name

    def _resolve_call_target(self, target: Optional[str]) -> Optional[str]:
        if target is None:
            return None
        if "." not in target:
            for idx in self._iter_visible_scope_indices():
                if target in self._symbol_aliases[idx]:
                    return self._symbol_aliases[idx][target]
                if target in self._module_aliases[idx]:
                    return self._module_aliases[idx][target]
                if target in self._non_import_locals[idx]:
                    return None
            return target
        root, rest = target.split(".", 1)
        resolved_root = self._resolve_module_name(root)
        if resolved_root is None:
            return None
        return f"{resolved_root}.{rest}"

    def _is_known_runtime_type_expr(self, expr: ast.AST) -> bool:
        """Returns True when expr is an unshadowed builtin or typing/collections.abc type expression."""
        if isinstance(expr, ast.Constant) and expr.value is None:
            return True
        if isinstance(expr, ast.Name):
            if expr.id in _PY39_BUILTIN_TYPE_NAMES and not self._is_locally_bound(
                expr.id
            ):
                return True
            resolved = self._resolve_call_target(expr.id)
            if resolved and "." in resolved:
                mod, attr = resolved.rsplit(".", 1)
                if mod in ("typing", "typing_extensions", "collections.abc"):
                    return attr not in _TYPING_NON_TYPE_CALLABLES
            return False
        if isinstance(expr, ast.Attribute):
            resolved = self._resolve_call_target(_call_target_name(expr))
            if resolved and "." in resolved:
                mod, attr = resolved.rsplit(".", 1)
                if mod in ("typing", "typing_extensions", "collections.abc"):
                    return attr not in _TYPING_NON_TYPE_CALLABLES
            return False
        if isinstance(expr, ast.Subscript):
            return self._is_known_runtime_type_expr(expr.value)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            return self._is_known_runtime_type_expr(
                expr.left
            ) or self._is_known_runtime_type_expr(expr.right)
        return False

    def _visit_annotation(
        self, node: Optional[ast.AST], *, evaluated_at_runtime: bool
    ) -> None:
        if node is None:
            return
        if evaluated_at_runtime and not self._has_future_annotations:
            if self._guarded_depth == 0 and _expr_contains_bitor(
                node, allow_arbitrary_subscript=True
            ):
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
        all_bound, non_imp = _collect_scope_bound_names(
            node.body, include_bare_annassign=False
        )
        self._push_scope("module", all_bound, non_imp)
        try:
            self.generic_visit(node)
        finally:
            self._pop_scope()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)

    def _is_skipif_version_decorator(self, dec: ast.AST) -> bool:
        if not isinstance(dec, ast.Call):
            return False
        resolved = self._resolve_call_target(_call_target_name(dec.func))
        if resolved not in ("pytest.mark.skipif", "unittest.skipIf"):
            return False
        cond_node: Optional[ast.AST] = dec.args[0] if dec.args else None
        if cond_node is None:
            for kw in dec.keywords:
                if kw.arg == "condition":
                    cond_node = kw.value
                    break
        return cond_node is not None and _is_inverse_version_guard_test(cond_node)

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

        body_all, body_non_imp = _collect_scope_bound_names(node.body)
        param_names = {arg.arg for arg in all_args}
        is_skipif_guarded = any(
            self._is_skipif_version_decorator(dec) for dec in node.decorator_list
        )
        self._push_scope("function", param_names | body_all, param_names | body_non_imp)
        if is_skipif_guarded:
            self._guarded_depth += 1
        saved_try = (
            self._try_mod_import_depth,
            self._try_sym_import_depth,
            self._try_attr_depth,
        )
        self._try_mod_import_depth = 0
        self._try_sym_import_depth = 0
        self._try_attr_depth = 0
        try:
            for stmt in node.body:
                self.visit(stmt)
        finally:
            (
                self._try_mod_import_depth,
                self._try_sym_import_depth,
                self._try_attr_depth,
            ) = saved_try
            if is_skipif_guarded:
                self._guarded_depth -= 1
            self._pop_scope()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)
        self._push_scope("class", set(), set())
        try:
            for stmt in node.body:
                self.visit(stmt)
                s_all, s_non_imp = _collect_scope_bound_names(
                    [stmt], include_bare_annassign=False
                )
                self._bound_scopes[-1].update(s_all)
                self._non_import_locals[-1].update(s_non_imp)
        finally:
            self._pop_scope()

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
        param_names = {arg.arg for arg in all_args}
        self._push_scope("lambda", param_names, set(param_names))
        saved_try = (
            self._try_mod_import_depth,
            self._try_sym_import_depth,
            self._try_attr_depth,
        )
        self._try_mod_import_depth = 0
        self._try_sym_import_depth = 0
        self._try_attr_depth = 0
        try:
            self.visit(node.body)
        finally:
            (
                self._try_mod_import_depth,
                self._try_sym_import_depth,
                self._try_attr_depth,
            ) = saved_try
            self._pop_scope()

    def _visit_comprehension_node(
        self,
        generators: Sequence[ast.comprehension],
        body_exprs: Sequence[ast.AST],
    ) -> None:
        if generators:
            self.visit(generators[0].iter)
        comp_targets: Set[str] = set()
        for gen in generators:
            comp_targets.update(_extract_target_names(gen.target))
        self._push_scope("comprehension", comp_targets, set(comp_targets))
        try:
            for idx, gen in enumerate(generators):
                if idx > 0:
                    self.visit(gen.iter)
                self.visit(gen.target)
                for cond in gen.ifs:
                    self.visit(cond)
            for expr in body_exprs:
                self.visit(expr)
        finally:
            self._pop_scope()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension_node(node.generators, (node.elt,))

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension_node(node.generators, (node.elt,))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension_node(node.generators, (node.elt,))

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension_node(node.generators, (node.key, node.value))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        in_eval_scope = bool(
            self._scope_kinds and self._scope_kinds[-1] in ("module", "class")
        )
        self._visit_annotation(
            node.annotation, evaluated_at_runtime=in_eval_scope
        )
        if node.value is not None:
            self.visit(node.value)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if not isinstance(node.op, ast.And):
            self.generic_visit(node)
            return
        accum_hasattrs: Set[Tuple[str, str]] = set()
        version_guarded = False
        for val in node.values:
            if version_guarded:
                self._guarded_depth += 1
            if accum_hasattrs:
                self._guarded_hasattrs.append(set(accum_hasattrs))
            try:
                self.visit(val)
            finally:
                if accum_hasattrs:
                    self._guarded_hasattrs.pop()
                if version_guarded:
                    self._guarded_depth -= 1
            accum_hasattrs.update(_extract_hasattr_guards(val))
            if _is_version_guard_test(val) or _is_type_checking_test(val):
                version_guarded = True

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if (
            self._guarded_depth == 0
            and self._in_annotation == 0
            and isinstance(node.op, ast.BitOr)
        ):
            if (
                (isinstance(node.left, ast.Constant) and node.left.value is None)
                or (isinstance(node.right, ast.Constant) and node.right.value is None)
            ):
                self._report(
                    node,
                    "PEP 604 union syntax with None (T | None) requires Python 3.10+",
                )
            elif (
                self._is_known_runtime_type_expr(node.left)
                or self._is_known_runtime_type_expr(node.right)
            ):
                self._report(
                    node,
                    "PEP 604 union syntax (A | B) requires Python 3.10+",
                )
        self.generic_visit(node)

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
            if self._module_aliases:
                self._module_aliases[-1][local_name] = (
                    alias.name if alias.asname else root_mod
                )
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
            for alias in node.names:
                if alias.name != "*":
                    local_name = alias.asname or alias.name
                    if self._bound_scopes:
                        self._bound_scopes[-1].add(local_name)
                    if self._non_import_locals:
                        self._non_import_locals[-1].add(local_name)
                    if self._module_aliases:
                        self._module_aliases[-1].pop(local_name, None)
                    if self._symbol_aliases:
                        self._symbol_aliases[-1].pop(local_name, None)
            return
        for alias in node.names:
            if alias.name != "*":
                local_name = alias.asname or alias.name
                if self._symbol_aliases:
                    self._symbol_aliases[-1][local_name] = f"{node.module}.{alias.name}"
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
            resolved_mod = self._resolve_module_name(node.value.id)
            if resolved_mod is not None:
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
            if (
                target
                in (
                    "isinstance",
                    "builtins.isinstance",
                    "issubclass",
                    "builtins.issubclass",
                )
                and len(node.args) >= 2
            ):
                if _expr_contains_bitor(node.args[1]):
                    self._report(
                        node,
                        f"PEP 604 union syntax in {target}(..., A | B) requires Python 3.10+",
                    )
            elif target in ("cast", "typing.cast", "typing_extensions.cast"):
                cast_typ: Optional[ast.AST] = node.args[0] if node.args else None
                if cast_typ is None:
                    for kw in node.keywords:
                        if kw.arg == "typ":
                            cast_typ = kw.value
                            break
                if cast_typ is not None and _expr_contains_bitor(
                    cast_typ, allow_arbitrary_subscript=True
                ):
                    self._report(
                        node,
                        "PEP 604 union syntax in typing.cast(A | B, ...) requires Python 3.10+",
                    )
            elif target in ("TypeVar", "typing.TypeVar", "typing_extensions.TypeVar"):
                tv_exprs: List[ast.AST] = list(node.args[1:])
                for kw in node.keywords:
                    if kw.arg == "default":
                        if target != "typing_extensions.TypeVar":
                            self._report(
                                node,
                                "typing.TypeVar(..., default=...) requires Python 3.13+",
                            )
                        tv_exprs.append(kw.value)
                    elif kw.arg == "bound":
                        tv_exprs.append(kw.value)
                if any(
                    _expr_contains_bitor(expr, allow_arbitrary_subscript=True)
                    for expr in tv_exprs
                ):
                    self._report(
                        node,
                        "PEP 604 union syntax in typing.TypeVar(...) requires Python 3.10+",
                    )
            elif target in ("NewType", "typing.NewType", "typing_extensions.NewType"):
                nt_typ: Optional[ast.AST] = (
                    node.args[1] if len(node.args) >= 2 else None
                )
                if nt_typ is None:
                    for kw in node.keywords:
                        if kw.arg == "tp":
                            nt_typ = kw.value
                            break
                if nt_typ is not None and _expr_contains_bitor(
                    nt_typ, allow_arbitrary_subscript=True
                ):
                    self._report(
                        node,
                        "PEP 604 union syntax in typing.NewType(...) requires Python 3.10+",
                    )
            elif target in ("zip", "builtins.zip"):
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
            syntax_errors.extend(_find_py310_parenthesized_with_errors(text, rel_str))
            syntax_errors.extend(_find_py312_pep701_fstring_errors(text, rel_str))
            syntax_errors.extend(
                _find_py311_starred_subscript_errors(tree, rel_str, text=text)
            )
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
