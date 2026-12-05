"""Tests for Python 3.10+ modernizations and Python 3.15 AST/builtin compatibility."""

from __future__ import annotations

import ast
import builtins
import sys
from typing import Any

import pytest

from pydoppelgangerhunt.canonical_path import CanonicalPath
from pydoppelgangerhunt.cli import EffectiveScanConfig
from pydoppelgangerhunt.fixer._df_closures import (
    _EAGER_CONSUMER_NAMES,
    _is_eagerly_consumed_genexp,
)
from pydoppelgangerhunt.fixer._df_visitors import (
    _FuncScopeVisitor,
    _extract_pattern_bound_name,
)
from pydoppelgangerhunt.fixer.patch import (
    _extract_helper_symbols,
    _parse_import_node_statements,
)
from pydoppelgangerhunt.fixer.scope import _ScopeVisitor
from pydoppelgangerhunt.fixer.source import (
    _find_module_helper_insertion_index,
    _get_module_imported_names,
)
from pydoppelgangerhunt.fixer.synthesis import _unwrap_iterable_item_type
from pydoppelgangerhunt.parser import get_ast_tokens


def _build_unpacking_dictcomp_module() -> ast.Module:
    """Constructs an AST representing `def f(dicts): return {**(item | extra) for item in dicts}`
    with `DictComp.value = None` (PEP 798 Python 3.15 shape)."""
    dict_comp = ast.DictComp(
        key=ast.BinOp(
            left=ast.Name(id="item", ctx=ast.Load()),
            op=ast.BitOr(),
            right=ast.Name(id="extra", ctx=ast.Load()),
        ),
        value=None,  # type: ignore[arg-type]
        generators=[
            ast.comprehension(
                target=ast.Name(id="item", ctx=ast.Store()),
                iter=ast.Name(id="dicts", ctx=ast.Load()),
                ifs=[],
                is_async=0,
            )
        ],
    )
    fn = ast.FunctionDef(
        name="merge_all",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="dicts")],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=[ast.Return(value=dict_comp)],
        decorator_list=[],
        returns=None,
    )
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    return mod


def test_dictcomp_unpacking_none_value_handled_in_func_scope_visitor() -> None:
    """_FuncScopeVisitor visits DictComp.key without crashing when DictComp.value is None."""
    mod = _build_unpacking_dictcomp_module()
    fn = mod.body[0]
    assert isinstance(fn, ast.FunctionDef)
    visitor = _FuncScopeVisitor()
    visitor.params.add("dicts")
    for stmt in fn.body:
        visitor.visit(stmt)
    assert "extra" in visitor.direct_loads
    assert "item" not in visitor.direct_loads


def test_dictcomp_unpacking_none_value_handled_in_scope_visitor() -> None:
    """_ScopeVisitor visits DictComp.key without crashing when DictComp.value is None."""
    mod = _build_unpacking_dictcomp_module()
    visitor = _ScopeVisitor()
    visitor.visit(mod)
    assert "extra" in visitor.loads
    assert "item" not in visitor.loads


def test_dictcomp_unpacking_none_value_handled_in_extract_helper_symbols() -> None:
    """_extract_helper_symbols collects free names from DictComp.key when DictComp.value is None."""
    mod = _build_unpacking_dictcomp_module()
    free_names, defined_names, _ = _extract_helper_symbols(mod)
    assert "extra" in free_names
    assert "item" not in free_names
    assert "merge_all" in defined_names


@pytest.mark.skipif(sys.version_info < (3, 15), reason="PEP 798 syntax requires Python 3.15+")
def test_pep798_native_comprehension_unpacking_syntax() -> None:
    """Parses and inspects real Python 3.15 unpacking comprehensions without errors."""
    code = (
        "def combine(dicts, matrix, fallback):\n"
        "    merged = {**(d | fallback | OUTER_DEFAULT) for d in dicts}\n"
        "    flat = [*(row + OUTER_LIST) for row in matrix]\n"
        "    unique = {*row for row in matrix}\n"
        "    stream = (*row for row in matrix)\n"
        "    return merged, flat, unique, list(stream)\n"
    )
    tree = ast.parse(code)
    free_names, _, _ = _extract_helper_symbols(tree)
    assert "OUTER_DEFAULT" in free_names
    assert "OUTER_LIST" in free_names
    assert "d" not in free_names
    assert "row" not in free_names
    assert "fallback" not in free_names

    tokens = get_ast_tokens(tree.body[0])
    assert "DictComp" in tokens
    assert "Starred" in tokens


@pytest.mark.parametrize(
    ("source", "is_lazy", "expected_stmt"),
    [
        ("import json", 1, "lazy import json"),
        ("import json as js", 1, "lazy import json as js"),
        ("from os import path", 1, "lazy from os import path"),
        ("from os import path as p", 1, "lazy from os import path as p"),
        ("import json", 0, "import json"),
        ("from os import path", 0, "from os import path"),
    ],
)
def test_parse_import_node_statements_preserves_lazy_flag(
    source: str,
    is_lazy: int,
    expected_stmt: str,
) -> None:
    """_parse_import_node_statements prefixes `lazy ` iff `is_lazy` is truthy."""
    node: Any = ast.parse(source).body[0]
    node.is_lazy = is_lazy
    name_stmts, wildcards = _parse_import_node_statements(node)
    assert wildcards == []
    assert len(name_stmts) == 1
    assert name_stmts[0][1] == expected_stmt


@pytest.mark.parametrize(
    ("source", "is_lazy", "expected_token"),
    [
        ("import json", 1, "LazyImport"),
        ("from os import path", 1, "LazyImportFrom"),
        ("import json", 0, "Import"),
        ("from os import path", 0, "ImportFrom"),
    ],
)
def test_get_ast_tokens_distinguishes_lazy_imports(
    source: str,
    is_lazy: int,
    expected_token: str,
) -> None:
    """get_ast_tokens emits LazyImport/LazyImportFrom when is_lazy=1 and Import/ImportFrom when 0."""
    tree = ast.parse(source)
    node: Any = tree.body[0]
    node.is_lazy = is_lazy
    tokens = get_ast_tokens(tree)
    assert expected_token in tokens


@pytest.mark.skipif(sys.version_info < (3, 15), reason="PEP 810 syntax requires Python 3.15+")
def test_pep810_native_lazy_import_syntax() -> None:
    """Native Python 3.15 lazy import syntax preserves the lazy prefix and distinct AST tokens."""
    tree = ast.parse("lazy import json\nlazy from pathlib import Path as P\n")
    imp_node = tree.body[0]
    from_node = tree.body[1]
    assert isinstance(imp_node, ast.Import)
    assert isinstance(from_node, ast.ImportFrom)
    assert _parse_import_node_statements(imp_node)[0] == [("json", "lazy import json")]
    assert _parse_import_node_statements(from_node)[0] == [
        ("P", "lazy from pathlib import Path as P")
    ]
    tokens = get_ast_tokens(tree)
    assert "LazyImport" in tokens
    assert "LazyImportFrom" in tokens


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        ("frozendict[str, int]", "str"),
        ("frozenset[int]", "int"),
        ("FrozenSet[bytes]", "bytes"),
        ("frozendict[int | str, float]", "Union[int, str]"),
    ],
)
def test_unwrap_iterable_item_type_frozen_containers(annotation: str, expected: str) -> None:
    """_unwrap_iterable_item_type supports frozendict, frozenset, and FrozenSet annotations."""
    assert _unwrap_iterable_item_type(annotation) == expected


def test_frozendict_eager_consumer_matches_runtime_builtins() -> None:
    """frozendict is listed as an eager generator consumer iff present in runtime builtins."""
    has_builtin = hasattr(builtins, "frozendict")
    assert ("frozendict" in _EAGER_CONSUMER_NAMES) is has_builtin

    tree = ast.parse("frozendict((k, v) for k, v in items)")
    expr_stmt = tree.body[0]
    assert isinstance(expr_stmt, ast.Expr)
    call = expr_stmt.value
    assert isinstance(call, ast.Call)
    genexp = call.args[0]
    assert isinstance(genexp, ast.GeneratorExp)
    parent_map: dict[ast.AST, ast.AST] = {genexp: call}
    assert _is_eagerly_consumed_genexp(genexp, parent_map) is has_builtin
    assert (
        _is_eagerly_consumed_genexp(genexp, parent_map, shadowed_names={"frozendict"})
        is False
    )


def test_module_match_conditional_imports_detected_and_positioned() -> None:
    """Module-level imports inside `match` blocks are detected and kept above helper insertion."""
    src = (
        "match mode:\n"
        "    case 'a':\n"
        "        import alpha\n"
        "    case _:\n"
        "        from beta import tool\n"
        "\n"
        "def run():\n"
        "    return 1\n"
    )
    imported = _get_module_imported_names(src, include_conditional=True)
    assert {"alpha", "tool"} <= imported
    unconditional = _get_module_imported_names(src, include_conditional=False)
    assert "alpha" not in unconditional
    assert "tool" not in unconditional

    lines = src.splitlines(keepends=True)
    insert_idx = _find_module_helper_insertion_index(lines)
    assert insert_idx >= 5


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        (ast.MatchAs(pattern=None, name="x"), "x"),
        (ast.MatchAs(pattern=None, name="_"), None),
        (ast.MatchAs(pattern=None, name=None), None),
        (ast.MatchStar(name="rest"), "rest"),
        (ast.MatchStar(name="_"), None),
        (ast.MatchMapping(keys=[], patterns=[], rest="kw"), "kw"),
        (ast.MatchMapping(keys=[], patterns=[], rest="_"), None),
        (ast.Name(id="not_a_pattern", ctx=ast.Load()), None),
    ],
)
def test_extract_pattern_bound_name_cases(node: ast.AST, expected: str | None) -> None:
    """_extract_pattern_bound_name extracts non-wildcard match targets and ignores other nodes."""
    assert _extract_pattern_bound_name(node) == expected


def test_public_dataclasses_define_slots() -> None:
    """Public frozen dataclasses use __slots__ to avoid per-instance __dict__ allocation."""
    assert "__slots__" in CanonicalPath.__dict__
    assert "__slots__" in EffectiveScanConfig.__dict__
    cp = CanonicalPath(raw="src/mod.py", repo_relative="src/mod.py")
    assert not hasattr(cp, "__dict__")
    assert cp.display_path == "src/mod.py"
