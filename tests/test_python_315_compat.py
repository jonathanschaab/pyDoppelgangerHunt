"""Tests for Python 3.10+ modernizations and Python 3.15 AST/builtin compatibility."""

from __future__ import annotations

import ast
import builtins
from pathlib import Path
import subprocess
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
    _FilePatchPlan,
    _extract_helper_symbols,
    _parse_import_node_statements,
    _render_file_patch_plan,
    _validate_module_helper_ordering,
    generate_refactoring_patch,
)
from pydoppelgangerhunt.fixer.scope import _ScopeVisitor
from pydoppelgangerhunt.fixer.source import (
    _find_module_helper_insertion_index,
    _get_module_imported_names,
)
from pydoppelgangerhunt.fixer.synthesis import _unwrap_iterable_item_type
from pydoppelgangerhunt.parser import get_ast_tokens, harvest_file_units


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


def _apply_patch_and_run(tmp_path: Path, source: str, patch_text: str) -> str:
    """Applies a unified diff with git apply inside tmp_path and executes the patched script."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    patch_file = tmp_path / "refactor.patch"
    patch_file.write_text(patch_text, encoding="utf-8")
    apply_proc = subprocess.run(
        ["git", "apply", str(patch_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert apply_proc.returncode == 0, f"git apply failed: {apply_proc.stderr}\n{patch_text}"
    mod_file = tmp_path / "mod.py"
    patched_text = mod_file.read_text(encoding="utf-8")
    assert patched_text != source
    run_orig = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        check=True,
    )
    run_patched = subprocess.run(
        [sys.executable, str(mod_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_patched.returncode == 0, (
        f"Patched execution failed:\nSTDERR: {run_patched.stderr}\nSOURCE:\n{patched_text}"
    )
    assert run_patched.stdout == run_orig.stdout
    return patched_text


@pytest.mark.parametrize(
    ("source", "anchor"),
    [
        (
            'mode = "a"\n'
            "items = [1, 4, 9]\n"
            "match mode:\n"
            '    case "a":\n'
            "        import math\n"
            "        r1 = [math.sqrt(x) + x * 2 for x in items if x > 0]\n"
            "        r2 = [math.sqrt(y) + y * 2 for y in items if y > 0]\n"
            "    case _:\n"
            "        r1 = []\n"
            "        r2 = []\n"
            "print(r1, r2)\n",
            "match mode:",
        ),
        (
            "import os\n"
            'mode = "a"\n'
            "items = [1, 4, 9]\n"
            "match mode:\n"
            '    case "a":\n'
            "        import math\n"
            "        r1 = [math.sqrt(x) + x * 2 for x in items if x > 0]\n"
            "        r2 = [math.sqrt(y) + y * 2 for y in items if y > 0]\n"
            "    case _:\n"
            "        r1 = []\n"
            "        r2 = []\n"
            "print(bool(os.name), r1, r2)\n",
            "match mode:",
        ),
        (
            'mode = "a"\n'
            "items = [1, 4, 9]\n"
            'if mode == "a":\n'
            "    import math\n"
            "    r1 = [math.sqrt(x) + x * 2 for x in items if x > 0]\n"
            "    r2 = [math.sqrt(y) + y * 2 for y in items if y > 0]\n"
            "print(r1, r2)\n",
            'if mode == "a":',
        ),
        (
            "items = [1, 4, 9]\n"
            "try:\n"
            "    import math\n"
            "    r1 = [math.sqrt(x) + x * 2 for x in items if x > 0]\n"
            "    r2 = [math.sqrt(y) + y * 2 for y in items if y > 0]\n"
            "except ImportError:\n"
            "    r1 = r2 = []\n"
            "print(r1, r2)\n",
            "try:",
        ),
        (
            "from contextlib import nullcontext\n"
            "items = [1, 4, 9]\n"
            "with nullcontext():\n"
            "    import math\n"
            "    r1 = [math.sqrt(x) + x * 2 for x in items if x > 0]\n"
            "    r2 = [math.sqrt(y) + y * 2 for y in items if y > 0]\n"
            "print(r1, r2)\n",
            "with nullcontext():",
        ),
        (
            "items = [1, 4, 9]\n"
            "r1 = [x * 2 + 1 for x in items if x > 0]\n"
            "r2 = [y * 2 + 1 for y in items if y > 0]\n"
            "import os\n"
            "print(bool(os.name), r1, r2)\n",
            "r1 = _shared_",
        ),
    ],
)
def test_eager_module_comprehension_in_import_block_executes_without_name_error(
    tmp_path: Path,
    source: str,
    anchor: str,
) -> None:
    """Extracted helpers called eagerly inside import blocks are defined before the block."""
    mod_file = tmp_path / "mod.py"
    mod_file.write_text(source, encoding="utf-8")
    units = harvest_file_units(
        str(mod_file), str(tmp_path), min_lines=1, min_tokens=5, comprehensions=True
    )
    comps = [u for u in units if u["kind"] == "comprehension"]
    assert len(comps) >= 2
    patch_text = generate_refactoring_patch(
        [(1.0, comps[0], comps[1])], repo_root=str(tmp_path), replace_clones=True
    )
    assert "def _shared_" in patch_text
    patched_text = _apply_patch_and_run(tmp_path, source, patch_text)
    assert patched_text.index("def _shared_") < patched_text.index(anchor)
    if "import os\nmode" in source:
        assert patched_text.index("import os") < patched_text.index("def _shared_")


def test_match_function_clones_with_eager_import_header_dependency_skipped(
    tmp_path: Path,
) -> None:
    """Skips extracting helpers whose eager header depends on an import inside the match block."""
    source = (
        'mode = "a"\n'
        "match mode:\n"
        '    case "a":\n'
        "        import decimal\n"
        "        def calc_a(x: decimal.Decimal = decimal.Decimal(1)) -> decimal.Decimal:\n"
        "            step = x + decimal.Decimal(2)\n"
        "            return step * decimal.Decimal(3)\n"
        "        def calc_b(y: decimal.Decimal = decimal.Decimal(1)) -> decimal.Decimal:\n"
        "            step = y + decimal.Decimal(2)\n"
        "            return step * decimal.Decimal(3)\n"
        "        out = (calc_a(), calc_b())\n"
    )
    mod_file = tmp_path / "mod.py"
    mod_file.write_text(source, encoding="utf-8")
    units = harvest_file_units(str(mod_file), str(tmp_path), min_lines=2, min_tokens=5)
    fns = [u for u in units if u["name"] in ("calc_a", "calc_b")]
    assert len(fns) == 2
    patch_text = generate_refactoring_patch(
        [(1.0, fns[0], fns[1])], repo_root=str(tmp_path), replace_clones=True
    )
    assert "def _shared_" not in patch_text


def test_match_function_clones_with_postponed_annotations_execute_cleanly(
    tmp_path: Path,
) -> None:
    """With postponed annotations and no eager defaults, helpers inside match extract and run."""
    source = (
        "from __future__ import annotations\n"
        'mode = "a"\n'
        "match mode:\n"
        '    case "a":\n'
        "        import decimal\n"
        "        def calc_a(x: decimal.Decimal) -> decimal.Decimal:\n"
        "            step = x + decimal.Decimal(2)\n"
        "            return step * decimal.Decimal(3)\n"
        "        def calc_b(y: decimal.Decimal) -> decimal.Decimal:\n"
        "            step = y + decimal.Decimal(2)\n"
        "            return step * decimal.Decimal(3)\n"
        "        print(calc_a(decimal.Decimal(1)), calc_b(decimal.Decimal(2)))\n"
    )
    mod_file = tmp_path / "mod.py"
    mod_file.write_text(source, encoding="utf-8")
    units = harvest_file_units(str(mod_file), str(tmp_path), min_lines=2, min_tokens=5)
    fns = [u for u in units if u["name"] in ("calc_a", "calc_b")]
    assert len(fns) == 2
    patch_text = generate_refactoring_patch(
        [(1.0, fns[0], fns[1])], repo_root=str(tmp_path), replace_clones=True
    )
    assert "def _shared_" in patch_text
    patched_text = _apply_patch_and_run(tmp_path, source, patch_text)
    assert patched_text.index("from __future__ import annotations") < patched_text.index(
        "def _shared_"
    )
    assert patched_text.index("def _shared_") < patched_text.index("match mode:")


@pytest.mark.parametrize(
    ("source", "helper_code", "extra_imports", "unit_start", "match_msg"),
    [
        (
            "from __future__ import annotations; r1 = [x for x in items]\n",
            "def _shared_h(items):\n    return [x for x in items]\n",
            [],
            1,
            "cannot insert module helper",
        ),
        (
            "match mode:\n    case 'a':\n        import decimal\n        r1 = f()\n",
            "def _shared_h(x: decimal.Decimal):\n    return x\n",
            [],
            4,
            "decimal",
        ),
        (
            "DEFAULT = 1\nimport os\nmatch mode:\n    case 'a':\n        import math\n        DEFAULT = 2\n        r1 = f()\n",
            "def _shared_h(x=DEFAULT):\n    return x\n",
            [],
            7,
            "DEFAULT",
        ),
        (
            "match mode:\n    case 'a':\n        from ext_mod import *\n        r1 = f()\n",
            "def _shared_h(x: UnboundType):\n    return x\n",
            [],
            4,
            "UnboundType",
        ),
        (
            "CONFIG = {}\nif True:\n    import math\n    CONFIG['default'] = 2\n    r1 = f()\n",
            "def _shared_h(x=CONFIG['default']):\n    return x\n",
            [],
            5,
            "CONFIG",
        ),
        (
            "CONFIG = {}\nif True:\n    import math\n    def g():\n        return _shared_h()\n    r1 = g()\n",
            "def _shared_h(x=CONFIG.get('default')):\n    return x\n",
            [],
            5,
            "CONFIG",
        ),
        (
            "from cfg import Opt\nif True:\n    import math\n    Opt.configure()\n    r1 = f()\n",
            "def _shared_h(x: Opt):\n    return x\n",
            [],
            5,
            "Opt",
        ),
    ],
)
def test_validate_module_helper_ordering_rejects_unorderable_cases(
    tmp_path: Path,
    source: str,
    helper_code: str,
    extra_imports: list[str],
    unit_start: int,
    match_msg: str,
) -> None:
    """Rejects header-floor collisions, eager late imports, rebound defaults, and star imports."""
    mod_file = tmp_path / "mod.py"
    plan = _FilePatchPlan(mod_file, "mod.py", source)
    with pytest.raises(ValueError, match=match_msg):
        _validate_module_helper_ordering(
            plan,
            helper_code,
            "_shared_h",
            extra_imports,
            [{"start": unit_start, "end": unit_start}],
        )


def test_render_file_patch_plan_places_eager_and_deferred_helpers_independently(
    tmp_path: Path,
) -> None:
    """Places an eagerly called helper before `match` while keeping a deferred helper after it."""
    source = (
        "match mode:\n"
        "    case 'a':\n"
        "        import alpha\n"
        "        r1 = _shared_eager()\n"
        "\n"
        "def run():\n"
        "    return _shared_deferred()\n"
    )
    mod_file = tmp_path / "mod.py"
    plan = _FilePatchPlan(mod_file, "mod.py", source)
    plan.module_helpers.append("def _shared_eager():\n    return 1\n")
    plan.module_helpers.append("def _shared_deferred(x: alpha.T):\n    return x\n")
    diff = _render_file_patch_plan(plan, replace_clones=False)
    assert diff.index("+def _shared_eager():") < diff.index(" match mode:")
    assert diff.index("         r1 = _shared_eager()") < diff.index(
        "+def _shared_deferred(x: alpha.T):"
    )
    assert diff.index("+def _shared_deferred(x: alpha.T):") < diff.index(" def run():")


def test_find_module_helper_insertion_index_respects_decorators_and_helper_names() -> None:
    """Does not split decorators from definitions and clamps only on referenced helper names."""
    decorated = [
        "import os\n",
        "@decorator\n",
        "def entry():\n",
        "    return 1\n",
    ]
    assert _find_module_helper_insertion_index(decorated) == 1

    match_src = [
        "import os\n",
        "match mode:\n",
        "    case 'a':\n",
        "        import math\n",
        "        val = _shared_eager()\n",
        "\n",
        "def entry():\n",
        "    return _shared_late()\n",
    ]
    assert (
        _find_module_helper_insertion_index(match_src, helper_names={"_shared_eager"})
        == 1
    )
    assert (
        _find_module_helper_insertion_index(match_src, helper_names={"_shared_late"})
        == 5
    )


@pytest.mark.parametrize(
    ("source", "helper_code", "extra_imports"),
    [
        (
            "CONFIG = {}\nif True:\n    import math\n    CONFIG['default'] = 2\n    r1 = f()\n",
            "def _shared_h(items: Any, flags: list[int]) -> dict[str, Any]:\n    return {}\n",
            ["from typing import Any"],
        ),
        (
            "if True:\n    import math\n    print(math.pi)\n    r1 = f()\n",
            "def _shared_h(items: Any, n: int = 3) -> Any:\n    return items\n",
            ["from typing import Any"],
        ),
    ],
)
def test_validate_module_helper_ordering_accepts_immutable_headers(
    tmp_path: Path,
    source: str,
    helper_code: str,
    extra_imports: list[str],
) -> None:
    """Accepts headers using only builtins, literals, and added imports despite skipped calls."""
    plan = _FilePatchPlan(tmp_path / "mod.py", "mod.py", source)
    unit_line = source.count("\n")
    _validate_module_helper_ordering(
        plan,
        helper_code,
        "_shared_h",
        extra_imports,
        [{"start": unit_line, "end": unit_line}],
    )


def test_function_clones_defined_and_invoked_inside_if_block_execute_cleanly(
    tmp_path: Path,
) -> None:
    """Helpers called from function bodies invoked within the same block precede the block."""
    source = (
        "CONFIG = {}\n"
        "if True:\n"
        "    import math\n"
        "    CONFIG['default'] = 2\n"
        "    def calc_a(x, scale=CONFIG['default']):\n"
        "        step = math.sqrt(x) + scale\n"
        "        return step * 3 + scale\n"
        "    def calc_b(y, scale=CONFIG['default']):\n"
        "        step = math.sqrt(y) + scale\n"
        "        return step * 3 + scale\n"
        "    out = (calc_a(4), calc_b(9))\n"
        "print(out)\n"
    )
    mod_file = tmp_path / "mod.py"
    mod_file.write_text(source, encoding="utf-8")
    units = harvest_file_units(str(mod_file), str(tmp_path), min_lines=2, min_tokens=5)
    fns = [u for u in units if u["name"] in ("calc_a", "calc_b")]
    assert len(fns) == 2
    patch_text = generate_refactoring_patch(
        [(1.0, fns[0], fns[1])], repo_root=str(tmp_path), replace_clones=True
    )
    assert "def _shared_" in patch_text
    patched_text = _apply_patch_and_run(tmp_path, source, patch_text)
    assert patched_text.index("def _shared_") < patched_text.index("if True:")
    helper_signature = patched_text.split("def _shared_", 1)[1].split("\n", 1)[0]
    assert "CONFIG" not in helper_signature
