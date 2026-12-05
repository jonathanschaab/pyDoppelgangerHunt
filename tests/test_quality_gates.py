"""Tests for Python 3.9 compatibility checks and quality gate runner helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

import pytest


def _load_script_module(script_name: str) -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_path.stem, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("code", "expected_substr"),
    [
        pytest.param(
            "def f(x):\n    return isinstance(x, int | str)\n",
            "PEP 604 union syntax",
            id="isinstance_bitor",
        ),
        pytest.param(
            "def f(a, b):\n    return list(zip(a, b, strict=True))\n",
            "zip(..., strict=...)",
            id="zip_strict",
        ),
        pytest.param(
            "from dataclasses import dataclass\n@dataclass(slots=True)\nclass C:\n    x: int\n",
            "@dataclass(slots=...)",
            id="dataclass_slots",
        ),
        pytest.param(
            "from typing import TypeGuard\n",
            "typing.TypeGuard",
            id="typing_typeguard",
        ),
        pytest.param(
            "import itertools\nxs = list(itertools.pairwise([1, 2, 3]))\n",
            "itertools.pairwise",
            id="itertools_pairwise",
        ),
        pytest.param(
            "import tomllib\n",
            "tomllib",
            id="unguarded_tomllib",
        ),
        pytest.param(
            "import sys\nif sys.version_info > (3, 9):\n    import tomllib\n",
            "tomllib",
            id="invalid_gt_3_9_guard",
        ),
        pytest.param(
            "import sys\nif sys.version_info >= (True, 10):\n    import tomllib\n",
            "tomllib",
            id="bool_in_version_tuple",
        ),
        pytest.param(
            "import typing\ndef parse(x: int | str) -> typing.Self:\n    return x\n",
            "PEP 604 union syntax",
            id="unpostponed_bitor_annotation",
        ),
        pytest.param(
            "import typing\ndef parse(x: int) -> typing.Self:\n    return x\n",
            "typing.Self",
            id="unpostponed_py310_attr_annotation",
        ),
        pytest.param(
            "from __future__ import annotations\nfrom typing import cast\nx = cast(int | str, 1)\n",
            "typing.cast",
            id="runtime_cast_bitor",
        ),
        pytest.param(
            "try:\n    from typing import TypeGuard\nexcept ModuleNotFoundError:\n    TypeGuard = None\n",
            "typing.TypeGuard",
            id="wrong_except_module_not_found_for_symbol",
        ),
        pytest.param(
            "import itertools\ntry:\n    xs = list(itertools.pairwise([1, 2]))\nexcept ImportError:\n    xs = []\n",
            "itertools.pairwise",
            id="wrong_except_import_error_for_attr",
        ),
        pytest.param(
            "import itertools as it\nxs = list(it.pairwise([1, 2]))\n",
            "itertools.pairwise",
            id="aliased_itertools_pairwise",
        ),
        pytest.param(
            "import ast\ndef is_match(n):\n    return isinstance(n, ast.Match)\n",
            "ast.Match",
            id="unguarded_ast_match",
        ),
        pytest.param(
            "from bisect import bisect_left\npos = bisect_left([1, 2], 1, key=lambda x: x)\n",
            "bisect.bisect_left(..., key=...)",
            id="bisect_key_kwarg",
        ),
        pytest.param(
            "def f(xs):\n    return aiter(xs)\n",
            "builtin 'aiter'",
            id="unguarded_aiter_builtin",
        ),
        pytest.param(
            "import typing\ndef make_model():\n    class Local:\n        x: int | str = 1\n        me: typing.Self\n",
            "PEP 604 union syntax",
            id="nested_class_body_bitor_annotation",
        ),
        pytest.param(
            "import typing\ndef make_model():\n    class Local:\n        me: typing.Self\n",
            "typing.Self",
            id="nested_class_body_typing_self",
        ),
        pytest.param(
            "from builtins import zip\nlist(zip([1], [2], strict=True))\n",
            "zip(..., strict=...)",
            id="builtins_zip_strict",
        ),
        pytest.param(
            "from builtins import aiter\n",
            "builtins.aiter",
            id="from_builtins_import_aiter",
        ),
        pytest.param(
            "from typing import TypeVar\nT = TypeVar('T', bound=int | str)\n",
            "typing.TypeVar",
            id="typevar_bitor_bound",
        ),
        pytest.param(
            "from typing import NewType\nUserId = NewType('UserId', int | str)\n",
            "typing.NewType",
            id="newtype_bitor",
        ),
        pytest.param(
            "from __future__ import annotations\nfrom typing import cast\nx = cast(typ=int | str, val=1)\n",
            "typing.cast",
            id="cast_keyword_typ_bitor",
        ),
        pytest.param(
            "ALIAS = int | None\n",
            "T | None",
            id="runtime_bitor_none_alias",
        ),
        pytest.param(
            "import dataclasses\nx = dataclasses.KW_ONLY\n",
            "dataclasses.KW_ONLY",
            id="dataclasses_kw_only_sentinel",
        ),
        pytest.param(
            "import asyncio\ncls = asyncio.TaskGroup\n",
            "asyncio.TaskGroup",
            id="asyncio_taskgroup",
        ),
        pytest.param(
            "import tokenize\nt = tokenize.FSTRING_START\n",
            "tokenize.FSTRING_START",
            id="tokenize_fstring_start",
        ),
        pytest.param(
            "from typing import TypeAliasType\n",
            "typing.TypeAliasType",
            id="typing_typealiastype",
        ),
        pytest.param(
            "from dataclasses import dataclass\n"
            "def local_fn():\n"
            "    from other_pkg import dataclass\n"
            "    return dataclass\n"
            "@dataclass(slots=True)\n"
            "class C:\n"
            "    x: int\n",
            "@dataclass(slots=...)",
            id="local_import_does_not_overwrite_module_alias",
        ),
        pytest.param(
            "xs = [aiter for aiter in range(3)]\naiter(xs)\n",
            "builtin 'aiter'",
            id="comprehension_target_does_not_shadow_outer_builtin",
        ),
        pytest.param(
            "import sys\ndef skipif(cond):\n    return lambda fn: fn\n"
            "@skipif(sys.version_info < (3, 10))\n"
            "def f():\n"
            "    return isinstance(1, int | str)\n",
            "PEP 604 union syntax",
            id="bare_custom_skipif_not_treated_as_version_guard",
        ),
    ],
)
def test_check_py39_compat_rejects_py310_plus_runtime_features(
    tmp_path: Path, code: str, expected_substr: str
) -> None:
    """Verifies check_py39_compat catches unguarded Python 3.10+ runtime features."""
    mod = _load_script_module("check_py39_compat.py")
    pkg = tmp_path / "pydoppelgangerhunt"
    pkg.mkdir()
    (pkg / "sample.py").write_text(code, encoding="utf-8")

    syntax_errs, runtime_errs = mod.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
    assert syntax_errs == []
    assert any(expected_substr in err for err in runtime_errs)


@pytest.mark.parametrize(
    ("code", "expected_substr"),
    [
        pytest.param(
            "def f(x):\n    match x:\n        case 1:\n            return 1\n",
            "3.10",
            id="match_case_syntax",
        ),
        pytest.param(
            "def f(a, b):\n    with (a() as x, b() as y):\n        return x, y\n",
            "Parenthesized 'with (...)'",
            id="parenthesized_multi_with",
        ),
        pytest.param(
            "def f(a):\n    with (a() as x):\n        return x\n",
            "Parenthesized 'with (...)'",
            id="parenthesized_single_as_with",
        ),
    ],
)
def test_check_py39_compat_rejects_py310_plus_syntax(
    tmp_path: Path, code: str, expected_substr: str
) -> None:
    """Verifies check_py39_compat populates syntax_errs on Python 3.10+ syntax constructs."""
    mod = _load_script_module("check_py39_compat.py")
    pkg = tmp_path / "pydoppelgangerhunt"
    pkg.mkdir()
    (pkg / "syntax_bad.py").write_text(code, encoding="utf-8")

    syntax_errs, _ = mod.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
    assert syntax_errs
    if sys.version_info >= (3, 10):
        assert any(expected_substr in err for err in syntax_errs)
    else:
        assert any("syntax" in err.lower() for err in syntax_errs)


def test_find_py310_parenthesized_with_errors_direct() -> None:
    """Verifies tokenizer-based parenthesized with detector on all Python versions."""
    mod = _load_script_module("check_py39_compat.py")
    bad_multi = "def f(a, b):\n    with (a() as x, b() as y):\n        return x, y\n"
    bad_as = "def f(a):\n    with (a() as x):\n        return x\n"
    good_single = "def f(a):\n    with (a()):\n        return 1\n"
    assert any(
        "Parenthesized 'with (...)'" in err
        for err in mod._find_py310_parenthesized_with_errors(bad_multi, "m.py")
    )
    assert any(
        "Parenthesized 'with (...)'" in err
        for err in mod._find_py310_parenthesized_with_errors(bad_as, "m.py")
    )
    assert mod._find_py310_parenthesized_with_errors(good_single, "m.py") == []


def test_check_py39_compat_allows_version_and_try_guards(tmp_path: Path) -> None:
    """Verifies version-guarded, TYPE_CHECKING-guarded, short-circuit, shadowed-param, and try/except code passes."""
    mod = _load_script_module("check_py39_compat.py")
    pkg = tmp_path / "pydoppelgangerhunt"
    pkg.mkdir()
    (pkg / "guarded.py").write_text(
        "from __future__ import annotations\n"
        "import sys\n"
        "from typing import TYPE_CHECKING\n"
        "from pytest import mark\n"
        "if TYPE_CHECKING:\n"
        "    from typing import TypeGuard\n"
        "try:\n"
        "    import tomllib\n"
        "except ModuleNotFoundError:\n"
        "    tomllib = None\n"
        "if sys.version_info >= (3, 10):\n"
        "    ok = isinstance(1, int | str)\n"
        "if sys.version_info[:2] > (3, 9):\n"
        "    ok2 = isinstance(1, int | str)\n"
        "if sys.version_info < (3, 10):\n"
        "    tomllib_alt = None\n"
        "else:\n"
        "    import tomllib as tomllib_alt\n"
        "import ast\n"
        "MATCH_TYPES = (ast.Match,) if hasattr(ast, 'Match') else ()\n"
        "def short_circuit_hasattr(n):\n"
        "    return hasattr(ast, 'Match') and isinstance(n, ast.Match)\n"
        "def param_shadows_module(enum):\n"
        "    return enum.property\n"
        "@mark.skipif(condition=sys.version_info < (3, 10), reason='3.10+')\n"
        "def py310_only_test():\n"
        "    return isinstance(1, int | str)\n"
        "def valid_paren_with(ctx_fn):\n"
        "    with (ctx_fn(1, 2)) as res:\n"
        "        return res\n"
        "from .typing import Self\n"
        "def accept_aiter_param(aiter):\n"
        "    return aiter\n"
        "def annotated(x: int | str) -> int | None:\n"
        "    return 1 if isinstance(x, (int, str)) else None\n",
        encoding="utf-8",
    )

    syntax_errs, runtime_errs = mod.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
    assert syntax_errs == []
    assert runtime_errs == []


def test_run_quality_gates_fallback_toml_and_runner_edge_cases(tmp_path: Path) -> None:
    """Verifies fallback TOML parsing, unterminated arrays, empty commands, min_python skips, --list, and failing gates."""
    mod = _load_script_module("run_quality_gates.py")
    toml_text = (
        "[gates.1]\n"
        'id = "type-safety"\n'
        'name = "Type Safety"\n'
        "commands = [\n"
        '    "python -m mypy pydoppelgangerhunt tests scripts",\n'
        '    "python scripts/check_py39_compat.py",\n'
        "]\n"
        "[gates.ast-security]\n"
        'id = "ast-security"\n'
        'name = "AST Security"\n'
        'command = "python -c \\"import pathlib; assert pathlib.Path(\'marker.txt\').is_file()\\""\n'
        'min_python = "3.9.0"\n'
        "[gates.future-py]\n"
        'id = "future-py"\n'
        'name = "Future Python Gate"\n'
        'command = "python -c \\"raise SystemExit(1)\\""\n'
        'min_python = "99.0"\n'
        "[gates.always-fail]\n"
        'id = "always-fail"\n'
        'name = "Failing Gate"\n'
        'command = "python -c \\"raise SystemExit(2)\\""\n'
        "[gates.empty-cmds]\n"
        'id = "empty-cmds"\n'
        'name = "Empty Gate"\n'
        "commands = []\n"
    )
    parsed = mod._fallback_parse_gates_toml(toml_text)  # pylint: disable=protected-access
    assert parsed["gates"]["1"]["id"] == "type-safety"
    assert parsed["gates"]["1"]["commands"] == [
        "python -m mypy pydoppelgangerhunt tests scripts",
        "python scripts/check_py39_compat.py",
    ]
    assert parsed["gates"]["ast-security"]["id"] == "ast-security"

    with pytest.raises(ValueError, match="Malformed or unsupported TOML section header"):
        mod._fallback_parse_gates_toml("[gates.1]\nid = 'a'\n[bad section]\nid = 'b'\n")  # pylint: disable=protected-access

    with pytest.raises(ValueError, match="Unterminated TOML array"):
        mod._fallback_parse_gates_toml('[gates.1]\ncommands = [\n    "python -V"\n')  # pylint: disable=protected-access

    spec_file = tmp_path / "gates.toml"
    spec_file.write_text(toml_text, encoding="utf-8")
    (tmp_path / "marker.txt").write_text("ok", encoding="utf-8")

    assert mod.run_gates(spec_file, list_only=True) == 0
    assert mod.run_gates(spec_file, target_gate="no_such_gate") == 1
    assert mod.run_gates(spec_file, target_gate="") == 1
    assert mod.run_gates(spec_file, target_gate="ast-security") == 0
    assert mod.run_gates(spec_file, target_gate="future-py") == 0
    assert mod.run_gates(spec_file, target_gate="always-fail") == 1
    assert mod.run_gates(spec_file, target_gate="empty-cmds") == 1


def test_quality_gates_spec_and_powershell_wrapper_contracts() -> None:
    """Verifies gates.toml includes scripts/ and audits virtualenv packages, and .ps1 forwards bound params."""
    repo_root = Path(__file__).resolve().parents[1]
    mod = _load_script_module("run_quality_gates.py")
    spec = mod._load_gates_toml(repo_root / "gates.toml")  # pylint: disable=protected-access
    gates = spec["gates"]

    assert "scripts" in gates["1"]["commands"][0]
    assert "scripts" in gates["2"]["commands"][1]
    assert "scripts" in gates["4"]["command"]
    assert gates["5"]["command"] == "python -m pip_audit --local"

    ps1_text = (repo_root / "scripts" / "check_quality_gates.ps1").read_text(encoding="utf-8")
    assert "--fast" not in ps1_text
    assert "$Fast" not in ps1_text
    assert '$PSBoundParameters.ContainsKey("Gate")' in ps1_text
    assert "[string]$Spec" in ps1_text


@pytest.mark.parametrize(
    ("code", "expect_syntax", "expect_runtime"),
    [
        pytest.param(
            "class C:\n    def zip(self, a, b):\n        return list(zip(a, b, strict=True))\n",
            False,
            True,
            id="class_method_named_zip_does_not_shadow_builtin_in_method_body",
        ),
        pytest.param(
            "from dataclasses import dataclass, field\n"
            "@dataclass\nclass C:\n    field: str = field(default='', kw_only=True)\n",
            False,
            True,
            id="class_annassign_rhs_evaluated_before_target_binds",
        ),
        pytest.param(
            "from __future__ import annotations\nCoord = int | str\n",
            False,
            True,
            id="runtime_pep604_union_without_none",
        ),
        pytest.param(
            "from typing import TypeVar\nT = TypeVar('T', default=int)\n",
            False,
            True,
            id="typevar_default_kwarg_py313",
        ),
        pytest.param(
            "a = (1, 2)\nx = [0][*a]\n",
            True,
            False,
            id="pep646_starred_subscript",
        ),
        pytest.param(
            "import itertools\ntry:\n    def load():\n        import tomllib\n        return tomllib\n"
            "    fn = lambda xs: list(itertools.pairwise(xs))\n"
            "except (ModuleNotFoundError, AttributeError):\n    pass\n",
            False,
            True,
            id="try_guard_does_not_leak_into_deferred_def_or_lambda",
        ),
        pytest.param(
            "from . import enum\nfrom .models import field\n"
            "x = enum.property\ny = field(kw_only=True)\n",
            False,
            False,
            id="control_relative_imports_shadow_stdlib_names",
        ),
        pytest.param(
            "from typing import Annotated\nREGISTRY = {3: (int, str)}\n"
            "def f(x: Annotated[int, 1 | 2], a: set, b: set) -> bool:\n"
            "    return isinstance(x, tuple(a | b)) or isinstance(x, REGISTRY[1 | 2])\n",
            False,
            False,
            id="control_bitwise_and_set_or_in_annotated_and_isinstance_allowed",
        ),
    ],
)
def test_check_py39_compat_scope_runtime_and_syntax_invariants(
    tmp_path: Path,
    code: str,
    expect_syntax: bool,
    expect_runtime: bool,
) -> None:
    """Verifies PEP 227 class visibility, runtime PEP 604/646/696 checks, try-guard scoping, and value-or controls."""
    mod = _load_script_module("check_py39_compat.py")
    pkg = tmp_path / "pydoppelgangerhunt"
    pkg.mkdir()
    (pkg / "sample.py").write_text(code, encoding="utf-8")

    syntax_errs, runtime_errs = mod.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
    assert bool(syntax_errs) is expect_syntax, syntax_errs
    assert bool(runtime_errs) is expect_runtime, runtime_errs


def test_check_py39_compat_pep701_fstring_and_fallback_toml_section_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies PEP 701 f-string rejection, unterminated array before next section, and CWD relative --spec."""
    compat = _load_script_module("check_py39_compat.py")
    pkg = tmp_path / "pydoppelgangerhunt"
    pkg.mkdir()
    (pkg / "pep701.py").write_text(
        'd = {"k": 1}\nx = f"{d["k"]}"\ny = f"{\'\\n\'.join([\'a\'])}"\n',
        encoding="utf-8",
    )
    syn_bad, _ = compat.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
    assert syn_bad

    (pkg / "pep701.py").write_text('d = {"k": 1}\nx = f"{d[\'k\']}"\n', encoding="utf-8")
    syn_ok, run_ok = compat.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
    assert syn_ok == [] and run_ok == []

    runner = _load_script_module("run_quality_gates.py")
    unterminated = (
        '[gates.1]\nid = "first"\ncommands = [\n    "python -V",\n'
        '[gates.2]\nid = "second"\ncommand = "python -V"\n'
    )
    with pytest.raises(ValueError, match="Unterminated TOML array"):
        runner._fallback_parse_gates_toml(unterminated)  # pylint: disable=protected-access

    custom_dir = tmp_path / "custom_cwd"
    custom_dir.mkdir()
    (custom_dir / "local_gates.toml").write_text(
        '[gates.1]\nid = "cwd-gate"\nname = "CWD Gate"\ncommand = "python -V"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(custom_dir)
    monkeypatch.setattr(sys, "argv", ["run_quality_gates.py", "--spec", "local_gates.toml", "--list"])
    with pytest.raises(SystemExit) as exc_info:
        runner.main()
    assert exc_info.value.code == 0
    ps1_text = (
        Path(__file__).resolve().parents[1] / "scripts" / "check_quality_gates.ps1"
    ).read_text(encoding="utf-8")
    assert '$PSBoundParameters.ContainsKey("Spec")' in ps1_text


@pytest.mark.parametrize(
    ("code", "expect_syntax", "expect_runtime"),
    [
        pytest.param(
            'a = (2, 3)\nd = {(1, 2, 3): "ok", (2, 3): "ok2"}\nx = d[(1, *a)]\ny = d[(*a,)]\n',
            False,
            False,
            id="parenthesized_starred_tuple_subscript_is_valid_py39",
        ),
        pytest.param(
            "a = (2, 3)\nx = d[(1), *a]\n",
            True,
            False,
            id="unparenthesized_starred_tuple_after_paren_elem_requires_py311",
        ),
        pytest.param(
            "from __future__ import annotations\n"
            "from collections.abc import Sequence, Mapping\n"
            "A = Sequence[int] | Mapping[str, int]\n",
            False,
            True,
            id="collections_abc_imported_name_pep604_union_detected",
        ),
        pytest.param(
            "from __future__ import annotations\n"
            "import collections.abc as cabc\n"
            "B = cabc.Iterable | cabc.Sized\n",
            False,
            True,
            id="collections_abc_module_attr_pep604_union_detected",
        ),
        pytest.param(
            "from dataclasses import dataclass, field\n"
            "@dataclass\nclass C:\n"
            "    field: str\n"
            "    other: int = field(default=0, kw_only=True)\n",
            False,
            True,
            id="bare_class_pep526_annotation_does_not_shadow_enclosing_symbol",
        ),
        pytest.param(
            "zip: object\n"
            "xs = list(zip([1], [2], strict=True))\n",
            False,
            True,
            id="bare_module_pep526_annotation_does_not_shadow_builtin",
        ),
        pytest.param(
            "def my_zip(*a, **kw):\n    return a\n"
            "zip: object = my_zip\n"
            "xs = list(zip([1], [2], strict=True))\n",
            False,
            False,
            id="value_assigned_pep526_annotation_shadows_builtin",
        ),
        pytest.param(
            "from typing import TYPE_CHECKING\n"
            "x = TYPE_CHECKING | 1\n",
            False,
            False,
            id="type_checking_name_bitwise_or_is_valid_py39",
        ),
        pytest.param(
            "import typing\n"
            "x = typing.TYPE_CHECKING | 1\n",
            False,
            False,
            id="typing_type_checking_attr_bitwise_or_is_valid_py39",
        ),
        pytest.param(
            "(x): int | str\n",
            False,
            True,
            id="non_simple_parenthesized_module_annassign_evaluated_at_runtime",
        ),
        pytest.param(
            "a = {}\na[0]: int | str\n",
            False,
            True,
            id="non_simple_subscript_module_annassign_evaluated_at_runtime",
        ),
        pytest.param(
            "class C:\n    a = {}\n    a[0]: int | str\n",
            False,
            True,
            id="non_simple_subscript_class_annassign_evaluated_at_runtime",
        ),
        pytest.param(
            "# a\x0cb\na = (2, 3)\nd = {(1, 2, 3): 0}\nx = d[(1, *a)]\n",
            False,
            False,
            id="form_feed_comment_does_not_shift_parenthesized_starred_subscript",
        ),
        pytest.param(
            "from typing_extensions import TypeVar\nT = TypeVar('T', default=int)\n",
            False,
            False,
            id="typing_extensions_typevar_default_is_valid_py39",
        ),
        pytest.param(
            "from typing_extensions import TypeVar\nT = TypeVar('T', default=int | str)\n",
            False,
            True,
            id="typing_extensions_typevar_default_pep604_union_still_rejected",
        ),
    ],
)
def test_check_py39_compat_starred_subscripts_collections_abc_and_bare_annotations(
    tmp_path: Path,
    code: str,
    expect_syntax: bool,
    expect_runtime: bool,
) -> None:
    """Verifies PEP 646 parenthesized tuple handling, collections.abc unions, bare annotations, and typing_extensions TypeVar."""
    compat = _load_script_module("check_py39_compat.py")
    pkg = tmp_path / "pydoppelgangerhunt"
    pkg.mkdir()
    (pkg / "sample.py").write_text(code, encoding="utf-8")
    syn, run = compat.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
    assert bool(syn) is expect_syntax, syn
    assert bool(run) is expect_runtime, run


def test_check_py39_compat_pep701_nested_fstring_and_multiline_string_holes(
    tmp_path: Path,
) -> None:
    """Verifies PEP 701 detection catches nested f-string quotes/backslashes, line continuations, and allows valid Py3.9 format specs."""
    compat = _load_script_module("check_py39_compat.py")
    pkg = tmp_path / "pydoppelgangerhunt"
    pkg.mkdir()
    sample = pkg / "fstr_sample.py"

    invalid_cases = [
        'x = f"{f\'a\\nb\'}"\n',
        'x = f"{f\'hello "world"\'}"\n',
        'x = f"{\'a"b\'}"\n',
        'x = f"{1:{\">5\"}}"\n',
        "x = f\"{'''a\nb'''}\"\n",
        'x = f"{1 + \\\n2}"\n',
        'x = f"""{1 + \\\n2}"""\n',
        'x = f"""{1 +\n\\\n2}"""\n',
        'x = f"{1\\\n:>5}"\n',
        'x = f"{f\'{1:\\t<5}\'}"\n',
    ]
    for idx, src in enumerate(invalid_cases, start=1):
        sample.write_text(src, encoding="utf-8")
        syn, _ = compat.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
        assert syn, f"Expected syntax error via check_paths for {src!r}"
        if sys.version_info >= (3, 12):
            errs = compat._find_py312_pep701_fstring_errors(src, f"bad_{idx}.py")  # pylint: disable=protected-access
            assert errs, f"Expected PEP 701 error for {src!r}"

    valid_cases = [
        'x = f"a\\nb"\n',
        "x = f\"{'hello'}\"\n",
        "x = f\"{f'hello'}\"\n",
        'x = f"""{"hello"}"""\n',
        'x = f"{1:\'>5}"\n',
        'x = f"{1:\\t<5}"\n',
        'x = f"{dt:%Y\\n%m}"\n',
        'x = f"{1:\\"<5}"\n',
        'x = f"{1:a\\\\b}"\n',
        'x = rf"{1:\\<5}"\n',
        'x = f"""{1 +\n2}"""\n',
        'x = f"""{1 +\n\n2}"""\n',
    ]
    for idx, src in enumerate(valid_cases, start=1):
        sample.write_text(src, encoding="utf-8")
        syn, _ = compat.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
        assert syn == [], f"Unexpected syntax error via check_paths for {src!r}: {syn}"
        if sys.version_info >= (3, 12):
            errs = compat._find_py312_pep701_fstring_errors(src, f"ok_{idx}.py")  # pylint: disable=protected-access
            assert errs == [], f"Unexpected PEP 701 error for {src!r}: {errs}"


@pytest.mark.parametrize(
    ("cmd", "is_windows", "expected"),
    [
        pytest.param(
            r"C:\Users\dev\.venv\Scripts\python.exe scripts\check_py39_compat.py",
            True,
            [r"C:\Users\dev\.venv\Scripts\python.exe", r"scripts\check_py39_compat.py"],
            id="win_unquoted_backslash_paths",
        ),
        pytest.param(
            r'"C:\Program Files\Python314\python.exe" -m pytest tests\fixer\test_depgraph.py',
            True,
            [r"C:\Program Files\Python314\python.exe", "-m", "pytest", r"tests\fixer\test_depgraph.py"],
            id="win_quoted_exe_with_spaces",
        ),
        pytest.param(
            r'"C:\dir with space\\" \\server\share\tools\python.exe',
            True,
            ["C:\\dir with space\\", r"\\server\share\tools\python.exe"],
            id="win_escaped_trailing_backslash_and_unc",
        ),
        pytest.param(
            r"C:\Users\O'Brien\python.exe --opt='a b' --flag=" + '"c d"',
            True,
            [r"C:\Users\O'Brien\python.exe", "--opt=a b", "--flag=c d"],
            id="win_apostrophe_in_path_and_quoted_option_values",
        ),
        pytest.param(
            "python -c \"import pathlib; assert pathlib.Path('marker.txt').is_file()\"",
            True,
            ["python", "-c", "import pathlib; assert pathlib.Path('marker.txt').is_file()"],
            id="win_python_inline_double_quoted",
        ),
        pytest.param(
            r'python -c "print(\"hi\")" ' + "'' " + '""',
            True,
            ["python", "-c", 'print("hi")', "", ""],
            id="win_escaped_quotes_and_empty_tokens",
        ),
        pytest.param(
            "python -c 'print(r\"C:\\new\")'",
            True,
            ["python", "-c", 'print(r"C:\\new")'],
            id="win_single_quoted_literal_backslashes",
        ),
        pytest.param(
            "python -c 'print(1)' --ignore=",
            False,
            ["python", "-c", "print(1)", "--ignore="],
            id="posix_delegates_to_shlex",
        ),
    ],
)
def test_split_gate_command_preserves_windows_paths_and_unwraps_quotes(
    cmd: str, is_windows: bool, expected: list[str]
) -> None:
    """Verifies Windows gate command splitting preserves backslashes while unwrapping paired quotes."""
    mod = _load_script_module("run_quality_gates.py")
    assert mod._split_gate_command(cmd, is_windows=is_windows) == expected  # pylint: disable=protected-access


@pytest.mark.parametrize(
    "bad_cmd",
    [
        'python -c "unterminated',
        "python -c 'unterminated",
        r'python -c "trailing\"',
    ],
)
def test_split_gate_command_rejects_unterminated_quotes_on_windows(bad_cmd: str) -> None:
    """Verifies unmatched quotes raise ValueError so run_gates reports invalid syntax."""
    mod = _load_script_module("run_quality_gates.py")
    with pytest.raises(ValueError, match="No closing quotation"):
        mod._split_gate_command(bad_cmd, is_windows=True)  # pylint: disable=protected-access


def test_run_gates_reports_launch_oserror_as_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies missing/unlaunchable gate executables print [FAILED] and return 1 instead of raising OSError."""
    mod = _load_script_module("run_quality_gates.py")
    spec_file = tmp_path / "gates.toml"
    spec_file.write_text(
        '[gates.1]\n'
        'id = "missing-tool"\n'
        'name = "Missing Tool"\n'
        'command = "nonexistent_gate_binary_xyz_987654 --version"\n',
        encoding="utf-8",
    )
    assert mod.run_gates(spec_file, target_gate="missing-tool") == 1
    captured = capsys.readouterr()
    assert "[FAILED] Gate 1: Missing Tool" in captured.err
    assert "failed to launch command" in captured.err
