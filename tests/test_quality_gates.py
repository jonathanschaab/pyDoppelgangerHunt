"""Tests for Python 3.9 compatibility checks and quality gate runner helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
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
    assert any(expected_substr in err for err in syntax_errs)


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
    assert '$PSBoundParameters.ContainsKey("Spec")' in ps1_text
