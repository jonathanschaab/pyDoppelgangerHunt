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


def test_check_py39_compat_allows_version_and_try_guards(tmp_path: Path) -> None:
    """Verifies version-guarded, TYPE_CHECKING-guarded, and try/except-guarded imports pass."""
    mod = _load_script_module("check_py39_compat.py")
    pkg = tmp_path / "pydoppelgangerhunt"
    pkg.mkdir()
    (pkg / "guarded.py").write_text(
        "from __future__ import annotations\n"
        "import sys\n"
        "from typing import TYPE_CHECKING\n"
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


def test_run_quality_gates_fallback_multiline_toml_and_unknown_gate(tmp_path: Path) -> None:
    """Verifies fallback TOML parser handles hyphenated sections, mixed keys, empty --gate, and cwd."""
    mod = _load_script_module("run_quality_gates.py")
    toml_text = (
        "[gates.1]\n"
        'id = "type-safety"\n'
        'name = "Type Safety"\n'
        "commands = [\n"
        '    "python -m mypy pydoppelgangerhunt tests",\n'
        '    "python scripts/check_py39_compat.py",\n'
        "]\n"
        "[gates.ast-security]\n"
        'id = "ast-security"\n'
        'name = "AST Security"\n'
        'command = "python -c \\"import pathlib; assert pathlib.Path(\'marker.txt\').is_file()\\""\n'
        'min_python = "3.9.0"\n'
    )
    parsed = mod._fallback_parse_gates_toml(toml_text)  # pylint: disable=protected-access
    assert parsed["gates"]["1"]["id"] == "type-safety"
    assert parsed["gates"]["1"]["commands"] == [
        "python -m mypy pydoppelgangerhunt tests",
        "python scripts/check_py39_compat.py",
    ]
    assert parsed["gates"]["ast-security"]["id"] == "ast-security"

    with pytest.raises(ValueError, match="Malformed or unsupported TOML section header"):
        mod._fallback_parse_gates_toml("[gates.1]\nid = 'a'\n[bad section]\nid = 'b'\n")  # pylint: disable=protected-access

    spec_file = tmp_path / "gates.toml"
    spec_file.write_text(toml_text, encoding="utf-8")
    (tmp_path / "marker.txt").write_text("ok", encoding="utf-8")
    assert mod.run_gates(spec_file, target_gate="no_such_gate") == 1
    assert mod.run_gates(spec_file, target_gate="") == 1
    assert mod.run_gates(spec_file, target_gate="ast-security") == 0

    ps1_text = (
        Path(__file__).resolve().parents[1] / "scripts" / "check_quality_gates.ps1"
    ).read_text(encoding="utf-8")
    assert "--fast" not in ps1_text
    assert "$Fast" not in ps1_text
