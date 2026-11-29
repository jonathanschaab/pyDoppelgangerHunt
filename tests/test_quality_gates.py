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
        "def annotated(x: int | str) -> int | None:\n"
        "    return 1 if isinstance(x, (int, str)) else None\n",
        encoding="utf-8",
    )

    syntax_errs, runtime_errs = mod.check_paths(tmp_path, root_names=("pydoppelgangerhunt",))
    assert syntax_errs == []
    assert runtime_errs == []


def test_run_quality_gates_fallback_multiline_toml_and_unknown_gate(tmp_path: Path) -> None:
    """Verifies fallback TOML parser parses multiline commands arrays and rejects unknown --gate."""
    mod = _load_script_module("run_quality_gates.py")
    toml_text = (
        "[gates.1]\n"
        'id = "type-safety"\n'
        'name = "Type Safety"\n'
        "commands = [\n"
        '    "python -m mypy pydoppelgangerhunt tests",\n'
        '    "python scripts/check_py39_compat.py",\n'
        "]\n"
    )
    parsed = mod._fallback_parse_gates_toml(toml_text)  # pylint: disable=protected-access
    assert parsed["gates"]["1"]["commands"] == [
        "python -m mypy pydoppelgangerhunt tests",
        "python scripts/check_py39_compat.py",
    ]

    spec_file = tmp_path / "gates.toml"
    spec_file.write_text(toml_text, encoding="utf-8")
    assert mod.run_gates(spec_file, target_gate="no_such_gate") == 1
