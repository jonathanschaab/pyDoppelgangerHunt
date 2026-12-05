"""Unit tests for cli and config."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock
import pytest

import pydoppelgangerhunt

from pydoppelgangerhunt import (
    clone_pair_fingerprint,
    clone_pair_structural_fingerprint,
    filter_clones_by_baseline,
    init_tool_configuration,
    load_baseline,
    load_toml_section,
    load_tool_config,
    namespaced_structural_fingerprint,
    pure_structural_fingerprint,
    record_baseline,
)


def test_load_tool_config_and_toml_section(tmp_path: Path) -> None:
    """Test loading [tool.pydoppelgangerhunt] from pyproject.toml and custom paths."""
    toml_file = tmp_path / "custom_config.toml"
    toml_file.write_text(
        """
[tool.pydoppelgangerhunt]
threshold = 0.72
min_lines = 12
idioms = true
exclude = ["custom_dir"]
exemptions = [["a.py:f1", "b.py:f2"]]
""",
        encoding="utf-8",
    )
    cfg = load_toml_section(toml_file, "pydoppelgangerhunt")
    assert cfg.get("threshold") == 0.72
    assert cfg.get("min_lines") == 12
    assert cfg.get("idioms") is True

    # Test load_tool_config on custom path
    loaded = load_tool_config(str(toml_file))
    assert loaded.get("threshold") == 0.72
    assert loaded.get("exclude") == ["custom_dir"]

    # Test load_tool_config on repository pyproject.toml
    repo_cfg = load_tool_config()
    assert "threshold" in repo_cfg
    assert repo_cfg.get("idioms") is True



def test_init_configuration_generation(tmp_path: Path) -> None:
    """Test --init generation for pyproject.toml and standalone .pydoppelgangerhunt.toml."""
    dir_empty = tmp_path / "empty_proj"
    dir_empty.mkdir()
    res_standalone = init_tool_configuration(str(dir_empty))
    assert ".pydoppelgangerhunt.toml" in res_standalone
    assert (dir_empty / ".pydoppelgangerhunt.toml").exists()
    content_standalone = (dir_empty / ".pydoppelgangerhunt.toml").read_text(encoding="utf-8")
    assert "[tool.pydoppelgangerhunt]" in content_standalone
    assert "threshold = 0.90" in content_standalone

    dir_pyproj = tmp_path / "pyproj_proj"
    dir_pyproj.mkdir()
    pyproject_file = dir_pyproj / "pyproject.toml"
    pyproject_file.write_text("[project]\nname = 'sample'\n", encoding="utf-8")
    res_pyproj = init_tool_configuration(str(dir_pyproj))
    assert "pyproject.toml" in res_pyproj
    content_pyproj = pyproject_file.read_text(encoding="utf-8")
    assert "[project]" in content_pyproj
    assert "[tool.pydoppelgangerhunt]" in content_pyproj

    res_idempotent = init_tool_configuration(str(dir_pyproj))
    assert "already configured" in res_idempotent



def test_baseline_record_load_and_filter(tmp_path: Path) -> None:
    """Test recording clone pairs to a baseline JSON file and filtering grandfathered hits."""
    baseline_file = tmp_path / "clones_baseline.json"
    u1 = {"file": "service/alpha.py", "start": 10, "end": 20, "name": "handler_a", "structural_hash": "hash_a1"}
    u2 = {"file": "service/beta.py", "start": 15, "end": 25, "name": "handler_b", "structural_hash": "hash_b1"}
    u3 = {"file": "service/gamma.py", "start": 30, "end": 40, "name": "handler_c", "structural_hash": "hash_c1"}
    u4 = {"file": "service/delta.py", "start": 35, "end": 45, "name": "handler_d", "structural_hash": "hash_d1"}

    mock_clones = [
        (0.95, u1, u2),
        (0.91, u3, u4),
    ]

    saved_path = record_baseline(mock_clones, str(baseline_file), target="service", threshold=0.90)
    assert Path(saved_path).exists()

    loaded_fps = load_baseline(str(baseline_file))
    assert len(loaded_fps) == 8
    fp1 = clone_pair_fingerprint(u1, u2)
    assert fp1 in loaded_fps
    assert clone_pair_structural_fingerprint(u1, u2) in loaded_fps
    assert namespaced_structural_fingerprint(u1, u2) in loaded_fps
    assert pure_structural_fingerprint(u1, u2) in loaded_fps

    new_clones, suppressed = filter_clones_by_baseline(mock_clones, loaded_fps)
    assert len(new_clones) == 0
    assert suppressed == 2

    u5 = {"file": "service/new.py", "start": 5, "end": 15, "name": "new_func"}
    mock_clones_with_new = mock_clones + [(0.98, u1, u5)]
    new_clones_2, suppressed_2 = filter_clones_by_baseline(mock_clones_with_new, loaded_fps)
    assert len(new_clones_2) == 1
    assert suppressed_2 == 2
    assert new_clones_2[0][2]["name"] == "new_func"



def test_cli_advanced_flags(tmp_path: Path) -> None:
    """Test CLI flags --html, --patch, --sort-by priority, and --top."""
    code = (
        "def compute_one(a, b):\n"
        "    res = a * 2 + b\n"
        "    return res if res > 0 else 0\n"
    )
    f1 = tmp_path / "f1.py"
    f2 = tmp_path / "f2.py"
    f1.write_text(code, encoding="utf-8")
    f2.write_text(code.replace("compute_one", "compute_two"), encoding="utf-8")

    html_out = tmp_path / "report.html"
    patch_out = tmp_path / "fix.patch"

    exit_code = pydoppelgangerhunt.main([
        str(tmp_path),
        "--min-lines", "3",
        "--min-tokens", "5",
        "--html", str(html_out),
        "--patch", str(patch_out),
        "--sort-by", "priority",
        "--top", "5",
        "--github-annotations",
    ])
    assert exit_code == 1
    assert html_out.is_file()
    assert "<!DOCTYPE html>" in html_out.read_text(encoding="utf-8")
    assert patch_out.is_file()
    assert len(patch_out.read_text(encoding="utf-8")) > 0



def test_cli_cluster_suggest_diff_and_formats(tmp_path: Path) -> None:
    """Test CLI flags --cluster, --suggest, --diff, --format sarif, and --stats."""
    code = (
        "def compute_alpha(x, y):\n"
        "    v1 = x * 10\n"
        "    v2 = y * 20\n"
        "    return v1 + v2\n"
    )
    f1 = tmp_path / "mod_a.py"
    f2 = tmp_path / "mod_b.py"
    f1.write_text(code, encoding="utf-8")
    f2.write_text(code.replace("compute_alpha", "compute_beta"), encoding="utf-8")

    sarif_out = tmp_path / "out.sarif"
    json_out = tmp_path / "out.json"
    summary_out = tmp_path / "summary.md"
    text_out = tmp_path / "out.txt"

    # Test cluster, suggest, diff
    code_cluster = pydoppelgangerhunt.main([
        str(tmp_path),
        "--threshold", "0.50",
        "--min-lines", "3",
        "--min-tokens", "5",
        "--cluster",
        "--suggest",
        "--diff",
        "--stats",
        "--summary", str(summary_out),
    ])
    assert code_cluster == 1
    assert summary_out.is_file()

    # Test format sarif and json
    code_sarif = pydoppelgangerhunt.main([
        str(tmp_path),
        "--threshold", "0.50",
        "--min-lines", "3",
        "--format", "sarif",
        "--output", str(sarif_out),
    ])
    assert code_sarif == 1
    assert sarif_out.is_file()

    code_json = pydoppelgangerhunt.main([
        str(tmp_path),
        "--threshold", "0.50",
        "--min-lines", "3",
        "--format", "json",
        "--output", str(json_out),
    ])
    assert code_json == 1
    assert json_out.is_file()

    # Test clean output with high threshold
    code_clean = pydoppelgangerhunt.main([
        str(tmp_path),
        "--threshold", "0.99",
        "--min-lines", "50",
        "--output", str(text_out),
    ])
    assert code_clean == 0
    assert text_out.is_file()
    assert "[OK]" in text_out.read_text(encoding="utf-8")



def test_cli_init_and_diff_only(tmp_path: Path, monkeypatch: Any) -> None:
    """Test CLI execution for --init and --diff-only."""
    # Test --init
    init_dir = tmp_path / "init_proj"
    init_dir.mkdir()
    code_init = pydoppelgangerhunt.main(["--init", str(init_dir)])
    assert code_init == 0
    assert (init_dir / ".pydoppelgangerhunt.toml").is_file()

    # Test --diff-only with monkeypatched git modified ranges
    from pydoppelgangerhunt import cli
    f = init_dir / "target.py"
    f.write_text("def a(): pass\n", encoding="utf-8")
    monkeypatch.setattr(
        cli,
        "get_git_modified_line_ranges",
        lambda since_ref=None, repo_root=None, cwd=None, **kwargs: {str(f.resolve()): [(1, 1)]},
    )
    code_diff = pydoppelgangerhunt.main([str(init_dir), "--diff-only", "--threshold", "0.90", "--min-lines", "1"])
    assert code_diff == 0



def test_toml_fallback_line_parser(tmp_path: Path, monkeypatch: Any) -> None:
    """Test fallback line-by-line parser when standard toml libraries raise error."""
    toml_file = tmp_path / "fallback.toml"
    toml_file.write_text(
        '[tool.pydoppelgangerhunt]\nthreshold = 0.85\nmin_lines = 10\nidioms = true\nflag = false\nname = "test"\n',
        encoding="utf-8",
    )
    import builtins
    from pydoppelgangerhunt import config
    orig_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("tomli", "tomllib"):
            raise ImportError("mocked no toml parser")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    res = config.load_toml_section(toml_file, "pydoppelgangerhunt")
    assert res.get("threshold") == 0.85
    assert res.get("min_lines") == 10
    assert res.get("idioms") is True
    assert res.get("flag") is False
    assert res.get("name") == "test"


def test_cli_normalization_and_frequency_flags(tmp_path: Path) -> None:
    """Test CLI flags --preserve-docstrings, --preserve-annotations, and --max-index-frequency."""
    f = tmp_path / "sample.py"
    f.write_text(
        'def compute(x: int) -> int:\n'
        '    """Sample docstring."""\n'
        '    return x * 2\n',
        encoding="utf-8",
    )
    code = pydoppelgangerhunt.main([
        str(tmp_path),
        "--preserve-docstrings",
        "--preserve-annotations",
        "--max-index-frequency", "0.20",
        "--threshold", "0.90",
    ])
    assert code == 0


def test_public_api_exports() -> None:
    """Verify that all declared exports in __all__ exist on pydoppelgangerhunt."""
    for name in pydoppelgangerhunt.__all__:
        assert hasattr(pydoppelgangerhunt, name), f"Missing export: {name}"
    assert "canonical_path_key" in pydoppelgangerhunt.__all__
    assert "normalize_path_string" in pydoppelgangerhunt.__all__
    assert "COMPOUND_BLOCK_TYPES" in pydoppelgangerhunt.__all__
    assert "BRANCH_NODE_TYPES" in pydoppelgangerhunt.__all__


def test_cli_dynamic_target_resolution(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify CLI target fallback resolution from tool config and directory detection."""
    monkeypatch.chdir(tmp_path)

    # 1. No target, no pyproject.toml -> defaults to '.'
    code_empty = pydoppelgangerhunt.main([])
    assert code_empty == 0

    # 2. Configured target in pyproject.toml
    sub_dir = tmp_path / "custom_module"
    sub_dir.mkdir()
    (sub_dir / "code.py").write_text("def f() -> int:\n    return 10\n", encoding="utf-8")
    pyproj = tmp_path / "pyproject.toml"
    pyproj.write_text('[tool.pydoppelgangerhunt]\ntarget = "custom_module"\n', encoding="utf-8")
    code_cfg = pydoppelgangerhunt.main([])
    assert code_cfg == 0

    # 3. CLI --init without target defaults to '.'
    init_dir = tmp_path / "new_repo"
    init_dir.mkdir()
    monkeypatch.chdir(init_dir)
    code_init = pydoppelgangerhunt.main(["--init"])
    assert code_init == 0
    assert (init_dir / ".pydoppelgangerhunt.toml").exists()


def test_cli_and_config_edge_cases(tmp_path: Path) -> None:
    """Verifies CLI diff/suggest output, warnings, Type-4 execution, and config fallbacks."""
    # pylint: disable=protected-access,import-outside-toplevel
    import os
    import sys
    from unittest import mock
    from pydoppelgangerhunt.cli import _audit_clone_risk_warnings, _write_artifact_file
    from pydoppelgangerhunt.config import (
        canonical_path_key,
        find_python_files,
        paths_match_boundary,
    )

    # 1. cli: _write_artifact_file with verbose=False
    dest_file = tmp_path / "silent_artifact.txt"
    _write_artifact_file(str(dest_file), "content", "TEST", verbose=False)
    assert dest_file.read_text(encoding="utf-8") == "content"

    # 2. cli: _audit_clone_risk_warnings divergence and coverage warnings
    u_mock1 = {"file": "svc/a.py", "start": 1, "end": 10}
    u_mock2 = {"file": "svc/b.py", "start": 1, "end": 10}
    mock_div = {"divergence_days": 120.5}
    with mock.patch("pydoppelgangerhunt.cli.check_temporal_divergence", return_value=mock_div):
        warns = _audit_clone_risk_warnings(u_mock1, u_mock2, audit_blame=True)
        assert any("Divergent clone risk" in w for w in warns)

    mock_cov_data = {"svc/a.py": {1, 2, 3}}
    with mock.patch("pydoppelgangerhunt.cli.check_asymmetric_coverage", return_value=(0.9, 0.1)):
        warns_cov = _audit_clone_risk_warnings(u_mock1, u_mock2, cov_data=mock_cov_data)
        assert any("Asymmetric test coverage" in w for w in warns_cov)

    # 3. cli: --diff, --suggest, --output, and @pytest.mark.parametrize tip
    test_repo = tmp_path / "test_repo"
    test_repo.mkdir()
    code_content = (
        "def test_foo(x):\n"
        "    a = x * 2\n"
        "    b = a + 1\n"
        "    c = b * 3\n"
        "    return c\n\n"
        "def test_bar(x):\n"
        "    a = x * 2\n"
        "    b = a + 1\n"
        "    c = b * 3\n"
        "    return c\n"
    )
    (test_repo / "test_sample.py").write_text(code_content, encoding="utf-8")
    out_file = tmp_path / "cli_report.txt"

    code_res = pydoppelgangerhunt.main([
        str(test_repo),
        "--threshold", "0.80",
        "--min-lines", "4",
        "--diff",
        "--suggest",
        "--audit-tests",
        "--output", str(out_file),
    ])
    assert code_res == 1
    assert out_file.exists()
    out_text = out_file.read_text(encoding="utf-8")
    assert "pytest.mark.parametrize" in out_text
    assert "Diff" in out_text

    # 4. cli: --type4 fallback when module missing and strict-type4 failure
    code_type4_missing = pydoppelgangerhunt.main([str(test_repo), "--type4"])
    assert code_type4_missing == 0

    fake_mod = mock.MagicMock()
    fake_mod.find_semantic_clones.return_value = [{"dummy": 1}]
    fake_mod.report_semantic_results.return_value = True
    with mock.patch.dict("sys.modules", {"check_semantic_clones": fake_mod}):
        clean_dir = tmp_path / "clean_empty"
        clean_dir.mkdir()
        code_strict = pydoppelgangerhunt.main([
            str(clean_dir),
            "--type4",
            "--strict-type4",
        ])
        assert code_strict == 1

    # 5. config: canonical_path_key non-Windows & paths_match_boundary edge cases
    with mock.patch.object(os, "name", "posix"):
        with mock.patch.object(sys, "platform", "linux"):
            assert canonical_path_key("Some/Path/File.py") == "Some/Path/File.py"

    assert not paths_match_boundary(None, "mod.py")
    assert not paths_match_boundary("mod.py", None)
    assert not paths_match_boundary("foo/a.py", "bar/b.py")

    # 6. config: find_python_files edge cases
    assert find_python_files(tmp_path / "non_existent_folder") == []
    txt_file = tmp_path / "doc.txt"
    txt_file.write_text("hello", encoding="utf-8")
    assert find_python_files(txt_file) == []
    py_single = test_repo / "test_sample.py"
    assert len(find_python_files(py_single)) == 1

    # 7. config: load_toml_section edge cases (flat toml, section transitions, unquoted values)
    assert load_toml_section(tmp_path / "missing.toml", "tool") == {}

    flat_toml = tmp_path / "flat.toml"
    flat_toml.write_text("threshold = 0.77\nmin_lines = 8\n", encoding="utf-8")
    flat_cfg = load_toml_section(flat_toml, "pydoppelgangerhunt")
    assert flat_cfg.get("threshold") == 0.77

    multi_section = tmp_path / "multi.toml"
    multi_section.write_text(
        "[tool.pydoppelgangerhunt]\n"
        "threshold = 0.88\n"
        "[tool.other]\n"
        "threshold = 0.11\n",
        encoding="utf-8",
    )
    multi_cfg = load_toml_section(multi_section, "pydoppelgangerhunt")
    assert multi_cfg.get("threshold") == 0.88

    # 8. config: load_tool_config fallback between candidates
    fallback_dir = tmp_path / "fallback_dir"
    fallback_dir.mkdir()
    (fallback_dir / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    (fallback_dir / ".pydoppelgangerhunt.toml").write_text(
        "[tool.pydoppelgangerhunt]\nthreshold = 0.93\n", encoding="utf-8"
    )
    fallback_cfg = load_tool_config(repo_root=str(fallback_dir))
    assert fallback_cfg.get("threshold") == 0.93


def test_toml_lists_and_quotes(tmp_path: Path, monkeypatch: Any) -> None:
    """Verifies zero-dependency TOML parser with single quotes, lists, and typed elements."""
    # pylint: disable=import-outside-toplevel
    import builtins
    from pydoppelgangerhunt import config
    from pydoppelgangerhunt.coverage import check_asymmetric_coverage, compute_unit_coverage

    toml_file = tmp_path / "extended.toml"
    toml_content = (
        "[tool.pydoppelgangerhunt]\n"
        "single_quoted = 'literal_value'\n"
        'double_quoted = "standard_value"\n'
        'exclude = ["dist", \'build\', "venv"]\n'
        'mixed_list = [1, 2.5, true, false, "alpha", \'beta\']\n'
        "flag_true = true\n"
        "flag_false = false\n"
        "int_val = 42\n"
        "float_val = 3.14\n"
    )
    toml_file.write_text(toml_content, encoding="utf-8")

    # 1. Test via standard parser
    std_cfg = config.load_toml_section(toml_file, "pydoppelgangerhunt")
    assert std_cfg.get("single_quoted") == "literal_value"
    assert std_cfg.get("double_quoted") == "standard_value"
    assert "dist" in std_cfg.get("exclude", [])

    # 2. Test via zero-dependency line parser fallback
    orig_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("tomli", "tomllib"):
            raise ImportError("mocked no toml parser")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)

    line_cfg = config.load_toml_section(toml_file, "pydoppelgangerhunt")
    assert line_cfg.get("single_quoted") == "literal_value"
    assert line_cfg.get("double_quoted") == "standard_value"
    assert line_cfg.get("exclude") == ["dist", "build", "venv"]
    assert line_cfg.get("mixed_list") == [1, 2.5, True, False, "alpha", "beta"]
    assert line_cfg.get("flag_true") is True
    assert line_cfg.get("flag_false") is False
    assert line_cfg.get("int_val") == 42
    assert line_cfg.get("float_val") == 3.14

    # 3. Coverage helper edge cases
    assert compute_unit_coverage({}, {"mod.py": {1, 2}}) == 0.0
    assert compute_unit_coverage({"file": "mod.py", "start": 1, "end": 5}, {}) == 0.0
    assert compute_unit_coverage({"file": "mod.py", "start": 1, "end": 5}, {"other.py": {1}}) == 0.0

    u_a = {"file": "mod.py", "start": 1, "end": 10}
    u_b = {"file": "mod.py", "start": 1, "end": 10}
    cov_data = {"mod.py": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}}
    assert check_asymmetric_coverage(u_a, u_b, cov_data, min_diff=0.40) is None


def test_cli_method_binding_and_repo_root(tmp_path: Path, monkeypatch: Any) -> None:
    """Verifies CLI --method-binding, repo_root forwarding, and metrics clamping."""
    # pylint: disable=import-outside-toplevel
    from unittest import mock
    import pytest
    from pydoppelgangerhunt.cli import _audit_clone_risk_warnings, build_arg_parser
    from pydoppelgangerhunt.fixer.binding import _is_same_file_path
    from pydoppelgangerhunt.metrics import compute_repository_dry_stats
    from pydoppelgangerhunt.reporters import extract_unit_source_code

    # 1. Test CLI argument parser for --method-binding
    parser = build_arg_parser()
    args_auto = parser.parse_args(["target_dir", "--method-binding", "auto"])
    assert args_auto.method_binding == "auto"
    args_method = parser.parse_args(["target_dir", "--method-binding", "method"])
    assert args_method.method_binding == "method"
    args_module = parser.parse_args(["target_dir", "--method-binding", "module"])
    assert args_module.method_binding == "module"
    with pytest.raises(SystemExit):
        parser.parse_args(["target_dir", "--method-binding", "invalid_mode"])

    # 2. Test CLI execution with --method-binding and repo_root forwarding
    sub_repo = tmp_path / "sub_repo"
    sub_repo.mkdir()
    code_a = (
        "def compute_alpha(x, y):\n"
        "    res = x * 2 + y * 3\n"
        "    val = res ** 2\n"
        "    return val + 1\n"
    )
    code_b = (
        "def compute_beta(x, y):\n"
        "    res = x * 2 + y * 3\n"
        "    val = res ** 2\n"
        "    return val + 1\n"
    )
    (sub_repo / "mod_a.py").write_text(code_a, encoding="utf-8")
    (sub_repo / "mod_b.py").write_text(code_b, encoding="utf-8")

    patch_file = tmp_path / "refactor.patch"
    cli_code = pydoppelgangerhunt.main([
        str(sub_repo),
        "--threshold", "0.80",
        "--min-lines", "4",
        "--method-binding", "module",
        "--patch", str(patch_file),
        "--suggest",
        "--diff",
    ])
    assert cli_code == 1
    assert patch_file.exists()

    # 3. Test extract_unit_source_code with relative paths and repo_root
    unit_rel = {"file": "mod_a.py", "start": 1, "end": 4, "name": "compute_alpha"}
    src_lines = extract_unit_source_code(unit_rel, repo_root=str(sub_repo))
    assert len(src_lines) == 4
    assert "compute_alpha" in src_lines[0]

    # Test that an existing Python file in CWD outside repo_root is blocked by containment
    cwd_outside = tmp_path / "cwd_outside"
    cwd_outside.mkdir()
    (cwd_outside / "cwd_only.py").write_text("SECRET = 1\n", encoding="utf-8")
    monkeypatch.chdir(cwd_outside)
    unit_cwd = {"file": "cwd_only.py", "start": 1, "end": 1, "name": "root"}
    cwd_lines = extract_unit_source_code(unit_cwd, repo_root=str(sub_repo))
    assert cwd_lines == ["# Source for root lines 1-1\n"]

    # 4. Test _is_same_file_path with repo_root
    assert _is_same_file_path("mod_a.py", "mod_a.py", repo_root=str(sub_repo))
    assert not _is_same_file_path("mod_a.py", "mod_b.py", repo_root=str(sub_repo))

    # 5. Test _audit_clone_risk_warnings forwarding repo_root
    with mock.patch("pydoppelgangerhunt.cli.check_temporal_divergence") as mock_div:
        mock_div.return_value = {"divergence_days": 120.0}
        warns = _audit_clone_risk_warnings(
            unit_rel, unit_rel, audit_blame=True, repo_root=str(sub_repo)
        )
        assert len(warns) == 1
        assert "Divergent clone risk" in warns[0]
        mock_div.assert_called_once_with(unit_rel, unit_rel, repo_root=str(sub_repo))

    # 6. Test defensive clamping in compute_repository_dry_stats (dloc > sloc)
    huge_clone = (
        0.95,
        {"file": str(sub_repo / "mod_a.py"), "start": 1, "end": 500},
        {"file": str(sub_repo / "mod_b.py"), "start": 1, "end": 500},
    )
    dry_stats = compute_repository_dry_stats(str(sub_repo), [huge_clone])
    assert dry_stats["duplication_pct"] == 100.0
    assert dry_stats["dry_score"] == 0.0
    assert dry_stats["grade"] == "F"


def test_baseline_prune_repo_root_and_html_reporter(tmp_path: Path) -> None:
    """Verifies prune_baseline repo_root, generate_html_report repo_root, and deque AST walk."""
    # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import prune_baseline, record_baseline
    from pydoppelgangerhunt.parser import _walk_ast_nodes
    from pydoppelgangerhunt.reporters import generate_html_report

    # 1. Test _walk_ast_nodes with deque BFS traversal
    sample_ast = ast.parse("def sample(a):\n    if a > 0:\n        return a * 2\n    return 0\n")
    walked_nodes = _walk_ast_nodes(sample_ast)
    assert len(walked_nodes) > 5
    assert isinstance(walked_nodes[0], ast.Module)
    assert isinstance(walked_nodes[1], ast.FunctionDef)

    # 2. Test prune_baseline forwarding repo_root to get_git_modified_line_ranges
    sub_repo = tmp_path / "nested_sub_repo"
    sub_repo.mkdir()
    f1 = sub_repo / "src_a.py"
    f2 = sub_repo / "src_b.py"
    code1 = (
        "def calc_one(x, y):\n"
        "    res = x * 10 + y * 20\n"
        "    val = res ** 2\n"
        "    return val + 1\n"
    )
    code2 = (
        "def calc_two(x, y):\n"
        "    res = x * 10 + y * 20\n"
        "    val = res ** 2\n"
        "    return val + 1\n"
    )
    f1.write_text(code1, encoding="utf-8")
    f2.write_text(code2, encoding="utf-8")

    u1 = {"file": "src_a.py", "start": 1, "end": 4, "name": "calc_one", "tokens": ["def", "calc_one"]}
    u2 = {"file": "src_b.py", "start": 1, "end": 4, "name": "calc_two", "tokens": ["def", "calc_two"]}
    clones = [(1.0, u1, u2)]

    base_file = sub_repo / "baseline.json"
    record_baseline(clones, str(base_file), str(sub_repo), 0.90)
    assert base_file.exists()

    with mock.patch("pydoppelgangerhunt.git_diff.get_git_modified_line_ranges") as mock_git:
        mock_git.return_value = {"src_a.py": [(1, 4)]}
        res = prune_baseline(str(base_file), active_clones=[], repo_root=str(sub_repo))
        assert res.skipped_dirty_count == 1
        assert res.retained_count == 1
        mock_git.assert_called_once_with(since_ref=None, repo_root=str(sub_repo))

    # Test prune_baseline fallback when git function raises TypeError
    with mock.patch("pydoppelgangerhunt.git_diff.get_git_modified_line_ranges") as mock_git_err:
        def _err_call(since_ref: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
            if "repo_root" in kwargs:
                raise TypeError("unexpected keyword argument 'repo_root'")
            return {}
        mock_git_err.side_effect = _err_call
        res_fallback = prune_baseline(str(base_file), active_clones=[], repo_root=str(sub_repo))
        assert res_fallback.pruned_count == 1
        assert res_fallback.retained_count == 0

    # 3. Test generate_html_report with explicit repo_root and target subfolder
    record_baseline(clones, str(base_file), str(sub_repo), 0.90)
    html_out = generate_html_report(clones, target=str(sub_repo), threshold=0.90, repo_root=str(sub_repo))
    assert "calc_one" in html_out
    assert "calc_two" in html_out
    assert "res ** 2" in html_out

    # 4. Test CLI integration with --prune-baseline and --html forwarding target_repo_root
    html_file = sub_repo / "report.html"
    cli_code = pydoppelgangerhunt.main([
        str(sub_repo),
        "--threshold", "0.80",
        "--min-lines", "3",
        "--min-tokens", "5",
        "--html", str(html_file),
    ])
    assert cli_code == 1
    assert html_file.exists()
    html_content = html_file.read_text(encoding="utf-8")
    assert "calc_one" in html_content
    assert "calc_two" in html_content

    # 5. Test CLI prune-baseline with dirty unstaged check
    f2.write_text("def different_function():\n    return 42\n", encoding="utf-8")
    norm_f1 = str(f1.resolve()).replace("\\", "/")
    with mock.patch("pydoppelgangerhunt.git_diff.get_git_modified_line_ranges") as mock_git_cli:
        mock_git_cli.return_value = {norm_f1: [(1, 4)]}
        cli_prune_code = pydoppelgangerhunt.main([
            str(sub_repo),
            "--threshold", "0.80",
            "--min-lines", "3",
            "--min-tokens", "5",
            "--baseline", str(base_file),
            "--prune-baseline",
        ])
        assert cli_prune_code == 0


def test_target_dir_config_and_pruneresult_export(tmp_path: Path) -> None:
    """Verifies PruneResult public export and target directory config discovery."""
    # pylint: disable=import-outside-toplevel
    from unittest import mock
    from pydoppelgangerhunt import PruneResult
    from pydoppelgangerhunt.baseline import PruneResult as BasePruneResult

    # 1. Test PruneResult export and attribute behavior
    assert PruneResult is BasePruneResult
    res = PruneResult(pruned_count=3, retained_count=7, skipped_dirty_count=2)
    assert res.pruned_count == 3
    assert res.retained_count == 7
    assert res.skipped_dirty_count == 2
    # 2-tuple unpacking backward compatibility
    pruned, retained = res
    assert pruned == 3
    assert retained == 7

    # 2. Test CLI automatic config discovery from target directory
    sub_proj = tmp_path / "sub_project_cfg"
    sub_proj.mkdir()
    (sub_proj / "pyproject.toml").write_text(
        """
[tool.pydoppelgangerhunt]
threshold = 0.77
min_lines = 11
""",
        encoding="utf-8",
    )
    (sub_proj / "dummy.py").write_text("x = 1\n", encoding="utf-8")

    # Run CLI without --config pointing to sub_proj
    # Should automatically discover pyproject.toml in sub_proj
    with mock.patch("pydoppelgangerhunt.cli.scan_target") as mock_scan:
        mock_scan.return_value = []
        exit_code = pydoppelgangerhunt.main([str(sub_proj)])
        assert exit_code == 0
        mock_scan.assert_called_once()
        _, kwargs = mock_scan.call_args
        assert kwargs.get("threshold") == 0.77
        assert kwargs.get("min_lines") == 11


def test_cli_and_fixer_helper_functions(tmp_path: Path) -> None:
    """Verifies extracted helper functions in cli.py and fixer."""
    # pylint: disable=import-outside-toplevel
    import argparse
    from unittest import mock
    from pydoppelgangerhunt.cli import (
        _format_scan_mode_description,
        _render_dry_scorecard,
        _render_pair_diff_and_suggestions,
        _run_type4_semantic_audit,
    )
    from pydoppelgangerhunt.fixer._synthesis_types import _format_helper_parameters

    # 1. Test _format_scan_mode_description
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions-only", action="store_true")
    parser.add_argument("--sliding-window", action="store_true")
    parser.add_argument("--complex-expressions", action="store_true")
    parser.add_argument("--clause-level", action="store_true")
    parser.add_argument("--data-tables", action="store_true")
    parser.add_argument("--class-level", action="store_true")
    parser.add_argument("--merge-subtrees", action="store_true")
    parser.add_argument("--blind-indexing", action="store_true")
    parser.add_argument("--blind-literals", action="store_true")
    parser.add_argument("--bag-of-tokens", action="store_true")
    parser.add_argument("--filter-boilerplate", action="store_true")
    parser.add_argument("--consistent-renaming", action="store_true")
    parser.add_argument("--tfidf", action="store_true")
    parser.add_argument("--harvest-closures", action="store_true")
    parser.add_argument("--commutative", action="store_true")
    parser.add_argument("--comprehensions", action="store_true")
    parser.add_argument("--abstract-expressions", action="store_true")
    parser.add_argument("--gapped-tolerance", action="store_true")
    parser.add_argument("--nms", action="store_true")
    args = parser.parse_args([
        "--sliding-window",
        "--comprehensions",
        "--nms",
    ])
    desc = _format_scan_mode_description(
        args,
        strip_annotations=True,
        strip_docstrings=False,
        idioms_enabled=True,
        call_seq_enabled=False,
        audit_tests_enabled=True,
        stop_shingles_enabled=False,
    )
    assert "functions + compound blocks" in desc
    assert "sliding windows" in desc
    assert "comprehensions" in desc
    assert "untyped" in desc
    assert "idioms canonicalized" in desc
    assert "audit tests" in desc
    assert "nms suppressed" in desc

    # 2. Test _render_dry_scorecard
    stats_good = {
        "grade": "A+",
        "dry_score": 98.5,
        "sloc": 1200,
        "dloc": 10,
        "duplication_pct": 0.83,
        "clone_pairs": 1,
        "clone_families": 1,
    }
    _render_dry_scorecard(stats_good, use_color=True)
    _render_dry_scorecard(stats_good, use_color=False)

    stats_poor = {
        "grade": "D",
        "dry_score": 55.0,
        "sloc": 1000,
        "dloc": 450,
        "duplication_pct": 45.0,
        "clone_pairs": 10,
        "clone_families": 4,
    }
    _render_dry_scorecard(stats_poor, use_color=False)

    # Empty stats defensive defaults
    _render_dry_scorecard({}, use_color=False)

    # 3. Test _render_pair_diff_and_suggestions
    dummy_u1 = {"file": "mod1.py", "start": 1, "end": 4, "name": "fn1", "source": "def fn1(): pass\n"}
    dummy_u2 = {"file": "mod2.py", "start": 1, "end": 4, "name": "fn2", "source": "def fn2(): pass\n"}
    pair_parser = argparse.ArgumentParser()
    pair_parser.add_argument("--suggest", action="store_true")
    pair_parser.add_argument("--diff", action="store_true")
    pair_args = pair_parser.parse_args(["--suggest", "--diff"])

    with mock.patch("pydoppelgangerhunt.cli.synthesize_refactoring_suggestion", return_value="suggestion block"), \
         mock.patch("pydoppelgangerhunt.cli.generate_clone_diff", return_value="--- diff block"):
        rendered_lines = _render_pair_diff_and_suggestions(
            dummy_u1,
            dummy_u2,
            args=pair_args,
            target_repo_root=str(tmp_path),
            use_color=False,
            indent="  ",
        )
        assert len(rendered_lines) == 2
        assert "suggestion block" in rendered_lines[0]
        assert "diff block" in rendered_lines[1]

    # When both suggest and diff are disabled
    no_args = pair_parser.parse_args([])
    assert _render_pair_diff_and_suggestions(
        dummy_u1,
        dummy_u2,
        args=no_args,
        target_repo_root=str(tmp_path),
        use_color=False,
    ) == []

    # 4. Test _run_type4_semantic_audit
    # Missing module
    assert not _run_type4_semantic_audit("target", [], strict_type4=True, use_color=False)

    # Mock module present with violations
    mock_mod = mock.MagicMock()
    mock_mod.find_semantic_clones.return_value = ["violation"]
    mock_mod.report_semantic_results.return_value = True
    with mock.patch.dict("sys.modules", {"check_semantic_clones": mock_mod}):
        # strict_type4=True returns True on violations
        assert _run_type4_semantic_audit("target", [], strict_type4=True, use_color=False)
        # strict_type4=False returns False even with violations
        assert not _run_type4_semantic_audit("target", [], strict_type4=False, use_color=False)

    # 5. Test _format_helper_parameters from fixer.py
    # Ordering: self/cls -> pos -> vararg -> kwonly -> kwarg
    inputs = ["kw", "args", "kwargs", "x", "self"]
    meta1 = {
        "self": {"name": "self", "type": "Any", "default": None, "kind": "pos"},
        "x": {"name": "x", "type": "int", "default": "0", "kind": "pos"},
        "args": {"name": "*args", "type": "Any", "default": None, "kind": "vararg"},
        "kw": {"name": "kw", "type": "str", "default": None, "kind": "kwonly"},
        "kwargs": {"name": "**kwargs", "type": "Any", "default": None, "kind": "kwarg"},
    }
    meta2 = dict(meta1)
    params = _format_helper_parameters(
        inputs,
        meta1,
        meta2,
        effective_binding="method",
        is_static_clone=False,
        is_class_receiver=False,
        type_merge_strategy="fallback_any",
    )
    assert params[0] == "self"
    assert params[1] == "x: int = 0"
    assert params[2] == "*args: Any"
    assert params[3] == "kw: str"
    assert params[4] == "**kwargs: Any"

    # Test receiver parameter injection when absent in method binding
    inputs_no_receiver = ["a", "b"]
    meta_no_rec = {
        "a": {"name": "a", "type": "int", "default": None, "kind": "pos"},
        "b": {"name": "b", "type": "int", "default": None, "kind": "pos"},
    }
    params_injected_cls = _format_helper_parameters(
        inputs_no_receiver,
        meta_no_rec,
        meta_no_rec,
        effective_binding="method",
        is_static_clone=False,
        is_class_receiver=True,
        type_merge_strategy="fallback_any",
    )
    assert params_injected_cls[0] == "cls"
    assert params_injected_cls[1] == "a: int"
    assert params_injected_cls[2] == "b: int"

    # Test positional argument default invalidation (non-default follows default)
    meta_invalid_order = {
        "p1": {"name": "p1", "type": "int", "default": "10", "kind": "pos"},
        "p2": {"name": "p2", "type": "int", "default": None, "kind": "pos"},
    }
    params_reset_defaults = _format_helper_parameters(
        ["p1", "p2"],
        meta_invalid_order,
        meta_invalid_order,
        effective_binding="module",
        is_static_clone=False,
        is_class_receiver=False,
        type_merge_strategy="fallback_any",
    )
    assert params_reset_defaults[0] == "p1: int"
    assert params_reset_defaults[1] == "p2: int"

    # Test kwonly marker '*' insertion when no *args is present
    meta_kwonly = {
        "k1": {"name": "k1", "type": "int", "default": "1", "kind": "kwonly"},
    }
    params_kwonly = _format_helper_parameters(
        ["k1"],
        meta_kwonly,
        meta_kwonly,
        effective_binding="module",
        is_static_clone=False,
        is_class_receiver=False,
        type_merge_strategy="fallback_any",
    )
    assert params_kwonly == ["*", "k1: int = 1"]


def test_cli_patch_replace_and_type_merge_strategy(tmp_path: Path) -> None:
    """Verifies CLI --replace-clones and --type-merge-strategy flags and config propagation."""
    # pylint: disable=import-outside-toplevel
    from unittest import mock
    from pydoppelgangerhunt.cli import build_arg_parser

    # 1. Test argument parser
    parser = build_arg_parser()
    args_def = parser.parse_args(["target_dir"])
    assert args_def.replace_clones is False
    assert args_def.type_merge_strategy is None

    args_custom = parser.parse_args([
        "target_dir",
        "--replace-clones",
        "--type-merge-strategy",
        "union",
    ])
    assert args_custom.replace_clones is True
    assert args_custom.type_merge_strategy == "union"

    # 2. Test CLI forwarding to generate_refactoring_patch
    sub_repo = tmp_path / "sub_repo_68"
    sub_repo.mkdir()
    code_a = (
        "def compute_1(x: int, y: int) -> int:\n"
        "    res = x * 10 + y * 20\n"
        "    val = res ** 2\n"
        "    return val + 1\n"
    )
    code_b = (
        "def compute_2(x: float, y: float) -> float:\n"
        "    res = x * 10 + y * 20\n"
        "    val = res ** 2\n"
        "    return val + 1\n"
    )
    (sub_repo / "mod_a.py").write_text(code_a, encoding="utf-8")
    (sub_repo / "mod_b.py").write_text(code_b, encoding="utf-8")

    patch_file = tmp_path / "replace.patch"
    with mock.patch("pydoppelgangerhunt.cli.generate_refactoring_patch") as mock_patch:
        mock_patch.return_value = "patch content"
        exit_code = pydoppelgangerhunt.main([
            str(sub_repo),
            "--threshold", "0.80",
            "--min-lines", "4",
            "--patch", str(patch_file),
            "--replace-clones",
            "--type-merge-strategy", "union",
        ])
        assert exit_code == 1
        mock_patch.assert_called_once()
        _, kwargs = mock_patch.call_args
        assert kwargs.get("replace_clones") is True
        assert kwargs.get("type_merge_strategy") == "union"
        assert kwargs.get("method_binding") == "auto"
        assert kwargs.get("cross_file_strategy") == "auto"
        assert kwargs.get("shared_module_name") == "_common.py"

    # 3. Test CLI explicit cross-file flags
    with mock.patch("pydoppelgangerhunt.cli.generate_refactoring_patch") as mock_patch_custom:
        mock_patch_custom.return_value = "custom patch"
        exit_code = pydoppelgangerhunt.main([
            str(sub_repo),
            "--threshold", "0.80",
            "--min-lines", "4",
            "--patch", str(patch_file),
            "--cross-file-strategy", "host_module",
            "--shared-module-name", "_shared_helpers.py",
        ])
        assert exit_code == 1
        mock_patch_custom.assert_called_once()
        _, kwargs_custom = mock_patch_custom.call_args
        assert kwargs_custom.get("cross_file_strategy") == "host_module"
        assert kwargs_custom.get("shared_module_name") == "_shared_helpers.py"

    # 4. Test CLI explicit cross-file skip flag
    with mock.patch("pydoppelgangerhunt.cli.generate_refactoring_patch") as mock_patch_skip:
        mock_patch_skip.return_value = "skip patch"
        exit_code = pydoppelgangerhunt.main([
            str(sub_repo),
            "--threshold", "0.80",
            "--min-lines", "4",
            "--patch", str(patch_file),
            "--cross-file-strategy", "skip",
        ])
        assert exit_code == 1
        mock_patch_skip.assert_called_once()
        _, kwargs_skip = mock_patch_skip.call_args
        assert kwargs_skip.get("cross_file_strategy") == "skip"

    # 5. Test config file defaults when flags omitted
    (sub_repo / "pyproject.toml").write_text(
        """
[tool.pydoppelgangerhunt]
threshold = 0.80
min_lines = 4
replace_clones = true
type_merge_strategy = "union"
cross_file_strategy = "shared_module"
shared_module_name = "_my_common.py"
""",
        encoding="utf-8",
    )
    with mock.patch("pydoppelgangerhunt.cli.generate_refactoring_patch") as mock_patch_cfg:
        mock_patch_cfg.return_value = "patch cfg content"
        exit_code = pydoppelgangerhunt.main([
            str(sub_repo),
            "--patch", str(patch_file),
        ])
        assert exit_code == 1
        mock_patch_cfg.assert_called_once()
        _, kwargs_cfg = mock_patch_cfg.call_args
        assert kwargs_cfg.get("replace_clones") is True
        assert kwargs_cfg.get("type_merge_strategy") == "union"
        assert kwargs_cfg.get("cross_file_strategy") == "shared_module"
        assert kwargs_cfg.get("shared_module_name") == "_my_common.py"


def test_cli_and_fixer_single_responsibility_helpers(tmp_path: Path) -> None:
    """Validates extracted single-responsibility helpers in cli.py and fixer."""
    # pylint: disable=import-outside-toplevel
    import argparse
    from unittest import mock
    from pydoppelgangerhunt.cli import (
        _apply_baseline_and_diff_filters,
        _render_text_violations,
    )
    from pydoppelgangerhunt.fixer.patch import _build_unit_delegation_call
    from pydoppelgangerhunt.fixer._synthesis_types import (
        _format_helper_docstring,
        _infer_helper_return_type,
    )

    # 1. Test _apply_baseline_and_diff_filters
    sample_clones = [
        (0.95, {"file": "mod1.py", "start": 1, "end": 10, "name": "fn1"}, {"file": "mod2.py", "start": 1, "end": 10, "name": "fn2"})
    ]
    # Prune without baseline path -> exit code 1
    args_err1 = argparse.Namespace(
        prune_baseline=True, baseline=None, diff_only=False, format="text"
    )
    _, exit_code = _apply_baseline_and_diff_filters(
        sample_clones, args_err1, {}, "."
    )
    assert exit_code == 1

    # Prune with missing file -> exit code 1
    args_err2 = argparse.Namespace(
        prune_baseline=True, baseline=str(tmp_path / "nonexistent.json"), diff_only=False, format="text"
    )
    _, exit_code = _apply_baseline_and_diff_filters(
        sample_clones, args_err2, {}, "."
    )
    assert exit_code == 1

    # Normal baseline loading & suppression
    base_file = tmp_path / "base.json"
    base_file.write_text("{}", encoding="utf-8")
    args_normal = argparse.Namespace(
        prune_baseline=False,
        baseline=str(base_file),
        diff_only=False,
        format="text",
    )
    with mock.patch("pydoppelgangerhunt.cli.load_baseline", return_value=set()):
        with mock.patch("pydoppelgangerhunt.cli.filter_clones_by_baseline", return_value=(sample_clones, 0)):
            res_clones, early_exit = _apply_baseline_and_diff_filters(
                sample_clones, args_normal, {}, "."
            )
            assert early_exit is None
            assert len(res_clones) == 1

    # 2. Test _render_text_violations (families and pairwise)
    u1 = {"file": "test_foo.py", "start": 1, "end": 5, "name": "test_one"}
    u2 = {"file": "test_bar.py", "start": 1, "end": 5, "name": "test_two"}
    clones = [(0.90, u1, u2)]

    # Flat clone report
    args_flat = argparse.Namespace(cluster=False, blame=False, suggest=False, diff=False)
    lines_flat = _render_text_violations(
        clones, 0.85, "priority", args=args_flat, audit_tests_enabled=True
    )
    assert any("[Priority" in ln for ln in lines_flat)
    assert any("@pytest.mark.parametrize" in ln for ln in lines_flat)
    assert any("Please refactor structural duplicates" in ln for ln in lines_flat)

    # Clustered family report
    fam = {
        "family_id": "fam_1",
        "member_count": 2,
        "avg_similarity": 0.90,
        "max_similarity": 0.90,
        "coherence": 1.0,
        "total_lines": 10,
        "unique_files": ["test_foo.py", "test_bar.py"],
        "medoid": u1,
        "members": [u1, u2],
    }
    args_cluster = argparse.Namespace(cluster=True, blame=False, suggest=False, diff=False)
    lines_fam = _render_text_violations(
        clones, 0.85, "similarity", args=args_cluster, families=[fam]
    )
    assert any("[fam_1]" in ln for ln in lines_fam)
    assert any("[medoid]" in ln for ln in lines_fam)

    # 3. Test _infer_helper_return_type
    # Async generator
    ret_async_gen = _infer_helper_return_type(
        "Any", [], set(), {"has_yield": True}, {}, {}, is_async=True
    )
    assert ret_async_gen == "AsyncIterator[Any]"

    # Sync generator with inferred item type
    ret_sync_gen = _infer_helper_return_type(
        "Any",
        [],
        set(),
        {"has_yield": True, "yield_expr_names": [("yield", "item")]},
        {"item": {"type": "int"}},
        {},
        is_async=False,
    )
    assert ret_sync_gen == "Iterator[int]"

    # Sync generator with yield from List[str]
    ret_sync_yf = _infer_helper_return_type(
        "Any",
        [],
        set(),
        {"has_yield": True, "yield_expr_names": [("yield_from", "items")]},
        {"items": {"type": "List[str]"}},
        {},
        is_async=False,
    )
    assert ret_sync_yf == "Iterator[str]"

    # Multi-output tuple with conditional output
    ret_tuple = _infer_helper_return_type(
        "Any",
        ["a", "b"],
        {"b"},
        {},
        {"a": {"type": "int"}, "b": {"type": "str"}},
        {},
    )
    assert ret_tuple == "Tuple[int, Optional[str]]"

    # Single output
    ret_single = _infer_helper_return_type(
        "Any",
        ["res"],
        set(),
        {},
        {"res": {"type": "float"}},
        {},
    )
    assert ret_single == "float"

    # Comprehension fallback
    ret_comp = _infer_helper_return_type(
        "Any", [], set(), {"has_return": False}, {}, {}, unit_kind="comprehension"
    )
    assert ret_comp == "Any"

    # Void fallback
    ret_void = _infer_helper_return_type(
        "Any", [], set(), {"has_return": False}, {}, {}, unit_kind="block"
    )
    assert ret_void == "None"

    # 4. Test _format_helper_docstring
    # Async generator call site
    doc_async = _format_helper_docstring(
        "helper", [], {"has_yield": True}, is_async=True
    )
    assert "async for _item in helper(...):" in doc_async

    # Sync generator call site with assignment
    doc_sync = _format_helper_docstring(
        "helper", ["res1", "res2"], {"has_yield": True}, is_async=False
    )
    assert "res1, res2 = (yield from helper(...))" in doc_sync

    # Hazard warning
    doc_hazard = _format_helper_docstring(
        "helper", [], {"control_flow_hazards": ["naked_break"]}
    )
    assert "WARNING: Non-local control flow hazard detected" in doc_hazard

    # 5. Test _build_unit_delegation_call
    orig_code = (
        "class MyService:\n"
        "    def do_work(self, a: int) -> int:\n"
        "        x = a * 2\n"
        "        return x\n"
    )
    orig_lines = orig_code.splitlines(keepends=True)
    target_unit = {"kind": "block", "start": 3, "end": 3}
    scope_inst = {
        "inputs": ["self", "a"],
        "outputs": ["x"],
        "param_details": [{"name": "self"}, {"name": "a"}],
    }
    call_inst = _build_unit_delegation_call(
        target_unit,
        orig_code,
        orig_lines,
        effective_binding="method",
        helper_name="_shared_calc",
        inputs=["self", "a"],
        outputs=["x"],
        scope=scope_inst,
    )
    assert "x = self._shared_calc(a)" in call_inst

    # Comprehension call (sub-line and whole-line)
    target_comp_sub = {
        "kind": "comprehension",
        "start": 3,
        "end": 3,
        "start_col": 12,
        "end_col": 17,
    }
    call_comp_sub = _build_unit_delegation_call(
        target_comp_sub,
        orig_code,
        orig_lines,
        effective_binding="module",
        helper_name="_shared_comp",
        inputs=["a"],
        outputs=[],
        scope=scope_inst,
    )
    assert call_comp_sub == "_shared_comp(a)"

    target_comp_whole = {"kind": "comprehension", "start": 3, "end": 3}
    call_comp_whole = _build_unit_delegation_call(
        target_comp_whole,
        orig_code,
        orig_lines,
        effective_binding="module",
        helper_name="_shared_comp",
        inputs=["a"],
        outputs=[],
        scope=scope_inst,
    )
    assert call_comp_whole == "        x = _shared_comp(a)\n"



def test_toml_array_value_nested_2d_arrays(tmp_path: Path) -> None:
    """Verifies that _parse_toml_array_value correctly parses nested 2D TOML arrays and exemptions."""
    from pydoppelgangerhunt.config import _parse_toml_array_value, load_toml_section  # pylint: disable=import-outside-toplevel

    # 1. 2D array of strings
    raw_2d = '[["pkg/a.py:f", "pkg/b.py:g"], ["pkg/c.py:h", "pkg/d.py:k"]]'
    parsed_2d = _parse_toml_array_value(raw_2d)
    assert parsed_2d == [["pkg/a.py:f", "pkg/b.py:g"], ["pkg/c.py:h", "pkg/d.py:k"]]

    # 2. Mixed types in nested arrays
    raw_mixed = '[["a", 1, True], ["b", 2.5, False]]'
    parsed_mixed = _parse_toml_array_value(raw_mixed)
    assert parsed_mixed == [["a", 1, True], ["b", 2.5, False]]

    # 3. Via load_toml_section zero-dependency fallback parser (tomllib/tomli blocked)
    import sys as _sys  # pylint: disable=import-outside-toplevel
    from unittest import mock  # pylint: disable=import-outside-toplevel

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[tool.pydoppelgangerhunt]\n'
        'exemptions = [["pkg/a.py:func1", "pkg/b.py:func2"]]\n',
        encoding="utf-8",
    )
    with mock.patch.dict(_sys.modules, {"tomllib": None, "tomli": None}):
        data = load_toml_section(cfg_file, "pydoppelgangerhunt")
    assert "exemptions" in data
    assert data["exemptions"] == [["pkg/a.py:func1", "pkg/b.py:func2"]]


def test_cli_replace_clones_without_patch_warning(tmp_path: Path, capsys: Any) -> None:
    """Verifies that CLI emits a friendly warning when --replace-clones is passed without --patch."""
    f = tmp_path / "target.py"
    f.write_text("x = 1\n", encoding="utf-8")

    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    code = main([str(f), "--replace-clones"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Warning: --replace-clones specified without --patch; no patch will be generated." in captured.out


def test_load_toml_section_multiline_nested_arrays_fallback(tmp_path: Path) -> None:
    """Verifies that the zero-dependency TOML fallback parser tracks bracket depth across multiline 2D arrays."""
    import builtins  # pylint: disable=import-outside-toplevel
    from unittest import mock  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.config import load_toml_section  # pylint: disable=import-outside-toplevel

    cfg = tmp_path / "pyproject.toml"
    cfg.write_text(
        "[tool.pydoppelgangerhunt]\n"
        "exemptions = [\n"
        '    ["pkg/a.py:func1", "pkg/b.py:func2"],\n'
        '    ["pkg/c.py:func3", "pkg/d.py:func4"]\n'
        "]\n",
        encoding="utf-8",
    )

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("tomllib", "tomli"):
            raise ImportError("Simulated missing toml library")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=fake_import):
        data = load_toml_section(cfg, "pydoppelgangerhunt")
        assert data["exemptions"] == [
            ["pkg/a.py:func1", "pkg/b.py:func2"],
            ["pkg/c.py:func3", "pkg/d.py:func4"],
        ]


def test_toml_line_parser_escaped_quote_inline_comment(tmp_path: Path) -> None:
    """Verifies that escaped quotes in strings don't cause trailing text to be misidentified as inline comments."""
    import builtins  # pylint: disable=import-outside-toplevel
    from unittest import mock  # pylint: disable=import-outside-toplevel

    cfg = tmp_path / "pyproject.toml"
    cfg.write_text(
        '[tool.pydoppelgangerhunt]\n'
        'pattern = "hello \\" # not a comment"\n'
        'threshold = 0.85 # this is a comment\n',
        encoding="utf-8",
    )

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("tomllib", "tomli"):
            raise ImportError("Simulated missing toml library")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=fake_import):
        data = load_toml_section(cfg, "pydoppelgangerhunt")
        assert data["pattern"] == 'hello " # not a comment'
        assert data["threshold"] == 0.85


def test_load_toml_section_non_mapping_resilience(tmp_path: Path) -> None:
    """Verifies that non-dict or malformed TOML sections do not raise TypeError and return empty dict."""
    cfg = tmp_path / "pyproject.toml"
    cfg.write_text(
        '[tool]\n'
        'pydoppelgangerhunt = 1\n',
        encoding="utf-8",
    )
    assert not load_toml_section(cfg, "pydoppelgangerhunt")

    cfg.write_text(
        '[tool]\n'
        'pydoppelgangerhunt = "scalar_value"\n',
        encoding="utf-8",
    )
    assert not load_toml_section(cfg, "pydoppelgangerhunt")

    cfg.write_text(
        'tool = 42\n',
        encoding="utf-8",
    )
    assert not load_toml_section(cfg, "pydoppelgangerhunt")


def test_parse_toml_array_value_escaped_quotes_and_commas() -> None:
    """Verifies _parse_toml_array_value handles basic-string escapes and TOML 1.0 literal strings."""
    from pydoppelgangerhunt.config import _parse_toml_array_value  # pylint: disable=import-outside-toplevel

    raw = '["hello \\"world\\", here", "item2", \'literal, comma\', \'C:\\dir\\\']'
    parsed = _parse_toml_array_value(raw)
    assert parsed == ['hello "world", here', 'item2', 'literal, comma', 'C:\\dir\\']


def test_cli_record_baseline_and_differential_scan_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that main() records baseline with corpus_calibration and passes it during --baseline runs."""
    from pydoppelgangerhunt.baseline import load_baseline  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "cli_repo"
    repo.mkdir()

    # Create dummy python files
    shared = (
        "def compute_total(a, b, c):\n"
        "    res = 0\n"
        "    for val in [a, b, c]:\n"
        "        if val > 0:\n"
        "            res += val * 2\n"
        "        else:\n"
        "            res -= val\n"
        "    return res\n"
    )
    (repo / "m1.py").write_text(shared, encoding="utf-8")
    (repo / "m2.py").write_text(shared, encoding="utf-8")

    baseline_json = tmp_path / "baseline.json"

    # Step 1: Record baseline via CLI
    test_args_record = [
        "pydoppelgangerhunt",
        str(repo),
        "--record-baseline",
        str(baseline_json),
        "--threshold",
        "0.90",
        "--min-lines",
        "6",
    ]
    monkeypatch.setattr("sys.argv", test_args_record)
    exit_code_record = main()
    assert exit_code_record == 0
    assert baseline_json.is_file()

    # Verify baseline contents
    loaded = load_baseline(str(baseline_json))
    assert loaded.corpus_calibration is not None
    assert loaded.corpus_calibration["total_units"] >= 2

    # Step 2: Run scan with --baseline to ensure calibration forwarding to scan_target
    import pydoppelgangerhunt.cli as cli_mod  # pylint: disable=import-outside-toplevel
    captured_kwargs: List[Dict[str, Any]] = []
    orig_scan = cli_mod.scan_target

    def spy_scan_target(*args: Any, **kwargs: Any) -> Any:
        captured_kwargs.append(dict(kwargs))
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "scan_target", spy_scan_target)

    test_args_scan = [
        "pydoppelgangerhunt",
        str(repo),
        "--baseline",
        str(baseline_json),
        "--threshold",
        "0.90",
        "--min-lines",
        "6",
    ]
    monkeypatch.setattr("sys.argv", test_args_scan)
    exit_code_scan = main()
    assert exit_code_scan == 0
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0].get("corpus_calibration") is not None
    assert captured_kwargs[0]["corpus_calibration"]["total_units"] >= 2

    # Step 3: Run differential scan with --baseline and --diff-only to verify differential forwarding
    captured_kwargs.clear()
    monkeypatch.setattr(
        "pydoppelgangerhunt.cli.get_git_modified_files",
        lambda since_ref=None, repo_root=None: [str(repo / "m1.py")],
    )
    monkeypatch.setattr(
        "pydoppelgangerhunt.cli.get_git_modified_line_ranges",
        lambda since_ref=None, repo_root=None: {str(repo / "m1.py"): [(1, 10)]},
    )
    test_args_diff = [
        "pydoppelgangerhunt",
        str(repo),
        "--baseline",
        str(baseline_json),
        "--diff-only",
        "--threshold",
        "0.90",
        "--min-lines",
        "6",
    ]
    monkeypatch.setattr("sys.argv", test_args_diff)
    exit_code_diff = main()
    assert exit_code_diff == 0
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0].get("corpus_calibration") is not None
    assert captured_kwargs[0]["corpus_calibration"]["total_units"] >= 2
    assert captured_kwargs[0].get("diff_files") is not None
    assert str(repo / "m1.py") in captured_kwargs[0]["diff_files"]


def test_normalize_path_string_nfc_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies normalize_path_string converts macOS NFD decomposed Unicode into canonical NFC while preserving POSIX identity."""
    import unicodedata
    from pydoppelgangerhunt.config import normalize_path_string, paths_match_boundary

    nfc_path = "src/café_module.py"
    nfd_path = unicodedata.normalize("NFD", nfc_path)
    assert nfc_path != nfd_path

    # 1. On macOS (darwin), NFD paths are normalized to canonical NFC to align with Git precomposeunicode
    monkeypatch.setattr("sys.platform", "darwin")
    norm_darwin_nfd = normalize_path_string(nfd_path)
    norm_darwin_nfc = normalize_path_string(nfc_path)
    assert norm_darwin_nfd == norm_darwin_nfc == "src/café_module.py"
    assert paths_match_boundary(nfd_path, nfc_path)
    assert paths_match_boundary(nfc_path, nfd_path)

    # 2. On standard POSIX (linux), distinct composed and decomposed filenames preserve filesystem identity
    monkeypatch.setattr("sys.platform", "linux")
    norm_posix_nfd = normalize_path_string(nfd_path)
    norm_posix_nfc = normalize_path_string(nfc_path)
    assert norm_posix_nfd != norm_posix_nfc
    assert norm_posix_nfd == nfd_path
    assert norm_posix_nfc == nfc_path
    assert not paths_match_boundary(nfd_path, nfc_path)


def test_cli_warns_on_calibration_config_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that main() emits an advisory warning when scan configuration differs from baseline calibration."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo_cfg_mismatch"
    repo.mkdir()
    code = (
        "def sample_func(x):\n"
        "    a = x + 1\n"
        "    b = a * 2\n"
        "    c = b - 3\n"
        "    return c * 4\n"
    )
    (repo / "f1.py").write_text(code, encoding="utf-8")
    baseline_file = tmp_path / "baseline_mismatch.json"

    # 1. Record baseline with min_lines=4
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--record-baseline",
            str(baseline_file),
            "--min-lines",
            "4",
            "--threshold",
            "0.90",
        ],
    )
    assert main() == 0
    capsys.readouterr()

    # 2. Run scan with min_lines=10 (config mismatch)
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(baseline_file),
            "--min-lines",
            "10",
            "--threshold",
            "0.90",
        ],
    )
    exit_code = main()
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Warning: Active scan configuration does not match baseline calibration config" in out


def test_cli_warns_on_calibration_unit_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that main() emits a calibration drift warning when repository units drift >= 20% from baseline."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo_unit_drift"
    repo.mkdir()
    code = (
        "def helper_action(val):\n"
        "    res = [x * 2 for x in val if x > 0]\n"
        "    return sum(res)\n"
    )
    (repo / "f1.py").write_text(code, encoding="utf-8")
    baseline_file = tmp_path / "baseline_drift.json"

    # 1. Record baseline with CLI to guarantee identical configuration settings
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--record-baseline",
            str(baseline_file),
            "--threshold",
            "0.90",
            "--min-lines",
            "3",
        ],
    )
    assert main() == 0
    capsys.readouterr()

    # 2. Artificially simulate repository unit drift in the recorded baseline
    raw_data = json.loads(baseline_file.read_text(encoding="utf-8"))
    assert "corpus_calibration" in raw_data
    raw_data["corpus_calibration"]["total_units"] = 100
    baseline_file.write_text(json.dumps(raw_data), encoding="utf-8")

    # 3. Run scan with --baseline (same config, but drifted unit count)
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(baseline_file),
            "--threshold",
            "0.90",
            "--min-lines",
            "3",
        ],
    )
    exit_code = main()
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Warning: Calibration drift detected: repository units drifted by" in out


def test_cli_inherits_baseline_min_corpus_size_without_mismatch_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that running --baseline without --min-corpus-units inherits min_corpus_size without spurious warnings."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo_inherit_mcs"
    repo.mkdir()
    code = (
        "def compute_delta(x, y):\n"
        "    diff = x - y\n"
        "    return diff * 2 if diff > 0 else 0\n"
    )
    (repo / "f1.py").write_text(code, encoding="utf-8")
    baseline_file = tmp_path / "baseline_mcs.json"

    # 1. Record baseline with --min-corpus-units 50
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--record-baseline",
            str(baseline_file),
            "--min-lines",
            "3",
            "--threshold",
            "0.90",
            "--min-corpus-units",
            "50",
        ],
    )
    assert main() == 0
    capsys.readouterr()

    # 2. Run scan without --min-corpus-units (should inherit from baseline cleanly without config mismatch warning)
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(baseline_file),
            "--min-lines",
            "3",
            "--threshold",
            "0.90",
        ],
    )
    assert main() == 0
    out = capsys.readouterr().out
    assert "Warning: Active scan configuration does not match baseline calibration config" not in out


def test_cli_verbose_flag_and_commit_divergence_reporting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that -v/--verbose flag is recognized and reports commit differences without AttributeError."""
    from pydoppelgangerhunt.cli import build_arg_parser, main  # pylint: disable=import-outside-toplevel
    import pydoppelgangerhunt.cli as cli_mod  # pylint: disable=import-outside-toplevel

    parser = build_arg_parser()
    parsed_v = parser.parse_args(["-v"])
    assert parsed_v.verbose is True
    parsed_verbose = parser.parse_args(["--verbose"])
    assert parsed_verbose.verbose is True
    parsed_none = parser.parse_args([])
    assert parsed_none.verbose is False

    repo = tmp_path / "repo_verbose"
    repo.mkdir(parents=True)
    (repo / "mod.py").write_text("def fn():\n    return 1\n", encoding="utf-8")

    baseline_file = repo / "baseline.json"
    recorded_hash = "1111222233334444555566667777888899990000"
    current_hash = "aaaabbbbccccddddeeeeffff0000111122223333"

    # Record baseline with recorded_commit
    data = {
        "version": "1.5.0",
        "created_at": "2026-01-01T00:00:00+00:00",
        "target": str(repo),
        "path_basis": "target_relative",
        "threshold": 0.90,
        "clone_count": 0,
        "recorded_commit": recorded_hash,
        "fingerprints": [],
    }
    baseline_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    monkeypatch.setattr(cli_mod, "get_git_head_commit", lambda repo_root=None: current_hash)

    # 1. Run without -v: should not report commit divergence, should not raise AttributeError
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(baseline_file),
            "--min-lines",
            "3",
        ],
    )
    assert main() == 0
    out_default = capsys.readouterr().out
    assert "differs from baseline recorded commit" not in out_default

    # 2. Run with -v: should report commit divergence
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(baseline_file),
            "--min-lines",
            "3",
            "-v",
        ],
    )
    assert main() == 0
    out_verbose = capsys.readouterr().out
    assert f"Repository HEAD commit {current_hash[:8]} differs from baseline recorded commit {recorded_hash[:8]}" in out_verbose


def test_cli_inherits_all_unspecified_bounds_from_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that cli.main inherits unspecified pruning/harvesting bounds from loaded calibration."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo_bounds"
    repo.mkdir(parents=True)
    code_fn = """
def sample_logic():
    a = 10
    b = 20
    c = 30
    d = 40
    e = 50
    f = 60
    g = 70
    h = 80
    i = 90
    j = 100
    k = 110
    l = 120
    return a + b + c + d + e + f + g + h + i + j + k + l
"""
    (repo / "sample1.py").write_text(code_fn, encoding="utf-8")
    (repo / "sample2.py").write_text(code_fn, encoding="utf-8")

    baseline_file = repo / "baseline.json"

    # 1. Record baseline with non-default bounds: min-lines=12, min-tokens=20, max-index-frequency=0.15, min-corpus-units=50
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--record-baseline",
            str(baseline_file),
            "--min-lines",
            "12",
            "--min-tokens",
            "20",
            "--max-index-frequency",
            "0.15",
            "--min-corpus-units",
            "50",
            "--threshold",
            "0.90",
        ],
    )
    assert main() == 0
    capsys.readouterr()

    # 2. Run scan with ONLY --baseline (no --min-lines, no --min-tokens, no --max-index-frequency, no --min-corpus-units)
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(baseline_file),
            "--threshold",
            "0.90",
        ],
    )
    assert main() == 0
    out = capsys.readouterr().out
    # The scan banner must reflect inherited min_lines=12
    assert "min_lines=12" in out
    # Calibration must be accepted without mismatch warning
    assert "Warning: Active scan configuration does not match baseline calibration config" not in out


def test_cli_inherits_representation_and_harvesting_modes_from_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that representation and harvesting modes are inherited from baseline calibration unless overridden."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    pkg_dir = tmp_path / "custom_modes_repo"
    pkg_dir.mkdir(parents=True)
    file_content = (
        "def compute_alpha(vals: list) -> int:\n"
        "    total = 0\n"
        "    for v in vals:\n"
        "        total += v\n"
        "    return total\n"
    )
    (pkg_dir / "mod_a.py").write_text(file_content, encoding="utf-8")
    (pkg_dir / "mod_b.py").write_text(file_content, encoding="utf-8")

    bl_path = pkg_dir / "baseline.json"

    # Step 1: Record baseline with --idioms, --bag-of-tokens, and --preserve-annotations
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(pkg_dir),
            "--record-baseline",
            str(bl_path),
            "--idioms",
            "--bag-of-tokens",
            "--preserve-annotations",
            "--min-lines",
            "3",
            "--threshold",
            "0.80",
        ],
    )
    exit_code_rec = main()
    assert exit_code_rec == 0
    capsys.readouterr()

    # Step 2: Scan with --baseline only (unspecified --idioms/--bag-of-tokens/--preserve-annotations)
    # Options should be inherited from active calibration, matching hash and avoiding warning
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(pkg_dir),
            "--baseline",
            str(bl_path),
            "--threshold",
            "0.80",
        ],
    )
    exit_code_scan = main()
    assert exit_code_scan == 0
    scan_out = capsys.readouterr().out
    assert "Warning: Active scan configuration does not match baseline calibration config" not in scan_out
    assert "idioms canonicalized" in scan_out
    assert "bag of tokens" in scan_out
    assert "untyped" not in scan_out  # preserve-annotations was active

    # Step 3: Explicit override (--no-idioms) must trigger configuration mismatch warning
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(pkg_dir),
            "--baseline",
            str(bl_path),
            "--no-idioms",
            "--threshold",
            "0.80",
        ],
    )
    exit_code_override = main()
    assert exit_code_override == 0
    override_out = capsys.readouterr().out
    assert "Warning: Active scan configuration does not match baseline calibration config" in override_out


def test_cli_inherits_null_max_index_frequency_from_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that max_index_frequency: null in calibration is preserved as None without reverting to 0.25."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import compute_corpus_calibration, record_baseline  # pylint: disable=import-outside-toplevel

    code = (
        "def sample_operation_handler():\n"
        "    val_one = 100\n"
        "    val_two = 200\n"
        "    val_three = 300\n"
        "    return val_one + val_two + val_three\n"
    )
    repo = tmp_path / "null_freq_repo"
    repo.mkdir(parents=True)
    (repo / "comp_a.py").write_text(code, encoding="utf-8")
    (repo / "comp_b.py").write_text(code, encoding="utf-8")

    bl_file = repo / "baseline_null_freq.json"

    # 1. Create and record baseline with max_index_frequency=None (disabled frequency pruning)
    from pydoppelgangerhunt.matcher import scan_target  # pylint: disable=import-outside-toplevel
    clones = scan_target(str(repo), min_lines=3, threshold=0.80)
    calib = compute_corpus_calibration([], max_index_frequency=None, min_lines=3, min_tokens=15, min_corpus_size=4)
    record_baseline(
        clones,
        str(bl_file),
        str(repo),
        0.80,
        repo_root=str(repo),
        corpus_calibration=calib,
    )

    # 2. Run CLI scan with ONLY --baseline (unspecified max_index_frequency)
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(bl_file),
            "--min-lines",
            "3",
            "--threshold",
            "0.80",
        ],
    )
    res = main()
    assert res == 0
    out = capsys.readouterr().out
    # Calibration should be accepted without configuration mismatch warning
    assert "Warning: Active scan configuration does not match baseline calibration config" not in out

    # 3. Explicit override (--max-index-frequency 0.20) should trigger configuration mismatch warning
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(bl_file),
            "--max-index-frequency",
            "0.20",
            "--min-lines",
            "3",
            "--threshold",
            "0.80",
        ],
    )
    res_override = main()
    assert res_override == 0
    out_override = capsys.readouterr().out
    assert "Warning: Active scan configuration does not match baseline calibration config" in out_override


def test_cli_diff_only_empty_diff_skips_full_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that --diff-only with an empty diff passes diff_files=[] to scan_target and skips scanning."""
    repo = tmp_path / "repo"
    repo.mkdir()
    f1 = repo / "a.py"
    f2 = repo / "b.py"
    code = "def duplicate():\n    x = 1\n    y = 2\n    return x + y\n"
    f1.write_text(code, encoding="utf-8")
    f2.write_text(code, encoding="utf-8")

    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(
        "pydoppelgangerhunt.cli._safe_call_git_diff_helper",
        lambda helper, *args, **kwargs: [] if "modified" in helper.__name__ else str(repo),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--diff-only",
            "--threshold",
            "0.80",
            "--min-lines",
            "3",
        ],
    )
    with mock.patch("pydoppelgangerhunt.cli.scan_target", wraps=pydoppelgangerhunt.cli.scan_target) as mock_scan:
        res = main()
        assert res == 0
        mock_scan.assert_called_once()
        _, kwargs = mock_scan.call_args
        assert kwargs.get("diff_files") == []
    out = capsys.readouterr().out
    assert "No structural code clones found" in out


def test_cli_main_passes_notebooks_and_exemptions_to_scan_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that cli.main passes include_notebooks and config exemptions to scan_target."""
    import pydoppelgangerhunt.cli
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo"
    repo.mkdir()
    pyproject = repo / "pyproject.toml"
    pyproject.write_text(
        '[tool.pydoppelgangerhunt]\nexemptions = [["a.py:foo", "b.py:foo"]]\n',
        encoding="utf-8",
    )
    (repo / "dummy.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--notebooks",
        ],
    )
    with mock.patch("pydoppelgangerhunt.cli.scan_target", wraps=pydoppelgangerhunt.cli.scan_target) as mock_scan:
        res = main()
        assert res == 0
        mock_scan.assert_called_once()
        _, kwargs = mock_scan.call_args
        assert kwargs.get("include_notebooks") is True
        assert kwargs.get("exemptions") == [("a.py:foo", "b.py:foo")]


def test_cli_skipped_novel_shingles_verbose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that cli.main prints an informational notice in text mode when novel shingles exceed budget under -v."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import compute_corpus_calibration, record_baseline  # pylint: disable=import-outside-toplevel
    import pydoppelgangerhunt.matcher

    repo = tmp_path / "repo_novel"
    repo.mkdir(parents=True)
    f = repo / "module.py"
    f.write_text(
        "def f1():\n    x = 1\n    y = 2\n    return x + y\n\n"
        "def f2():\n    x = 1\n    y = 2\n    return x + y\n\n"
        "def f3():\n    x = 1\n    y = 2\n    return x + y\n",
        encoding="utf-8",
    )

    baseline_file = tmp_path / "baseline.json"
    calib = compute_corpus_calibration([], min_lines=3)
    calib["total_units"] = 100
    calib["shingle_frequencies"] = {}
    record_baseline([], str(baseline_file), str(repo), 0.90, corpus_calibration=calib)

    monkeypatch.setattr(pydoppelgangerhunt.matcher, "MAX_NOVEL_SHINGLE_PAIR_BUDGET", 1)

    # Run without -v: should NOT print advisory
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(baseline_file),
            "--min-lines",
            "3",
            "--format",
            "text",
            "--no-color",
        ],
    )
    assert main() == 0
    out_default = capsys.readouterr().out
    assert "high-density novel shingle(s) exceeded candidate pair budget" not in out_default

    # Run with -v: should print advisory
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(baseline_file),
            "--min-lines",
            "3",
            "--format",
            "text",
            "--no-color",
            "-v",
        ],
    )
    assert main() == 0
    out_verbose = capsys.readouterr().out
    assert "high-density novel shingle(s) exceeded candidate pair budget during differential scan." in out_verbose


def test_cli_min_calibration_frequency_flag_and_pyproject_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies --min-calibration-frequency CLI flag and pyproject.toml loading."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import load_baseline  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "min_calib_freq_repo"
    repo.mkdir(parents=True)
    f1 = repo / "a.py"
    f2 = repo / "b.py"
    f3 = repo / "c.py"

    code_shared = "def common_task():\n    return 42\n"
    code_singleton = "def unique_task():\n    return 9999\n"

    f1.write_text(code_shared, encoding="utf-8")
    f2.write_text(code_shared, encoding="utf-8")
    f3.write_text(code_singleton, encoding="utf-8")

    bl_file = repo / "baseline_cutoff.json"

    # 1. Record baseline with --min-calibration-frequency 2
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--min-lines",
            "2",
            "--threshold",
            "0.80",
            "--record-baseline",
            str(bl_file),
            "--min-calibration-frequency",
            "2",
        ],
    )
    assert main() == 0

    base_obj = load_baseline(str(bl_file))
    calib = base_obj.corpus_calibration
    assert calib is not None
    assert calib.get("min_frequency") == 2
    freqs = calib.get("shingle_frequencies", {})
    # All retained shingles must have frequency >= 2
    for count in freqs.values():
        assert count >= 2

    # 2. Re-run scan with --baseline (no explicit flag) -> inherits min_frequency=2 without warning
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--min-lines",
            "2",
            "--threshold",
            "0.80",
            "--baseline",
            str(bl_file),
            "--no-color",
        ],
    )
    assert main() == 0
    out = capsys.readouterr().out
    assert "Warning: Active scan configuration does not match baseline calibration config" not in out

    # 3. pyproject.toml configuration test
    pyproject = repo / "pyproject.toml"
    pyproject.write_text(
        "[tool.pydoppelgangerhunt]\nmin_calibration_frequency = 3\nmin_lines = 2\nthreshold = 0.80\n",
        encoding="utf-8",
    )
    bl_file_toml = repo / "baseline_toml.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--config",
            str(pyproject),
            "--record-baseline",
            str(bl_file_toml),
        ],
    )
    assert main() == 0
    base_toml = load_baseline(str(bl_file_toml))
    assert base_toml.corpus_calibration is not None
    assert base_toml.corpus_calibration.get("min_frequency") == 3


def test_paths_match_boundary_notebook_anchors_default() -> None:
    """Verifies that paths_match_boundary defaults to strip_anchor=True for notebook cells while preserving literal hashes."""
    from pydoppelgangerhunt.config import paths_match_boundary  # pylint: disable=import-outside-toplevel

    # 1. Default strip_anchor=True matches different cells of the same notebook
    assert paths_match_boundary("analysis.ipynb#cell_1", "analysis.ipynb#cell_2")
    assert paths_match_boundary("sub/analysis.ipynb#cell_1", "analysis.ipynb#cell_2")
    assert paths_match_boundary("analysis.ipynb#cell_1", "analysis.ipynb")

    # 2. Explicit strip_anchor=False compares full strings with anchors
    assert not paths_match_boundary("analysis.ipynb#cell_1", "analysis.ipynb#cell_2", strip_anchor=False)
    assert paths_match_boundary("analysis.ipynb#cell_1", "sub/analysis.ipynb#cell_1", strip_anchor=False)

    # 3. Literal # in filename is NOT stripped as a cell anchor
    assert paths_match_boundary("report#cellular.ipynb", "other/report#cellular.ipynb")
    assert not paths_match_boundary("report#1.py", "report#2.py")


def test_cli_warns_on_conflicting_strip_and_preserve_flags(tmp_path: Path, capsys: Any) -> None:
    """Verifies that CLI warns when both strip and preserve flags are supplied and prioritizes preserve."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    target_file = tmp_path / "sample.py"
    target_file.write_text("x: int = 1\n", encoding="utf-8")

    # 1. Conflicting annotations flags
    code = main([str(target_file), "--strip-annotations", "--preserve-annotations"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Conflicting flags --strip-annotations and --preserve-annotations specified" in captured.err

    # 2. Conflicting docstring flags
    code_doc = main([str(target_file), "--strip-docstrings", "--preserve-docstrings"])
    assert code_doc == 0
    captured_doc = capsys.readouterr()
    assert "Conflicting flags --strip-docstrings and --preserve-docstrings specified" in captured_doc.err


def test_resolve_effective_config_precedence_and_calibration_export() -> None:
    """Verifies that _resolve_effective_config properly handles precedence hierarchy and calibration dict export."""
    from pydoppelgangerhunt.cli import (  # pylint: disable=import-outside-toplevel
        build_arg_parser,
        _resolve_effective_config,
    )

    parser = build_arg_parser()

    # 1. Defaults with empty tool_cfg and empty calib_dict
    args = parser.parse_args([])
    eff = _resolve_effective_config(args, tool_cfg={}, calib_dict={})
    assert eff.min_lines == 8
    assert eff.min_tokens == 15
    assert eff.window_size == 5
    assert eff.min_expr_complexity == 4
    assert eff.min_frequency == 1
    assert eff.max_index_frequency == 0.25
    assert not eff.call_sequences
    assert not eff.audit_tests
    assert not eff.idioms
    assert not eff.stop_shingles
    assert not eff.bag_of_tokens
    assert not eff.tfidf

    # 2. Calibration inheritance when CLI and tool_cfg are absent
    calib = {
        "min_lines": 14,
        "min_tokens": 25,
        "window_size": 7,
        "min_expr_complexity": 6,
        "min_frequency": 3,
        "max_index_frequency": 0.12,
        "excludes": ["custom_calib_exclude"],
        "call_sequences": True,
        "audit_tests": True,
        "idioms": True,
        "filter_stop_shingles": True,
        "bag_of_tokens": True,
    }
    args_calib = parser.parse_args([])
    eff_calib = _resolve_effective_config(args_calib, tool_cfg={}, calib_dict=calib)
    assert eff_calib.min_lines == 14
    assert eff_calib.min_tokens == 25
    assert eff_calib.window_size == 7
    assert eff_calib.min_expr_complexity == 6
    assert eff_calib.min_frequency == 3
    assert eff_calib.max_index_frequency == 0.12
    assert "custom_calib_exclude" in eff_calib.excludes
    assert eff_calib.call_sequences
    assert eff_calib.audit_tests
    assert eff_calib.idioms
    assert eff_calib.stop_shingles
    assert eff_calib.bag_of_tokens
    assert not eff_calib.tfidf

    # 2b. tool_cfg inheritance for tfidf
    eff_tool = _resolve_effective_config(parser.parse_args([]), tool_cfg={"tfidf": True}, calib_dict={})
    assert eff_tool.tfidf

    # 3. CLI override takes highest precedence
    args_override = parser.parse_args([
        "--min-lines",
        "22",
        "--min-calibration-frequency",
        "5",
        "--call-sequences",
        "--no-idioms",
        "--bag-of-tokens",
        "--tfidf",
    ])
    eff_override = _resolve_effective_config(args_override, tool_cfg={"min_lines": 18}, calib_dict=calib)
    assert eff_override.min_lines == 22
    assert eff_override.min_frequency == 5
    assert eff_override.call_sequences
    assert not eff_override.idioms
    assert eff_override.bag_of_tokens
    assert eff_override.tfidf

    # 4. to_calibration_config export
    calib_export = eff_override.to_calibration_config(args_override, scope="sub/pkg")
    assert calib_export["min_lines"] == 22
    assert calib_export["min_frequency"] == 5
    assert calib_export["call_sequences"] is True
    assert calib_export["idioms"] is False
    assert calib_export["bag_of_tokens"] is True
    assert calib_export["scope"] == "sub/pkg"


def test_cli_top_n_interaction_with_baseline_suppression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that --top truncation occurs after baseline suppression, preserving unsuppressed clones."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import record_baseline  # pylint: disable=import-outside-toplevel
    import pydoppelgangerhunt.cli as cli_mod  # pylint: disable=import-outside-toplevel

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    f1 = pkg / "a.py"
    f2 = pkg / "b.py"
    f3 = pkg / "c.py"
    code = "def duplicate():\n    v1 = 1\n    v2 = 2\n    v3 = 3\n    return v1 + v2 + v3\n"
    f1.write_text(code, encoding="utf-8")
    f2.write_text(code, encoding="utf-8")
    f3.write_text(code, encoding="utf-8")

    u_a = {"file": "a.py", "name": "duplicate", "tokens": ["def", "duplicate"]}
    u_b = {"file": "b.py", "name": "duplicate", "tokens": ["def", "duplicate"]}
    base_file = tmp_path / "base.json"
    record_baseline([(1.0, u_a, u_b)], str(base_file), target=str(pkg), threshold=0.80)

    captured_clones = []
    orig_render = cli_mod._render_text_violations

    def mock_render(clones: Any, *args: Any, **kwargs: Any) -> Any:
        captured_clones.extend(clones)
        return orig_render(clones, *args, **kwargs)

    monkeypatch.setattr(cli_mod, "_render_text_violations", mock_render)

    exit_code = main([
        str(pkg),
        "--baseline", str(base_file),
        "--top", "1",
        "--min-lines", "3",
        "--min-tokens", "5",
        "--threshold", "0.80",
    ])
    assert exit_code == 1
    assert len(captured_clones) == 1
    files = {captured_clones[0][1].get("file"), captured_clones[0][2].get("file")}
    assert not (files == {"a.py", "b.py"})


def test_cli_top_non_positive_rejected(tmp_path: Path) -> None:
    """Verifies that --top <= 0 is rejected at argparse level with code 2."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    pkg = tmp_path / "pkg"
    pkg.mkdir()

    for val in ("0", "-1"):
        with pytest.raises(SystemExit) as exc_info:
            main([
                str(pkg),
                "--top", val,
                "--min-lines", "3",
                "--min-tokens", "4",
                "--threshold", "0.80",
            ])
        assert exc_info.value.code == 2


def test_cli_main_passes_bag_of_tokens_and_tfidf_to_scan_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that cli.main correctly forwards resolved bag_of_tokens and tfidf to scan_target."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    import pydoppelgangerhunt.cli as cli_mod  # pylint: disable=import-outside-toplevel

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    f1 = pkg / "mod.py"
    f1.write_text("x = 1\n", encoding="utf-8")

    captured_kwargs: Dict[str, Any] = {}

    def mock_scan_target(*args: Any, **kwargs: Any) -> List[Any]:
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(cli_mod, "scan_target", mock_scan_target)

    # 1. Flags enabled via CLI
    main([str(pkg), "--bag-of-tokens", "--tfidf"])
    assert captured_kwargs.get("bag_of_tokens") is True
    assert captured_kwargs.get("tfidf") is True

    # 2. Flags disabled via CLI
    captured_kwargs.clear()
    main([str(pkg), "--no-bag-of-tokens", "--no-tfidf"])
    assert captured_kwargs.get("bag_of_tokens") is False
    assert captured_kwargs.get("tfidf") is False


def test_cli_novel_pair_budget_resolution_and_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that novel_pair_budget is resolved from CLI and tool_cfg aliases and passed to scan_target."""
    from pydoppelgangerhunt.cli import (  # pylint: disable=import-outside-toplevel
        build_arg_parser,
        main,
        _resolve_effective_config,
    )
    import pydoppelgangerhunt.cli as cli_mod  # pylint: disable=import-outside-toplevel

    parser = build_arg_parser()

    # 1. Defaults with empty tool_cfg and empty calib_dict
    args_default = parser.parse_args([])
    eff_default = _resolve_effective_config(args_default, tool_cfg={}, calib_dict={})
    assert eff_default.novel_pair_budget is None

    # 2. tool_cfg setting
    eff_tool = _resolve_effective_config(parser.parse_args([]), tool_cfg={"novel_pair_budget": 25000}, calib_dict={})
    assert eff_tool.novel_pair_budget == 25000

    # 2b. tool_cfg aliases
    eff_alias1 = _resolve_effective_config(parser.parse_args([]), tool_cfg={"max_novel_shingle_pair_budget": 30000}, calib_dict={})
    assert eff_alias1.novel_pair_budget == 30000

    eff_alias2 = _resolve_effective_config(parser.parse_args([]), tool_cfg={"novel_shingle_pair_budget": 40000}, calib_dict={})
    assert eff_alias2.novel_pair_budget == 40000

    # 3. CLI override takes highest precedence
    args_cli = parser.parse_args(["--novel-pair-budget", "5000"])
    eff_cli = _resolve_effective_config(args_cli, tool_cfg={"novel_pair_budget": 25000}, calib_dict={})
    assert eff_cli.novel_pair_budget == 5000

    # 4. CLI main forwards to scan_target
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "mod.py").write_text("x = 1\n", encoding="utf-8")

    captured_kwargs: Dict[str, Any] = {}

    def mock_scan_target(*args: Any, **kwargs: Any) -> List[Any]:
        captured_kwargs.update(kwargs)
        return []

    monkeypatch.setattr(cli_mod, "scan_target", mock_scan_target)

    main([str(pkg), "--novel-pair-budget", "15000"])
    assert captured_kwargs.get("novel_pair_budget") == 15000


def test_cli_record_baseline_displays_size_and_calibration_compression_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that CLI --record-baseline prints file size and calibration reduction metrics."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import load_baseline  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "bench_repo"
    repo.mkdir()
    code_common = (
        "def task_common(a, b, c):\n"
        "    res = a * 2 + b * 3 + c * 4\n"
        "    for val in range(10):\n"
        "        res += val\n"
        "    return res\n"
    )
    code_unique = (
        "def task_unique(x, y, z):\n"
        "    total = x * 10 + y * 20 + z * 30\n"
        "    for item in [1, 2, 3, 4]:\n"
        "        total -= item\n"
        "    return total\n"
    )
    (repo / "f1.py").write_text(code_common, encoding="utf-8")
    (repo / "f2.py").write_text(code_common, encoding="utf-8")
    (repo / "f3.py").write_text(code_unique, encoding="utf-8")

    bl_calib_pruned = tmp_path / "baseline_calib_pruned.json"

    # 1. Run with --min-calibration-frequency 2
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--min-lines",
            "3",
            "--threshold",
            "0.80",
            "--record-baseline",
            str(bl_calib_pruned),
            "--min-calibration-frequency",
            "2",
        ],
    )
    assert main() == 0
    out_pruned = capsys.readouterr().out
    assert "[OK] Recorded" in out_pruned
    assert "KB]" in out_pruned
    assert "Calibration:" in out_pruned
    assert "shingles pruned" in out_pruned
    assert "reduction" in out_pruned
    assert "compression via min-frequency 2" in out_pruned

    # Verify baseline JSON contents
    loaded = load_baseline(str(bl_calib_pruned))
    assert loaded.corpus_calibration is not None
    assert loaded.corpus_calibration["pruned_shingle_count"] > 0
    assert loaded.calibration_reduction_ratio is not None
    assert loaded.calibration_reduction_ratio > 0.0

    # 2. Run with default min-frequency (1) - no pruning
    bl_default = tmp_path / "baseline_default.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--min-lines",
            "3",
            "--threshold",
            "0.80",
            "--record-baseline",
            str(bl_default),
        ],
    )
    assert main() == 0
    out_default = capsys.readouterr().out
    assert "[OK] Recorded" in out_default
    assert "KB]" in out_default
    assert "shingles pruned" not in out_default


def test_cli_verbose_discarded_calibration_mismatch_advisory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies that cli.main prints discarded calibration advisory to sys.stderr under -v."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "calib_mismatch_repo"
    repo.mkdir()
    code = (
        "def compute_something(a, b, c):\n"
        "    res = a * 2 + b * 3 + c * 4\n"
        "    for val in range(10):\n"
        "        res += val\n"
        "    return res\n"
    )
    (repo / "mod.py").write_text(code, encoding="utf-8")

    bl_file = tmp_path / "baseline_no_bag.json"

    # Step 1: Record baseline without bag-of-tokens
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--min-lines",
            "3",
            "--threshold",
            "0.80",
            "--record-baseline",
            str(bl_file),
        ],
    )
    assert main() == 0
    capsys.readouterr()

    # Step 2: Run scan with --bag-of-tokens (configuration mismatch) WITHOUT -v
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(bl_file),
            "--min-lines",
            "3",
            "--threshold",
            "0.80",
            "--bag-of-tokens",
            "--format",
            "text",
            "--no-color",
        ],
    )
    assert main() == 0
    captured_default = capsys.readouterr()
    assert "Corpus calibration was discarded due to configuration mismatch" not in captured_default.err
    assert "Corpus calibration was discarded due to configuration mismatch" not in captured_default.out

    # Step 3: Run scan with --bag-of-tokens WITH -v
    monkeypatch.setattr(
        "sys.argv",
        [
            "pydoppelgangerhunt",
            str(repo),
            "--baseline",
            str(bl_file),
            "--min-lines",
            "3",
            "--threshold",
            "0.80",
            "--bag-of-tokens",
            "--format",
            "text",
            "--no-color",
            "-v",
        ],
    )
    assert main() == 0
    captured_verbose = capsys.readouterr()
    assert "Corpus calibration was discarded due to configuration mismatch" in captured_verbose.err
    assert "bag_of_tokens" in captured_verbose.err
    assert "falling back to full corpus scan" in captured_verbose.err


def test_cli_closure_strictness_and_skip_closures_flags(tmp_path: Path) -> None:
    """Verifies CLI accepts --closure-strictness as the sole closure strictness knob and rejects legacy flags."""
    from pydoppelgangerhunt.cli import (  # pylint: disable=import-outside-toplevel
        build_arg_parser,
        main,
    )

    # 1. Test build_arg_parser defaults and removal of legacy --skip-pre-unit-closures
    parser = build_arg_parser()
    args_default = parser.parse_args([])
    assert args_default.closure_strictness is None
    assert not hasattr(args_default, "skip_pre_unit_closures")
    with pytest.raises(SystemExit):
        parser.parse_args(["--skip-pre-unit-closures"])

    # 2. Test flag parsing
    args_strict = parser.parse_args(["--closure-strictness", "strict"])
    assert args_strict.closure_strictness == "strict"

    args_lenient = parser.parse_args(["--closure-strictness", "lenient"])
    assert args_lenient.closure_strictness == "lenient"

    args_pedantic = parser.parse_args(["--closure-strictness", "pedantic"])
    assert args_pedantic.closure_strictness == "pedantic"

    # 3. Test execution and propagation to generate_refactoring_patch
    repo = tmp_path / "patch_repo"
    repo.mkdir()
    patch_out = repo / "refactor.patch"
    (repo / "f.py").write_text("x = 1\n", encoding="utf-8")

    dummy_clone = (
        0.95,
        {"name": "u1", "file": "f.py", "start": 1, "end": 1},
        {"name": "u2", "file": "f.py", "start": 1, "end": 1},
    )

    with mock.patch("pydoppelgangerhunt.cli.scan_target", return_value=[dummy_clone]):
        with mock.patch(
            "pydoppelgangerhunt.cli.generate_refactoring_patch", return_value="# patch\n"
        ) as mock_patch:
            exit_code = main([
                str(repo),
                "--patch",
                str(patch_out),
                "--closure-strictness",
                "lenient",
            ])
            assert exit_code == 1
            mock_patch.assert_called_once()
            _, kwargs = mock_patch.call_args
            assert kwargs.get("closure_strictness") == "lenient"

            # Unrecognized strictness string is rejected at parse time
            mock_patch.reset_mock()
            with pytest.raises(SystemExit):
                main([
                    str(repo),
                    "--patch",
                    str(patch_out),
                    "--closure-strictness",
                    "custom_unrecognized",
                ])
            mock_patch.assert_not_called()


def test_cli_main_omitted_top_does_not_raise(tmp_path: Path) -> None:
    """Verifies that omitting --top leaves args.top=None without raising TypeError."""
    from pydoppelgangerhunt.cli import main

    repo = tmp_path / "top_test_repo"
    repo.mkdir()
    (repo / "sample.py").write_text("a = 1\n", encoding="utf-8")
    with mock.patch("pydoppelgangerhunt.cli.scan_target", return_value=[]):
        exit_code = main([str(repo)])
        assert exit_code == 0


def test_cli_closure_strictness_and_skip_closures_precedence_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verifies precedence diagnostics when CLI --closure-strictness overrides pyproject.toml."""
    import logging  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "precedence_repo"
    repo.mkdir()
    patch_out = repo / "refactor.patch"
    (repo / "f.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[tool.pydoppelgangerhunt]\nclosure_strictness = "strict"\n',
        encoding="utf-8",
    )

    dummy_clone = (
        0.95,
        {"name": "u1", "file": "f.py", "start": 1, "end": 1},
        {"name": "u2", "file": "f.py", "start": 1, "end": 1},
    )

    with mock.patch("pydoppelgangerhunt.cli.scan_target", return_value=[dummy_clone]):
        with mock.patch(
            "pydoppelgangerhunt.cli.generate_refactoring_patch", return_value="# patch\n"
        ) as mock_patch:
            # 1. Config strictness overridden by CLI --closure-strictness lenient warns
            with caplog.at_level(logging.WARNING):
                exit_code = main([
                    str(repo),
                    "--patch",
                    str(patch_out),
                    "--closure-strictness",
                    "lenient",
                ])
            assert exit_code == 1
            mock_patch.assert_called_once()
            _, kwargs = mock_patch.call_args
            assert kwargs.get("closure_strictness") == "lenient"
            assert any(
                "overrides configured closure_strictness='strict'" in r.message
                for r in caplog.records
            )

            # 2. Matching CLI --closure-strictness strict does not warn
            caplog.clear()
            mock_patch.reset_mock()
            with caplog.at_level(logging.WARNING):
                exit_code = main([
                    str(repo),
                    "--patch",
                    str(patch_out),
                    "--closure-strictness",
                    "strict",
                ])
            assert exit_code == 1
            mock_patch.assert_called_once()
            assert not any(
                "overrides configured closure_strictness" in r.message
                for r in caplog.records
            )

            # 3. CLI --closure-strictness pedantic overrides strict config and forwards allowlist
            caplog.clear()
            mock_patch.reset_mock()
            with caplog.at_level(logging.WARNING):
                exit_code = main([
                    str(repo),
                    "--patch",
                    str(patch_out),
                    "--closure-strictness",
                    "pedantic",
                    "--non-suppressing-ctx-managers",
                    "SafeA,SafeB",
                ])
            assert exit_code == 1
            mock_patch.assert_called_once()
            _, kwargs = mock_patch.call_args
            assert kwargs.get("closure_strictness") == "pedantic"
            assert kwargs.get("non_suppressing_ctx_managers") == ("SafeA", "SafeB")
            assert any(
                "overrides configured closure_strictness='strict'" in r.message
                for r in caplog.records
            )


def test_cli_unrecognized_config_closure_strictness_fails_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies unrecognized closure_strictness in pyproject.toml exits 2 with a configuration error."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "fallback_repo"
    repo.mkdir()
    patch_out = repo / "refactor.patch"
    (repo / "f.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[tool.pydoppelgangerhunt]\nclosure_strictness = "unrecognized_custom_mode"\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit) as exc_info:
        main([
            str(repo),
            "--patch",
            str(patch_out),
        ])
    assert exc_info.value.code == 2
    assert "Invalid closure_strictness" in capsys.readouterr().err


def test_resolve_closure_strictness_mode_thread_safety() -> None:
    """Verifies that concurrent invocations of resolve_closure_strictness_mode deduplicate warnings across threads."""
    import concurrent.futures  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.config import (  # pylint: disable=import-outside-toplevel
        clear_closure_warning_cache,
        resolve_closure_strictness_mode,
    )

    clear_closure_warning_cache()

    def _worker(val: str) -> str:
        return resolve_closure_strictness_mode(val)

    with mock.patch("pydoppelgangerhunt.config.logger.warning") as mock_warn:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(_worker, f"unknown_mode_{i % 3}") for i in range(50)]
            results = [f.result() for f in futures]

    assert all(r == "strict" for r in results)
    assert mock_warn.call_count == 3


def test_resolve_closure_strictness_rejects_unshipped_and_unknown_modes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies that unshipped aliases and unknown strictness strings warn once per distinct value and fall back to strict."""
    import logging  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.config import (  # pylint: disable=import-outside-toplevel
        clear_closure_warning_cache,
        resolve_closure_strictness_mode,
    )

    clear_closure_warning_cache()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert resolve_closure_strictness_mode("fail_closed") == "strict"
        assert resolve_closure_strictness_mode("fail_closed") == "strict"
        assert resolve_closure_strictness_mode("fast") == "strict"
        assert resolve_closure_strictness_mode("skip") == "strict"
        assert resolve_closure_strictness_mode("strict_with") == "strict"

    assert not [
        r.message
        for r in caplog.records
        if "Deprecated closure_strictness" in r.message
    ]

    warn_msgs = [
        r.message
        for r in caplog.records
        if "Unrecognized closure_strictness" in r.message
    ]
    assert len(warn_msgs) == 4
    for bad_val in ("fail_closed", "fast", "skip", "strict_with"):
        assert any(f"Unrecognized closure_strictness '{bad_val}'" in m for m in warn_msgs)


def test_cli_pedantic_config_and_ctx_manager_merging(
    tmp_path: Path,
) -> None:
    """Verifies closure_strictness in pyproject.toml and variadic normalize_non_suppressing_ctx_managers merging."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.config import (  # pylint: disable=import-outside-toplevel
        normalize_non_suppressing_ctx_managers,
    )

    merged = normalize_non_suppressing_ctx_managers(
        "LockA, LockB",
        ["LockB", "pkg.LockC"],
        None,
        ("LockA", "LockD"),
    )
    assert merged == ("LockA", "LockB", "LockD", "pkg.LockC")

    repo = tmp_path / "strict_with_repo"
    repo.mkdir()
    patch_out = repo / "refactor.patch"
    (repo / "f.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[tool.pydoppelgangerhunt]\nclosure_strictness = "pedantic"\n',
        encoding="utf-8",
    )
    dummy_clone = (
        0.95,
        {"name": "u1", "file": "f.py", "start": 1, "end": 1},
        {"name": "u2", "file": "f.py", "start": 1, "end": 1},
    )
    with mock.patch("pydoppelgangerhunt.cli.scan_target", return_value=[dummy_clone]):
        with mock.patch(
            "pydoppelgangerhunt.cli.generate_refactoring_patch", return_value="# patch\n"
        ) as mock_patch:
            exit_code = main([str(repo), "--patch", str(patch_out)])
            assert exit_code == 1
            _, kwargs = mock_patch.call_args
            assert kwargs.get("closure_strictness") == "pedantic"

            # Repeated --non-suppressing-ctx-managers flags merge with config list
            (repo / "pyproject.toml").write_text(
                '[tool.pydoppelgangerhunt]\nnon_suppressing_ctx_managers = ["CfgMgr"]\n',
                encoding="utf-8",
            )
            mock_patch.reset_mock()
            exit_code3 = main([
                str(repo),
                "--patch",
                str(patch_out),
                "--non-suppressing-ctx-managers",
                "CliA,CliB",
                "--non-suppressing-ctx-managers",
                "CliC",
            ])
            assert exit_code3 == 1
            _, kwargs3 = mock_patch.call_args
            assert kwargs3.get("non_suppressing_ctx_managers") == (
                "CfgMgr",
                "CliA",
                "CliB",
                "CliC",
            )


def test_cli_suggest_plumbing_closure_strictness_and_ctx_managers(
    tmp_path: Path,
) -> None:
    """Verifies --suggest forwards closure_strictness and non_suppressing_ctx_managers."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.reporters import (  # pylint: disable=import-outside-toplevel
        synthesize_refactoring_suggestion,
    )

    repo = tmp_path / "suggest_plumbing_repo"
    repo.mkdir()
    mod_src = (
        "def run_a(items, compute):\n"
        "    with CustomSafeMgr():\n"
        "        val = compute(items)\n"
        "    res = val + 1\n"
        "    return res\n\n"
        "def run_b(items, compute):\n"
        "    with CustomSafeMgr():\n"
        "        val = compute(items)\n"
        "    res = val + 1\n"
        "    return res\n"
    )
    f_path = repo / "svc.py"
    f_path.write_text(mod_src, encoding="utf-8")
    u1 = {
        "name": "run_a:block",
        "file": str(f_path),
        "start": 2,
        "end": 4,
        "kind": "compound_block",
        "source_text": mod_src,
    }
    u2 = {
        "name": "run_b:block",
        "file": str(f_path),
        "start": 8,
        "end": 10,
        "kind": "compound_block",
        "source_text": mod_src,
    }

    sug_pedantic_allowed = synthesize_refactoring_suggestion(
        u1,
        u2,
        repo_root=str(repo),
        closure_strictness="pedantic",
        non_suppressing_ctx_managers=("CustomSafeMgr",),
    )
    assert "def _shared_" in sug_pedantic_allowed

    dummy_clone = (0.98, u1, u2)
    with mock.patch("pydoppelgangerhunt.cli.scan_target", return_value=[dummy_clone]):
        with mock.patch(
            "pydoppelgangerhunt.cli.synthesize_refactoring_suggestion",
            return_value="# suggestion",
        ) as mock_suggest:
            exit_code = main([
                str(repo),
                "--suggest",
                "--closure-strictness",
                "pedantic",
                "--non-suppressing-ctx-managers",
                "MgrOne,MgrTwo",
                "--non-suppressing-ctx-managers",
                "MgrThree",
            ])
            assert exit_code == 1
            mock_suggest.assert_called_once()
            _, sug_kwargs = mock_suggest.call_args
            assert sug_kwargs.get("closure_strictness") == "pedantic"
            assert sug_kwargs.get("non_suppressing_ctx_managers") == (
                "MgrOne",
                "MgrThree",
                "MgrTwo",
            )


def test_cli_replace_clones_keeps_reports_strict_and_preserves_unit_policy(
    tmp_path: Path,
) -> None:
    """Verifies --replace-clones keeps --suggest/--html strict and lets --patch apply pedantic only to unset units."""
    from pydoppelgangerhunt.cli import main

    repo = tmp_path / "replace_clones_cli"
    repo.mkdir()
    (repo / "m.py").write_text("x = 1\n", encoding="utf-8")
    html_out = repo / "report.html"
    patch_out = repo / "refactor.patch"
    dummy_clone = (
        0.95,
        {"name": "u1", "file": "m.py", "start": 1, "end": 1},
        {"name": "u2", "file": "m.py", "start": 1, "end": 1},
    )

    with mock.patch("pydoppelgangerhunt.cli.scan_target", return_value=[dummy_clone]), \
         mock.patch("pydoppelgangerhunt.cli.generate_html_report", return_value="<html/>") as mock_html, \
         mock.patch("pydoppelgangerhunt.cli.generate_refactoring_patch", return_value="# patch\n") as mock_patch, \
         mock.patch("pydoppelgangerhunt.cli.synthesize_refactoring_suggestion", return_value="sug") as mock_sug:
        code = main([
            str(repo),
            "--suggest",
            "--html",
            str(html_out),
            "--patch",
            str(patch_out),
            "--replace-clones",
        ])
        assert code == 1
        assert mock_html.call_args.kwargs.get("closure_strictness") is None
        assert mock_sug.call_args.kwargs.get("closure_strictness") is None
        assert mock_patch.call_args.kwargs.get("replace_clones") is True
        assert mock_patch.call_args.kwargs.get("closure_strictness") is None

        # An unrecognized config closure_strictness in pyproject.toml exits 2 cleanly
        (repo / "pyproject.toml").write_text(
            '[tool.pydoppelgangerhunt]\nclosure_strictness = "bogus_cfg"\n',
            encoding="utf-8",
        )
        with pytest.raises(SystemExit) as exc_info:
            main([
                str(repo),
                "--html",
                str(html_out),
                "--patch",
                str(patch_out),
                "--replace-clones",
            ])
        assert exc_info.value.code == 2

        # Explicit closure_strictness = "strict" opts --patch out to strict
        (repo / "pyproject.toml").write_text(
            '[tool.pydoppelgangerhunt]\nclosure_strictness = "strict"\n',
            encoding="utf-8",
        )
        code2 = main([
            str(repo),
            "--html",
            str(html_out),
            "--patch",
            str(patch_out),
            "--replace-clones",
        ])
        assert code2 == 1
        assert mock_html.call_args.kwargs.get("closure_strictness") == "strict"
        assert mock_patch.call_args.kwargs.get("closure_strictness") == "strict"


def test_resolve_unit_closure_policy_unrecognized_mode_and_precedence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies resolve_unit_closure_policy precedence and warning behavior for unrecognized modes."""
    import logging  # pylint: disable=import-outside-toplevel

    from pydoppelgangerhunt.config import (
        ResolvedClosurePolicy,
        clear_closure_warning_cache,
        resolve_unit_closure_policy,
    )

    clear_closure_warning_cache()
    with caplog.at_level(logging.WARNING):
        res_bogus = resolve_unit_closure_policy(
            {"closure_strictness": "unrecognized_unit_val"},
            closure_strictness="lenient",
        )
        assert res_bogus == ResolvedClosurePolicy("lenient", ())
        assert any(
            "Unrecognized closure_strictness 'unrecognized_unit_val'" in r.message
            for r in caplog.records
        )

        caplog.clear()
        res_override = resolve_unit_closure_policy(
            {"closure_strictness": "pedantic"},
            closure_strictness="strict",
        )
        assert res_override == ResolvedClosurePolicy("strict", ())

        caplog.clear()
        res_fallback = resolve_unit_closure_policy(
            {"closure_strictness": "pedantic"},
            closure_strictness="unrecognized_caller_val",
        )
        assert res_fallback == ResolvedClosurePolicy("pedantic", ())
        assert any(
            "Unrecognized closure_strictness 'unrecognized_caller_val'" in r.message
            for r in caplog.records
        )


def test_nested_heuristic_ctx_manager_session_does_not_escalate_empty_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies an empty nested warn=True session does not escalate an outer warn=False session."""
    import logging  # pylint: disable=import-outside-toplevel

    from pydoppelgangerhunt.config import (
        heuristic_ctx_manager_session,
        record_heuristic_non_suppressing_ctx_manager,
    )

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="pydoppelgangerhunt.config"):
        with heuristic_ctx_manager_session(warn=False):
            record_heuristic_non_suppressing_ctx_manager("OuterSafeMgr")
            with heuristic_ctx_manager_session(warn=True):
                pass
    summary_records = [
        r for r in caplog.records if "unproven context manager(s)" in r.message
    ]
    assert len(summary_records) == 1
    assert summary_records[0].levelno == logging.INFO
    assert "OuterSafeMgr" in summary_records[0].message

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="pydoppelgangerhunt.config"):
        with heuristic_ctx_manager_session(warn=False):
            record_heuristic_non_suppressing_ctx_manager("OuterSafeMgr")
            with heuristic_ctx_manager_session(warn=True):
                record_heuristic_non_suppressing_ctx_manager("InnerSafeMgr")
    warn_records = [
        r for r in caplog.records if "unproven context manager(s)" in r.message
    ]
    assert len(warn_records) == 1
    assert warn_records[0].levelno == logging.WARNING
    assert "OuterSafeMgr" in warn_records[0].message
    assert "InnerSafeMgr" in warn_records[0].message


@pytest.mark.parametrize(
    ("outer_warn", "target_kind", "expected_level_name"),
    [
        pytest.param(False, "nested_default_session", "INFO", id="outer_false_nested_default_session"),
        pytest.param(False, "generate_refactoring_patch", "INFO", id="outer_false_patch_inherits_info"),
        pytest.param(False, "generate_html_report", "INFO", id="outer_false_html_report_inherits_info"),
        pytest.param(None, "nested_default_session", "WARNING", id="neg_outer_default_session_warns"),
        pytest.param(True, "generate_refactoring_patch", "WARNING", id="neg_outer_true_patch_warns"),
    ],
)
def test_outer_heuristic_session_warn_false_preserved_across_wrappers(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    outer_warn: Optional[bool],
    target_kind: str,
    expected_level_name: str,
) -> None:
    """Verifies nested default heuristic_ctx_manager_session, generate_refactoring_patch, and generate_html_report honor an outer warn=False setting."""
    import logging  # pylint: disable=import-outside-toplevel

    from pydoppelgangerhunt.config import (
        clear_closure_warning_cache,
        heuristic_ctx_manager_session,
        record_heuristic_non_suppressing_ctx_manager,
    )
    from pydoppelgangerhunt.fixer import generate_refactoring_patch
    from pydoppelgangerhunt.reporters import generate_html_report

    mod_src = (
        "def proc_a(NeutralSessionGuard, items):\n"
        "    with NeutralSessionGuard():\n"
        "        total = sum(items)\n"
        "    return total\n"
        "\n"
        "def proc_b(NeutralSessionGuard, items):\n"
        "    with NeutralSessionGuard():\n"
        "        total = sum(items)\n"
        "    return total\n"
    )
    mod_file = tmp_path / "mod.py"
    mod_file.write_text(mod_src, encoding="utf-8")
    u1 = {"file": str(mod_file), "name": "proc_a:w", "kind": "compound_block", "start": 2, "end": 3}
    u2 = {"file": str(mod_file), "name": "proc_b:w", "kind": "compound_block", "start": 7, "end": 8}

    clear_closure_warning_cache()
    expected_level = getattr(logging, expected_level_name)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="pydoppelgangerhunt.config"):
        cm = (
            heuristic_ctx_manager_session()
            if outer_warn is None
            else heuristic_ctx_manager_session(warn=outer_warn)
        )
        with cm:
            if target_kind == "nested_default_session":
                with heuristic_ctx_manager_session():
                    record_heuristic_non_suppressing_ctx_manager("NeutralSessionGuard")
            elif target_kind == "generate_refactoring_patch":
                patch_out = generate_refactoring_patch(
                    [(1.0, u1, u2)],
                    repo_root=str(tmp_path),
                    replace_clones=True,
                    closure_strictness="strict",
                )
                assert "def _shared_" in patch_out
            else:
                html_out = generate_html_report(
                    [(1.0, u1, u2)],
                    str(mod_file),
                    0.8,
                    repo_root=str(tmp_path),
                    closure_strictness="strict",
                )
                assert "def _shared_" in html_out

    summary_records = [
        r for r in caplog.records if "unproven context manager(s)" in r.message
    ]
    assert len(summary_records) == 1
    assert summary_records[0].levelno == expected_level
    assert "NeutralSessionGuard" in summary_records[0].message


def test_render_pair_diff_and_suggestions_preload_failure_counts_once(
    tmp_path: Any,
) -> None:
    """Verifies preload errors increment on_diagnostic_error once while rendering diagnostics for active flags."""
    # pylint: disable=import-outside-toplevel
    import argparse
    from collections import OrderedDict
    from unittest import mock

    from pydoppelgangerhunt.cli import _render_pair_diff_and_suggestions

    dummy_u1 = {"file": "mod1.py", "start": 1, "end": 3, "name": "fn1", "source": "def fn1(): pass\n"}
    dummy_u2 = {"file": "mod2.py", "start": 1, "end": 3, "name": "fn2", "source": "def fn2(): pass\n"}
    parser = argparse.ArgumentParser()
    parser.add_argument("--suggest", action="store_true")
    parser.add_argument("--diff", action="store_true")
    both_args = parser.parse_args(["--suggest", "--diff"])
    suggest_only_args = parser.parse_args(["--suggest"])

    errors = 0

    def _inc_error() -> None:
        nonlocal errors
        errors += 1

    cache: OrderedDict[str, Any] = OrderedDict()
    with mock.patch(
        "pydoppelgangerhunt.cli.resolve_cached_unit_source_and_tree",
        side_effect=SyntaxError("invalid syntax"),
    ), mock.patch(
        "pydoppelgangerhunt.cli.synthesize_refactoring_suggestion"
    ) as mock_sug, mock.patch(
        "pydoppelgangerhunt.cli.generate_clone_diff"
    ) as mock_diff:
        lines = _render_pair_diff_and_suggestions(
            dummy_u1,
            dummy_u2,
            args=both_args,
            target_repo_root=str(tmp_path),
            use_color=False,
            file_cache=cache,
            on_diagnostic_error=_inc_error,
        )
        assert errors == 1
        assert len(lines) == 2
        assert "[REFACTOR SUGGESTION] Diagnostic: suggestion skipped due to SyntaxError" in lines[0]
        assert "# Diagnostic: diff skipped due to SyntaxError" in lines[1]
        mock_sug.assert_not_called()
        mock_diff.assert_not_called()

        errors = 0
        lines_sug = _render_pair_diff_and_suggestions(
            dummy_u1,
            dummy_u2,
            args=suggest_only_args,
            target_repo_root=str(tmp_path),
            use_color=False,
            file_cache=cache,
            on_diagnostic_error=_inc_error,
        )
        assert errors == 1
        assert len(lines_sug) == 1
        assert "[REFACTOR SUGGESTION] Diagnostic: suggestion skipped due to SyntaxError" in lines_sug[0]


def test_cli_exit_code_3_for_clean_scan_with_diagnostic_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifies CLI exits 3 (distinct from usage error 2 and clone+error 4) when 0 clones are found and an internal diagnostic error occurs."""
    from pydoppelgangerhunt.cli import main

    clean_file = tmp_path / "clean_mod.py"
    clean_file.write_text("def solo(x):\n    return x + 1\n", encoding="utf-8")
    html_out = tmp_path / "clean_diag.html"

    def _diag_html(*_args: Any, **kwargs: Any) -> str:
        cb = kwargs.get("on_diagnostic_error")
        if callable(cb):
            cb()
        return "<html/>"

    with mock.patch("pydoppelgangerhunt.cli.generate_html_report", side_effect=_diag_html):
        code = main([str(clean_file), "--html", str(html_out)])
    assert code == 3
    assert "1 internal diagnostic error(s) occurred" in capsys.readouterr().err


def test_cli_exit_code_4_for_clones_with_diagnostic_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifies CLI exits 4 when clones are found and an internal diagnostic error occurs during rendering."""
    from pydoppelgangerhunt.cli import main

    dup_file = tmp_path / "dup_mod.py"
    dup_file.write_text(
        "def a(x):\n    y = x + 1\n    z = y * 2\n    return z\n\n"
        "def b(x):\n    y = x + 1\n    z = y * 2\n    return z\n",
        encoding="utf-8",
    )
    html_out = tmp_path / "dup_diag.html"

    def _diag_html(*_args: Any, **kwargs: Any) -> str:
        cb = kwargs.get("on_diagnostic_error")
        if callable(cb):
            cb()
        return "<html/>"

    with mock.patch("pydoppelgangerhunt.cli.generate_html_report", side_effect=_diag_html):
        code = main([str(dup_file), "--min-lines", "3", "--html", str(html_out)])
    assert code == 4
    assert "1 internal diagnostic error(s) occurred" in capsys.readouterr().err


def test_cli_main_preserves_global_warning_filters_while_console_main_silences_escapes(
    tmp_path: Path,
) -> None:
    """Verifies cli.main() never mutates warnings.filters while console_main() silences target-repo escape warnings."""
    import sys
    import warnings
    from pydoppelgangerhunt.cli import console_main, main

    escape_warning_cls: type[Warning] = (
        SyntaxWarning if sys.version_info >= (3, 12) else DeprecationWarning
    )
    esc_file = tmp_path / "escape_mod.py"
    esc_file.write_text(
        'def parse_a(s):\n    pat = "\\d+\\s+"\n    out = pat + s\n    return out\n\n'
        'def parse_b(s):\n    pat = "\\d+\\s+"\n    out = pat + s\n    return out\n',
        encoding="utf-8",
    )
    # 1. Programmatic cli.main() must leave process-global warnings.filters untouched
    with warnings.catch_warnings(record=True) as main_caught:
        warnings.simplefilter("always", SyntaxWarning)
        warnings.simplefilter("always", escape_warning_cls)
        before_filters = list(warnings.filters)
        code_main = main([str(esc_file), "--min-lines", "3", "--suggest"])
        after_filters = list(warnings.filters)
    assert code_main == 1
    assert after_filters == before_filters
    assert any(
        issubclass(w.category, escape_warning_cls)
        and "invalid escape" in str(w.message)
        for w in main_caught
    )

    # 2. Standalone console_main() configures process-level filters to suppress target escape noise
    with warnings.catch_warnings(record=True) as console_caught:
        warnings.simplefilter("always", SyntaxWarning)
        warnings.simplefilter("always", escape_warning_cls)
        code_console = console_main([str(esc_file), "--min-lines", "3", "--suggest"])
    assert code_console == 1
    assert not [
        w
        for w in console_caught
        if issubclass(w.category, escape_warning_cls)
        and "invalid escape" in str(w.message)
    ]


@pytest.mark.parametrize("stage", ["preload", "suggest", "diff"])
def test_cli_render_pair_diff_and_suggestions_propagates_memory_error(
    stage: str,
) -> None:
    """Verifies _render_pair_diff_and_suggestions never swallows MemoryError across preload, suggest, or diff."""
    import argparse
    from collections import OrderedDict
    from pydoppelgangerhunt.cli import _render_pair_diff_and_suggestions

    u1 = {"file": "a.py", "name": "a", "start": 1, "end": 2}
    u2 = {"file": "b.py", "name": "b", "start": 1, "end": 2}
    args = argparse.Namespace(suggest=(stage != "diff"), diff=(stage == "diff"))
    file_cache: Optional[OrderedDict[str, Any]] = (
        OrderedDict() if stage == "preload" else None
    )
    target = (
        "pydoppelgangerhunt.cli.resolve_cached_unit_source_and_tree"
        if stage == "preload"
        else (
            "pydoppelgangerhunt.cli.synthesize_refactoring_suggestion"
            if stage == "suggest"
            else "pydoppelgangerhunt.cli.generate_clone_diff"
        )
    )
    diag_calls = 0

    def _on_diag() -> None:
        nonlocal diag_calls
        diag_calls += 1

    with mock.patch(target, side_effect=MemoryError("oom")):
        with pytest.raises(MemoryError, match="oom"):
            _render_pair_diff_and_suggestions(
                u1,
                u2,
                args=args,
                use_color=False,
                file_cache=file_cache,
                on_diagnostic_error=_on_diag,
            )
    assert diag_calls == 0


def test_heuristic_ctx_manager_session_atomic_pop_and_drain_prevents_lost_worker_entries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies closing session buckets are skipped and atomically popped on drain so late worker records are not dropped."""
    import contextvars
    import logging
    import threading
    from pydoppelgangerhunt.config import (
        _active_heuristic_sessions,
        _get_or_create_thread_bucket_locked,
        _warned_closure_lock,
        clear_closure_warning_cache,
        heuristic_ctx_manager_session,
        log_heuristic_ctx_manager_summary,
        record_heuristic_non_suppressing_ctx_manager,
    )

    clear_closure_warning_cache()
    caplog.clear()
    captured_ctx: list[contextvars.Context] = []
    with caplog.at_level(logging.WARNING, logger="pydoppelgangerhunt.config"):
        with heuristic_ctx_manager_session(warn=True):
            record_heuristic_non_suppressing_ctx_manager("InSessionMgr")
            captured_ctx.append(contextvars.copy_context())
            # Simulate a bucket marked closing: _get_or_create_thread_bucket_locked must bypass it
            with _warned_closure_lock:
                for b in _active_heuristic_sessions.values():
                    b.closing = True
                bypass_bucket = _get_or_create_thread_bucket_locked()
                assert bypass_bucket not in _active_heuristic_sessions.values()
                for b in _active_heuristic_sessions.values():
                    b.closing = False

    assert any("InSessionMgr" in rec.message for rec in caplog.records)
    assert not _active_heuristic_sessions

    # A late worker thread running with the exited session's copied context must record into its fallback bucket, not be dropped.
    worker_flushed: list[tuple[str, ...]] = []
    worker_exc: list[BaseException] = []

    def _late_worker() -> None:
        try:
            record_heuristic_non_suppressing_ctx_manager("LateWorkerMgr")
            worker_flushed.append(log_heuristic_ctx_manager_summary(warn=False))
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            worker_exc.append(exc)

    t = threading.Thread(target=lambda: captured_ctx[0].run(_late_worker))
    t.start()
    t.join(timeout=5.0)
    assert not worker_exc
    assert worker_flushed == [("LateWorkerMgr",)]


def test_cli_patch_help_text_and_diagnostic_error_callback_integration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verifies --closure-strictness help text, --patch diagnostic error callback/exit code, and UnitSchema.file typing."""
    import os
    from typing import get_type_hints
    from pydoppelgangerhunt.cli import build_arg_parser, main
    from pydoppelgangerhunt.fixer.source import UnitSchema

    # 1. CLI help accurately states '--patch' defaults to pedantic when unset
    help_text = build_arg_parser().format_help()
    assert "'--patch'" in help_text
    assert "'--replace-clones' defaults to 'pedantic'" not in help_text

    # 2. UnitSchema.file accepts both str and os.PathLike[str]
    hints = get_type_hints(UnitSchema)
    assert os.PathLike[str] in getattr(hints["file"], "__args__", ())

    # 3. Unexpected pair rollback in --patch invokes on_diagnostic_error, logs stderr summary, and exits 4
    dup_file = tmp_path / "patch_diag.py"
    dup_file.write_text(
        "def alpha(x):\n    a = x + 1\n    b = a * 2\n    return b + 3\n\n"
        "def beta(x):\n    a = x + 1\n    b = a * 2\n    return b + 3\n",
        encoding="utf-8",
    )
    patch_out = tmp_path / "out.patch"
    with mock.patch(
        "pydoppelgangerhunt.fixer.patch.synthesize_shared_helper_code",
        side_effect=RuntimeError("synthetic patch pair boom"),
    ):
        code = main([str(dup_file), "--min-lines", "3", "--patch", str(patch_out)])
    assert code == 4
    assert "1 internal diagnostic error(s) occurred" in capsys.readouterr().err


def test_load_toml_section_authoritative_parser_never_falls_through(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies tomllib/tomli never falls through on absent sections or malformed TOML and fallback honors literal strings."""
    import builtins  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.config import (  # pylint: disable=import-outside-toplevel
        _strip_toml_inline_comment,
        load_toml_section,
    )

    # 1. Valid TOML lacking [tool.pydoppelgangerhunt] whose multiline string mentions the header must return {}
    decoy_toml = tmp_path / "decoy.toml"
    decoy_toml.write_text(
        '[project]\n'
        'name = "demo"\n'
        'description = """\n'
        '[tool.pydoppelgangerhunt]\n'
        'threshold = 0.12\n'
        '"""\n',
        encoding="utf-8",
    )
    assert load_toml_section(decoy_toml, "pydoppelgangerhunt") == {}

    # 2. Malformed TOML fails closed to {} under tomllib/tomli instead of scraping partial keys
    import importlib.util  # pylint: disable=import-outside-toplevel

    broken_toml = tmp_path / "broken.toml"
    broken_toml.write_text(
        "threshold = 0.77\nunquoted = invalid_toml_value\n",
        encoding="utf-8",
    )
    if importlib.util.find_spec("tomllib") or importlib.util.find_spec("tomli"):
        assert load_toml_section(broken_toml, "pydoppelgangerhunt") == {}

    # 3. Zero-dependency fallback treats single-quoted strings as TOML literal strings (no backslash escaping)
    assert (
        _strip_toml_inline_comment("path = 'C:\\proj\\' # trailing comment")
        == "path = 'C:\\proj\\'"
    )
    lit_toml = tmp_path / "literal.toml"
    lit_toml.write_text(
        "[tool.pydoppelgangerhunt]\n"
        "exclude = [\n"
        "    'C:\\proj\\', # windows literal path\n"
        "    'build',\n"
        "]\n"
        "threshold = 0.85\n",
        encoding="utf-8",
    )
    orig_import = builtins.__import__

    def _block_toml(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("tomllib", "tomli"):
            raise ImportError("no toml")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_toml)
    fallback_cfg = load_toml_section(lit_toml, "pydoppelgangerhunt")
    assert fallback_cfg["exclude"] == ["C:\\proj\\", "build"]
    assert fallback_cfg["threshold"] == 0.85


def test_custom_pathlike_unit_files_consistent_across_modules(tmp_path: Path) -> None:
    """Verifies custom os.PathLike[str] unit['file'] values resolve via os.fspath() across non-fixer modules."""
    import os  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        clone_pair_fingerprint,
        clone_pair_structural_fingerprint,
        namespaced_structural_fingerprint,
    )
    from pydoppelgangerhunt.canonical_path import (  # pylint: disable=import-outside-toplevel
        CanonicalPathResolver,
    )
    from pydoppelgangerhunt.clustering import (  # pylint: disable=import-outside-toplevel
        _normalize_unit_file,
        unit_key,
    )
    from pydoppelgangerhunt.coverage import (  # pylint: disable=import-outside-toplevel
        compute_unit_coverage,
    )
    from pydoppelgangerhunt.git_diff import (  # pylint: disable=import-outside-toplevel
        DiffRangeMap,
        compute_unit_diff_overlap,
    )
    from pydoppelgangerhunt.matcher import (  # pylint: disable=import-outside-toplevel
        _normalize_matcher_file,
        _resolve_diff_unit_indices,
    )
    from pydoppelgangerhunt.metrics import (  # pylint: disable=import-outside-toplevel
        compute_repository_dry_stats,
    )

    class _OpaquePath(os.PathLike[str]):
        def __init__(self, target: str) -> None:
            self._target = target

        def __fspath__(self) -> str:
            return self._target

        def __str__(self) -> str:
            return "<opaque-handle>"

    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    (pkg_dir / "mod_a.py").write_text("x = 1\ny = 2\nz = 3\n", encoding="utf-8")
    (pkg_dir / "mod_b.py").write_text("x = 1\ny = 2\nz = 3\n", encoding="utf-8")

    u_str_a = {"file": "pkg/mod_a.py", "name": "fn_a", "start": 1, "end": 3, "tokens": ["A", "B"]}
    u_str_b = {"file": "pkg/mod_b.py", "name": "fn_b", "start": 1, "end": 3, "tokens": ["A", "B"]}
    u_pl_a = {**u_str_a, "file": _OpaquePath("pkg/mod_a.py")}
    u_pl_b = {**u_str_b, "file": _OpaquePath("pkg/mod_b.py")}

    assert clone_pair_fingerprint(u_pl_a, u_pl_b) == clone_pair_fingerprint(u_str_a, u_str_b)
    assert clone_pair_structural_fingerprint(u_pl_a, u_pl_b) == clone_pair_structural_fingerprint(
        u_str_a, u_str_b
    )
    assert namespaced_structural_fingerprint(u_pl_a, u_pl_b) == namespaced_structural_fingerprint(
        u_str_a, u_str_b
    )
    assert unit_key(u_pl_a) == unit_key(u_str_a)
    assert _normalize_unit_file(u_pl_a) == _normalize_unit_file(u_str_a)
    assert _normalize_matcher_file(u_pl_a["file"]) == _normalize_matcher_file(u_str_a["file"])

    diff_map = DiffRangeMap(repo_ranges={"pkg/mod_a.py": [(1, 2)]})
    assert diff_map.get_ranges_for_unit(u_pl_a, unit_basis="repo") == [(1, 2)]
    assert compute_unit_diff_overlap(u_pl_a, diff_map, unit_basis="repo") == compute_unit_diff_overlap(
        u_str_a, diff_map, unit_basis="repo"
    )
    assert compute_unit_diff_overlap(u_pl_a, {"pkg/mod_a.py": [(1, 2)]}) == (2, round(2 / 3, 4))

    resolver = CanonicalPathResolver(target_root=str(tmp_path), repo_root=str(tmp_path))
    assert _resolve_diff_unit_indices(
        [u_pl_a, u_str_a, u_pl_b],
        ["pkg/mod_a.py"],
        resolver,
        is_target_relative_harvest=False,
    ) == {0, 1}

    assert compute_unit_coverage(u_pl_a, {"pkg/mod_a.py": {1, 2, 3}}) == 1.0
    stats_pl = compute_repository_dry_stats(str(tmp_path), [(1.0, u_pl_a, u_pl_b)])
    stats_str = compute_repository_dry_stats(str(tmp_path), [(1.0, u_str_a, u_str_b)])
    assert stats_pl["dloc"] == stats_str["dloc"] == 6


def test_format_synthesized_helper_suggestion_preserves_embedded_control_chars() -> None:
    """Verifies reporter helper indentation uses physical newlines rather than splitting on form-feed or vertical-tab."""
    from pydoppelgangerhunt.reporters import (  # pylint: disable=import-outside-toplevel,protected-access
        _format_synthesized_helper_suggestion,
    )

    helper_code = 'def _shared():\n    return "a\x0cb\x0bc"\n'
    rendered = _format_synthesized_helper_suggestion(
        "_shared",
        "0 varying line(s) detected between clone blocks.",
        helper_code,
        pair_heuristics=set(),
        pair_wildcards=set(),
        sc1={},
        sc2={},
    )
    assert '        return "a\x0cb\x0bc"' in rendered


def test_find_python_files_component_excludes_and_toml_fallback_hardening(
    tmp_path: Path,
) -> None:
    """Verifies component-wise excludes in find_python_files and TOML fallback multiline/escape/sci-notation handling."""
    import builtins  # pylint: disable=import-outside-toplevel
    from unittest import mock  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.config import (  # pylint: disable=import-outside-toplevel
        find_python_files,
        find_matching_path_value,
    )

    # Component-wise excludes must not drop environment.py/builder.py/distance.py
    # and must still exclude proj/env/ even when ancestor dir contains 'env'.
    proj = tmp_path / "env_workspace" / "proj"
    (proj / "env").mkdir(parents=True)
    for fname in ("environment.py", "builder.py", "distance.py", "normal.py"):
        (proj / fname).write_text("x = 1\n", encoding="utf-8")
    (proj / "env" / "site_pkg.py").write_text("x = 1\n", encoding="utf-8")

    found_names = sorted(p.name for p in find_python_files(proj))
    assert found_names == ["builder.py", "distance.py", "environment.py", "normal.py"]

    class _PL:
        def __init__(self, p: str) -> None:
            self._p = p

        def __fspath__(self) -> str:
            return self._p

    assert find_matching_path_value(_PL("pkg/a.py"), {"pkg/a.py": 7}) == 7

    # TOML fallback: multiline description must not hijack section, sci-notation & escapes work, inline table raises
    cfg = tmp_path / "pyproject.toml"
    cfg.write_text(
        '[project]\n'
        'description = """\n'
        '[tool.pydoppelgangerhunt]\n'
        'closure_strictness = "lenient"\n'
        '"""\n'
        '[tool.pydoppelgangerhunt]\n'
        'threshold = 9e-1\n'
        'exclude = ["checks\\\\encapsulated"]\n',
        encoding="utf-8",
    )
    real_import = builtins.__import__

    def _no_toml(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("tomllib", "tomli"):
            raise ImportError("no toml")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=_no_toml):
        loaded = load_toml_section(cfg, "pydoppelgangerhunt")
        assert loaded["threshold"] == 0.9
        assert loaded["exclude"] == ["checks\\encapsulated"]
        assert "closure_strictness" not in loaded

        bad_cfg = tmp_path / "bad_inline.toml"
        bad_cfg.write_text(
            "[tool.pydoppelgangerhunt]\nnon_suppressing_ctx_managers = {bad = true}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="non_suppressing_ctx_managers"):
            load_toml_section(bad_cfg, "pydoppelgangerhunt")

        headerless = tmp_path / ".pydoppelgangerhunt.toml"
        headerless.write_text("min_tokens = 25\nidioms = true\n", encoding="utf-8")
        hl_loaded = load_toml_section(headerless, "pydoppelgangerhunt")
        assert hl_loaded == {"min_tokens": 25, "idioms": True}


def test_cli_structured_stdout_isolation_medoid_and_numeric_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies JSON stdout stays pure under --type4/--github-annotations/--prune-baseline and invalid ints/floats exit 2."""
    import json  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "cli_iso"
    repo.mkdir()
    (repo / "a.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (repo / "b.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    clone = (
        0.95,
        {"name": "run", "file": "a.py", "start": 1, "end": 2},
        {"name": "run", "file": "b.py", "start": 1, "end": 2},
    )
    with mock.patch("pydoppelgangerhunt.cli.scan_target", return_value=[clone]):
        rc = main([str(repo), "--format", "json", "--type4", "--github-annotations"])
        assert rc == 1
        captured = capsys.readouterr()
        parsed = json.loads(captured.out)
        assert parsed["clone_count"] == 1
        assert "::warning " in captured.err

        # --prune-baseline missing baseline prints error to stderr
        rc_prune = main([str(repo), "--format", "json", "--prune-baseline"])
        assert rc_prune == 1
        cap_prune = capsys.readouterr()
        assert cap_prune.out == ""
        assert "[ERROR]" in cap_prune.err

        # --cluster marks only the medoid unit, not same-named members
        rc_cluster = main([str(repo), "--cluster"])
        assert rc_cluster == 1
        cap_cluster = capsys.readouterr()
        assert cap_cluster.out.count("[medoid]") == 1

    # Negative CLI integers fail with exit code 2
    with pytest.raises(SystemExit) as exc_neg:
        main([str(repo), "--min-lines", "-5"])
    assert exc_neg.value.code == 2

    # Malformed TOML float fails with exit code 2
    bad_cfg = tmp_path / "bad_float.toml"
    bad_cfg.write_text('[tool.pydoppelgangerhunt]\nthreshold = "high"\n', encoding="utf-8")
    with pytest.raises(SystemExit) as exc_float:
        main([str(repo), "--config", str(bad_cfg)])
    assert exc_float.value.code == 2


def test_toml_fallback_multiline_strings_unicode_escapes_and_cli_cluster_freq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies fallback TOML triple-quoted parsing, strict unicode escapes, config cluster, and frequency bounds."""
    import sys as _sys  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.cli import main as cli_main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.config import (  # pylint: disable=import-outside-toplevel
        _load_raw_toml_section,
        _unescape_toml_basic_string,
    )

    assert _unescape_toml_basic_string(r"\u0x41") == r"\u0x41"
    assert _unescape_toml_basic_string(r"\u+041") == r"\u+041"
    assert _unescape_toml_basic_string(r"\uD800") == r"\uD800"
    assert _unescape_toml_basic_string(r"\u0041") == "A"

    monkeypatch.setitem(_sys.modules, "tomllib", None)
    monkeypatch.setitem(_sys.modules, "tomli", None)
    p1 = tmp_path / "ml_close.toml"
    p1.write_text(
        '[project]\nclassifiers = [\n    """\n    hello\n"""]\n\n[tool.pydoppelgangerhunt]\nthreshold = 0.75\n',
        encoding="utf-8",
    )
    assert _load_raw_toml_section(p1, "pydoppelgangerhunt") == {"threshold": 0.75}

    p2 = tmp_path / "triple_scalar.toml"
    p2.write_text('[tool.pydoppelgangerhunt]\nclosure_strictness = """pedantic"""\n', encoding="utf-8")
    assert _load_raw_toml_section(p2, "pydoppelgangerhunt") == {"closure_strictness": "pedantic"}

    p3 = tmp_path / "triple_hash.toml"
    p3.write_text(
        '[project]\nclassifiers = ["""Uses "C#" """]\n\n[tool.pydoppelgangerhunt]\nthreshold = 0.75\n',
        encoding="utf-8",
    )
    assert _load_raw_toml_section(p3, "pydoppelgangerhunt") == {"threshold": 0.75}

    repo = tmp_path / "cluster_repo"
    repo.mkdir()
    dup_body = "def alpha(x):\n    a = x + 1\n    b = a * 2\n    c = b - 3\n    return c\n"
    (repo / "a.py").write_text(dup_body, encoding="utf-8")
    (repo / "b.py").write_text(dup_body.replace("alpha", "beta"), encoding="utf-8")
    cfg_cluster = tmp_path / "cluster.toml"
    cfg_cluster.write_text("[tool.pydoppelgangerhunt]\ncluster = true\nmin_lines = 4\nmin_tokens = 5\n", encoding="utf-8")
    rc = cli_main([str(repo), "--config", str(cfg_cluster)])
    assert rc == 1
    assert "Clone Family" in capsys.readouterr().out

    for bad_freq in ("nan", "inf", "-0.5", "1.5"):
        with pytest.raises(SystemExit) as exc_freq:
            cli_main([str(repo), "--max-index-frequency", bad_freq])
        assert exc_freq.value.code == 2


def test_toml_fallback_multiline_and_cli_config_and_output_hardening(
    tmp_path: Path, monkeypatch: Any, capsys: Any, caplog: Any
) -> None:
    """Verifies TOML multiline/special-float/header fallback, CLI config type checks, ANSI stripping, and stderr diagnostics."""
    # pylint: disable=import-outside-toplevel
    import logging
    import math
    import sys as _sys
    import pytest
    from pydoppelgangerhunt.cli import _resolve_frequency_option, main as cli_main
    from pydoppelgangerhunt.config import (
        _load_raw_toml_section,
        _parse_toml_array_value,
        find_python_files,
        heuristic_ctx_manager_session,
        load_toml_section,
    )

    # 1. TOML fallback multiline scalars, multiline arrays, quotes+commas, nan/inf, padded headers
    monkeypatch.setitem(_sys.modules, "tomllib", None)
    monkeypatch.setitem(_sys.modules, "tomli", None)

    assert _parse_toml_array_value('["""foo"bar,baz""", "dist"]') == ['foo"bar,baz', "dist"]
    assert len(_parse_toml_array_value('[{a = 1, b = 2}, "x"]')) == 2

    p_bad_ml = tmp_path / "ml_strict.toml"
    p_bad_ml.write_text(
        '[ tool.pydoppelgangerhunt ]\nclosure_strictness = """\nbogus_invalid"""\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_toml_section(p_bad_ml, "pydoppelgangerhunt")

    p_ml_arr = tmp_path / "ml_arr.toml"
    p_ml_arr.write_text(
        '[tool.pydoppelgangerhunt]\nexclude = [\n    """\nbuild""",\n    "dist",\n]\nthreshold = nan\n',
        encoding="utf-8",
    )
    parsed_ml = _load_raw_toml_section(p_ml_arr, "pydoppelgangerhunt")
    assert parsed_ml["exclude"] == ["build", "dist"]
    assert math.isnan(parsed_ml["threshold"])

    p_hdrless = tmp_path / "hdrless.toml"
    p_hdrless.write_text('target = "src"\nreplace_clones = true\n', encoding="utf-8")
    assert _load_raw_toml_section(p_hdrless, "pydoppelgangerhunt") == {
        "target": "src",
        "replace_clones": True,
    }

    # 2. Malformed exclude and exemptions in TOML fail with exit code 2
    repo = tmp_path / "cli_repo"
    repo.mkdir()
    dup_fn = "def alpha(x):\n    a = x + 1\n    b = a * 2\n    c = b - 3\n    return c\n"
    (repo / "a.py").write_text(dup_fn, encoding="utf-8")
    (repo / "b.py").write_text(dup_fn.replace("alpha", "beta"), encoding="utf-8")

    for bad_toml in (
        '[tool.pydoppelgangerhunt]\nexclude = "venv"\n',
        "[tool.pydoppelgangerhunt]\nexclude = 123\n",
        '[tool.pydoppelgangerhunt]\nexemptions = "a.py:alpha"\n',
        "[tool.pydoppelgangerhunt]\nexemptions = [123]\n",
    ):
        bad_cfg = tmp_path / "bad.toml"
        bad_cfg.write_text(bad_toml, encoding="utf-8")
        with pytest.raises(SystemExit) as exc_bad:
            cli_main([str(repo), "--config", str(bad_cfg)])
        assert exc_bad.value.code == 2

    # 3. --output file contains zero ANSI escape codes even with --color and --diff
    out_txt = tmp_path / "report.txt"
    rc = cli_main([str(repo), "--min-lines", "4", "--min-tokens", "5", "--color", "--diff", "--output", str(out_txt)])
    assert rc == 1
    assert "\x1b[" not in out_txt.read_text(encoding="utf-8")
    capsys.readouterr()

    # 4. --format json -v emits discarded_mismatch diagnostic to stderr (not stdout)
    base_json = tmp_path / "base.json"
    cli_main([str(repo), "--min-lines", "4", "--min-tokens", "5", "--record-baseline", str(base_json)])
    capsys.readouterr()
    rc_json = cli_main([
        str(repo), "--min-lines", "4", "--min-tokens", "5",
        "--baseline", str(base_json), "--bag-of-tokens", "--format", "json", "-v",
    ])
    assert rc_json in (0, 1)
    cap_json = capsys.readouterr()
    assert "discarded due to configuration mismatch" in cap_json.err
    assert "discarded due to configuration mismatch" not in cap_json.out

    # 5. cli.main preserves enclosing heuristic_ctx_manager_session(warn=False)
    cm_repo = tmp_path / "cm_repo"
    cm_repo.mkdir()
    cm_code = (
        "def run_a(mgr, compute, flag):\n"
        "    with mgr():\n"
        "        v = compute()\n"
        "    if flag:\n"
        "        a = v + 1\n"
        "        b = a * 2\n"
        "        c = b + 3\n"
        "        return c\n"
        "    return 0\n"
    )
    (cm_repo / "m1.py").write_text(cm_code, encoding="utf-8")
    (cm_repo / "m2.py").write_text(cm_code.replace("run_a", "run_b"), encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="pydoppelgangerhunt.config"):
        with heuristic_ctx_manager_session(warn=False):
            cli_main([
                str(cm_repo), "--min-lines", "4", "--min-tokens", "5",
                "--closure-strictness", "strict", "--suggest",
            ])
    info_msgs = [
        rec for rec in caplog.records
        if rec.levelno == logging.INFO and "unproven context manager" in rec.getMessage().lower()
    ]
    warn_msgs = [
        rec for rec in caplog.records
        if rec.levelno >= logging.WARNING and "unproven context manager" in rec.getMessage().lower()
    ]
    assert info_msgs, "Expected heuristic summary at INFO under warn=False"
    assert not warn_msgs, "warn=False must suppress WARNING escalation"
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="pydoppelgangerhunt.config"):
        with heuristic_ctx_manager_session(warn=True):
            cli_main([
                str(cm_repo), "--min-lines", "4", "--min-tokens", "5",
                "--closure-strictness", "strict", "--suggest",
            ])
    assert any(
        rec.levelno >= logging.WARNING and "unproven context manager" in rec.getMessage().lower()
        for rec in caplog.records
    ), "Negative control: warn=True must emit heuristic summary at WARNING"

    # 6. _resolve_frequency_option treats calibration 0.0 as None & --audit-tests preserves non-test dirs
    assert _resolve_frequency_option(None, {}, {"max_index_frequency": 0.0}, False) is None
    dir_repo = tmp_path / "dir_repo"
    (dir_repo / "latest_cache").mkdir(parents=True)
    (dir_repo / "Tests").mkdir(parents=True)
    (dir_repo / "latest_cache" / "m.py").write_text("x = 1\n", encoding="utf-8")
    (dir_repo / "Tests" / "t.py").write_text("y = 2\n", encoding="utf-8")
    found = find_python_files(dir_repo, excludes=["latest_cache", "Tests"], audit_tests=True)
    found_names = {p.name for p in found}
    assert "t.py" in found_names
    assert "m.py" not in found_names


def test_cli_baseline_guardrails_config_format_sort_audit_tests_and_diff_calibration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verifies --diff-only baseline incompatibility, --top record preservation, config format/sort_by, audit_tests SLOC, and diff calibration warning."""
    # pylint: disable=import-outside-toplevel
    import json
    import subprocess
    import pydoppelgangerhunt as pdh
    from pydoppelgangerhunt import cli, metrics

    # 1. --diff-only rejects --prune-baseline / --record-baseline; --top does not truncate --record-baseline
    repo = tmp_path / "git_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    fn_tpl = "def fn_{n}(x, y):\n    a = x + y\n    b = a * 2\n    c = b - 3\n    return c\n"
    for name in ("a", "b", "c"):
        (repo / f"mod_{name}.py").write_text(fn_tpl.format(n=name), encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    bl = repo / "baseline.json"
    with pytest.raises(SystemExit) as exc_rec:
        cli.main([str(repo), "--diff-only", "--record-baseline", str(bl)])
    assert exc_rec.value.code == 2
    assert not bl.exists()

    assert cli.main([str(repo), "--min-lines", "4", "--min-tokens", "10", "--top", "1", "--record-baseline", str(bl)]) == 0
    assert json.loads(bl.read_text(encoding="utf-8"))["clone_count"] == 3
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc_prune:
        cli.main([str(repo), "--diff-only", "--baseline", str(bl), "--prune-baseline"])
    assert exc_prune.value.code == 2
    assert json.loads(bl.read_text(encoding="utf-8"))["clone_count"] == 3

    # 2. --diff-only --baseline emits no spurious calibration mismatch warning on default baseline
    capsys.readouterr()
    assert cli.main([str(repo), "--min-lines", "4", "--min-tokens", "10", "--diff-only", "--baseline", str(bl)]) == 0
    diff_out = capsys.readouterr().out
    assert "Warning: Active scan configuration does not match baseline calibration config" not in diff_out

    # Negative control: genuine --min-lines mismatch still warns
    assert cli.main([str(repo), "--min-lines", "12", "--min-tokens", "10", "--diff-only", "--baseline", str(bl)]) == 0
    mismatch_out = capsys.readouterr().out
    assert "Warning: Active scan configuration does not match baseline calibration config" in mismatch_out

    # 3. pyproject.toml format & sort_by honored by CLI, invalid values exit 2, and missing Namespace attrs default cleanly
    cfg_repo = tmp_path / "cfg_repo"
    cfg_repo.mkdir()
    (cfg_repo / "dup.py").write_text(
        fn_tpl.format(n="one") + "\n" + fn_tpl.format(n="two"),
        encoding="utf-8",
    )
    (cfg_repo / "pyproject.toml").write_text(
        '[tool.pydoppelgangerhunt]\nformat = "text"\nsort_by = "priority"\n',
        encoding="utf-8",
    )
    capsys.readouterr()
    assert cli.main([str(cfg_repo), "--min-lines", "4", "--min-tokens", "10", "--no-color"]) == 1
    prio_out = capsys.readouterr().out
    assert "[Priority " in prio_out

    (cfg_repo / "pyproject.toml").write_text(
        '[tool.pydoppelgangerhunt]\nformat = "json"\n',
        encoding="utf-8",
    )
    capsys.readouterr()
    assert cli.main([str(cfg_repo), "--min-lines", "4", "--min-tokens", "10"]) == 1
    parsed_json = json.loads(capsys.readouterr().out)
    assert parsed_json["tool"] == "pyDoppelgangerHunt"

    for bad_toml in ('format = "yaml"\n', 'sort_by = "bogus"\n'):
        (cfg_repo / "pyproject.toml").write_text(
            f"[tool.pydoppelgangerhunt]\n{bad_toml}",
            encoding="utf-8",
        )
        with pytest.raises(SystemExit) as exc_cfg:
            cli.main([str(cfg_repo)])
        assert exc_cfg.value.code == 2

    import argparse
    mock_ns = argparse.Namespace(linkage=None)
    assert (
        cli._resolve_cli_choice_options(  # pylint: disable=protected-access
            cli.build_arg_parser(), mock_ns, {"format": "json", "sort_by": "priority"}
        )
        == "single"
    )
    assert (getattr(mock_ns, "format"), getattr(mock_ns, "sort_by")) == ("json", "priority")
    assert cli.build_arg_parser().parse_args([str(cfg_repo), "--linkage", "centroid"]).linkage == "centroid"

    # 4. compute_repository_dry_stats honors audit_tests=True (negative control: False omits tests/)
    tests_repo = tmp_path / "tests_only"
    (tests_repo / "tests").mkdir(parents=True)
    (tests_repo / "tests" / "test_dup.py").write_text(
        "def test_one():\n    a = 1 + 2\n    b = a * 3\n    c = b - 4\n    assert c == 5\n\n"
        "def test_two():\n    a = 1 + 2\n    b = a * 3\n    c = b - 4\n    assert c == 5\n",
        encoding="utf-8",
    )
    clones = pdh.scan_target(tests_repo, min_lines=4, min_tokens=10, threshold=0.90, audit_tests=True)
    assert len(clones) == 1
    stats_inc = metrics.compute_repository_dry_stats(tests_repo, clones, audit_tests=True)
    stats_exc = metrics.compute_repository_dry_stats(tests_repo, clones, audit_tests=False)
    assert stats_inc["sloc"] == 10 and stats_inc["duplication_pct"] == 100.0
    assert stats_exc["sloc"] == 0
