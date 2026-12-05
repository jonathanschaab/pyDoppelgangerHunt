"""Unit tests for report generation (SARIF, JSON, HTML, Markdown, and ANSI color)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

from pydoppelgangerhunt import (
    cluster_clone_families,
    colorize,
    compute_medoid,
    compute_repository_dry_stats,
    extract_unit_source_code,
    format_github_annotations,
    format_json_report,
    format_markdown_summary,
    format_sarif_report,
    generate_clone_diff,
    generate_html_report,
    supports_color,
)


def test_sarif_210_report_generation() -> None:
    """Test generation and structure of OASIS SARIF 2.1.0 report."""
    mock_clones = [
        (
            0.95,
            {
                "name": "func_alpha",
                "file": "src/module_a.py",
                "start": 10,
                "end": 25,
                "kind": "function",
                "token_count": 35,
            },
            {
                "name": "func_beta",
                "file": "src/module_b.py",
                "start": 30,
                "end": 45,
                "kind": "function",
                "token_count": 35,
            },
        )
    ]
    sarif = format_sarif_report(mock_clones, target="src", threshold=0.90)
    assert sarif["version"] == "2.1.0"
    assert "$schema" in sarif
    runs = sarif["runs"]
    assert len(runs) == 1
    driver = runs[0]["tool"]["driver"]
    assert driver["name"] == "pyDoppelgangerHunt"
    assert driver["rules"][0]["id"] == "PYDOPPEL001"
    results = runs[0]["results"]
    assert len(results) == 1
    assert results[0]["ruleId"] == "PYDOPPEL001"
    assert (
        results[0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        == "src/module_a.py"
    )
    assert (
        results[0]["relatedLocations"][0]["physicalLocation"]["artifactLocation"]["uri"]
        == "src/module_b.py"
    )

def test_json_report_generation() -> None:
    """Test generation of structured JSON report representation."""
    mock_clones = [
        (
            0.88,
            {
                "name": "worker_one",
                "file": "worker.py",
                "start": 5,
                "end": 20,
                "kind": "compound_block",
                "token_count": 40,
            },
            {
                "name": "worker_two",
                "file": "worker.py",
                "start": 30,
                "end": 45,
                "kind": "compound_block",
                "token_count": 40,
            },
        )
    ]
    data = format_json_report(mock_clones, target="worker.py", threshold=0.85)
    assert data["tool"] == "pyDoppelgangerHunt"
    assert data["clone_count"] == 1
    assert data["clones"][0]["similarity"] == 0.88
    assert data["clones"][0]["unit_a"]["name"] == "worker_one"
    assert data["clones"][0]["unit_b"]["name"] == "worker_two"

def test_dry_score_calculation_and_markdown_summary(tmp_path: Path) -> None:
    """Test calculation of repository DRY score, DLOC, and Markdown summary formatting."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    f1 = src_dir / "file1.py"
    f2 = src_dir / "file2.py"

    f1.write_text("\n".join([f"line_{i} = {i}" for i in range(1, 51)]), encoding="utf-8")
    f2.write_text("\n".join([f"line_{i} = {i}" for i in range(1, 51)]), encoding="utf-8")

    u1 = {"file": str(f1), "start": 10, "end": 19, "name": "block_a"}
    u2 = {"file": str(f2), "start": 20, "end": 29, "name": "block_b"}
    clones = [(0.95, u1, u2)]

    stats = compute_repository_dry_stats(str(src_dir), clones)
    assert stats["sloc"] == 100
    assert stats["dloc"] == 20
    assert stats["duplication_pct"] == 20.0
    assert stats["dry_score"] == 80.0
    assert stats["grade"] == "C"
    assert stats["clone_pairs"] == 1
    assert stats["clone_families"] == 1

    md_summary = format_markdown_summary(stats, target=str(src_dir))
    assert "## pyDoppelgangerHunt DRY Quality Audit Summary" in md_summary
    assert "| **Repository DRY Score** | **80.0% (Grade: C)** |" in md_summary
    assert "| **Total Source Lines (SLOC)** | 100 |" in md_summary
    assert "| **Duplicated Lines (DLOC)** | 20 |" in md_summary

def test_ansi_color_formatting(monkeypatch: Any) -> None:
    """Test ANSI terminal color formatting and NO_COLOR detection."""
    red_text = colorize("error", "\033[31m", enabled=True)
    assert "\033[31m" in red_text and "\033[0m" in red_text
    plain_text = colorize("error", "\033[31m", enabled=False)
    assert plain_text == "error"

    assert supports_color(color_override=True) is True
    assert supports_color(color_override=False) is False

    monkeypatch.setenv("NO_COLOR", "1")
    assert supports_color(color_override=None) is False
    monkeypatch.delenv("NO_COLOR", raising=False)

def test_html_report_generation() -> None:
    """Test generating interactive standalone HTML reports."""
    u1 = {
        "file": "pkg/mod_a.py",
        "name": "func_a",
        "type": "function",
        "start": 10,
        "end": 25,
        "sloc": 16,
        "tokens": 45,
        "complexity": 3,
        "ast_node": None,
    }
    u2 = {
        "file": "pkg/mod_b.py",
        "name": "func_b",
        "type": "function",
        "start": 50,
        "end": 65,
        "sloc": 16,
        "tokens": 45,
        "complexity": 3,
        "ast_node": None,
    }
    clones = [(0.95, u1, u2)]
    families = cluster_clone_families(clones)
    stats = {
        "dry_score": 92.5,
        "grade": "A",
        "sloc": 2000,
        "dloc": 150,
        "duplication_pct": 7.5,
        "clone_pairs": 1,
        "clone_families": 1,
        "total_files": 10,
    }

    html = generate_html_report(clones, "pkg", 0.90, families=families, stats=stats)
    assert "<!DOCTYPE html>" in html
    assert "pyDoppelgangerHunt Audit Report" in html
    assert "92.5%" in html
    assert "DRY Score" in html
    assert "func_a" in html
    assert "func_b" in html
    assert "svg" in html

def test_github_actions_annotations() -> None:
    """Test emission of GitHub Actions workflow warning annotations."""
    u1 = {
        "file": "pkg/foo.py",
        "name": "calc",
        "type": "function",
        "start": 12,
        "end": 30,
    }
    u2 = {
        "file": "pkg/bar.py",
        "name": "compute",
        "type": "function",
        "start": 45,
        "end": 63,
    }
    clones = [(0.92, u1, u2)]
    annotations = format_github_annotations(clones)
    assert any("file=pkg/foo.py,line=12" in a for a in annotations)
    assert any("file=pkg/bar.py,line=45" in a for a in annotations)
    assert any("92.0%" in a for a in annotations)

def test_colored_clone_diff(tmp_path: Path) -> None:
    """Test generate_clone_diff with color=True and color=False."""
    f1 = tmp_path / "u1.py"
    f2 = tmp_path / "u2.py"
    f1.write_text("def f1():\n    a = 1\n    return a\n", encoding="utf-8")
    f2.write_text("def f2():\n    a = 2\n    return a\n", encoding="utf-8")
    u1 = {"file": str(f1), "start": 1, "end": 3, "name": "f1"}
    u2 = {"file": str(f2), "start": 1, "end": 3, "name": "f2"}

    diff_plain = generate_clone_diff(u1, u2, color=False)
    assert "---" in diff_plain
    assert "+++" in diff_plain

    diff_colored = generate_clone_diff(u1, u2, color=True)
    assert "\033[" in diff_colored

def test_dry_score_grade_tiers(tmp_path: Path) -> None:
    """Test compute_repository_dry_stats letter grading from A+ down to F."""
    f = tmp_path / "code.py"
    f.write_text("x = 1\n" * 100, encoding="utf-8")

    # A+ (0 duplicates)
    s_a_plus = compute_repository_dry_stats(str(tmp_path), [])
    assert s_a_plus["grade"] == "A+"

    # A (4% duplication -> 96% dry)
    u1 = {"file": str(f), "start": 1, "end": 2, "name": "u1"}
    u2 = {"file": str(f), "start": 3, "end": 4, "name": "u2"}
    s_a = compute_repository_dry_stats(str(tmp_path), [(0.95, u1, u2)])
    assert s_a["grade"] == "A"

    # B (8% duplication -> 92% dry)
    u_b1 = {"file": str(f), "start": 1, "end": 4, "name": "u1"}
    u_b2 = {"file": str(f), "start": 5, "end": 8, "name": "u2"}
    s_b = compute_repository_dry_stats(str(tmp_path), [(0.95, u_b1, u_b2)])
    assert s_b["grade"] == "B"

    # C (16% duplication -> 84% dry)
    u_c1 = {"file": str(f), "start": 1, "end": 8, "name": "u1"}
    u_c2 = {"file": str(f), "start": 9, "end": 16, "name": "u2"}
    s_c = compute_repository_dry_stats(str(tmp_path), [(0.95, u_c1, u_c2)])
    assert s_c["grade"] == "C"

    # F (26% duplication -> 74% dry)
    u_f1 = {"file": str(f), "start": 1, "end": 13, "name": "u1"}
    u_f2 = {"file": str(f), "start": 14, "end": 26, "name": "u2"}
    s_f = compute_repository_dry_stats(str(tmp_path), [(0.95, u_f1, u_f2)])
    assert s_f["grade"] == "F"

def test_clustering_transitivity_and_medoid_coherence(tmp_path: Path) -> None:
    """Verifies complete/average/medoid linkage strategies, chaining prevention, and medoid coherence."""
    import pytest  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    u_a = {"file": "mod_a.py", "start": 1, "end": 10, "name": "fn_a"}
    u_b = {"file": "mod_b.py", "start": 1, "end": 10, "name": "fn_b"}
    u_c = {"file": "mod_c.py", "start": 1, "end": 10, "name": "fn_c"}

    # 1. Transitive chaining test: A ~ B (0.95), B ~ C (0.90), no edge A ~ C
    clones_chain = [
        (0.95, u_a, u_b),
        (0.90, u_b, u_c),
    ]

    # Single linkage chains transitively into 1 family with 3 members
    f_single = cluster_clone_families(clones_chain, linkage="single")
    assert len(f_single) == 1
    assert f_single[0]["member_count"] == 3

    # Complete linkage (clique partitioning) isolates the strongest clique and drops chaining
    f_complete = cluster_clone_families(clones_chain, linkage="complete", min_similarity_floor=0.80)
    assert len(f_complete) == 1
    assert f_complete[0]["member_count"] == 2
    assert [m["name"] for m in f_complete[0]["members"]] == ["fn_a", "fn_b"]

    # Average linkage with floor 0.80 prevents merge because cross-cluster similarity is (0.0 + 0.90)/2 = 0.45 < 0.80
    f_average = cluster_clone_families(clones_chain, linkage="average", min_similarity_floor=0.80)
    assert len(f_average) == 1
    assert f_average[0]["member_count"] == 2

    # 2. Triangle clique: all edges present
    clones_triangle = [
        (0.95, u_a, u_b),
        (0.90, u_b, u_c),
        (0.85, u_a, u_c),
    ]
    for strategy in ("single", "complete", "average", "medoid"):
        f_tri = cluster_clone_families(clones_triangle, linkage=strategy, min_similarity_floor=0.80)
        assert len(f_tri) == 1
        assert f_tri[0]["member_count"] == 3
        assert f_tri[0]["medoid"]["name"] == "fn_b"
        assert f_tri[0]["min_similarity"] == 0.85
        assert f_tri[0]["max_similarity"] == 0.95
        assert round(f_tri[0]["coherence"], 4) == round((1.0 + 0.95 + 0.90) / 3, 4)

    # 3. compute_medoid standalone validation
    sim_map = {
        ("k1", "k2"): 0.9,
        ("k2", "k1"): 0.9,
        ("k2", "k3"): 0.8,
        ("k3", "k2"): 0.8,
    }
    m_key, m_score = compute_medoid(["k1", "k2", "k3"], sim_map)
    assert m_key == "k2"
    assert m_score > 0.8

    # Memoization validation
    memo: Dict[Tuple[str, ...], Tuple[str, float]] = {}
    m_key_c, m_score_c = compute_medoid(["k1", "k2", "k3"], sim_map, cache=memo)
    assert m_key_c == "k2"
    assert len(memo) == 1
    m_key_hit, m_score_hit = compute_medoid(["k3", "k2", "k1"], sim_map, cache=memo)
    assert (m_key_hit, m_score_hit) == (m_key_c, m_score_c)

    # Edge cases in compute_medoid
    single_key, single_score = compute_medoid(["only_one"], {})
    assert single_key == "only_one"
    assert single_score == 1.0

    with pytest.raises(ValueError, match="empty member set"):
        compute_medoid([], {})

    # Invalid linkage strategy raises ValueError
    with pytest.raises(ValueError, match="Unsupported linkage"):
        cluster_clone_families(clones_triangle, linkage="invalid_strategy")

    # Empty clones list returns empty families
    assert not cluster_clone_families([])

    # 4. JSON report serialization with medoid and coherence
    tri_fams = cluster_clone_families(clones_triangle, linkage="complete", min_similarity_floor=0.80)
    json_rep = format_json_report(clones_triangle, "target_pkg", 0.80, families=tri_fams)
    assert "families" in json_rep
    fam_entry = json_rep["families"][0]
    assert fam_entry["medoid"]["name"] == "fn_b"
    assert fam_entry["min_similarity"] == 0.85
    assert "coherence" in fam_entry

    # 5. HTML report serialization with medoid badge and coherence
    html_rep = generate_html_report(clones_triangle, "target_pkg", 0.80, families=tri_fams)
    assert "[medoid]" in html_rep
    assert "coherence" in html_rep

    # 6. CLI execution with --linkage complete and --min-cluster-similarity
    f1 = tmp_path / "cli_mod1.py"
    f1.write_text("def run_task(a, b):\n    print(a)\n    print(b)\n    return a + b\n", encoding="utf-8")
    f2 = tmp_path / "cli_mod2.py"
    f2.write_text("def run_task(a, b):\n    print(a)\n    print(b)\n    return a + b\n", encoding="utf-8")

    exit_code = main([
        str(tmp_path),
        "--threshold", "0.70",
        "--min-lines", "3",
        "--min-tokens", "5",
        "--cluster",
        "--linkage", "complete",
        "--min-cluster-similarity", "0.75",
    ])
    assert exit_code == 1

def test_defensive_reporting_and_metrics_with_none_fields(tmp_path: Path) -> None:
    """Verifies that reporters, clustering, and metrics do not crash with NoneType/KeyError on synthetic units."""
    from pydoppelgangerhunt.baseline import extract_unit_namespace
    from pydoppelgangerhunt.clustering import cluster_clone_families
    from pydoppelgangerhunt.metrics import compute_repository_dry_stats
    from pydoppelgangerhunt.reporters import (
        format_json_report,
        format_sarif_report,
        generate_clone_diff,
        generate_html_report,
    )

    # 1. extract_unit_namespace handles None or empty string gracefully
    assert extract_unit_namespace(None) == "."  # type: ignore[arg-type]
    assert extract_unit_namespace("") == "."

    u1: Dict[str, Any] = {
        "file": None,
        "name": None,
        "start": None,
        "end": None,
    }
    u2: Dict[str, Any] = {
        "file": None,
        "name": None,
        "start": None,
        "end": None,
    }

    # 2. generate_clone_diff
    diff = generate_clone_diff(u1, u2)
    assert isinstance(diff, str)

    # 3. format_sarif_report
    sarif = format_sarif_report([(0.9, u1, u2)], "target", 0.8)
    assert len(sarif["runs"][0]["results"]) == 1

    # 4. format_json_report with mock families
    mock_family = {
        "family_id": "CF-001",
        "member_count": 2,
        "unique_files": ["."],
        "avg_similarity": 0.9,
        "max_similarity": 0.9,
        "min_similarity": 0.9,
        "coherence": 1.0,
        "total_lines": 1,
        "medoid": {"name": None, "file": None, "start": None, "end": None},
        "members": [u1, u2],
    }
    json_rep = format_json_report([(0.9, u1, u2)], "target", 0.8, families=[mock_family])
    assert json_rep["clone_count"] == 1
    assert json_rep["clones"][0]["unit_a"]["name"] == "unit1"
    assert json_rep["families"][0]["medoid"]["name"] == "medoid"
    assert json_rep["families"][0]["members"][0]["name"] == "member"

    # 5. generate_html_report
    html = generate_html_report([(0.9, u1, u2)], "target", 0.8, families=[mock_family])
    assert "unit1" in html
    assert "unit2" in html

    # 6. compute_repository_dry_stats
    f = tmp_path / "sample.py"
    f.write_text("x = 1\ny = 2\n", encoding="utf-8")
    stats = compute_repository_dry_stats(str(tmp_path), [(0.9, u1, u2)])
    assert stats["sloc"] == 2
    assert stats["clone_pairs"] == 1

    # 7. cluster_clone_families
    u_a: Dict[str, Any] = {"file": None, "name": "a", "start": None, "end": None}
    u_b: Dict[str, Any] = {"file": None, "name": "b", "start": None, "end": None}
    families = cluster_clone_families([(0.95, u_a, u_b)], min_similarity_floor=0.8)
    assert len(families) == 1

def test_syntax_error_fallback_delegation_and_defensive_extract_source_code() -> None:
    """Verifies scanner fallback delegation on SyntaxError and defensive source code / HTML report bounds."""
    from pydoppelgangerhunt.fixer.patch import (  # pylint: disable=protected-access
        _build_whole_method_delegation,
    )
    from pydoppelgangerhunt.fixer.source import (  # pylint: disable=protected-access
        _scan_sig_line,
    )
    from pydoppelgangerhunt.reporters import extract_unit_source_code

    # 1. _scan_sig_line paren and colon detection
    pos, depth = _scan_sig_line("def f(x: int = 1) -> int: return x", 0)
    assert pos == 24
    assert depth == 0

    pos_m1, depth_m1 = _scan_sig_line("def f(", 0)
    assert pos_m1 == -1
    assert depth_m1 == 1

    pos_m2, depth_m2 = _scan_sig_line("    x: int = 1,", 1)
    assert pos_m2 == -1
    assert depth_m2 == 1

    pos_m3, depth_m3 = _scan_sig_line(") -> int: return x", 1)
    assert pos_m3 == 8
    assert depth_m3 == 0

    pos_c, depth_c = _scan_sig_line("def g():  # note: colon", 0)
    assert pos_c == 7
    assert depth_c == 0

    pos_bs, depth_bs = _scan_sig_line('def h(s: str = "\\\\"): pass', 0)
    assert pos_bs == 20
    assert depth_bs == 0

    # 2. _build_whole_method_delegation fallback on SyntaxError
    bad_src = "def add(x: int, y: int = 1) -> int: return x + y\nif {\n"
    unit = {"file": "mod.py", "name": "add", "start": 1, "end": 1}
    del_res = _build_whole_method_delegation(bad_src, unit, "", "_shared_add", "x, y=y")
    assert "def add(x: int, y: int = 1) -> int:\n" in del_res
    assert "return _shared_add(x, y=y)\n" in del_res
    assert "return x + y" not in del_res

    bad_multi = "def multi(\n    x: int,\n) -> int: return x + 1\nif {\n"
    unit_m = {"file": "mod.py", "name": "multi", "start": 1, "end": 3}
    del_m = _build_whole_method_delegation(bad_multi, unit_m, "", "_shared_multi", "x")
    assert ") -> int:\n" in del_m
    assert "return _shared_multi(x)\n" in del_m
    assert "return x + 1" not in del_m

    # 3. extract_unit_source_code with empty or missing files and None bounds/names
    u_none: Dict[str, Any] = {"file": "", "name": None, "start": 40, "end": None}
    lines_none = extract_unit_source_code(u_none)
    assert lines_none == ["# Source for unit lines 40-40\n"]

    u_missing: Dict[str, Any] = {"file": "nonexistent_file_xyz.py", "name": None, "start": 55, "end": None}
    lines_missing = extract_unit_source_code(u_missing)
    assert lines_missing == ["# Source for unit lines 55-55\n"]


def test_extract_unit_source_code_rejects_out_of_root_absolute_path(tmp_path: Path) -> None:
    """Verifies that extract_unit_source_code rejects absolute paths outside repo_root without falling back to CWD."""
    sub_root = tmp_path / "sub_repo"
    sub_root.mkdir()
    outside_file = tmp_path / "outside.py"
    outside_file.write_text("secret = 42\n", encoding="utf-8")

    inside_file = sub_root / "inside.py"
    inside_file.write_text("public = 1\n", encoding="utf-8")

    u_outside: Dict[str, Any] = {
        "file": str(outside_file),
        "name": "secret_var",
        "start": 1,
        "end": 1,
    }
    lines = extract_unit_source_code(u_outside, repo_root=str(sub_root))
    assert lines == ["# Source for secret_var lines 1-1\n"]
    assert "secret = 42" not in "".join(lines)

    u_inside: Dict[str, Any] = {
        "file": str(inside_file),
        "name": "public_var",
        "start": 1,
        "end": 1,
    }
    lines_in = extract_unit_source_code(u_inside, repo_root=str(sub_root))
    assert lines_in == ["public = 1\n"]


def test_extract_unit_source_code_relative_path_containment_in_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that relative paths are strictly resolved against repo_root and cannot escape to CWD."""
    repo = tmp_path / "target_repo"
    repo.mkdir()
    outside_file = tmp_path / "outside_secret.py"
    outside_file.write_text("SUPER_SECRET = 999\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)

    # Traversal attempting to escape repo
    u_traverse = {"file": "../outside_secret.py", "name": "secret", "start": 1, "end": 1}
    lines = extract_unit_source_code(u_traverse, repo_root=str(repo))
    assert lines == ["# Source for secret lines 1-1\n"]
    assert "SUPER_SECRET" not in "".join(lines)

    # Non-python extension rejection
    u_non_py = {"file": "config.ini", "name": "cfg", "start": 1, "end": 1}
    (repo / "config.ini").write_text("[section]\nkey=val\n", encoding="utf-8")
    lines_non_py = extract_unit_source_code(u_non_py, repo_root=str(repo))
    assert lines_non_py == ["# Source for cfg lines 1-1\n"]

    # 4. generate_html_report with family member None values
    fam: Dict[str, Any] = {
        "family_id": "CF-001",
        "member_count": 1,
        "avg_similarity": 0.9,
        "members": [{"file": None, "start": 10, "end": None, "name": None}],
        "medoid": None,
    }
    html = generate_html_report([], "target", 0.9, families=[fam])
    assert "CF-001" in html
    assert ":10-10</code> (member)" in html

def test_artifact_dirs_clustering_helper_and_defensive_scoring(tmp_path: Path) -> None:
    """Verifies artifact directory creation, clustering deduplication helper, and defensive scoring."""
    from pydoppelgangerhunt.cli import (  # pylint: disable=import-outside-toplevel
        _write_artifact_file,
        main as cli_main,
    )
    from pydoppelgangerhunt.clustering import (  # pylint: disable=import-outside-toplevel,protected-access
        _extract_unique_clusters,
    )
    from pydoppelgangerhunt.matcher import compute_priority_score  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.reporters import (  # pylint: disable=import-outside-toplevel
        emit_structured_report,
        format_markdown_summary,
    )

    # 1. _write_artifact_file creates nested missing parent directories
    nested_art = tmp_path / "nested" / "deep" / "summary.md"
    _write_artifact_file(str(nested_art), "# Title\n", "SUMMARY", verbose=False)
    assert nested_art.is_file()
    assert nested_art.read_text(encoding="utf-8") == "# Title\n"

    # 2. emit_structured_report creates nested missing parent directories
    nested_json = tmp_path / "build" / "reports" / "report.json"
    emit_structured_report({"test": True}, "JSON", str(nested_json))
    assert nested_json.is_file()
    assert '"test": true' in nested_json.read_text(encoding="utf-8")

    # 3. cli_main creates nested missing parent directories for --output
    py_file = tmp_path / "sample.py"
    py_file.write_text("def unique_one():\n    return 1\n", encoding="utf-8")
    nested_out = tmp_path / "out" / "cli" / "result.txt"
    code = cli_main([str(tmp_path), "--output", str(nested_out)])
    assert code == 0
    assert nested_out.is_file()
    assert "No structural code clones found" in nested_out.read_text(encoding="utf-8")

    # 4. _extract_unique_clusters dedupes and deterministically sorts clusters
    shared_c1 = {"node_b", "node_a"}
    shared_c2 = {"node_c"}
    c_map = {
        "node_a": shared_c1,
        "node_b": shared_c1,
        "node_c": shared_c2,
    }
    extracted = _extract_unique_clusters(c_map, ["node_a", "node_b", "node_c"])
    assert extracted == [["node_a", "node_b"], ["node_c"]]

    # 5. compute_priority_score defensive bounds on partial/missing unit keys
    u_partial1 = {"name": "partial1"}
    u_partial2 = {"name": "partial2"}
    score = compute_priority_score(0.95, u_partial1, u_partial2)
    assert score > 0.0
    assert isinstance(score, float)

    # 6. format_markdown_summary with empty stats and backticks / pipes in names
    empty_stats: Dict[str, Any] = {
        "package_sloc": {"pkg|sub`dir": 120},
    }
    md_summary = format_markdown_summary(empty_stats, target="target`pkg")
    assert "target'pkg" in md_summary
    assert "`target`pkg`" not in md_summary
    assert "pkg\\|sub'dir" in md_summary
    assert "Repository DRY Score" in md_summary


def test_extract_unit_source_code_symlink_parents_and_root_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that symlinked parent components and out-of-root files are rejected."""
    # 1. Symlinked parent directory when repo_root is provided
    repo = tmp_path / "repo"
    repo.mkdir()
    sub_dir = repo / "sym_parent"
    sub_dir.mkdir()
    target_file = sub_dir / "target.py"
    target_file.write_text("def foo():\n    pass\n", encoding="utf-8")

    orig_is_symlink = Path.is_symlink

    def mock_symlink(self: Path) -> bool:
        if self == sub_dir or self.resolve() == sub_dir.resolve():
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_symlink)
    u_sym_parent = {"file": "sym_parent/target.py", "start": 1, "end": 2, "name": "foo"}
    res_sym = extract_unit_source_code(u_sym_parent, repo_root=str(repo))
    assert res_sym == ["# Source for foo lines 1-2\n"]

    # 2. Symlinked parent directory when repo_root is omitted (None)
    monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)
    cwd_sym = Path.cwd().resolve() / "mock_link_dir"

    def mock_cwd_sym(self: Path) -> bool:
        if self == cwd_sym or self.resolve() == cwd_sym.resolve():
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_cwd_sym)
    u_cwd_sym = {"file": "mock_link_dir/secret.py", "start": 1, "end": 1, "name": "secret"}
    res_cwd_sym = extract_unit_source_code(u_cwd_sym, repo_root=None)
    assert res_cwd_sym == ["# Source for secret lines 1-1\n"]

    # 3. Clean execution without symlinks works normally
    monkeypatch.setattr(Path, "is_symlink", orig_is_symlink)
    u_clean = {"file": "sym_parent/target.py", "start": 1, "end": 2, "name": "foo"}
    res_clean = extract_unit_source_code(u_clean, repo_root=str(repo))
    assert res_clean == ["def foo():\n", "    pass\n"]

    # 4. Absolute path through a symlink alias resolving to root is rejected
    repo_alias = tmp_path / "repo_alias"
    file_via_alias = repo_alias / "sym_parent" / "target.py"

    def mock_alias_symlink(self: Path) -> bool:
        if self == repo_alias or self.resolve() == repo_alias.resolve():
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_alias_symlink)
    u_alias = {"file": str(file_via_alias), "start": 1, "end": 2, "name": "foo"}
    res_alias = extract_unit_source_code(u_alias, repo_root=str(repo))
    assert res_alias == ["# Source for foo lines 1-2\n"]


def test_extract_unit_source_code_rejects_global_tempdir_when_repo_root_omitted(tmp_path: Path) -> None:
    """Verifies that when repo_root is None, files in the system tempdir are rejected."""
    secret_file = tmp_path / "secret.py"
    secret_file.write_text("SECRET_KEY = 'secret'\n", encoding="utf-8")
    u_secret = {"file": str(secret_file), "start": 1, "end": 1, "name": "secret"}
    # When repo_root is omitted, tmp_path (outside CWD) must be rejected
    res = extract_unit_source_code(u_secret, repo_root=None)
    assert res == ["# Source for secret lines 1-1\n"]


def test_extract_unit_source_code_uppercase_notebook_and_case_insensitive_cell_anchor(tmp_path: Path) -> None:
    """Verifies that extract_unit_source_code, parser, and config handle uppercase notebooks case-insensitively."""
    from pydoppelgangerhunt.config import find_python_files  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.metrics import compute_repository_dry_stats  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.parser import harvest_file_units  # pylint: disable=import-outside-toplevel

    nb_file = tmp_path / "ANALYSIS.IPYNB"
    nb_content = {
        "cells": [
            {
                "cell_type": "code",
                "source": ["def calculate_total():\n", "    val = 42\n", "    return val\n"],
            }
        ]
    }
    nb_file.write_text(json.dumps(nb_content), encoding="utf-8")

    # 1. extract_unit_source_code extracts code cell lines, not raw JSON
    unit = {
        "file": "ANALYSIS.IPYNB#cell_1",
        "start": 1,
        "end": 3,
        "name": "calculate_total",
    }
    lines = extract_unit_source_code(unit, repo_root=str(tmp_path))
    assert lines == ["def calculate_total():\n", "    val = 42\n", "    return val\n"]

    # 2. Case-insensitive #CELL_1 anchor
    unit_upper_anchor = {
        "file": "ANALYSIS.IPYNB#CELL_1",
        "start": 1,
        "end": 3,
        "name": "calculate_total",
    }
    lines_upper = extract_unit_source_code(unit_upper_anchor, repo_root=str(tmp_path))
    assert lines_upper == ["def calculate_total():\n", "    val = 42\n", "    return val\n"]

    # 3. find_python_files discovers uppercase .IPYNB
    discovered = find_python_files(str(tmp_path), include_notebooks=True)
    assert any(p.name == "ANALYSIS.IPYNB" for p in discovered)

    # 4. harvest_file_units harvests AST units from uppercase .IPYNB
    harvested = harvest_file_units(str(nb_file), repo_root=str(tmp_path), min_lines=1, min_tokens=1)
    assert len(harvested) >= 1
    assert any("calculate_total" in (u.get("name") or "") for u in harvested)

    # 5. compute_repository_dry_stats counts SLOC for uppercase .IPYNB
    stats = compute_repository_dry_stats(str(tmp_path), clones=[], include_notebooks=True)
    assert stats["sloc"] >= 3


def test_extract_unit_source_code_notebook_with_literal_hash_in_filename(tmp_path: Path) -> None:
    """Verifies that extract_unit_source_code distinguishes literal hashes in filenames from cell anchors."""
    from pydoppelgangerhunt.reporters import extract_unit_source_code  # pylint: disable=import-outside-toplevel

    nb_file = tmp_path / "report#cellular.ipynb"
    nb_content = {
        "cells": [
            {
                "cell_type": "code",
                "source": ["def run_cell_one():\n", "    return 1\n"],
            },
            {
                "cell_type": "code",
                "source": ["def run_cell_two():\n", "    return 2\n"],
            },
        ]
    }
    nb_file.write_text(json.dumps(nb_content), encoding="utf-8")

    # 1. Unanchored notebook fails closed instead of leaking raw nbformat JSON lines
    unit_whole = {
        "file": "report#cellular.ipynb",
        "start": 1,
        "end": 2,
    }
    whole_lines = extract_unit_source_code(unit_whole, repo_root=str(tmp_path))
    assert whole_lines == []

    # 2. File with valid cell anchor extracts code from that specific cell
    unit_cell1 = {
        "file": "report#cellular.ipynb#cell_1",
        "start": 1,
        "end": 2,
        "name": "run_cell_one",
    }
    lines_cell1 = extract_unit_source_code(unit_cell1, repo_root=str(tmp_path))
    assert lines_cell1 == ["def run_cell_one():\n", "    return 1\n"]

    unit_cell2 = {
        "file": "report#cellular.ipynb#cell_2",
        "start": 1,
        "end": 2,
        "name": "run_cell_two",
    }
    lines_cell2 = extract_unit_source_code(unit_cell2, repo_root=str(tmp_path))
    assert lines_cell2 == ["def run_cell_two():\n", "    return 2\n"]

    # 3. Unanchored notebook with .ipynb# fragment in basename also fails closed without leaking JSON
    nb_cell_file = tmp_path / "report.ipynb#cellular.ipynb"
    nb_cell_file.write_text(json.dumps(nb_content), encoding="utf-8")
    unit_literal_cell = {
        "file": "report.ipynb#cellular.ipynb",
        "start": 1,
        "end": 2,
    }
    literal_lines = extract_unit_source_code(unit_literal_cell, repo_root=str(tmp_path))
    assert literal_lines == []


def test_extract_unit_source_code_source_lines_is_sliced_flag_and_source_text() -> None:
    """Verifies that source_lines_is_sliced flag explicitly overrides the length heuristic,
    and in-memory source_text is used when source_lines is not provided."""
    # 1. When source_lines_is_sliced is False, slice full-file line list even if count matches
    whole_file_lines = ["line 1\n", "line 2\n", "line 3\n"]
    # Unit whose span happens to equal len(whole_file_lines): start=2, end=4 (span=3)
    unit_full_file = {
        "start": 2,
        "end": 3,
        "source_lines": whole_file_lines,
        "source_lines_is_sliced": False,
    }
    extracted = extract_unit_source_code(unit_full_file)
    assert extracted == ["line 2\n", "line 3\n"]

    # 2. When source_lines_is_sliced is True, return source_lines as-is
    unit_sliced = {
        "start": 10,
        "end": 20,
        "source_lines": ["part a\n", "part b\n"],
        "source_lines_is_sliced": True,
    }
    extracted_sliced = extract_unit_source_code(unit_sliced)
    assert extracted_sliced == ["part a\n", "part b\n"]

    # 3. In-memory source_text fallback when source_lines is None
    unit_source_text = {
        "start": 2,
        "end": 3,
        "source_text": "line 1\nline 2\nline 3\nline 4\n",
    }
    extracted_text = extract_unit_source_code(unit_source_text)
    assert extracted_text == ["line 2\n", "line 3\n"]

    # 4. In-memory source_text whose line count matches (end - start + 1) is not treated as sliced
    unit_matching_len_source_text = {
        "start": 2,
        "end": 3,
        "source_text": "line 1\nline 2\n",
    }
    extracted_match = extract_unit_source_code(unit_matching_len_source_text)
    assert extracted_match == ["line 2\n"]


def test_extract_unit_source_code_end_coord_resolution() -> None:
    """Verifies that extract_unit_source_code slices using resolved e_d."""
    lines = [f"line {i}\n" for i in range(1, 10)]
    unit = {
        "start": "3:0",
        "end": "5:10",
        "source_lines": lines,
        "source_lines_is_sliced": False,
    }
    extracted = extract_unit_source_code(unit)
    assert extracted == ["line 3\n", "line 4\n", "line 5\n"]


def test_reports_with_colon_formatted_line_coordinates(tmp_path: Path) -> None:
    """Verifies that reporters handle colon-formatted line coordinates safely."""
    f1 = tmp_path / "foo.py"
    f1.write_text("def a():\n    pass\n", encoding="utf-8")
    f2 = tmp_path / "bar.py"
    f2.write_text("def b():\n    pass\n", encoding="utf-8")

    u1 = {
        "name": "a",
        "file": str(f1),
        "start": "1:0",
        "end": "2:4",
        "kind": "function",
        "token_count": 10,
    }
    u2 = {
        "name": "b",
        "file": str(f2),
        "start": "1:0",
        "end": "2:4",
        "kind": "function",
        "token_count": 10,
    }
    clones = [(0.95, u1, u2)]

    # 1. SARIF report
    sarif = format_sarif_report(clones, target=str(tmp_path), threshold=0.8)
    res = sarif["runs"][0]["results"][0]
    assert res["locations"][0]["physicalLocation"]["region"]["startLine"] == 1
    assert res["locations"][0]["physicalLocation"]["region"]["endLine"] == 2

    # 2. GitHub annotations
    ann = format_github_annotations(clones)
    assert len(ann) == 2
    assert "line=1,endLine=2" in ann[0]

    # 3. JSON report
    fam = {
        "family_id": "CF-001",
        "member_count": 2,
        "unique_files": [str(f1), str(f2)],
        "avg_similarity": 0.95,
        "max_similarity": 0.95,
        "total_lines": 4,
        "medoid": u1,
        "members": [u1, u2],
    }
    json_rep = format_json_report(clones, target=str(tmp_path), threshold=0.8, families=[fam])
    assert json_rep["clones"][0]["unit_a"]["start"] == 1
    assert json_rep["clones"][0]["unit_a"]["end"] == 2
    assert json_rep["families"][0]["medoid"]["start"] == 1
    assert json_rep["families"][0]["members"][0]["start"] == 1

    # 4. Clone diff
    diff_txt = generate_clone_diff(u1, u2, repo_root=str(tmp_path))
    assert "1-2" in diff_txt

    # 5. HTML report
    html_rep = generate_html_report(clones, target=str(tmp_path), threshold=0.8, families=[fam])
    assert "1-2" in html_rep


@pytest.mark.parametrize("target_kind", ["suggestion", "html", "cache_resolve"])
def test_reporters_memory_error_propagates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_kind: str,
) -> None:
    """Verifies MemoryError is never swallowed as a per-pair diagnostic in reporters."""
    from pydoppelgangerhunt.reporters import (
        resolve_cached_unit_source_and_tree,
        synthesize_refactoring_suggestion,
    )

    f1 = tmp_path / "mem1.py"
    f1.write_text("def a(x):\n    return x + 1\n\ndef b(x):\n    return x + 1\n", encoding="utf-8")
    u1 = {"name": "a", "file": str(f1), "start": 1, "end": 2, "kind": "function"}
    u2 = {"name": "b", "file": str(f1), "start": 4, "end": 5, "kind": "function"}

    def _raise_mem(*_args: Any, **_kwargs: Any) -> Any:
        raise MemoryError("synthetic OOM")

    if target_kind == "suggestion":
        monkeypatch.setattr("pydoppelgangerhunt.fixer.synthesis.synthesize_shared_helper_code", _raise_mem)
        with pytest.raises(MemoryError, match="synthetic OOM"):
            synthesize_refactoring_suggestion(u1, u2, repo_root=str(tmp_path))
    elif target_kind == "html":
        monkeypatch.setattr("pydoppelgangerhunt.reporters.synthesize_refactoring_suggestion", _raise_mem)
        with pytest.raises(MemoryError, match="synthetic OOM"):
            generate_html_report([(0.99, u1, u2)], str(tmp_path), 0.9, repo_root=str(tmp_path))
    else:
        monkeypatch.setattr("pydoppelgangerhunt.fixer._df_cache._get_or_parse_tree", _raise_mem)
        with pytest.raises(MemoryError, match="synthetic OOM"):
            resolve_cached_unit_source_and_tree(u1, repo_root=str(tmp_path))


@pytest.mark.parametrize(
    ("exc_factory", "expected_reason"),
    [
        pytest.param(lambda: SyntaxError("bad token"), "unparseable or invalid syntax", id="syntax_error"),
        pytest.param(lambda: OSError("disk error"), "source file read or decode failure", id="os_error"),
        pytest.param(lambda: RecursionError("deep ast"), "pathological ast", id="recursion_error"),
    ],
)
def test_synthesize_refactoring_suggestion_classifies_specific_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: Any,
    expected_reason: str,
) -> None:
    """Verifies suggestion synthesis reports accurate failure reasons for SyntaxError, OSError, and RecursionError."""
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    f1 = tmp_path / "err_mod.py"
    f1.write_text("def a(x):\n    return x + 1\n\ndef b(x):\n    return x + 1\n", encoding="utf-8")
    u1 = {"name": "a", "file": str(f1), "start": 1, "end": 2, "kind": "function"}
    u2 = {"name": "b", "file": str(f1), "start": 4, "end": 5, "kind": "function"}

    def _boom(*_args: Any, **_kwargs: Any) -> str:
        raise exc_factory()

    monkeypatch.setattr("pydoppelgangerhunt.fixer.synthesis.synthesize_shared_helper_code", _boom)
    sug = synthesize_refactoring_suggestion(u1, u2, repo_root=str(tmp_path))
    assert expected_reason in sug


def test_html_report_card_fallback_preserves_real_line_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies per-pair HTML rendering fallback preserves real start/end bounds instead of collapsing to 1-1."""
    f1 = tmp_path / "bounds1.py"
    f2 = tmp_path / "bounds2.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("y = 1\n", encoding="utf-8")
    u1 = {"name": "alpha", "file": str(f1), "start": 12, "end": 20, "kind": "function"}
    u2 = {"name": "beta", "file": str(f2), "start": 35, "end": 44, "kind": "function"}

    def _boom(*_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("card failure")

    monkeypatch.setattr("pydoppelgangerhunt.reporters.generate_clone_diff", _boom)
    html_out = generate_html_report(
        [(0.95, u1, u2)], str(tmp_path), 0.9, repo_root=str(tmp_path)
    )
    assert "Diagnostic: pair rendering failed" in html_out
    assert "12-20" in html_out
    assert "35-44" in html_out


def test_public_exports_and_pathlike_unit_schema_contract(tmp_path: Path) -> None:
    """Verifies _PHYSICAL_LINE_RE emits DeprecationWarning, fixer.__all__ is public-only, and validate_unit_schema accepts str PathLike."""
    import warnings
    import pydoppelgangerhunt as pkg
    import pydoppelgangerhunt.fixer as fixer_pkg
    from pydoppelgangerhunt.fixer.source import validate_unit_schema

    assert "is_subroutine_unit" in fixer_pkg.__all__
    assert "_PHYSICAL_LINE_RE" not in pkg.__all__
    assert not [name for name in fixer_pkg.__all__ if name.startswith("_")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        regex_val = getattr(pkg, "_PHYSICAL_LINE_RE")
    assert regex_val.pattern
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)

    class _StrPathLike:
        def __fspath__(self) -> str:
            return str(tmp_path / "mod.py")

    class _BytesPathLike:
        def __fspath__(self) -> bytes:
            return b"mod.py"

    validate_unit_schema({"file": _StrPathLike(), "start": 1, "end": 2})
    with pytest.raises(ValueError, match="Expected str or str PathLike"):
        validate_unit_schema({"file": _BytesPathLike(), "start": 1, "end": 2})


def test_whitespace_source_text_falls_back_cleanly_in_reporters(tmp_path: Path) -> None:
    """Verifies whitespace-only source_text falls back to file_source/disk and rejects all-whitespace sources."""
    from pydoppelgangerhunt.reporters import (
        resolve_cached_unit_source_and_tree,
        synthesize_refactoring_suggestion,
    )

    real_src = (
        "def compute_a(x):\n"
        "    total = x + 1\n"
        "    return total * 2\n"
    )
    f1 = tmp_path / "mod_a.py"
    f2 = tmp_path / "mod_b.py"
    f1.write_text(real_src, encoding="utf-8")
    f2.write_text(
        "def compute_b(x):\n"
        "    total = x + 1\n"
        "    return total * 2\n",
        encoding="utf-8",
    )

    u_file_src = {
        "name": "compute_a",
        "file": str(tmp_path / "virtual.py"),
        "start": 1,
        "end": 3,
        "kind": "function",
        "source_text": "   \n\t  ",
        "file_source": real_src,
    }
    resolved_src, resolved_tree = resolve_cached_unit_source_and_tree(
        u_file_src, repo_root=str(tmp_path)
    )
    assert resolved_src == real_src
    assert resolved_tree is not None

    u_disk_1 = {
        "name": "compute_a",
        "file": str(f1),
        "start": 1,
        "end": 3,
        "kind": "function",
        "source_text": "   \n\t  ",
    }
    u_disk_2 = {
        "name": "compute_b",
        "file": str(f2),
        "start": 1,
        "end": 3,
        "kind": "function",
        "source_text": " \n ",
    }
    disk_src, disk_tree = resolve_cached_unit_source_and_tree(
        u_disk_1, repo_root=str(tmp_path)
    )
    assert disk_src == real_src
    assert disk_tree is not None

    suggestion = synthesize_refactoring_suggestion(
        u_disk_1, u_disk_2, repo_root=str(tmp_path)
    )
    assert "def _shared_compute(" in suggestion

    html_out = generate_html_report(
        [(0.95, u_disk_1, u_disk_2)], str(tmp_path), 0.9, repo_root=str(tmp_path)
    )
    assert "def compute_a" in html_out
    assert "def compute_b" in html_out

    u_all_whitespace = {
        "name": "empty",
        "file": str(tmp_path / "missing.py"),
        "start": 1,
        "end": 1,
        "kind": "function",
        "source_text": "   \n\t  ",
        "file_source": "   \n  ",
    }
    assert resolve_cached_unit_source_and_tree(
        u_all_whitespace, repo_root=str(tmp_path)
    ) == (None, None)


@pytest.mark.parametrize(
    ("unit_in", "eff_src", "expected_source_text", "expected_source_lines"),
    [
        pytest.param(
            {"start": 1, "end": 1, "source_text": "   \n\t"},
            "x = 1\n",
            "x = 1\n",
            None,
            id="whitespace_source_text_gets_attached",
        ),
        pytest.param(
            {"start": 1, "end": 1, "source_lines": []},
            "x = 1\n",
            "x = 1\n",
            [],
            id="empty_source_lines_list_gets_attached",
        ),
        pytest.param(
            {"start": 1, "end": 1, "source_lines": None, "source_text": ""},
            "x = 1\n",
            "x = 1\n",
            None,
            id="none_source_lines_and_empty_text_gets_attached",
        ),
        pytest.param(
            {"start": 1, "end": 1},
            "   \n",
            None,
            None,
            id="control_blank_effective_source_not_attached",
        ),
        pytest.param(
            {"start": 1, "end": 1, "source_text": "y = 2\n"},
            "x = 1\n",
            "y = 2\n",
            None,
            id="control_non_empty_source_text_preserved",
        ),
        pytest.param(
            {"start": 1, "end": 1, "source_lines": ["y = 2\n"]},
            "x = 1\n",
            None,
            ["y = 2\n"],
            id="control_non_empty_source_lines_prevents_overwriting",
        ),
    ],
)
def test_with_unit_source_text_handles_empty_and_populated_fields(
    unit_in: dict[str, Any],
    eff_src: str,
    expected_source_text: Any,
    expected_source_lines: Any,
) -> None:
    """Verifies with_unit_source_text attaches eff_src only when both unit source_text and source_lines are unset or empty."""
    from pydoppelgangerhunt.reporters import _prepare_effective_suggestion_unit
    from pydoppelgangerhunt.source_lines import with_unit_source_text

    res = with_unit_source_text(unit_in, eff_src)
    assert res.get("source_text") == expected_source_text
    if "source_lines" in unit_in:
        assert res.get("source_lines") == expected_source_lines

    rep_res = _prepare_effective_suggestion_unit(
        unit_in, repo_root=None, source_text=eff_src, tree=None
    )
    expected_rep_unit = with_unit_source_text(
        unit_in, eff_src, buffer_format="python"
    )
    assert rep_res.unit == expected_rep_unit
    assert rep_res.unit is not unit_in


@pytest.mark.parametrize(
    (
        "src1",
        "src2",
        "unit_kind",
        "expected_present",
        "expected_absent",
    ),
    [
        pytest.param(
            "class A:\n    def f(self, items):\n        res = [self.a + x for x in items]\n        return res\n",
            "class B:\n    def g(self, items):\n        return [self.b + x for x in items]\n",
            "comprehension",
            ("mismatched attribute access",),
            ("output arity mismatch",),
            id="whole_line_comprehension_reports_attr_mismatch_instead_of_output_arity",
        ),
        pytest.param(
            "class A:\n    def f(self, x):\n        res = self.a + self.scale(x)\n        return res\n",
            "class B:\n    def g(self, x):\n        return self.b + self.scale(x)\n",
            "complex_expr",
            ("mismatched attribute access",),
            ("output arity mismatch",),
            id="whole_line_complex_expr_reports_attr_mismatch_instead_of_output_arity",
        ),
        pytest.param(
            "class A:\n    def f(self, out, items, z):\n        out[self.k] = [x + z for x in items]\n        return out\n",
            "class B:\n    def g(self, items):\n        return [y + 1 for y in items]\n",
            "comprehension",
            ("skipped as structurally incompatible",),
            ("output arity mismatch", "mismatched attribute access"),
            id="whole_line_comprehension_prunes_lhs_attr_and_drops_output_arity",
        ),
        pytest.param(
            "class A:\n    def f(self, items):\n        res = [self.a + x for x in items]\n        return res\n",
            "class B:\n    def g(self, items):\n        return [self.b + x for x in items]\n",
            "function",
            ("output arity mismatch",),
            (),
            id="control_function_unit_keeps_output_arity_mismatch",
        ),
        pytest.param(
            "class A:\n    def f(self, items):\n        res = [self.a + x for x in items]\n        return res\n",
            "class B:\n    def g(self, items):\n        _unused = [self.a + x for x in items]\n",
            "compound_block",
            ("output arity mismatch",),
            (),
            id="control_compound_block_unit_keeps_output_arity_mismatch",
        ),
    ],
)
def test_expression_pair_ignores_superseded_output_arity_skip_reason(
    src1: str,
    src2: str,
    unit_kind: str,
    expected_present: tuple[str, ...],
    expected_absent: tuple[str, ...],
) -> None:
    """Verifies expression pairs drop pre-pruning output arity skip reasons when LHS outputs are pruned."""
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    start1, end1 = (2, 4) if unit_kind == "function" else (3, 3)
    start2, end2 = (2, 3) if unit_kind == "function" else (3, 3)
    u1: dict[str, Any] = {
        "name": f"f:{unit_kind}",
        "kind": unit_kind,
        "start": start1,
        "end": end1,
        "source_text": src1,
        "enclosing_class": "A",
        "receiver_param": "self",
        "receiver_kind": "instance",
        "outputs": ["res"],
    }
    u2: dict[str, Any] = {
        "name": f"g:{unit_kind}",
        "kind": unit_kind,
        "start": start2,
        "end": end2,
        "source_text": src2,
        "enclosing_class": "B",
        "receiver_param": "self",
        "receiver_kind": "instance",
        "outputs": [],
    }
    sug = synthesize_refactoring_suggestion(u1, u2)
    assert "skipped as structurally incompatible" in sug
    for needle in expected_present:
        assert needle in sug, sug
    for forbidden in expected_absent:
        assert forbidden not in sug, sug


@pytest.mark.parametrize(
    (
        "src1",
        "src2",
        "unit_kind",
        "line_no",
        "start_col",
        "end_col",
        "expect_calls",
        "expected_phrase",
    ),
    [
        pytest.param(
            "def f1(items):\n    total = 0\n    res = [(total := x) for x in items]\n    return res, total\n",
            "def f2(items):\n    total = 0\n    res = [(total := y) for y in items]\n    return res, total\n",
            "comprehension",
            3,
            10,
            39,
            0,
            "severed closure cell",
            id="unsafe_comprehension_skips_redundant_helper_synthesis",
        ),
        pytest.param(
            "def f1(x):\n    return (x + 1)\n",
            "def f2(x):\n    return (x + 1)\n",
            "complex_expr",
            2,
            99,
            120,
            0,
            "invalid unit columns",
            id="invalid_col_complex_expr_skips_redundant_helper_synthesis",
        ),
        pytest.param(
            "def f1(items):\n    return [x + 1 for x in items]\n",
            "def f2(items):\n    return [y + 1 for y in items]\n",
            "comprehension",
            2,
            11,
            33,
            1,
            "Extract duplicated logic",
            id="control_safe_comprehension_runs_helper_synthesis",
        ),
    ],
)
def test_synthesize_refactoring_suggestion_skips_synthesis_on_safety_skip_reasons(
    monkeypatch: pytest.MonkeyPatch,
    src1: str,
    src2: str,
    unit_kind: str,
    line_no: int,
    start_col: int,
    end_col: int,
    expect_calls: int,
    expected_phrase: str,
) -> None:
    """Verifies unsafe expression pairs bypass redundant synthesize_shared_helper_code calls."""
    from pydoppelgangerhunt.fixer import synthesis as synth_mod
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    call_count = 0
    real_synth = synth_mod.synthesize_shared_helper_code

    def _counting_synth(*args: Any, **kwargs: Any) -> str:
        nonlocal call_count
        call_count += 1
        return real_synth(*args, **kwargs)

    monkeypatch.setattr(synth_mod, "synthesize_shared_helper_code", _counting_synth)

    u1: dict[str, Any] = {
        "name": f"f1:{unit_kind}",
        "kind": unit_kind,
        "start": line_no,
        "end": line_no,
        "start_col": start_col,
        "end_col": end_col,
        "source_text": src1,
    }
    u2: dict[str, Any] = {
        "name": f"f2:{unit_kind}",
        "kind": unit_kind,
        "start": line_no,
        "end": line_no,
        "start_col": start_col,
        "end_col": end_col,
        "source_text": src2,
    }
    sug = synthesize_refactoring_suggestion(
        u1,
        u2,
        closure_strictness="strict",
    )
    assert call_count == expect_calls, sug
    assert expected_phrase in sug, sug


@pytest.mark.parametrize(
    (
        "kind1",
        "kind2",
        "bad_cols_on_u1",
        "expect_synth_calls",
        "expect_output_calls",
        "expected_phrases",
    ),
    [
        pytest.param(
            "complex_expr",
            "compound_block",
            False,
            0,
            0,
            ("skipped as structurally incompatible", "mismatched expression kinds"),
            id="expr_vs_stmt_skips_synthesis_and_output_pairing",
        ),
        pytest.param(
            "compound_block",
            "comprehension",
            False,
            0,
            0,
            ("skipped as structurally incompatible", "mismatched expression kinds"),
            id="stmt_vs_comprehension_skips_synthesis_and_output_pairing",
        ),
        pytest.param(
            "complex_expr",
            "compound_block",
            True,
            0,
            0,
            ("rejected as unsafe", "invalid unit columns", "mismatched expression kinds"),
            id="expr_vs_stmt_preserves_safety_hazard_diagnostics",
        ),
        pytest.param(
            "comprehension",
            "complex_expr",
            False,
            1,
            1,
            ("Extract duplicated logic",),
            id="control_comprehension_and_complex_expr_align_and_synthesize",
        ),
        pytest.param(
            "complex_expr",
            "comprehension",
            False,
            1,
            1,
            ("Extract duplicated logic",),
            id="control_complex_expr_and_comprehension_align_and_synthesize",
        ),
        pytest.param(
            "complex_expr",
            None,
            False,
            1,
            1,
            ("Extract duplicated logic",),
            id="control_missing_partner_kind_aligns_and_synthesizes",
        ),
    ],
)
def test_synthesize_refactoring_suggestion_short_circuits_mismatched_expr_kinds(
    monkeypatch: pytest.MonkeyPatch,
    kind1: str,
    kind2: str | None,
    bad_cols_on_u1: bool,
    expect_synth_calls: int,
    expect_output_calls: int,
    expected_phrases: tuple[str, ...],
) -> None:
    """Verifies synthesize_refactoring_suggestion short-circuits on _align_pair_expr_kinds conflict."""
    from pydoppelgangerhunt.fixer import dataflow as df_mod
    from pydoppelgangerhunt.fixer import synthesis as synth_mod
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    synth_calls = 0
    output_calls = 0
    real_synth = synth_mod.synthesize_shared_helper_code
    real_resolve = df_mod.resolve_clone_pair_outputs

    def _spy_synth(*args: Any, **kwargs: Any) -> str:
        nonlocal synth_calls
        synth_calls += 1
        return real_synth(*args, **kwargs)

    def _spy_resolve(*args: Any, **kwargs: Any) -> Any:
        nonlocal output_calls
        output_calls += 1
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(synth_mod, "synthesize_shared_helper_code", _spy_synth)
    monkeypatch.setattr(df_mod, "resolve_clone_pair_outputs", _spy_resolve)

    src1 = "def f1(items):\n    y = [i + 1 for i in items]\n    return y\n"
    src2 = "def f2(items):\n    y = [i + 1 for i in items]\n    return y\n"
    expr_start = src1.splitlines()[1].index("[")
    expr_end = src1.splitlines()[1].index("]") + 1
    u1: dict[str, Any] = {
        "name": "f1:u",
        "kind": kind1,
        "start": 2,
        "end": 2,
        "source_text": src1,
    }
    if bad_cols_on_u1:
        u1["start_col"] = 99
        u1["end_col"] = 120
    elif kind1 in ("complex_expr", "comprehension"):
        u1["start_col"] = expr_start
        u1["end_col"] = expr_end

    u2: dict[str, Any] = {
        "name": "f2:u",
        "start": 2,
        "end": 2,
        "source_text": src2,
    }
    if kind2 is not None:
        u2["kind"] = kind2
    if kind2 in ("complex_expr", "comprehension") or kind2 is None:
        u2["start_col"] = expr_start
        u2["end_col"] = expr_end

    sug = synthesize_refactoring_suggestion(u1, u2, closure_strictness="strict")
    assert synth_calls == expect_synth_calls, sug
    assert output_calls == expect_output_calls, sug
    for phrase in expected_phrases:
        assert phrase in sug, sug


@pytest.mark.parametrize(
    ("src1", "range1", "src2", "range2", "expect_rejected"),
    [
        pytest.param(
            "def f1(x):\n    if x < 0:\n        return 0\n    y = x * 2\n    return y\n",
            (2, 4),
            "def f2(x):\n    if x < 0:\n        return 0\n    y = x * 2\n    return y\n",
            (2, 4),
            True,
            id="nonterminal_early_return_before_fallthrough_assignment",
        ),
        pytest.param(
            "def f1(x):\n    if x < 0:\n        return 0\n    return x * 2\n",
            (2, 3),
            "def f2(x):\n    if x < 0:\n        return 0\n    return x * 2\n",
            (2, 3),
            True,
            id="standalone_conditional_if_return_block",
        ),
        pytest.param(
            "def f1(x):\n    if x < 0:\n        return 0\n    return x * 2\n",
            (2, 4),
            "def f2(x):\n    if x < 0:\n        return 0\n    y = x * 2\n    return y\n",
            (2, 4),
            True,
            id="asymmetric_one_terminal_one_nonterminal_return",
        ),
        pytest.param(
            "def f1(x):\n    if x < 0:\n        return 0\n    return x * 2\n",
            (2, 4),
            "def f2(x):\n    if x < 0:\n        return 0\n    return x * 2\n",
            (2, 4),
            False,
            id="control_unconditional_terminal_return_on_both_units",
        ),
    ],
)
def test_synthesize_refactoring_suggestion_rejects_nonterminal_embedded_return(
    src1: str,
    range1: tuple[int, int],
    src2: str,
    range2: tuple[int, int],
    expect_rejected: bool,
) -> None:
    """Verifies synthesize_refactoring_suggestion rejects non-terminal embedded returns as unsafe while allowing unconditional terminal returns."""
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    lines1 = src1.splitlines(keepends=True)
    lines2 = src2.splitlines(keepends=True)
    u1: dict[str, Any] = {
        "name": "f1:blk",
        "file": "early_ret.py",
        "start": range1[0],
        "end": range1[1],
        "kind": "compound_block",
        "source_text": src1,
        "source_code": "".join(lines1[range1[0] - 1 : range1[1]]),
    }
    u2: dict[str, Any] = {
        "name": "f2:blk",
        "file": "early_ret.py",
        "start": range2[0],
        "end": range2[1],
        "kind": "compound_block",
        "source_text": src2,
        "source_code": "".join(lines2[range2[0] - 1 : range2[1]]),
    }
    sug = synthesize_refactoring_suggestion(u1, u2)
    if expect_rejected:
        assert "rejected as unsafe" in sug, sug
        assert "embedded return" in sug, sug
        assert "def _shared_" not in sug, sug
    else:
        assert "def _shared_" in sug, sug
        assert "rejected as unsafe" not in sug, sug


@pytest.mark.parametrize(
    ("cand_lines", "expect_terminal"),
    [
        pytest.param(
            ["    y = x + 1\n", "    return (\n", "        y * 2\n", "    )\n"],
            True,
            id="multiline_parenthesized_return",
        ),
        pytest.param(
            ["    data = await fetch(x)\n", "    return data\n"],
            True,
            id="async_await_followed_by_return",
        ),
        pytest.param(
            ["    if x < 0:\n", "        return 0\n"],
            False,
            id="conditional_return_inside_if",
        ),
        pytest.param(
            ['    """\n', "    return 1\n", '    """\n'],
            False,
            id="triple_quoted_string_containing_return_text",
        ),
        pytest.param(
            ["# Unable to read missing.py\n"],
            False,
            id="placeholder_comment_only",
        ),
    ],
)
def test_lines_end_with_unconditional_return_cases(
    cand_lines: list[str],
    expect_terminal: bool,
) -> None:
    """Verifies AST-based unconditional terminal return detection handles multiline, async, conditional, and string-literal edge cases."""
    from pydoppelgangerhunt.fixer.source import lines_end_with_unconditional_return

    assert lines_end_with_unconditional_return(cand_lines) is expect_terminal


@pytest.mark.parametrize(
    ("unit_kind", "u1_exists", "u2_exists", "u2_extra", "expect_helper"),
    [
        pytest.param(
            "function",
            True,
            False,
            {},
            True,
            id="whole_function_real_u1_missing_u2_synthesizes_preview",
        ),
        pytest.param(
            "function",
            False,
            True,
            {},
            False,
            id="control_missing_u1_rejected",
        ),
        pytest.param(
            "compound_block",
            True,
            False,
            {},
            False,
            id="control_subroutine_missing_u2_rejected",
        ),
        pytest.param(
            "function",
            True,
            False,
            {"start": 50, "end": 60, "source_text": "x = 1\n"},
            False,
            id="control_explicit_source_text2_placeholder_rejected",
        ),
    ],
)
def test_synthesize_refactoring_suggestion_missing_u2_preview_parity(
    tmp_path: Path,
    unit_kind: str,
    u1_exists: bool,
    u2_exists: bool,
    u2_extra: dict[str, Any],
    expect_helper: bool,
) -> None:
    """Verifies synthesize_refactoring_suggestion matches preview-only synthesis for missing u2 on whole functions while rejecting unsafe placeholders."""
    from pydoppelgangerhunt.fixer import clear_dataflow_cache
    from pydoppelgangerhunt.fixer.synthesis import synthesize_shared_helper_code
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    if unit_kind == "function":
        src = "def compute_a(x):\n    y = x + 1\n    return y * 2\n"
        start_ln, end_ln = 1, 3
    else:
        src = (
            "def compute_a(x):\n"
            "    if x > 0:\n"
            "        y = x + 1\n"
            "        z = y * 2\n"
            "    return z\n"
        )
        start_ln, end_ln = 2, 4

    f1 = tmp_path / "present_a.py"
    f2 = tmp_path / "present_b.py"
    if u1_exists:
        f1.write_text(src, encoding="utf-8")
    if u2_exists:
        f2.write_text(src.replace("compute_a", "compute_b"), encoding="utf-8")

    u1: dict[str, Any] = {
        "name": "compute_a",
        "file": str(f1),
        "start": start_ln,
        "end": end_ln,
        "kind": unit_kind,
    }
    u2: dict[str, Any] = {
        "name": "compute_b",
        "file": str(f2),
        "start": start_ln,
        "end": end_ln,
        "kind": unit_kind,
        **u2_extra,
    }
    explicit_src2 = u2_extra.get("source_text")
    clear_dataflow_cache()
    sug = synthesize_refactoring_suggestion(
        u1, u2, repo_root=str(tmp_path), source_text2=explicit_src2
    )
    helper = synthesize_shared_helper_code(
        u1, u2, repo_root=str(tmp_path), source_text2=explicit_src2
    )
    if expect_helper:
        assert "def _shared_" in sug, sug
        assert "def _shared_" in helper, helper
        assert "rejected as unsafe" not in sug, sug
    else:
        assert "def _shared_" not in sug, sug
        assert helper == "", helper


def test_copy_scope_dict_preserves_namedtuple_and_rejection_context_isolates_caller_scopes() -> None:
    """Verifies _copy_scope_dict preserves NamedTuple subclasses and _resolve_rejection_scope_context avoids mutating caller scopes."""
    from typing import NamedTuple
    from pydoppelgangerhunt.fixer.source import _copy_scope_dict
    from pydoppelgangerhunt.reporters import _resolve_rejection_scope_context

    class _SampleMeta(NamedTuple):
        label: str
        items: list[str]

    orig_meta = _SampleMeta("guard", ["a"])
    orig_scope: dict[str, Any] = {
        "inputs": ["x"],
        "outputs": ["res"],
        "meta": orig_meta,
        "tags": {"t1"},
    }
    copied = _copy_scope_dict(orig_scope)
    assert isinstance(copied["meta"], _SampleMeta)
    assert copied["meta"].label == "guard"
    assert copied["meta"].items == ["a"]
    copied["meta"].items.append("b")
    copied["inputs"].append("y")
    copied["tags"].add("t2")
    assert orig_meta.items == ["a"]
    assert orig_scope["inputs"] == ["x"]
    assert orig_scope["tags"] == {"t1"}

    caller_sc1: dict[str, Any] = {"inputs": ["x"], "outputs": ["res"]}
    caller_sc2: dict[str, Any] = {"inputs": ["y"], "outputs": ["out"]}

    def _mutating_prune(
        u: dict[str, Any], sc: dict[str, Any], _lines: Any
    ) -> None:
        u["mutated"] = True
        sc["outputs"].clear()
        sc["inputs"].append("pruned")

    ctx = _resolve_rejection_scope_context(
        {"name": "u1", "outputs": ["res"]},
        {"name": "u2", "outputs": ["out"]},
        caller_sc1,
        caller_sc2,
        ["res = [x for x in xs]\n"],
        ["out = [y for y in ys]\n"],
        is_expr_unit=True,
        pair_skip_reason="output arity mismatch",
        prune_lhs_fn=_mutating_prune,
        superseded_skip_reasons=("output arity mismatch",),
    )
    assert ctx.pair_skip_reason is None
    assert ctx.scope1["outputs"] == []
    assert caller_sc1 == {"inputs": ["x"], "outputs": ["res"]}
    assert caller_sc2 == {"inputs": ["y"], "outputs": ["out"]}


@pytest.mark.parametrize(
    ("u1_body", "u2_body", "expect_unsafe_label"),
    [
        pytest.param(
            "    total = self.left + 1\n    return total\n",
            "    total = self.right + 1\n    return total\n",
            False,
            id="terminal_embedded_return_structural_mismatch_not_labeled_unsafe",
        ),
        pytest.param(
            "    if flag:\n        return self.left\n    total = self.left + 1\n",
            "    if flag:\n        return self.right\n    total = self.right + 1\n",
            True,
            id="control_nonterminal_embedded_return_labeled_unsafe",
        ),
    ],
)
def test_terminal_embedded_return_not_misclassified_as_safety_hazard_in_suggestion(
    tmp_path: Path,
    u1_body: str,
    u2_body: str,
    expect_unsafe_label: bool,
) -> None:
    """Verifies terminal embedded returns are excluded from safety_reasons when synthesis fails for structural reasons."""
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    src = (
        "class Box:\n"
        "    def first(self, flag):\n"
        + "".join("    " + ln for ln in u1_body.splitlines(keepends=True))
        + "    def second(self, flag):\n"
        + "".join("    " + ln for ln in u2_body.splitlines(keepends=True))
    )
    mod_file = tmp_path / "box.py"
    mod_file.write_text(src, encoding="utf-8")
    lines = src.splitlines()
    first_def = next(i for i, ln in enumerate(lines, 1) if "def first(" in ln)
    second_def = next(i for i, ln in enumerate(lines, 1) if "def second(" in ln)
    u1: dict[str, Any] = {
        "name": "Box.first:block",
        "file": str(mod_file),
        "start": first_def + 1,
        "end": second_def - 1,
        "kind": "sliding_window",
    }
    u2: dict[str, Any] = {
        "name": "Box.second:block",
        "file": str(mod_file),
        "start": second_def + 1,
        "end": len(lines),
        "kind": "sliding_window",
    }
    suggestion = synthesize_refactoring_suggestion(u1, u2, repo_root=str(tmp_path))
    if expect_unsafe_label:
        assert "rejected as unsafe" in suggestion, suggestion
        assert "embedded return" in suggestion, suggestion
    else:
        assert "skipped as structurally incompatible" in suggestion, suggestion
        assert "rejected as unsafe" not in suggestion, suggestion
        assert "embedded return" not in suggestion, suggestion


@pytest.mark.parametrize(
    ("mode", "allowlist", "with_expr", "reject_pair", "expected_summary_fragment"),
    [
        pytest.param(
            "strict",
            None,
            "CustomTx()",
            True,
            None,
            id="rejected_strict_heuristic_pair_does_not_emit_session_summary",
        ),
        pytest.param(
            "strict",
            None,
            "CustomTx()",
            False,
            "CustomTx",
            id="control_accepted_strict_heuristic_pair_emits_session_summary",
        ),
        pytest.param(
            "pedantic",
            ["*.atomic"],
            "db.atomic()",
            True,
            None,
            id="rejected_pedantic_wildcard_pair_does_not_emit_session_summary",
        ),
        pytest.param(
            "pedantic",
            ["*.atomic"],
            "db.atomic()",
            False,
            "*.atomic",
            id="control_accepted_pedantic_wildcard_pair_emits_session_summary",
        ),
    ],
)
def test_rejected_suggestion_pairs_do_not_leak_session_summary_warnings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    allowlist: list[str] | None,
    with_expr: str,
    reject_pair: bool,
    expected_summary_fragment: str | None,
) -> None:
    """Verifies rejected pairs in synthesize_refactoring_suggestion and generate_html_report do not leak heuristic/wildcard warnings."""
    import logging  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.config import (  # pylint: disable=import-outside-toplevel
        clear_closure_warning_cache,
        heuristic_ctx_manager_session,
    )
    from pydoppelgangerhunt.reporters import (  # pylint: disable=import-outside-toplevel
        synthesize_refactoring_suggestion,
    )

    body_tail = "    if items:\n        return res\n" if reject_pair else ""
    src = (
        "def alpha(db, items, step):\n"
        f"    with {with_expr}:\n"
        "        val = step(items)\n"
        "    cb = lambda: val\n"
        "    res = cb()\n"
        + body_tail
        + "    out = res + 1\n"
        + "    return out\n\n"
        + "def beta(db, items, step):\n"
        + f"    with {with_expr}:\n"
        + "        val = step(items)\n"
        + "    cb = lambda: val\n"
        + "    res = cb()\n"
        + body_tail
        + "    out = res + 1\n"
        + "    return out\n"
    )
    mod_file = tmp_path / "summary_iso.py"
    mod_file.write_text(src, encoding="utf-8")
    lines = src.splitlines()
    alpha_cb = next(i for i, ln in enumerate(lines, 1) if ln == "    cb = lambda: val")
    beta_cb = next(
        i
        for i, ln in enumerate(lines, 1)
        if i > alpha_cb and ln == "    cb = lambda: val"
    )
    span_len = 4 if reject_pair else 2
    u1: dict[str, Any] = {
        "name": "alpha:block",
        "file": str(mod_file),
        "start": alpha_cb,
        "end": alpha_cb + span_len,
        "kind": "sliding_window",
    }
    u2: dict[str, Any] = {
        "name": "beta:block",
        "file": str(mod_file),
        "start": beta_cb,
        "end": beta_cb + span_len,
        "kind": "sliding_window",
    }

    clear_closure_warning_cache()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pydoppelgangerhunt.config"):
        with heuristic_ctx_manager_session():
            sug = synthesize_refactoring_suggestion(
                u1,
                u2,
                repo_root=str(tmp_path),
                closure_strictness=mode,
                non_suppressing_ctx_managers=allowlist,
            )
    if expected_summary_fragment is None:
        assert "rejected as unsafe" in sug
        assert "Summary:" not in caplog.text
    else:
        assert "Extract duplicated logic" in sug
        assert "# Note:" in sug
        assert "Summary:" in caplog.text
        assert expected_summary_fragment in caplog.text

    clear_closure_warning_cache()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pydoppelgangerhunt.config"):
        html_out = generate_html_report(
            [(0.98, u1, u2)],
            str(tmp_path),
            0.9,
            repo_root=str(tmp_path),
            closure_strictness=mode,
            non_suppressing_ctx_managers=allowlist,
        )
    if expected_summary_fragment is None:
        assert "rejected as unsafe" in html_out
        assert "Summary:" not in caplog.text
    else:
        assert "# Note:" in html_out
        assert "Summary:" in caplog.text
        assert expected_summary_fragment in caplog.text


@pytest.mark.parametrize(
    "failure_kind",
    [
        pytest.param("missing_file", id="missing_file_negative_cached_across_pairs"),
        pytest.param("unreadable_file", id="unreadable_file_negative_cached_across_pairs"),
    ],
)
def test_multi_pair_reports_negative_cache_missing_and_unreadable_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    """Verifies generate_html_report and CLI --suggest/--diff probe missing or unreadable files at most once across multiple clone pairs."""
    from argparse import Namespace  # pylint: disable=import-outside-toplevel
    from collections import OrderedDict  # pylint: disable=import-outside-toplevel
    import pydoppelgangerhunt.cli as cli_mod  # pylint: disable=import-outside-toplevel
    import pydoppelgangerhunt.fixer.source as fixer_source_mod  # pylint: disable=import-outside-toplevel
    import pydoppelgangerhunt.reporters as reporters_mod  # pylint: disable=import-outside-toplevel
    import pydoppelgangerhunt.source_lines as source_lines_mod  # pylint: disable=import-outside-toplevel

    target_file = tmp_path / ("missing_mod.py" if failure_kind == "missing_file" else "unreadable_mod.py")
    if failure_kind == "unreadable_file":
        target_file.write_text("def a():\n    return 1\n", encoding="utf-8")

    clones = [
        (
            0.99,
            {"name": f"f{i}_a", "file": str(target_file), "start": 1, "end": 2, "kind": "function"},
            {"name": f"f{i}_b", "file": str(target_file), "start": 4, "end": 5, "kind": "function"},
        )
        for i in range(3)
    ]

    orig_resolve_path = source_lines_mod.resolve_safe_unit_file_path
    orig_load_text = fixer_source_mod._load_unit_file_text
    orig_extract_lines = source_lines_mod.extract_unit_source_lines_with_state

    counts = {"resolve_path": 0, "load_text": 0, "extract_lines": 0}

    def _spy_resolve_path(*args: Any, **kwargs: Any) -> Any:
        counts["resolve_path"] += 1
        return orig_resolve_path(*args, **kwargs)

    def _spy_load_text(*args: Any, **kwargs: Any) -> Any:
        counts["load_text"] += 1
        if failure_kind == "unreadable_file":
            return None
        return orig_load_text(*args, **kwargs)

    def _spy_extract_lines(*args: Any, **kwargs: Any) -> Any:
        counts["extract_lines"] += 1
        return orig_extract_lines(*args, **kwargs)

    monkeypatch.setattr(source_lines_mod, "resolve_safe_unit_file_path", _spy_resolve_path)
    monkeypatch.setattr(reporters_mod, "resolve_safe_unit_file_path", _spy_resolve_path)
    monkeypatch.setattr(fixer_source_mod, "_load_unit_file_text", _spy_load_text)
    monkeypatch.setattr(source_lines_mod, "extract_unit_source_lines_with_state", _spy_extract_lines)

    html_out = generate_html_report(clones, str(tmp_path), 0.9, repo_root=str(tmp_path))
    assert "unavailable source placeholder" in html_out
    if failure_kind == "missing_file":
        assert counts["resolve_path"] == 1
        assert counts["load_text"] == 0
    else:
        assert counts["load_text"] == 1
    assert counts["extract_lines"] == 0

    counts["resolve_path"] = 0
    counts["load_text"] = 0
    counts["extract_lines"] = 0
    cli_cache: OrderedDict[str, tuple[str | None, Any]] = OrderedDict()
    args = Namespace(suggest=True, diff=True)
    rendered: list[str] = []
    for _, u1, u2 in clones:
        rendered.extend(
            cli_mod._render_pair_diff_and_suggestions(
                u1,
                u2,
                args=args,
                repo_root=str(tmp_path),
                target_repo_root=str(tmp_path),
                use_color=False,
                file_cache=cli_cache,
            )
        )
    assert any("unavailable source placeholder" in ln for ln in rendered)
    if failure_kind == "missing_file":
        assert counts["resolve_path"] == 1
        assert counts["load_text"] == 0
    else:
        assert counts["load_text"] == 1
    assert counts["extract_lines"] == 0


@pytest.mark.parametrize(
    ("u1", "u2", "err_pattern"),
    [
        pytest.param(
            {"name": "test_a", "start": 1, "end": 2, "inputs": {"x"}},
            {"name": "test_b", "start": 1, "end": 2},
            "ordered sequence",
            id="test_pair_with_set_inputs_rejected_upfront",
        ),
        pytest.param(
            {"name": "f1", "kind": "complex_expr", "start": 5, "end": 2},
            {"name": "f2", "kind": "compound_block", "start": 1, "end": 2},
            "Inverted line coordinates",
            id="mismatched_kinds_with_inverted_lines_rejected_upfront",
        ),
        pytest.param(
            {"name": "f1", "kind": "function", "start": 1, "end": 2},
            {"name": "f2", "kind": "function", "start": 1, "end": 2, "outputs": {"y"}},
            "ordered sequence",
            id="u2_set_outputs_rejected_upfront",
        ),
    ],
)
def test_synthesize_refactoring_suggestion_validates_unit_schema_upfront(
    u1: dict[str, Any],
    u2: dict[str, Any],
    err_pattern: str,
) -> None:
    """Verifies synthesize_refactoring_suggestion validates both unit schemas upfront even on early-return paths."""
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    with pytest.raises(ValueError, match=err_pattern):
        synthesize_refactoring_suggestion(u1, u2)


@pytest.mark.parametrize(
    ("kinds_aligned", "expect_reason"),
    [
        pytest.param(False, True, id="explicit_kinds_aligned_false_emits_mismatch_reason"),
        pytest.param(True, False, id="explicit_kinds_aligned_true_omits_mismatch_reason"),
    ],
)
def test_collect_suggestion_rejection_reasons_respects_kinds_aligned_flag(
    kinds_aligned: bool,
    expect_reason: bool,
) -> None:
    """Verifies _collect_suggestion_rejection_reasons treats kinds_aligned as the single source of truth."""
    from pydoppelgangerhunt.reporters import _collect_suggestion_rejection_reasons

    empty_scope: dict[str, Any] = {
        "control_flow_hazards": [],
        "closure_hazard_reasons": [],
        "is_async": False,
        "has_yield": False,
        "nonlocals": [],
        "globals": [],
        "attrs_read": [],
        "attrs_written": [],
    }
    info = _collect_suggestion_rejection_reasons(
        {"file": "a.py", "start": 1, "end": 1, "kind": "comprehension"},
        {"file": "b.py", "start": 1, "end": 1, "kind": "complex_expr"},
        empty_scope,
        empty_scope,
        pair_skip_reason=None,
        has_async_gen_hazard=False,
        kinds_aligned=kinds_aligned,
    )
    assert ("mismatched expression kinds" in info.reasons) is expect_reason


@pytest.mark.parametrize(
    (
        "u1_exists",
        "u2_exists",
        "u1_kind",
        "u2_kind",
        "u2_file_name",
        "u2_extra",
        "expect_unsafe",
        "expected_reason",
    ),
    [
        pytest.param(
            True,
            False,
            "function",
            "function",
            "missing_b.py",
            {"is_async": False},
            False,
            "async mismatch",
            id="preview_allowed_missing_u2_async_mismatch_is_structural",
        ),
        pytest.param(
            True,
            False,
            "function",
            "function",
            "missing_b.py",
            {},
            False,
            "async mismatch",
            id="preview_allowed_missing_u2_default_sync_vs_async_u1_is_structural",
        ),
        pytest.param(
            True,
            False,
            "compound_block",
            "compound_block",
            "missing_sub.py",
            {"is_async": False},
            True,
            "unavailable source placeholder",
            id="control_subroutine_missing_u2_still_rejected_as_unsafe",
        ),
        pytest.param(
            True,
            False,
            "function",
            "function",
            "missing.ipynb#cell_0",
            {"is_async": False},
            True,
            "unavailable source placeholder",
            id="control_malformed_notebook_u2_still_rejected_as_unsafe",
        ),
        pytest.param(
            False,
            True,
            "function",
            "function",
            "present_b.py",
            {"is_async": False},
            True,
            "unavailable source placeholder",
            id="control_missing_u1_still_rejected_as_unsafe",
        ),
    ],
)
def test_synthesize_refactoring_suggestion_missing_u2_structural_vs_safety_label(
    tmp_path: Path,
    u1_exists: bool,
    u2_exists: bool,
    u1_kind: str,
    u2_kind: str,
    u2_file_name: str,
    u2_extra: dict[str, Any],
    expect_unsafe: bool,
    expected_reason: str,
) -> None:
    """Verifies preview-allowed missing u2 structural failures are not mislabeled as unsafe placeholder rejections."""
    from pydoppelgangerhunt.fixer import clear_dataflow_cache
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    if u1_kind == "function":
        src1 = "async def compute_a(x):\n    y = x + 1\n    return y * 2\n"
        src2 = "def compute_b(x):\n    y = x + 1\n    return y * 2\n"
        s_line, e_line = 1, 3
    else:
        src1 = (
            "async def compute_a(x):\n"
            "    if x > 0:\n"
            "        y = x + 1\n"
            "        z = y * 2\n"
            "    return z\n"
        )
        src2 = src1.replace("async def compute_a", "def compute_b")
        s_line, e_line = 2, 4

    f1 = tmp_path / "present_a.py"
    f2 = tmp_path / u2_file_name
    if u1_exists:
        f1.write_text(src1, encoding="utf-8")
    if u2_exists:
        f2.write_text(src2, encoding="utf-8")

    u1: dict[str, Any] = {
        "name": "compute_a",
        "file": str(f1),
        "start": s_line,
        "end": e_line,
        "kind": u1_kind,
        "is_async": True,
    }
    u2: dict[str, Any] = {
        "name": "compute_b",
        "file": str(f2),
        "start": s_line,
        "end": e_line,
        "kind": u2_kind,
        **u2_extra,
    }
    clear_dataflow_cache()
    sug = synthesize_refactoring_suggestion(u1, u2, repo_root=str(tmp_path))
    assert expected_reason in sug, sug
    if expect_unsafe:
        assert "rejected as unsafe" in sug, sug
    else:
        assert "skipped as structurally incompatible" in sug, sug
        assert "rejected as unsafe" not in sug, sug
        assert "unavailable source placeholder" not in sug, sug


def test_resolve_cached_unit_source_and_tree_uses_typed_cache_keys(tmp_path: Path) -> None:
    """Verifies report file_cache stores typed _ReportFileCacheKey entries instead of NUL-delimited strings."""
    from collections import OrderedDict  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.reporters import (  # pylint: disable=import-outside-toplevel,protected-access
        _ReportFileCacheKey,
        resolve_cached_unit_source_and_tree,
    )

    existing = tmp_path / "present.py"
    existing.write_text("def alpha():\n    return 1\n", encoding="utf-8")
    cache: OrderedDict[Any, tuple[str | None, Any]] = OrderedDict()

    miss_res = resolve_cached_unit_source_and_tree(
        {"file": "missing.py", "start": 1, "end": 2},
        repo_root=str(tmp_path),
        file_cache=cache,
    )
    hit_res = resolve_cached_unit_source_and_tree(
        {"file": "present.py", "start": 1, "end": 2},
        repo_root=str(tmp_path),
        file_cache=cache,
    )
    assert miss_res == (None, None)
    assert hit_res[0] == "def alpha():\n    return 1\n"
    assert hit_res[1] is not None
    assert len(cache) == 2
    assert all(isinstance(k, _ReportFileCacheKey) for k in cache)
    assert any(k.is_missing for k in cache)
    assert any(not k.is_missing for k in cache)


def test_reporters_security_escaping_identifiers_medoid_and_pathlike(tmp_path: Path) -> None:
    """Verifies HTML grade XSS escaping, GHA annotation escaping, sanitized helper names, medoid identity, and PathLike targets."""
    import json  # pylint: disable=import-outside-toplevel
    from collections import OrderedDict  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.reporters import (  # pylint: disable=import-outside-toplevel,protected-access
        _extract_unit_lines_for_report,
        format_github_annotations,
        format_json_report,
        format_sarif_report,
        generate_html_report,
        resolve_cached_unit_source_and_tree,
        synthesize_refactoring_suggestion,
    )

    # 1. HTML grade XSS escaping & PathLike target
    html_out = generate_html_report(
        [],
        tmp_path,
        0.9,
        stats={
            "dry_score": 80.0,
            "grade": '<img src=x onerror="alert(1)">',
            "sloc": 10,
            "dloc": 2,
            "duplication_pct": 20.0,
        },
        families=[
            {
                "family_id": "FAM-1",
                "member_count": 2,
                "avg_similarity": 0.95,
                "medoid": {"file": "a.py", "start": 1, "end": 5, "name": "run"},
                "members": [
                    {"file": "a.py", "start": 1, "end": 5, "name": "run"},
                    {"file": "b.py", "start": 1, "end": 5, "name": "run"},
                ],
            }
        ],
    )
    assert "<img src=x" not in html_out
    assert "&lt;img src=x" in html_out
    assert html_out.count("<strong>[medoid]</strong>") == 1

    # 2. GitHub Actions annotation escaping
    anns = format_github_annotations(
        [
            (
                0.95,
                {"file": "a,b:c%d.py", "start": 1, "end": 2, "name": "f\n::error::pwn"},
                {"file": "b.py", "start": 3, "end": 4, "name": "g%20"},
            )
        ]
    )
    assert "file=a%2Cb%3Ac%25d.py" in anns[0]
    assert "\n" not in anns[0]
    assert "%0A" in anns[1]
    assert "%25" in anns[0]

    # 3. PathLike JSON & SARIF serialization
    assert json.dumps(format_json_report([], tmp_path, 0.9))
    assert json.dumps(format_sarif_report([], tmp_path, 0.9))

    # 4. Preloaded miss on unanchored .ipynb does not read raw JSON from disk
    nb_path = tmp_path / "raw.ipynb"
    nb_path.write_text('{"cells": [], "nbformat": 4}', encoding="utf-8")
    assert (
        _extract_unit_lines_for_report(
            {"file": "raw.ipynb", "start": 1, "end": 2},
            str(tmp_path),
            None,
            preloaded=True,
        )
        == []
    )
    # Valid .py inside dir.ipynb#1/ keeps placeholder
    py_under_hash_dir = _extract_unit_lines_for_report(
        {"file": "dir.ipynb#1/mod.py", "name": "fn", "start": 1, "end": 2},
        str(tmp_path),
        None,
        preloaded=True,
    )
    assert py_under_hash_dir == ["# Source for fn lines 1-2\n"]

    # 5. Cache anchor normalization (#cell_1 vs #cell1 share one key) & PathLike repo_root
    nb2 = tmp_path / "nb.ipynb"
    nb2.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "code", "source": ["a = 1\n"]},
                    {"cell_type": "code", "source": ["b = 2\n"]},
                ],
                "nbformat": 4,
            }
        ),
        encoding="utf-8",
    )
    cache: OrderedDict[Any, tuple[str | None, Any]] = OrderedDict()
    r1 = resolve_cached_unit_source_and_tree(
        {"file": "nb.ipynb#cell_1", "start": 1, "end": 1},
        repo_root=tmp_path,
        file_cache=cache,
    )
    r2 = resolve_cached_unit_source_and_tree(
        {"file": "nb.ipynb#cell1", "start": 1, "end": 1},
        repo_root=tmp_path,
        file_cache=cache,
    )
    assert r1[0] == r2[0] == "a = 1\n"
    assert len(cache) == 1

    # 6. Hyphenated unit names synthesize valid Python identifiers
    src = (
        "def f1(x: int) -> int:\n"
        "    a = x + 1\n"
        "    b = a * 2\n"
        "    return b\n\n"
        "def f2(x: int) -> int:\n"
        "    a = x + 1\n"
        "    b = a * 2\n"
        "    return b\n"
    )
    u_a = {"name": "f1:stmts_2-4", "file": "mod.py", "start": 2, "end": 4, "kind": "statement_window", "source_text": src}
    u_b = {"name": "f2:stmts_2-4", "file": "mod.py", "start": 7, "end": 9, "kind": "statement_window", "source_text": src}
    sug = synthesize_refactoring_suggestion(u_a, u_b)
    assert "def _shared_stmts_2_4(" in sug, sug
    assert "skipped as structurally incompatible" not in sug, sug


def test_sarif_uri_encoding_and_markdown_html_escaping() -> None:
    """Verifies SARIF encodes URIs/omits %SRCROOT% on absolute paths and Markdown/HTML reports escape inputs."""
    from pydoppelgangerhunt.reporters import (  # pylint: disable=import-outside-toplevel
        _render_html_family_cards,
        format_markdown_summary,
        format_sarif_report,
    )

    u_nb = {
        "file": "my dir/100% nb.ipynb#cell_1",
        "start": 1,
        "end": 1,
        "start_col": 10,
        "end_col": 4,
        "name": "calc",
    }
    u_abs = {
        "file": "/abs/path/mod.py",
        "start": 2,
        "end": 5,
        "name": "calc",
    }
    sarif = format_sarif_report([(0.95, u_nb, u_abs)], "repo", 0.9)
    res = sarif["runs"][0]["results"][0]
    loc0 = res["locations"][0]["physicalLocation"]
    assert loc0["artifactLocation"]["uri"] == "my%20dir/100%25%20nb.ipynb"
    assert loc0["region"]["startColumn"] == 11
    assert "endColumn" not in loc0["region"]
    loc1 = res["relatedLocations"][0]["physicalLocation"]
    assert "uriBaseId" not in loc1["artifactLocation"]

    md = format_markdown_summary(
        stats={
            "sloc": 10,
            "dloc": 0,
            "duplication_pct": 0.0,
            "grade": "A|\nB",
            "package_sloc": {"pkg|\nx": 10},
            "package_dloc": {"pkg|\nx": 0},
        },
        target="pkg|\n<script>alert(1)</script>",
    )
    assert "<script>" not in md
    assert "&lt;script&gt;" in md

    html_cards = _render_html_family_cards(
        [{"family_id": 1, "member_count": "<script>x</script>", "avg_similarity": 0.9, "members": []}],
    )
    assert "<script>x</script>" not in html_cards
    assert "&lt;script&gt;x&lt;/script&gt;" in html_cards


def test_nbformat_file_source_suggestion_unicode_columns_and_html_resilience() -> None:
    """Verifies nbformat cell suggestion extraction, UTF-8 char columns, inverted col guard, and HTML safety."""
    import json as _json  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.reporters import (  # pylint: disable=import-outside-toplevel
        format_github_annotations,
        format_sarif_report,
        generate_html_report,
        synthesize_refactoring_suggestion,
    )

    # 1. Inline nbformat file_source produces a real refactoring suggestion instead of failing closed
    nb_payload = _json.dumps(
        {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                {
                    "cell_type": "code",
                    "metadata": {},
                    "source": [
                        "def compute_a(x):\n",
                        "    val = x * 2 + 1\n",
                        "    return val + 5\n",
                    ],
                },
                {
                    "cell_type": "code",
                    "metadata": {},
                    "source": [
                        "def compute_b(y):\n",
                        "    val = y * 2 + 1\n",
                        "    return val + 5\n",
                    ],
                },
            ],
        }
    )
    u_nb1 = {
        "file": "demo.ipynb#cell_1",
        "name": "compute_a",
        "start": 1,
        "end": 3,
        "kind": "function",
        "file_source": nb_payload,
        "buffer_format": "nbformat",
    }
    u_nb2 = {
        "file": "demo.ipynb#cell_2",
        "name": "compute_b",
        "start": 1,
        "end": 3,
        "kind": "function",
        "file_source": nb_payload,
        "buffer_format": "nbformat",
    }
    sug = synthesize_refactoring_suggestion(u_nb1, u_nb2)
    assert "unavailable source placeholder" not in sug.lower()
    assert "def _shared" in sug

    # 2. Multi-byte UTF-8 line converts byte offsets to 1-based Unicode character columns and guards inverted cols
    line_unicode = "x = '\U0001f389' + [v for v in a]\n"
    byte_sc = len("x = '\U0001f389' + ".encode("utf-8"))
    byte_ec = len("x = '\U0001f389' + [v for v in a]".encode("utf-8"))
    expected_char_sc = len("x = '\U0001f389' + ") + 1
    expected_char_ec = len("x = '\U0001f389' + [v for v in a]") + 1
    u_uni = {
        "file": "uni.py",
        "name": "comp",
        "start": 1,
        "end": 1,
        "start_col": byte_sc,
        "end_col": byte_ec,
        "source_text": line_unicode,
    }
    u_inv = {
        "file": "inv.py",
        "name": "inv",
        "start": 5,
        "end": 5,
        "start_col": 10,
        "end_col": 4,
    }
    sarif = format_sarif_report([(0.95, u_uni, u_inv)], target=".", threshold=0.8)
    reg0 = sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"]
    assert reg0["startColumn"] == expected_char_sc
    assert reg0["endColumn"] == expected_char_ec
    gh_annots = format_github_annotations([(0.95, u_uni, u_inv)])
    assert f"col={expected_char_sc},endColumn={expected_char_ec}" in gh_annots[0]
    assert "col=11," in gh_annots[1]
    assert "endColumn=" not in gh_annots[1]

    # 3. HTML report isolates malformed similarity values and tolerates partial stats/families dicts
    errors: list[int] = []
    html_out = generate_html_report(
        [(float("nan"), u_inv, u_inv)],  # type: ignore[list-item]
        target=".",
        threshold=0.8,
        families=[{"family_id": "CF-001"}],
        stats={"sloc": 10},
        on_diagnostic_error=lambda: errors.append(1),
    )
    assert len(errors) == 1
    assert "N/A Match" in html_out
    assert "CF-001" in html_out


def test_rejected_suggestion_forwards_repo_root_for_same_file_classification(tmp_path: Path) -> None:
    """Verifies _format_rejected_suggestion forwards repo_root so relative/absolute same-file units are not mislabeled cross-file."""
    # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion

    mod = tmp_path / "mod.py"
    mod.write_text(
        "GLOBAL_A = 1\n"
        "GLOBAL_B = 2\n"
        "def f1(x):\n"
        "    global GLOBAL_A\n"
        "    GLOBAL_A += x\n"
        "    return GLOBAL_A\n\n"
        "def f2(x):\n"
        "    global GLOBAL_B\n"
        "    GLOBAL_B += x\n"
        "    return GLOBAL_B\n",
        encoding="utf-8",
    )
    u1 = {"file": "mod.py", "name": "f1", "start": 3, "end": 6, "kind": "function"}
    u2 = {"file": str(mod), "name": "f2", "start": 8, "end": 11, "kind": "function"}
    sug = synthesize_refactoring_suggestion(u1, u2, repo_root=str(tmp_path))
    assert "[mismatched global access]" in sug
    assert "[cross-file global access]" not in sug

    # Negative control: genuinely distinct files report cross-file global access
    mod2 = tmp_path / "other.py"
    mod2.write_text(
        "GLOBAL_A = 1\n"
        "def f2(x):\n"
        "    global GLOBAL_A\n"
        "    GLOBAL_A += x\n"
        "    return GLOBAL_A\n",
        encoding="utf-8",
    )
    u2_other = {"file": str(mod2), "name": "f2", "start": 2, "end": 5, "kind": "function"}
    sug_cross = synthesize_refactoring_suggestion(u1, u2_other, repo_root=str(tmp_path))
    assert "[cross-file global access]" in sug_cross
