"""Unit tests for grandfathered baseline recording, loading, filtering, pruning, and path matching."""

from __future__ import annotations
import ast
import json
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
)
from unittest import mock
import pytest
import pydoppelgangerhunt
from pydoppelgangerhunt import (
    UnionFind,
    analyze_unit_variable_scope,
    cluster_clone_families,
    compute_repository_dry_stats,
    filter_clones_by_baseline,
    filter_clones_by_git_diff,
    generate_refactoring_patch,
    load_baseline,
    parse_git_diff_hunks,
    prune_baseline,
    record_baseline,
    scan_target,
    synthesize_shared_helper_code,
)


def test_modular_pydoppelgangerhunt_exports() -> None:
    """Test that pydoppelgangerhunt package exports clean public API and metadata."""
    assert pydoppelgangerhunt.__version__ == "2.0.0"
    assert callable(pydoppelgangerhunt.main)
    assert callable(pydoppelgangerhunt.scan_target)
    assert callable(pydoppelgangerhunt.cluster_clone_families)
    assert callable(pydoppelgangerhunt.record_baseline)
    assert callable(pydoppelgangerhunt.load_baseline)
    assert callable(pydoppelgangerhunt.pure_structural_fingerprint)
    assert callable(pydoppelgangerhunt.extract_unit_namespace)
    assert callable(pydoppelgangerhunt.namespaced_structural_fingerprint)
    assert callable(pydoppelgangerhunt.prune_baseline)
    assert isinstance(pydoppelgangerhunt.DEFAULT_STOP_SHINGLES, set)
    assert callable(pydoppelgangerhunt.get_boilerplate_stop_shingles)
    assert callable(pydoppelgangerhunt.compute_unit_diff_overlap)
    assert pydoppelgangerhunt.MAJOR_POLICY_THRESHOLD == 0.50
    assert pydoppelgangerhunt.NEW_POLICY_THRESHOLD == 0.80
    assert callable(pydoppelgangerhunt.replace_unit_in_source)
    assert callable(pydoppelgangerhunt.check_units_overlap)
    assert callable(pydoppelgangerhunt.filter_overlapping_clone_units)
    assert callable(pydoppelgangerhunt.refactor_module_units)

def test_baseline_drift_immunity_across_line_shifts(tmp_path: Path) -> None:
    """Test that grandfathered baseline matches via structural hash despite line position shifts."""
    pkg = tmp_path / "baseline_pkg"
    pkg.mkdir()

    file_a = pkg / "worker_a.py"
    file_b = pkg / "worker_b.py"

    code_body = (
        "def run_computation(x, y):\n"
        "    acc = 0\n"
        "    for val in range(x):\n"
        "        acc += val * y\n"
        "    return acc\n"
    )
    file_a.write_text(code_body, encoding="utf-8")
    file_b.write_text(code_body, encoding="utf-8")

    initial_clones = scan_target(str(pkg), min_lines=3, min_tokens=10, threshold=0.90)
    assert len(initial_clones) >= 1
    baseline_path = tmp_path / "baseline.json"
    record_baseline(initial_clones, str(baseline_path), target=str(pkg), threshold=0.90)
    fps = load_baseline(str(baseline_path))

    # Shift lines in file_a by inserting 15 comment lines at top
    shifted_code = ("# Upstream edit shifting lines down\n" * 15) + code_body
    file_a.write_text(shifted_code, encoding="utf-8")

    shifted_clones = scan_target(str(pkg), min_lines=3, min_tokens=10, threshold=0.90)
    assert len(shifted_clones) >= 1
    _, u1, u2 = shifted_clones[0]
    # Verify line numbers indeed shifted
    assert u1["start"] >= 16 or u2["start"] >= 16

    # Verify structural fingerprint suppresses the clone despite the line shift
    remaining, suppressed = filter_clones_by_baseline(shifted_clones, fps)
    assert suppressed >= 1
    assert len(remaining) == 0

def test_fixer_scope_analysis_and_signature_synthesis(tmp_path: Path) -> None:
    """Test AST variable scope analysis and concrete parameter signature synthesis."""
    file_a = tmp_path / "math_a.py"
    file_b = tmp_path / "math_b.py"

    file_a.write_text(
        "def compute_coords(x: float, y: float) -> float:\n"
        "    scaled = (x * 2.0) + (y * 3.0)\n"
        "    return scaled\n",
        encoding="utf-8",
    )
    file_b.write_text(
        "def compute_coords_v2(x: float, y: float) -> float:\n"
        "    scaled = (x * 2.0) + (y * 3.0)\n"
        "    return scaled\n",
        encoding="utf-8",
    )

    u1 = {"file": str(file_a), "start": 1, "end": 3, "name": "compute_coords"}
    u2 = {"file": str(file_b), "start": 1, "end": 3, "name": "compute_coords_v2"}

    scope = analyze_unit_variable_scope(u1, u2, repo_root=str(tmp_path))
    assert scope["inputs"] == ["x", "y"]
    assert "scaled" in scope["outputs"]
    assert "scaled" in scope["locals"]

    helper = synthesize_shared_helper_code(u1, u2, repo_root=str(tmp_path))
    assert "def _shared_compute_coords" in helper
    assert "x: float, y: float" in helper
    assert "-> float:" in helper
    assert "*args" not in helper

    patch = generate_refactoring_patch([(0.95, u1, u2)], repo_root=str(tmp_path))
    assert "--- a/" in patch
    assert "+++ b/" in patch
    assert "def _shared_compute_coords" in patch

    # Test single-unit scope analysis
    scope_single = analyze_unit_variable_scope(u1, repo_root=str(tmp_path))
    assert scope_single["inputs"] == ["x", "y"]
    assert scope_single["return_type"] == "float"

    # Test async function with *args and **kwargs
    file_async = tmp_path / "async_service.py"
    file_async.write_text(
        "async def fetch_record(record_id: int, *extra_args: Any, **options: Any) -> int:\n"
        "    return record_id\n",
        encoding="utf-8",
    )
    u_async = {"file": str(file_async), "start": 1, "end": 2, "name": "fetch_record"}
    scope_async = analyze_unit_variable_scope(u_async, repo_root=str(tmp_path))
    assert "record_id" in scope_async["inputs"]
    assert "extra_args" in scope_async["inputs"]
    assert "options" in scope_async["inputs"]
    assert "record_id" in scope_async["outputs"]
    assert scope_async["return_type"] == "int"

    # Test closure-captured variables from outer lexical scopes
    file_closure = tmp_path / "closure_service.py"
    file_closure.write_text(
        "def make_multiplier(factor: int):\n"
        "    def inner_mult(x: int) -> int:\n"
        "        return x * factor\n"
        "    return inner_mult\n",
        encoding="utf-8",
    )
    u_closure = {"file": str(file_closure), "start": 2, "end": 3, "name": "inner_mult"}
    scope_closure = analyze_unit_variable_scope(u_closure, repo_root=str(tmp_path))
    assert "x" in scope_closure["inputs"]
    assert "factor" in scope_closure["inputs"]
    assert "factor" in scope_closure["free_vars"]
    assert scope_closure["return_type"] == "int"

    # Test nonlocal and global variable declarations
    file_scope_vars = tmp_path / "scope_vars.py"
    file_scope_vars.write_text(
        "def stateful_step():\n"
        "    global global_cache\n"
        "    nonlocal outer_counter\n"
        "    outer_counter += 1\n"
        "    global_cache = outer_counter\n"
        "    return outer_counter\n",
        encoding="utf-8",
    )
    u_state = {"file": str(file_scope_vars), "start": 1, "end": 6, "name": "stateful_step"}
    scope_state = analyze_unit_variable_scope(u_state, repo_root=str(tmp_path))
    assert "outer_counter" in scope_state["nonlocals"]
    assert "global_cache" in scope_state["globals"]
    assert "outer_counter" in scope_state["inputs"]
    assert "outer_counter" in scope_state["outputs"]

    # Test class instance attributes (self.x, self.y)
    file_cls = tmp_path / "point_cls.py"
    file_cls.write_text(
        "class Point:\n"
        "    def translate(self, dx: float, dy: float = 0.0) -> None:\n"
        "        self.x += dx\n"
        "        self.y += dy\n",
        encoding="utf-8",
    )
    u_cls = {"file": str(file_cls), "start": 2, "end": 4, "name": "translate"}
    scope_cls = analyze_unit_variable_scope(u_cls, repo_root=str(tmp_path))
    assert scope_cls["inputs"][0] == "self"
    assert "self.x" in scope_cls["attrs_read"]
    assert "self.x" in scope_cls["attrs_written"]
    assert "self.y" in scope_cls["attrs_read"]
    assert "self.y" in scope_cls["attrs_written"]
    assert scope_cls["return_type"] == "None"

    # Test keyword-only parameters and defaults preservation
    file_kw = tmp_path / "kw_service.py"
    file_kw.write_text(
        "def fetch_api(url: str, timeout: float = 5.0, *, retries: int = 3) -> dict:\n"
        "    return {'url': url}\n",
        encoding="utf-8",
    )
    u_kw = {"file": str(file_kw), "start": 1, "end": 2, "name": "fetch_api"}
    scope_kw = analyze_unit_variable_scope(u_kw, repo_root=str(tmp_path))
    assert "url" in scope_kw["inputs"]
    assert "timeout" in scope_kw["inputs"]
    assert "retries" in scope_kw["inputs"]
    assert scope_kw["return_type"] == "dict"

    helper_kw = synthesize_shared_helper_code(u_kw, u_kw, repo_root=str(tmp_path))
    assert "url: str" in helper_kw
    assert "timeout: float = 5.0" in helper_kw
    assert "*, retries: int = 3" in helper_kw
    assert "-> dict:" in helper_kw

    # Test conflicting defaults and conflicting types between clone units
    file_conf1 = tmp_path / "conf1.py"
    file_conf2 = tmp_path / "conf2.py"
    file_conf1.write_text(
        "def process_data(val: int, timeout: float = 10.0) -> int:\n"
        "    return val + int(timeout)\n",
        encoding="utf-8",
    )
    file_conf2.write_text(
        "def process_data_v2(val: float, timeout: float = 20.0) -> str:\n"
        "    return str(val + timeout)\n",
        encoding="utf-8",
    )
    u_c1 = {"file": str(file_conf1), "start": 1, "end": 2, "name": "process_data"}
    u_c2 = {"file": str(file_conf2), "start": 1, "end": 2, "name": "process_data_v2"}
    helper_conf = synthesize_shared_helper_code(u_c1, u_c2, repo_root=str(tmp_path))
    sig_conf = helper_conf.split("\n")[0]
    # Conflicting types val: int vs float fallback to Any
    assert "val: Any" in sig_conf
    # Conflicting defaults 10.0 vs 20.0 are safely omitted from signature
    assert "timeout: float," in sig_conf or "timeout: float)" in sig_conf
    assert "= 10.0" not in sig_conf
    assert "= 20.0" not in sig_conf
    # Test nested function handling (top-level function guard)
    file_nested = tmp_path / "nested_func.py"
    file_nested.write_text(
        "def outer_calc(base: int) -> int:\n"
        "    def inner_step(step: int) -> int:\n"
        "        return base + step\n"
        "    return inner_step(5)\n",
        encoding="utf-8",
    )
    u_nested = {"file": str(file_nested), "start": 1, "end": 4, "name": "outer_calc"}
    scope_nested = analyze_unit_variable_scope(u_nested, repo_root=str(tmp_path))
    assert scope_nested["inputs"] == ["base"]
    assert scope_nested["return_type"] == "int"

    # Test classmethod with cls parameter ordering
    file_cm = tmp_path / "cm_service.py"
    file_cm.write_text(
        "class Builder:\n"
        "    @classmethod\n"
        "    def build(cls, tag: str = 'item') -> str:\n"
        "        return f'{tag}'\n",
        encoding="utf-8",
    )
    u_cm = {"file": str(file_cm), "start": 2, "end": 4, "name": "build"}
    scope_cm = analyze_unit_variable_scope(u_cm, repo_root=str(tmp_path))
    assert scope_cm["inputs"][0] == "cls"
    helper_cm = synthesize_shared_helper_code(u_cm, u_cm, repo_root=str(tmp_path))
    assert (
        "def _shared_build(cls, tag: str = 'item') -> str:" in helper_cm
        or "def _shared_build(cls: Any, tag: str = 'item') -> str:" in helper_cm
    )

    # Test positional default order invalidation (clearing preceding defaults)
    file_ord1 = tmp_path / "ord1.py"
    file_ord2 = tmp_path / "ord2.py"
    file_ord1.write_text(
        "def order_func(a: int = 1, b: int = 2) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    file_ord2.write_text(
        "def order_func_v2(a: int = 1, b: int = 3) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    u_o1 = {"file": str(file_ord1), "start": 1, "end": 2, "name": "order_func"}
    u_o2 = {"file": str(file_ord2), "start": 1, "end": 2, "name": "order_func_v2"}
    helper_ord = synthesize_shared_helper_code(u_o1, u_o2, repo_root=str(tmp_path))
    sig_ord = helper_ord.split("\n")[0]
    assert "a: int, b: int" in sig_ord
    assert "= 1" not in sig_ord

    # Test type_merge_strategy="union"
    helper_union = synthesize_shared_helper_code(u_c1, u_c2, type_merge_strategy="union", repo_root=str(tmp_path))
    sig_union = helper_union.split("\n")[0]
    assert "Union[int, float]" in sig_union
    assert "Union[int, str]" in sig_union

    # Test read-only nonlocal variable (in inputs, but NOT in outputs)
    file_ro_nl = tmp_path / "ro_nonlocal.py"
    file_ro_nl.write_text(
        "def read_only_step(x: int) -> int:\n"
        "    nonlocal scale_factor\n"
        "    return x * scale_factor\n",
        encoding="utf-8",
    )
    u_ro_nl = {"file": str(file_ro_nl), "start": 1, "end": 3, "name": "read_only_step"}
    scope_ro_nl = analyze_unit_variable_scope(u_ro_nl, repo_root=str(tmp_path))
    assert "scale_factor" in scope_ro_nl["inputs"]
    assert "scale_factor" in scope_ro_nl["nonlocals"]
    # Conservative check: scale_factor was only read, never stored, so NOT in outputs
    assert "scale_factor" not in scope_ro_nl["outputs"]

    # Test canonical argument kind ordering (pos -> vararg -> kwonly -> kwarg)
    file_full_args = tmp_path / "full_args.py"
    file_full_args.write_text(
        "def complex_sig(self, a: int, *args: Any, b: int = 1, **kwargs: Any) -> bool:\n"
        "    return True\n",
        encoding="utf-8",
    )
    u_fa = {"file": str(file_full_args), "start": 1, "end": 2, "name": "complex_sig"}
    helper_fa = synthesize_shared_helper_code(u_fa, u_fa, repo_root=str(tmp_path))
    sig_fa = helper_fa.split("\n")[0]
    assert "self: Any, a: int, *args: Any, b: int = 1, **kwargs: Any" in sig_fa
    assert "-> bool:" in sig_fa


    # Test empty / invalid source unit
    scope_empty = analyze_unit_variable_scope({"file": "non_existent.py", "start": 1, "end": 1, "name": "bad"})
    assert scope_empty["inputs"] == []

    # Test vector fallback and invalid baseline JSON
    from pydoppelgangerhunt.baseline import compute_unit_structural_hash  # pylint: disable=import-outside-toplevel
    assert compute_unit_structural_hash({"structural_hash": "existing12345678"}) == "existing12345678"
    assert len(compute_unit_structural_hash({"tokens": ["alpha", "beta"]})) == 16
    h_vec = compute_unit_structural_hash({"vector": {"token_x": 3, "token_y": 1}})
    assert len(h_vec) == 16

    corrupt_json = tmp_path / "corrupt.json"
    corrupt_json.write_text("NOT_JSON_DATA", encoding="utf-8")
    assert load_baseline(str(corrupt_json)) == set()
    assert load_baseline(str(tmp_path / "absent.json")) == set()

    # Test fixer with no common lines fallback and non-existent patch targets
    file_diff1 = tmp_path / "diff1.py"
    file_diff2 = tmp_path / "diff2.py"
    file_diff1.write_text("def unique_one():\n    return 1\n", encoding="utf-8")
    file_diff2.write_text("def unique_two():\n    return 2\n", encoding="utf-8")
    u_d1 = {"file": str(file_diff1), "start": 1, "end": 2, "name": "unique_one"}
    u_d2 = {"file": str(file_diff2), "start": 1, "end": 2, "name": "unique_two"}
    helper_uncommon = synthesize_shared_helper_code(u_d1, u_d2, repo_root=str(tmp_path))
    assert "_shared_unique_one_unique_two" in helper_uncommon

    u_missing = {"file": "no_such_file_on_disk.py", "start": 1, "end": 2, "name": "miss"}
    assert generate_refactoring_patch([(0.9, u_missing, u_d2)]) == ""

    # Test cli risk warnings helper
    from pydoppelgangerhunt import cli  # pylint: disable=import-outside-toplevel
    warn_u1 = {"file": "mod1.py", "start": 1, "end": 10, "name": "f1"}
    warn_u2 = {"file": "mod2.py", "start": 1, "end": 10, "name": "f2"}
    risk_lines = cli._audit_clone_risk_warnings(  # pylint: disable=protected-access
        warn_u1,
        warn_u2,
        audit_blame=False,
        cov_data={"mod1.py": {1, 2}, "mod2.py": set(range(1, 10))},
        use_color=False,
    )
    assert len(risk_lines) == 1
    assert "Asymmetric test coverage" in risk_lines[0]
    assert "mod1.py (20%)" in risk_lines[0]
    assert "mod2.py (90%)" in risk_lines[0]

def test_path_independent_structural_fingerprint_rename_and_fallback(tmp_path: Path) -> None:
    """Test pure structural fingerprinting across file renames and legacy baseline fallback."""
    u1 = {"file": "dir_a/worker.py", "name": "do_work", "structural_hash": "hash_worker_01"}
    u2 = {"file": "dir_b/worker.py", "name": "do_work", "structural_hash": "hash_worker_02"}

    # Pure structural fingerprint is independent of file paths and order-invariant
    pure_fp = pydoppelgangerhunt.pure_structural_fingerprint(u1, u2)
    pure_fp_rev = pydoppelgangerhunt.pure_structural_fingerprint(u2, u1)
    assert pure_fp == pure_fp_rev
    assert "hash_worker_01" in pure_fp and "hash_worker_02" in pure_fp
    assert "dir_a" not in pure_fp and "dir_b" not in pure_fp

    # Simulate baseline recording
    baseline_path = tmp_path / "baseline_v120.json"
    pydoppelgangerhunt.record_baseline([(0.95, u1, u2)], str(baseline_path), "test_target", 0.90)

    # Move/rename dir_a/worker.py to dir_renamed/worker.py
    u1_renamed = {"file": "dir_renamed/worker.py", "name": "do_work", "structural_hash": "hash_worker_01"}
    active_clones = [(0.95, u1_renamed, u2)]

    # Old fingerprints (fp, sfp) won't match because path changed, but pure_sfp will match!
    loaded_fps = pydoppelgangerhunt.load_baseline(str(baseline_path))
    remaining, suppressed = pydoppelgangerhunt.filter_clones_by_baseline(active_clones, loaded_fps)
    assert suppressed == 1
    assert len(remaining) == 0

    # Test backward-compatibility with v1.0/v1.1 legacy baseline JSON lacking pure_structural_fingerprint
    legacy_baseline = tmp_path / "baseline_legacy.json"
    legacy_data = {
        "version": "1.1.0",
        "fingerprints": [
            {
                "fingerprint": "old_dir/a.py:calc <===> old_dir/b.py:calc",
                "structural_fingerprint": "old_dir/a.py#hash_c1 <===> old_dir/b.py#hash_c2",
                "hash_a": "hash_c1",
                "hash_b": "hash_c2",
            }
        ]
    }
    legacy_baseline.write_text(json.dumps(legacy_data), encoding="utf-8")
    loaded_legacy_fps = pydoppelgangerhunt.load_baseline(str(legacy_baseline))
    # Check that synthesized pure structural fingerprint is present
    expected_pure = "hash_c1 <===> hash_c2"
    assert expected_pure in loaded_legacy_fps

    # Verify a renamed clone matching hash_c1 and hash_c2 is suppressed using legacy baseline
    u_renamed_a = {"file": "new_dir/a.py", "name": "calc", "structural_hash": "hash_c1"}
    u_renamed_b = {"file": "new_dir/b.py", "name": "calc", "structural_hash": "hash_c2"}
    rem_legacy, supp_legacy = pydoppelgangerhunt.filter_clones_by_baseline(
        [(0.92, u_renamed_a, u_renamed_b)], loaded_legacy_fps
    )
    assert supp_legacy == 1
    assert len(rem_legacy) == 0

def test_baseline_pruning_and_cli(tmp_path: Path) -> None:
    """Test prune_baseline removing orphaned entries, synchronizing renames, and CLI integration."""
    u1 = {"file": "src/active_a.py", "name": "active_a", "structural_hash": "hash_act_a"}
    u2 = {"file": "src/active_b.py", "name": "active_b", "structural_hash": "hash_act_b"}
    u_dead1 = {"file": "src/dead_a.py", "name": "dead_a", "structural_hash": "hash_dead_a"}
    u_dead2 = {"file": "src/dead_b.py", "name": "dead_b", "structural_hash": "hash_dead_b"}
    u_moved1 = {"file": "src/old_loc.py", "name": "calc", "structural_hash": "hash_moved"}
    u_moved2 = {"file": "src/fixed_loc.py", "name": "calc", "structural_hash": "hash_fixed"}

    baseline_file = tmp_path / "prune_test_baseline.json"
    initial_clones = [
        (0.95, u1, u2),
        (0.92, u_dead1, u_dead2),
        (0.90, u_moved1, u_moved2),
    ]
    pydoppelgangerhunt.record_baseline(initial_clones, str(baseline_file), "test_pkg", 0.90)

    # Now simulate u_dead1/u_dead2 being deleted/refactored (not active)
    # and u_moved1 being moved to src/new_loc.py
    u_moved1_new = {"file": "src/new_loc.py", "name": "calc", "structural_hash": "hash_moved"}
    current_active = [
        (0.95, u1, u2),
        (0.90, u_moved1_new, u_moved2),
    ]

    pruned_count, retained_count = pydoppelgangerhunt.prune_baseline(str(baseline_file), current_active)
    assert pruned_count == 1
    assert retained_count == 2

    # Verify pruned baseline content
    content = json.loads(baseline_file.read_text(encoding="utf-8"))
    assert content["clone_count"] == 2
    assert len(content["fingerprints"]) == 2
    # Verify moved clone was retained and synchronized to new file path
    fps_files = [(item["file_a"], item["file_b"]) for item in content["fingerprints"]]
    assert any("src/new_loc.py" in (f1, f2) for f1, f2 in fps_files)

    # Test edge cases: non-existent file, corrupt file, invalid JSON structure
    assert pydoppelgangerhunt.prune_baseline(str(tmp_path / "missing.json"), current_active) == (0, 0)
    corrupt_f = tmp_path / "corrupt_baseline.json"
    corrupt_f.write_text("invalid json content", encoding="utf-8")
    assert pydoppelgangerhunt.prune_baseline(str(corrupt_f), current_active) == (0, 0)
    not_dict_f = tmp_path / "not_dict.json"
    not_dict_f.write_text("[1, 2, 3]", encoding="utf-8")
    assert pydoppelgangerhunt.prune_baseline(str(not_dict_f), current_active) == (0, 0)

    # CLI test: --prune-baseline without baseline specified
    code_missing_base = pydoppelgangerhunt.main([str(tmp_path), "--prune-baseline"])
    assert code_missing_base == 1

    # CLI test: --prune-baseline with non-existent baseline file
    code_not_found = pydoppelgangerhunt.main([str(tmp_path), "--baseline", str(tmp_path / "no_such_file.json"), "--prune-baseline"])
    assert code_not_found == 1

    # CLI test: valid execution with --prune-baseline
    src_dir = tmp_path / "cli_src"
    src_dir.mkdir()
    f1 = src_dir / "mod1.py"
    f2 = src_dir / "mod2.py"
    shared_code = "def compute_val(x, y):\n    res = x * y\n    print(res)\n    return res + 1\n"
    f1.write_text(shared_code, encoding="utf-8")
    f2.write_text(shared_code, encoding="utf-8")

    cli_base = tmp_path / "cli_baseline.json"
    # First record baseline
    record_ret = pydoppelgangerhunt.main([str(src_dir), "--threshold", "0.70", "--min-lines", "3", "--min-tokens", "5", "--record-baseline", str(cli_base)])
    assert record_ret == 0
    assert cli_base.exists()

    # Now prune baseline (nothing pruned, 1 retained, clone suppressed)
    prune_ret = pydoppelgangerhunt.main([str(src_dir), "--threshold", "0.70", "--min-lines", "3", "--min-tokens", "5", "--baseline", str(cli_base), "--prune-baseline"])
    assert prune_ret == 0

def test_cross_namespace_collision_prevention_and_granular_tracking(tmp_path: Path) -> None:
    """Test that identical boilerplate across different modules is disambiguated and tracked granularly."""
    bp_hash = "hash_boilerplate_common"
    u_auth1 = {"file": "auth/views.py", "name": "to_dict", "structural_hash": bp_hash}
    u_auth2 = {"file": "auth/helpers.py", "name": "to_dict", "structural_hash": bp_hash}

    u_bill1 = {"file": "billing/views.py", "name": "to_dict", "structural_hash": bp_hash}
    u_bill2 = {"file": "billing/helpers.py", "name": "to_dict", "structural_hash": bp_hash}

    # Verify extract_unit_namespace
    assert pydoppelgangerhunt.extract_unit_namespace("auth/views.py") == "auth"
    assert pydoppelgangerhunt.extract_unit_namespace("billing/helpers.py") == "billing"
    assert pydoppelgangerhunt.extract_unit_namespace("standalone.py") == "."
    assert pydoppelgangerhunt.extract_unit_namespace("./nested/dir/mod.py") == "nested/dir"

    # Verify namespaced structural fingerprints
    ns_auth = pydoppelgangerhunt.namespaced_structural_fingerprint(u_auth1, u_auth2)
    ns_bill = pydoppelgangerhunt.namespaced_structural_fingerprint(u_bill1, u_bill2)
    assert ns_auth != ns_bill
    assert "auth#hash_boilerplate_common" in ns_auth
    assert "billing#hash_boilerplate_common" in ns_bill

    # Pure structural fingerprint is identical
    pure_auth = pydoppelgangerhunt.pure_structural_fingerprint(u_auth1, u_auth2)
    pure_bill = pydoppelgangerhunt.pure_structural_fingerprint(u_bill1, u_bill2)
    assert pure_auth == pure_bill

    # Record baseline grandfathering ONLY the auth/ boilerplate pair
    base_file = tmp_path / "baseline_disambig.json"
    pydoppelgangerhunt.record_baseline([(0.98, u_auth1, u_auth2)], str(base_file), "test_ns", 0.90)

    loaded_base = pydoppelgangerhunt.load_baseline(str(base_file))

    # Test 1: Scan both clone pairs -> auth is suppressed, billing is NOT (detected as new)
    active_clones = [
        (0.98, u_auth1, u_auth2),
        (0.98, u_bill1, u_bill2),
    ]
    new_clones, suppressed = pydoppelgangerhunt.filter_clones_by_baseline(active_clones, loaded_base)
    assert suppressed == 1
    assert len(new_clones) == 1
    assert new_clones[0][1]["file"] == "billing/views.py"

    # Test 2: Even if auth/ pair is absent, billing/ cannot hijack auth's grandfathered record
    active_bill_only = [(0.98, u_bill1, u_bill2)]
    new_clones_bill, suppressed_bill = pydoppelgangerhunt.filter_clones_by_baseline(active_bill_only, loaded_base)
    assert suppressed_bill == 0
    assert len(new_clones_bill) == 1

    # Test 3: Granular 1-to-1 matching within the same namespace
    u_auth3 = {"file": "auth/extra.py", "name": "to_dict", "structural_hash": bp_hash}
    u_auth4 = {"file": "auth/other.py", "name": "to_dict", "structural_hash": bp_hash}
    two_auth_pairs = [
        (0.98, u_auth1, u_auth2),
        (0.98, u_auth3, u_auth4),
    ]
    new_two, supp_two = pydoppelgangerhunt.filter_clones_by_baseline(two_auth_pairs, loaded_base)
    assert supp_two == 1
    assert len(new_two) == 1
    assert new_two[0][1]["file"] == "auth/extra.py"

    # Test 4: File rename resilience within the same namespace
    u_auth1_renamed = {"file": "auth/auth_views.py", "name": "to_dict", "structural_hash": bp_hash}
    renamed_active = [(0.98, u_auth1_renamed, u_auth2)]
    new_renamed, supp_renamed = pydoppelgangerhunt.filter_clones_by_baseline(renamed_active, loaded_base)
    assert supp_renamed == 1
    assert len(new_renamed) == 0

def test_stale_unstaged_diff_protection_during_baseline_pruning(tmp_path: Path) -> None:
    """Test that prune_baseline protects inactive entries touching unstaged git changes."""
    u_auth1 = {"file": "src/auth/views.py", "name": "login", "structural_hash": "hash_auth_login"}
    u_auth2 = {"file": "src/auth/helpers.py", "name": "login", "structural_hash": "hash_auth_login"}
    u_clean1 = {"file": "src/calc/math.py", "name": "add", "structural_hash": "hash_clean_add"}
    u_clean2 = {"file": "src/calc/utils.py", "name": "add", "structural_hash": "hash_clean_add"}

    base_file = tmp_path / "prune_dirty_baseline.json"
    pydoppelgangerhunt.record_baseline(
        [(0.95, u_auth1, u_auth2), (0.95, u_clean1, u_clean2)],
        str(base_file),
        "test_prune",
        0.90,
    )

    active_clones: List[Any] = []
    dirty_unstaged = {"src/auth/views.py": [(10, 20)]}

    prune_res = pydoppelgangerhunt.prune_baseline(
        str(base_file),
        active_clones,
        unstaged_modified_ranges=dirty_unstaged,
    )
    assert isinstance(prune_res, tuple)
    pruned, retained = prune_res
    assert pruned == 1
    assert retained == 1
    assert prune_res.skipped_dirty_count == 1
    assert prune_res.pruned_count == 1
    assert prune_res.retained_count == 1

    data = json.loads(base_file.read_text(encoding="utf-8"))
    assert data["clone_count"] == 1
    assert data["fingerprints"][0]["file_a"] == "src/auth/views.py"

    # Clean worktree prunes the remaining entry
    prune_res_clean = pydoppelgangerhunt.prune_baseline(
        str(base_file),
        active_clones,
        unstaged_modified_ranges={},
    )
    assert prune_res_clean.pruned_count == 1
    assert prune_res_clean.retained_count == 0
    assert prune_res_clean.skipped_dirty_count == 0

    data_clean = json.loads(base_file.read_text(encoding="utf-8"))
    assert data_clean["clone_count"] == 0
    assert len(data_clean["fingerprints"]) == 0

def test_cli_prune_baseline_with_unstaged_diff(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    """Test CLI output for --prune-baseline when unstaged git changes protect entries."""
    src_dir = tmp_path / "cli_dirty"
    src_dir.mkdir()
    f1 = src_dir / "mod1.py"
    f2 = src_dir / "mod2.py"
    code = "def compute_val(x, y):\n    res = x * y\n    print(res)\n    return res + 1\n"
    f1.write_text(code, encoding="utf-8")
    f2.write_text(code, encoding="utf-8")

    cli_base = tmp_path / "cli_prune_test.json"
    pydoppelgangerhunt.main([
        str(src_dir),
        "--threshold", "0.70",
        "--min-lines", "3",
        "--min-tokens", "5",
        "--record-baseline", str(cli_base),
    ])
    assert cli_base.exists()

    # Now mod2 has different function, mod1 has unstaged changes
    f2.write_text("def different_function():\n    return 42\n", encoding="utf-8")
    norm_f1 = str(f1.resolve()).replace("\\", "/")
    monkeypatch.setattr(
        "pydoppelgangerhunt.git_diff.get_git_modified_line_ranges",
        lambda since_ref=None, repo_root=None: {norm_f1: [(1, 5)]},
    )

    exit_code = pydoppelgangerhunt.main([
        str(src_dir),
        "--threshold", "0.70",
        "--min-lines", "3",
        "--min-tokens", "5",
        "--baseline", str(cli_base),
        "--prune-baseline",
    ])
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "skipped due to unstaged git changes" in captured

def test_defensive_unit_start_end_none_handling(tmp_path: Path) -> None:
    """Verifies that units with None start or end lines do not crash with TypeError."""
    from pydoppelgangerhunt.baseline import clone_pair_fingerprint, record_baseline
    from pydoppelgangerhunt.clustering import unit_key
    from pydoppelgangerhunt.fixer import check_units_overlap, filter_overlapping_clone_units, refactor_module_units

    u_null_bounds: Dict[str, Any] = {
        "file": str(tmp_path / "mod.py"),
        "start": None,
        "end": None,
        "name": None,
    }
    u_null_bounds2: Dict[str, Any] = {
        "file": str(tmp_path / "mod.py"),
        "start": None,
        "end": None,
        "name": None,
    }

    # Should not raise TypeError: int() argument must be ... not 'NoneType'
    key = unit_key(u_null_bounds)
    assert ":1-1:unit" in key

    assert check_units_overlap(u_null_bounds, u_null_bounds2) is True

    retained = filter_overlapping_clone_units([u_null_bounds, u_null_bounds2])
    assert len(retained) == 1

    fp = clone_pair_fingerprint(u_null_bounds, u_null_bounds2)
    assert "unit" in fp

    base_file = str(tmp_path / "base.json")
    saved = record_baseline([(1.0, u_null_bounds, u_null_bounds2)], base_file, "target", 0.8)
    assert Path(saved).is_file()

    out = refactor_module_units("x = 1\n", [])
    assert out == "x = 1\n"

def test_block_termination_git_blame_baseline_match_and_html_report(tmp_path: Path) -> None:
    """Verifies edge cases across block termination, git blame, baseline matching, and HTML reporting."""
    from pydoppelgangerhunt.fixer._df_block_flow import (
        _analyze_block_assignment,
        _block_terminates,
    )
    from pydoppelgangerhunt.fixer._df_with_rules import _walrus_assignment_in_expr
    from pydoppelgangerhunt.git_diff import get_git_blame_info
    from pydoppelgangerhunt.baseline import _match_clone_record, prune_baseline
    from pydoppelgangerhunt.reporters import generate_html_report
    import unittest.mock as mock

    # 1. _block_terminates on try-except-else terminating branches
    tree_term = ast.parse(
        "try:\n    x = 1\nexcept Exception:\n    return 2\nelse:\n    return 3\n"
    )
    assert _block_terminates(tree_term.body) is True

    tree_nonterm1 = ast.parse(
        "try:\n    return 1\nexcept Exception:\n    pass\n"
    )
    assert _block_terminates(tree_nonterm1.body) is False

    tree_nonterm2 = ast.parse(
        "try:\n    x = 1\nexcept Exception:\n    return 2\nelse:\n    pass\n"
    )
    assert _block_terminates(tree_nonterm2.body) is False

    # 2. _analyze_block_assignment with orelse deletions and unconditional deletion discarding
    # 2a. Deletion in else clause demoted to conditional
    tree_del_else = ast.parse(
        "x = 10\ntry:\n    pass\nexcept Exception:\n    pass\nelse:\n    del x\n"
    )
    d_else, c_else = _analyze_block_assignment(tree_del_else.body)
    assert "x" not in d_else
    assert "x" in c_else

    # 2b. Unconditional deletion in both try and except discarded from definite and conditional
    tree_del_both = ast.parse(
        "x = 10\ntry:\n    del x\nexcept Exception:\n    del x\n"
    )
    d_both, c_both = _analyze_block_assignment(tree_del_both.body)
    assert "x" not in d_both
    assert "x" not in c_both

    # 2c. Unconditional deletion in try with terminating except handler
    tree_del_term = ast.parse(
        "x = 10\ntry:\n    del x\nexcept Exception:\n    return 1\n"
    )
    d_term, c_term = _analyze_block_assignment(tree_del_term.body)
    assert "x" not in d_term
    assert "x" not in c_term

    # 3. _walrus_assignment_in_expr in AST slice bounds
    tree_slice = ast.parse("y = a[(b := 1) : (c := 2)]")
    assert isinstance(tree_slice.body[0], ast.Assign)
    d_sl, c_sl = _walrus_assignment_in_expr(tree_slice.body[0].value)
    assert "b" in (d_sl | c_sl)
    assert "c" in (d_sl | c_sl)

    # 4. get_git_blame_info with out-of-order headers without author line
    with mock.patch("pydoppelgangerhunt.git_diff._run_git_command") as mock_git:
        mock_git.return_value = (
            "0000000000000000000000000000000000000001 1 1 1\n"
            "author-time 1700000000\n"
            "summary Initial commit\n"
        )
        blame = get_git_blame_info("test.py", 1, 5)
        assert blame["author"] == "Unknown"
        assert blame["timestamp"] == 1700000000

    # 5. _match_clone_record and prune_baseline with None name_a and name_b values
    c_keys = {
        "fp": "fp",
        "sfp": "sfp",
        "ns_sfp": "ns_sfp",
        "pure_sfp": "pure_sfp",
        "namespaces": ["ns_a", "ns_b"],
        "names": ["name_a", "name_b"],
    }
    unconsumed = [
        {
            "pure_structural_fingerprint": "pure_sfp",
            "hash_a": "h1",
            "hash_b": "h2",
            "name_a": None,
            "name_b": None,
        }
    ]
    # Verify no TypeError '<' not supported between instances of 'NoneType'
    matched = _match_clone_record(c_keys, unconsumed)
    assert matched is not None

    b_file = tmp_path / "baseline.json"
    b_file.write_text(
        '{"fingerprints": [{"pure_structural_fingerprint": "pure_sfp", "hash_a": "h1", "hash_b": "h2", "name_a": null, "name_b": null}]}',
        encoding="utf-8",
    )
    pruned_cnt, retained_cnt = prune_baseline(str(b_file), [])
    assert pruned_cnt == 1
    assert retained_cnt == 0

    # 6. HTML entity escaping in generate_html_report
    u_special_1 = {
        "file": "pkg/foo.py",
        "start": 1,
        "end": 2,
        "name": "<lambda>",
    }
    u_special_2 = {
        "file": "pkg/bar.py",
        "start": 1,
        "end": 2,
        "name": "<listcomp>",
    }
    html_out = generate_html_report([(0.9, u_special_1, u_special_2)], "My <Package>", 0.8)
    assert "&lt;lambda&gt;" in html_out
    assert "&lt;listcomp&gt;" in html_out
    assert "My &lt;Package&gt;" in html_out

def test_windows_path_case_insensitivity_and_unicode_resilience(tmp_path: Any, monkeypatch: Any) -> None:
    """Verifies Windows case-insensitive path matching, UnicodeDecodeError resilience, and markdown table escaping."""
    import sys
    from pydoppelgangerhunt.baseline import load_baseline, prune_baseline
    from pydoppelgangerhunt.config import (
        find_matching_path_value,
        init_tool_configuration,
        paths_match_boundary,
    )
    from pydoppelgangerhunt.fixer import generate_refactoring_patch
    from pydoppelgangerhunt.fixer.binding import (
        _is_same_file_path,
        _populate_unit_receiver_metadata,
    )
    from pydoppelgangerhunt.reporters import format_markdown_summary

    # 1. Windows case-insensitive boundary path matching
    monkeypatch.setattr(sys, "platform", "win32")
    assert paths_match_boundary("C:/Project/Sub/Engine.py", "c:/project/sub/engine.py")
    assert paths_match_boundary("C:/Project/Sub/Engine.py", "sub/engine.py")
    assert paths_match_boundary("sub/engine.py", "C:/Project/Sub/Engine.py")
    assert not paths_match_boundary("C:/Project/Sub/Other.py", "sub/engine.py")

    # 2. find_matching_path_value with Windows case insensitivity
    data_map = {"c:/repo/sub/module.py": 42}
    val = find_matching_path_value("C:/Repo/Sub/Module.py", data_map)
    assert val == 42
    val_rel = find_matching_path_value("sub/module.py", data_map)
    assert val_rel == 42
    assert find_matching_path_value("experiments/run#1.ipynb#cell_3", {"experiments/run#1.ipynb": 100}) == 100

    # 3. _is_same_file_path using boundary matching and notebook cell anchor equality
    assert _is_same_file_path("./Sub/Module.ipynb#cell1", "sub/module.ipynb#cell_1")
    assert not _is_same_file_path("./Sub/Module.ipynb#cell1", "sub/module.ipynb#cell_2")
    assert not _is_same_file_path("./Sub/Module.ipynb#cell1", "sub/module.ipynb")
    assert _is_same_file_path("C:/Repo/Sub/Module.py", "c:/repo/sub/module.py")
    assert _is_same_file_path("C:/Repo/Sub/Module.py", "sub/module.py", repo_root="C:/Repo")
    assert not _is_same_file_path("C:/Repo/Sub/Module.py", "sub/module.py")

    # 4. UnicodeDecodeError resilience across file reading
    bad_file = tmp_path / "corrupted.py"
    bad_file.write_bytes(b"\x80\xff\xfe\x00\x01not-utf8")
    u_corrupt = {"file": str(bad_file), "start": 1, "end": 2, "name": "bad"}

    # _populate_unit_receiver_metadata does not raise
    _populate_unit_receiver_metadata(u_corrupt, repo_root=str(tmp_path))
    assert u_corrupt.get("receiver_kind") is None

    # generate_refactoring_patch skips corrupted files gracefully
    patch = generate_refactoring_patch([(1.0, u_corrupt, u_corrupt)], repo_root=str(tmp_path))
    assert patch == ""

    # load_baseline and prune_baseline with non-UTF8 baseline file
    bad_baseline = tmp_path / "bad_baseline.json"
    bad_baseline.write_bytes(b"\xff\xfe\x00corrupt")
    base_fps = load_baseline(str(bad_baseline))
    assert len(base_fps) == 0

    pruned = prune_baseline(str(bad_baseline), [])
    assert pruned.pruned_count == 0

    # init_tool_configuration with non-UTF8 pyproject.toml leaves file untouched and uses standalone config
    bad_pyproject = tmp_path / "pyproject.toml"
    bad_bytes = b"\x80\xff[project]\nname='bad'\n"
    bad_pyproject.write_bytes(bad_bytes)
    res_cfg = init_tool_configuration(str(tmp_path))
    assert bad_pyproject.read_bytes() == bad_bytes
    assert ".pydoppelgangerhunt.toml" in res_cfg

    # 5. Markdown table escaping for pipe characters in package names
    stats_with_pipe = {
        "dry_score": 95.0,
        "grade": "A",
        "sloc": 1000,
        "dloc": 50,
        "duplication_pct": 5.0,
        "clone_pairs": 1,
        "clone_families": 1,
        "package_sloc": {"pkg|with|pipes": 500, "normal_pkg": 500},
    }
    summary = format_markdown_summary(stats_with_pipe, "test_repo")
    assert "| `pkg\\|with\\|pipes` | 500 |" in summary
    assert "| `normal_pkg` | 500 |" in summary

def test_notebook_source_code_and_matcher_path_robustness(tmp_path: Any) -> None:
    """Verifies notebook cell source extraction, clone diffing, and matcher/baseline path equivalence."""
    from pydoppelgangerhunt.baseline import (
        clone_pair_fingerprint,
        clone_pair_structural_fingerprint,
        extract_unit_namespace,
        record_baseline,
    )
    from pydoppelgangerhunt.matcher import merge_adjacent_clones, suppress_subclones
    from pydoppelgangerhunt.reporters import (
        extract_unit_source_code,
        format_sarif_report,
        generate_clone_diff,
    )

    # 1. extract_unit_source_code and generate_clone_diff from Jupyter Notebook code cells
    nb_content = {
        "cells": [
            {
                "cell_type": "code",
                "source": ["def calc(x):\n", "    y = x * 2\n", "    return y\n"],
            },
            {
                "cell_type": "code",
                "source": ["def calc(x):\n", "    y = x * 3\n", "    return y\n"],
            },
        ]
    }
    nb_path = tmp_path / "notebook.ipynb"
    nb_path.write_text(json.dumps(nb_content), encoding="utf-8")

    u1 = {"file": f"{nb_path}#cell_1", "start": 1, "end": 3, "name": "calc"}
    u2 = {"file": f"{nb_path}#cell_2", "start": 1, "end": 3, "name": "calc"}

    lines1 = extract_unit_source_code(u1, repo_root=str(tmp_path))
    assert lines1 == ["def calc(x):\n", "    y = x * 2\n", "    return y\n"]

    diff_text = generate_clone_diff(u1, u2, repo_root=str(tmp_path))
    assert "-    y = x * 2" in diff_text
    assert "+    y = x * 3" in diff_text

    # Out-of-bounds cell index fallback
    u_oob = {"file": f"{nb_path}#cell_99", "start": 1, "end": 3, "name": "oob"}
    lines_oob = extract_unit_source_code(u_oob, repo_root=str(tmp_path))
    assert lines_oob == []


    # 2. format_sarif_report normalizes leading dot-slash and strips synthetic cell anchors from artifact URI
    u_dot_cell = {"file": "./notebook.ipynb#cell_1", "start": 1, "end": 3, "name": "calc"}
    sarif = format_sarif_report([(1.0, u_dot_cell, u_dot_cell)], "repo", 0.9)
    uri = sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
    assert uri == "notebook.ipynb"

    # 3. merge_adjacent_clones consolidates hits across dot-slash file representations
    u1_w1 = {"file": "./mod.py", "name": "f:w1", "start": 10, "end": 15, "lines": 6, "shingles": {"s1"}, "token_count": 20, "kind": "sliding_window"}
    u2_w1 = {"file": "mod.py", "name": "g:w1", "start": 30, "end": 35, "lines": 6, "shingles": {"s1"}, "token_count": 20, "kind": "sliding_window"}
    u1_w2 = {"file": "mod.py", "name": "f:w2", "start": 11, "end": 16, "lines": 6, "shingles": {"s2"}, "token_count": 20, "kind": "sliding_window"}
    u2_w2 = {"file": "./mod.py", "name": "g:w2", "start": 31, "end": 36, "lines": 6, "shingles": {"s2"}, "token_count": 20, "kind": "sliding_window"}

    merged = merge_adjacent_clones([(1.0, u1_w1, u2_w1), (1.0, u1_w2, u2_w2)], line_tolerance=2)
    assert len(merged) == 1
    assert merged[0][1]["start"] == 10
    assert merged[0][1]["end"] == 16

    # 4. suppress_subclones eliminates redundant sub-clones across dot-slash file representations
    u_parent1 = {"file": "./worker.py", "name": "worker", "start": 1, "end": 50, "token_count": 100}
    u_parent2 = {"file": "worker.py", "name": "worker2", "start": 1, "end": 50, "token_count": 100}
    u_child1 = {"file": "worker.py", "name": "worker:w1", "start": 10, "end": 25, "token_count": 30}
    u_child2 = {"file": "./worker.py", "name": "worker2:w1", "start": 10, "end": 25, "token_count": 30}

    suppressed = suppress_subclones([(1.0, u_parent1, u_parent2), (0.98, u_child1, u_child2)])
    assert len(suppressed) == 1
    assert suppressed[0][1]["name"] == "worker"

    # 5. baseline fingerprint and recording path normalization
    u_b1 = {"file": "./core/engine.py", "start": 5, "end": 15, "name": "run", "tokens": ["a", "b"]}
    u_b2 = {"file": "core/engine.py", "start": 5, "end": 15, "name": "run", "tokens": ["a", "b"]}
    assert clone_pair_fingerprint(u_b1, u_b1) == clone_pair_fingerprint(u_b2, u_b2)
    assert clone_pair_structural_fingerprint(u_b1, u_b1) == clone_pair_structural_fingerprint(u_b2, u_b2)
    assert extract_unit_namespace("./core/engine.py") == "core"

    base_json = tmp_path / "baseline.json"
    record_baseline([(1.0, u_b1, u_b2)], str(base_json), "repo", 0.9)
    base_data = json.loads(base_json.read_text(encoding="utf-8"))
    assert base_data["fingerprints"][0]["file_a"] == "core/engine.py"
    assert base_data["fingerprints"][0]["file_b"] == "core/engine.py"

def test_git_diff_metrics_matcher_clustering(tmp_path: Path) -> None:
    """Verifies git diff hunk parsing, blame parsing, UnionFind rank orders,

    metrics relative package path resolution, matcher edge cases, and coverage readers.
    """
    # pylint: disable=protected-access,import-outside-toplevel
    import sqlite3
    from pydoppelgangerhunt.baseline import clone_pair_fingerprint, prune_baseline
    from pydoppelgangerhunt.coverage import _read_sqlite_coverage, _read_xml_coverage
    from pydoppelgangerhunt.git_diff import (
        _run_git_command,
        get_git_blame_info,
        get_git_modified_line_ranges,
    )
    from pydoppelgangerhunt.matcher import (
        _split_exemption_endpoint,
        call_sequence_similarity,
        compute_pair_similarity,
        jaccard_similarity,
        merge_adjacent_clones,
        tfidf_multiset_jaccard_similarity,
    )

    # 1. git_diff: parse_git_diff_hunks single-line hunks and deleted-file bleed prevention
    diff_data = (
        "--- a/file_one.py\n"
        "+++ b/file_one.py\n"
        "@@ -10 +10 @@\n"
        "+added_single_line\n"
        "--- a/file_deleted.py\n"
        "+++ /dev/null\n"
        "@@ -1,5 +0,0 @@\n"
        "-deleted_line\n"
        "--- a/file_two.py\n"
        "+++ b/file_two.py\n"
        "@@ -20,2 +20,2 @@\n"
        "+line20\n+line21\n"
    )
    parsed_hunks = parse_git_diff_hunks(diff_data)
    assert parsed_hunks.get("file_one.py") == [(10, 10)]
    assert "file_deleted.py" not in parsed_hunks
    assert parsed_hunks.get("file_two.py") == [(20, 21)]

    # 2. git_diff: _run_git_command exception safety and range queries
    with mock.patch("subprocess.run", side_effect=OSError("binary failure")):
        assert _run_git_command(["status"]) is None

    mock_diff = "+++ b/target_mod.py\n@@ -5,3 +5,3 @@\n"
    with mock.patch("pydoppelgangerhunt.git_diff._run_git_command", return_value=mock_diff):
        ranges = get_git_modified_line_ranges(since_ref="HEAD~1")
        assert "target_mod.py" in ranges

    with mock.patch("pydoppelgangerhunt.git_diff._run_git_command", return_value=None):
        assert get_git_modified_line_ranges() == {}

    # 3. git_diff: filter_clones_by_git_diff empty ranges & both_units flag
    unit_alpha = {"file": "mod_a.py", "start": 5, "end": 15}
    unit_beta = {"file": "mod_b.py", "start": 5, "end": 15}
    clone_candidate = [(0.92, unit_alpha, unit_beta)]
    assert filter_clones_by_git_diff(clone_candidate, {}) == []

    matched_ranges = {"mod_a.py": [(5, 10)], "mod_b.py": [(5, 10)]}
    both_filtered = filter_clones_by_git_diff(
        clone_candidate, matched_ranges, both_units=True
    )
    assert len(both_filtered) == 1

    # 4. git_diff: get_git_blame_info empty file and invalid timestamp handling
    blame_empty = get_git_blame_info("", 1, 5)
    assert blame_empty["author"] == "Unknown"

    porcelain_sample = (
        "fedcba9876543210fedcba9876543210fedcba98 1 1 1\n"
        "author Dev Master\n"
        "author-time not_a_valid_integer\n"
        "summary Patch update\n"
        "\tval = 42\n"
    )
    with mock.patch("pydoppelgangerhunt.git_diff._run_git_command", return_value=porcelain_sample):
        blame_res = get_git_blame_info("mod_a.py", 1, 1)
        assert blame_res["commit"] == "fedcba98"
        assert blame_res["author"] == "Dev Master"
        assert blame_res["timestamp"] == 0

    # 5. UnionFind: rank orders and self-union branch coverage
    uf = UnionFind()
    assert uf.find("item_solo") == "item_solo"
    root_1 = uf.union("elem_a", "elem_b")
    root_2 = uf.union("elem_c", "elem_d")
    assert uf.union("elem_e", "elem_c") == root_2
    assert uf.union("elem_c", "elem_f") == root_2
    assert uf.union("elem_a", "elem_a") == root_1

    # 6. clustering: tolerance-floor rejection and medoid sub-threshold rejection
    cand_1 = {"file": "c1.py", "name": "f1", "start": 1, "end": 10}
    cand_2 = {"file": "c2.py", "name": "f2", "start": 1, "end": 10}
    fams_tol = cluster_clone_families(
        [(0.77, cand_1, cand_2)],
        linkage="complete",
        min_similarity_floor=0.80,
        linkage_tolerance=0.05,
    )
    assert len(fams_tol) == 0

    cand_3 = {"file": "c3.py", "name": "f3", "start": 1, "end": 10}
    # In medoid linkage, cand_3 cannot merge with {cand_1, cand_2} because sim(cand_2, cand_3) < floor
    fams_med = cluster_clone_families(
        [(0.95, cand_1, cand_2), (0.75, cand_2, cand_3)],
        linkage="medoid",
        min_similarity_floor=0.80,
    )
    assert len(fams_med) == 1
    assert fams_med[0]["member_count"] == 2

    # 7. metrics: package_sloc relative to target_dir and OSError handling
    stat_root = tmp_path / "repo_metrics"
    svc_sub = stat_root / "services_pkg"
    svc_sub.mkdir(parents=True)
    (svc_sub / "handler.py").write_text("def run_job():\n    return 100\n", encoding="utf-8")
    (stat_root / "entrypoint.py").write_text("import sys\n", encoding="utf-8")

    stats = compute_repository_dry_stats(str(stat_root), [])
    assert "services_pkg" in stats["package_sloc"]

    with mock.patch("builtins.open", side_effect=OSError("Disk read failure")):
        stats_error = compute_repository_dry_stats(str(stat_root), [])
        assert stats_error["sloc"] == 0

    # 8. matcher: empty fallbacks, exemptions, and alternative similarity modes
    assert jaccard_similarity(set(), set()) == 0.0
    assert call_sequence_similarity([], []) == 0.0
    assert tfidf_multiset_jaccard_similarity({}, {}, {}) == 0.0
    assert merge_adjacent_clones([]) == []

    assert _split_exemption_endpoint("no_colon_path") == ("no_colon_path", None)
    assert _split_exemption_endpoint("file.py:sym") == ("file.py", "sym")

    unit_trace_1 = {"calls": ["step_a", "step_b", "step_c"]}
    unit_trace_2 = {"calls": ["step_a", "step_b", "step_c"]}
    assert compute_pair_similarity(unit_trace_1, unit_trace_2, call_sequences=True) == 1.0

    unit_vec_1 = {"vector": {"tok_x": 3, "tok_y": 1}, "shingles": set()}
    unit_vec_2 = {"vector": {"tok_x": 3, "tok_y": 1}, "shingles": set()}
    idf_map = {"tok_x": 1.2, "tok_y": 1.8}
    assert compute_pair_similarity(
        unit_vec_1, unit_vec_2, tfidf=True, bag_of_tokens=True, idf_weights=idf_map
    ) == 1.0

    # 9. baseline: plain set consumable suppression and prune error recovery
    u_base_1 = {"file": "b1.py", "name": "fn1", "tokens": ["tok_a", "tok_b"], "start": 1, "end": 10}
    u_base_2 = {"file": "b2.py", "name": "fn2", "tokens": ["tok_a", "tok_b"], "start": 1, "end": 10}
    fp_base = clone_pair_fingerprint(u_base_1, u_base_2)
    plain_fp_set = {fp_base}
    rem, supp = filter_clones_by_baseline([(0.95, u_base_1, u_base_2)], plain_fp_set)
    assert supp == 1
    assert len(rem) == 0

    with mock.patch(
        "pydoppelgangerhunt.git_diff.get_git_modified_line_ranges",
        side_effect=RuntimeError("git failure"),
    ):
        base_doc = {"fingerprints": [99999, "legacy_raw_str", {"fingerprint": "dict_raw"}]}
        base_file = tmp_path / "mock_baseline.json"
        base_file.write_text(json.dumps(base_doc), encoding="utf-8")
        prune_res = prune_baseline(str(base_file), active_clones=[])
        assert prune_res.pruned_count == 2
        assert prune_res.retained_count == 0
        assert prune_res.skipped_dirty_count == 0
        assert prune_res == (2, 0)

    # 10. coverage: SQLite bit bounds & unmapped IDs, and XML parse exceptions
    db_cov = tmp_path / ".coverage_bit_bounds"
    db_conn = sqlite3.connect(str(db_cov))
    db_c = db_conn.cursor()
    db_c.execute("CREATE TABLE file (id INTEGER PRIMARY KEY, path TEXT)")
    db_c.execute("CREATE TABLE line_bits (file_id INTEGER, num_bits INTEGER, bits BLOB)")
    db_c.execute("INSERT INTO file VALUES (1, 'recorded.py')")
    db_c.execute("INSERT INTO line_bits VALUES (1, 2, ?)", (b"\xff",))
    db_c.execute("INSERT INTO line_bits VALUES (888, 5, ?)", (b"\xff",))
    db_conn.commit()
    db_conn.close()

    cov_result = _read_sqlite_coverage(str(db_cov))
    assert cov_result.get("recorded.py") == {1, 2}

    xml_cov = tmp_path / "cov_malformed.xml"
    xml_cov.write_text(
        "<coverage><project><package><classes><class filename='m.py'>"
        "<lines><line number='not_a_num' hits='1'/></lines></class></classes></package></project></coverage>",
        encoding="utf-8",
    )
    assert _read_xml_coverage(str(xml_cov)) == {"m.py": set()}
    xml_cov.write_text("<<<NOT_XML>>>", encoding="utf-8")
    assert _read_xml_coverage(str(xml_cov)) == {}

def test_multiline_toml_and_baseline_disambiguation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests multi-line TOML array parsing in zero-dep fallback, baseline structural reconstruction, and record disambiguation."""
    # pylint: disable=import-outside-toplevel
    import builtins
    from pydoppelgangerhunt.baseline import (
        _match_clone_record,
        _record_matches_names,
        load_baseline,
        prune_baseline,
    )
    from pydoppelgangerhunt.config import _parse_toml_array_value, load_toml_section

    # 1. Direct _parse_toml_array_value validation
    assert _parse_toml_array_value("['alpha', 'beta']") == ["alpha", "beta"]
    assert _parse_toml_array_value("[ 10, 2.5, true, false, 'text' ]") == [
        10,
        2.5,
        True,
        False,
        "text",
    ]
    assert not _parse_toml_array_value("")

    # 2. Multi-line TOML array parsing via zero-dependency line fallback
    multiline_toml = tmp_path / "multiline.toml"
    multiline_toml.write_text(
        """[tool.pydoppelgangerhunt]
threshold = 0.88 # inline comment
exclude = [
    "venv", # comment 1
    ".venv",
    "build",
    "dist",
]
flags = [
    true,
    false,
]
values = [ 10, 20, 30 ]
""",
        encoding="utf-8",
    )
    orig_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("tomli", "tomllib"):
            raise ImportError("mocked no toml parser")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    cfg = load_toml_section(multiline_toml, "pydoppelgangerhunt")
    assert cfg.get("threshold") == 0.88
    assert cfg.get("exclude") == ["venv", ".venv", "build", "dist"]
    assert cfg.get("flags") == [True, False]
    assert cfg.get("values") == [10, 20, 30]
    monkeypatch.undo()

    # 3. Baseline structural fingerprint reconstruction in load_baseline and prune_baseline
    base_json = tmp_path / "legacy_base.json"
    base_json.write_text(
        json.dumps({
            "version": "1.3.0",
            "fingerprints": [
                {
                    "file_a": "pkg/mod_a.py",
                    "name_a": "compute",
                    "hash_a": "aaaa111122223333",
                    "file_b": "pkg/mod_b.py",
                    "name_b": "calculate",
                    "hash_b": "bbbb111122223333",
                }
            ],
        }),
        encoding="utf-8",
    )
    loaded_base = load_baseline(str(base_json))
    assert len(loaded_base.records) == 1
    rec = loaded_base.records[0]
    expected_sfp = "pkg/mod_a.py#aaaa111122223333 <===> pkg/mod_b.py#bbbb111122223333"
    assert rec.get("structural_fingerprint") == expected_sfp
    assert expected_sfp in loaded_base

    u1 = {"file": "pkg/mod_a.py", "name": "new_compute", "structural_hash": "aaaa111122223333"}
    u2 = {"file": "pkg/mod_b.py", "name": "new_calc", "structural_hash": "bbbb111122223333"}
    prune_res = prune_baseline(str(base_json), [(0.95, u1, u2)], unstaged_modified_ranges={})
    assert prune_res.retained_count == 1
    assert prune_res.pruned_count == 0

    # 4. _match_clone_record Pass 1 disambiguation prioritizing matching structural hash
    rec_stale = {
        "fingerprint": "service.py:worker <===> client.py:worker",
        "structural_fingerprint": "service.py#old1 <===> client.py#old2",
        "name_a": "worker",
        "name_b": "worker",
    }
    rec_fresh = {
        "fingerprint": "service.py:worker <===> client.py:worker",
        "structural_fingerprint": "service.py#new1 <===> client.py#new2",
        "name_a": "worker",
        "name_b": "worker",
    }
    keys_p1 = {
        "fp": "service.py:worker <===> client.py:worker",
        "sfp": "service.py#new1 <===> client.py#new2",
        "ns_sfp": "dummy",
        "pure_sfp": "dummy",
        "namespaces": [".", "."],
        "names": ["worker", "worker"],
    }
    matched_p1 = _match_clone_record(keys_p1, [rec_stale, rec_fresh])
    assert matched_p1 is rec_fresh

    # 5. _match_clone_record Pass 3/4 disambiguation prioritizing symbol names
    rec_diff_names = {
        "namespaced_structural_fingerprint": "pkg#h1 <===> pkg#h2",
        "pure_structural_fingerprint": "h1 <===> h2",
        "namespace_a": "pkg",
        "namespace_b": "pkg",
        "name_a": "alpha",
        "name_b": "beta",
    }
    rec_same_names = {
        "namespaced_structural_fingerprint": "pkg#h1 <===> pkg#h2",
        "pure_structural_fingerprint": "h1 <===> h2",
        "namespace_a": "pkg",
        "namespace_b": "pkg",
        "name_a": "worker",
        "name_b": "worker",
    }
    assert _record_matches_names(rec_same_names, ["worker", "worker"]) is True
    assert _record_matches_names(rec_diff_names, ["worker", "worker"]) is False

    keys_ns = {
        "fp": "nomatch",
        "sfp": "nomatch",
        "ns_sfp": "pkg#h1 <===> pkg#h2",
        "pure_sfp": "h1 <===> h2",
        "namespaces": ["pkg", "pkg"],
        "names": ["worker", "worker"],
    }
    matched_ns = _match_clone_record(keys_ns, [rec_diff_names, rec_same_names])
    assert matched_ns is rec_same_names

def test_control_flow_hazards_and_baseline_pruning(tmp_path: Path) -> None:
    """Verifies that generate_refactoring_patch declines units with naked loop controls,

    and prune_baseline correctly uses sfp_to_clone and name disambiguation across identical hashes.
    """
    from pydoppelgangerhunt.baseline import prune_baseline  # pylint: disable=import-outside-toplevel

    # 1. Test generate_refactoring_patch with naked break and naked continue
    loop_code = (
        "def process_items(items: list) -> None:\n"
        "    for x in items:\n"
        "        if x < 0:\n"
        "            break\n"
        "        if x == 0:\n"
        "            continue\n"
        "        print(x)\n"
    )
    src_file = tmp_path / "proc.py"
    src_file.write_text(loop_code, encoding="utf-8")

    u_break = {
        "file": str(src_file),
        "start": 3,
        "end": 4,
        "name": "process_items:If_break",
        "kind": "compound_block",
    }
    u_continue = {
        "file": str(src_file),
        "start": 5,
        "end": 6,
        "name": "process_items:If_continue",
        "kind": "compound_block",
    }

    # Patch generation should decline (return empty string) for naked_break and naked_continue
    patch_break = generate_refactoring_patch([(0.95, u_break, u_break)], repo_root=str(tmp_path))
    assert patch_break == ""

    patch_continue = generate_refactoring_patch([(0.95, u_continue, u_continue)], repo_root=str(tmp_path))
    assert patch_continue == ""

    # 2. Test prune_baseline sfp_to_clone and name-disambiguated ns_sfp_to_clones
    base_json = tmp_path / "baseline_multi.json"
    data = {
        "version": "1.3.0",
        "created_at": "2026-01-01T00:00:00+00:00",
        "target": ".",
        "threshold": 0.8,
        "clone_count": 2,
        "fingerprints": [
            {
                "file_a": "pkg/mod1.py",
                "name_a": "alpha",
                "hash_a": "1111222233334444",
                "file_b": "pkg/mod1.py",
                "name_b": "beta",
                "hash_b": "1111222233334444",
            },
            {
                "file_a": "pkg/mod2.py",
                "name_a": "gamma",
                "hash_a": "1111222233334444",
                "file_b": "pkg/mod2.py",
                "name_b": "delta",
                "hash_b": "1111222233334444",
            },
        ],
    }
    base_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # Active clones: pair in mod1 was renamed from beta -> beta_renamed, while mod2 pair is active as-is
    u_m1_a = {"file": "pkg/mod1.py", "name": "alpha", "structural_hash": "1111222233334444"}
    u_m1_b = {"file": "pkg/mod1.py", "name": "beta_renamed", "structural_hash": "1111222233334444"}
    u_m2_a = {"file": "pkg/mod2.py", "name": "gamma", "structural_hash": "1111222233334444"}
    u_m2_b = {"file": "pkg/mod2.py", "name": "delta", "structural_hash": "1111222233334444"}

    active = [
        (0.95, u_m1_a, u_m1_b),
        (0.95, u_m2_a, u_m2_b),
    ]
    res = prune_baseline(str(base_json), active, unstaged_modified_ranges={})
    assert res.retained_count == 2
    assert res.pruned_count == 0

    saved_data = json.loads(base_json.read_text(encoding="utf-8"))
    recs = saved_data["fingerprints"]
    # mod1 record should be updated to beta_renamed, without adopting mod2's file path
    m1_rec = next(r for r in recs if r["file_a"] == "pkg/mod1.py")
    assert m1_rec["name_b"] == "beta_renamed"
    assert m1_rec["file_b"] == "pkg/mod1.py"

    m2_rec = next(r for r in recs if r["file_a"] == "pkg/mod2.py")
    assert m2_rec["name_b"] == "delta"
    assert m2_rec["file_b"] == "pkg/mod2.py"

def test_baseline_hash_unpacking_and_prune_synchronization(tmp_path: Path) -> None:
    """Verifies that load_baseline unpacks pure structural hashes and prune_baseline synchronizes self-healed records."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        load_baseline,
        prune_baseline,
    )

    # 1. Baseline file with pure_structural_fingerprint but missing explicit hash_a and hash_b
    b_file = tmp_path / "baseline_legacy.json"
    b_file.write_text(
        json.dumps({
            "version": "1.2.0",
            "fingerprints": [
                {
                    "fingerprint": "a.py:f1 <===> b.py:f2",
                    "pure_structural_fingerprint": "1111222233334444 <===> 5555666677778888",
                }
            ],
        }),
        encoding="utf-8",
    )
    loaded = load_baseline(str(b_file))
    rec = loaded.records[0]
    assert rec["hash_a"] == "1111222233334444"
    assert rec["hash_b"] == "5555666677778888"

    # 2. Self-healing in prune_baseline synchronizes pure_structural_fingerprint, hash_a, and hash_b
    from pydoppelgangerhunt.baseline import clone_pair_structural_fingerprint  # pylint: disable=import-outside-toplevel

    u1 = {"file": "mod1.py", "name": "f1_renamed", "tokens": ["x", "+", "1"]}
    u2 = {"file": "mod2.py", "name": "f2_renamed", "tokens": ["y", "+", "2"]}
    sfp_orig = clone_pair_structural_fingerprint(u1, u2)
    b_file2 = tmp_path / "baseline_healing.json"
    b_file2.write_text(
        json.dumps({
            "version": "1.2.0",
            "fingerprints": [
                {
                    "fingerprint": "old1.py:f1 <===> old2.py:f2",
                    "structural_fingerprint": sfp_orig,
                }
            ],
        }),
        encoding="utf-8",
    )
    active_clones = [(1.0, u1, u2)]

    res = prune_baseline(str(b_file2), active_clones, unstaged_modified_ranges={})
    assert res.retained_count == 1
    updated_data = json.loads(b_file2.read_text(encoding="utf-8"))
    updated_rec = updated_data["fingerprints"][0]
    assert updated_rec["file_a"] == "mod1.py"
    assert "pure_structural_fingerprint" in updated_rec
    assert "hash_a" in updated_rec
    assert "hash_b" in updated_rec

def test_baseline_backward_compatibility_v10_to_v13(tmp_path: Path) -> None:
    """Verifies that legacy baseline files (v1.0.0 - v1.3.0) load cleanly with corpus_calibration=None."""
    from pydoppelgangerhunt.baseline import load_baseline  # pylint: disable=import-outside-toplevel

    for version in ["1.0.0", "1.1.0", "1.2.0", "1.3.0"]:
        legacy_file = tmp_path / f"baseline_{version}.json"
        legacy_file.write_text(
            json.dumps({
                "version": version,
                "target": "pkg",
                "threshold": 0.90,
                "fingerprints": [
                    "pkg/a.py:foo <===> pkg/b.py:bar",
                    {
                        "fingerprint": "pkg/c.py:c1 <===> pkg/d.py:d1",
                        "structural_fingerprint": "pkg/c.py#111 <===> pkg/d.py#222",
                    },
                ],
            }),
            encoding="utf-8",
        )
        loaded = load_baseline(str(legacy_file))
        assert loaded.corpus_calibration is None
        assert "pkg/a.py:foo <===> pkg/b.py:bar" in loaded
        assert "pkg/c.py#111 <===> pkg/d.py#222" in loaded

def test_red_team_baseline_and_matcher_hardening(tmp_path: Path) -> None:
    """Verifies robustness fixes for recursion limits, unhashable stops, and negative bounds."""
    from pydoppelgangerhunt._baseline_calibration import (  # pylint: disable=import-outside-toplevel
        _deep_tuple,
        _deserialize_shingle_key,
    )
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        load_baseline,
    )
    from pydoppelgangerhunt.matcher import scan_target  # pylint: disable=import-outside-toplevel

    # 1. _deep_tuple depth limit and cycle safety
    deep_val: Any = [1]
    for _ in range(25):
        deep_val = [deep_val]
    with pytest.raises(ValueError, match="Exceeded maximum nesting depth"):
        _deep_tuple(deep_val)

    # Key deserialization handles exceeded recursion depth without crashing
    deep_json = json.dumps(deep_val)
    deserialized = _deserialize_shingle_key(deep_json)
    assert deserialized == deep_json

    # Cyclic list raises ValueError in _deep_tuple
    cyclic: List[Any] = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError, match="Cyclic container detected"):
        _deep_tuple(cyclic)

    # Mutual/indirect cycle raises ValueError
    cycle_a: List[Any] = []
    cycle_b: List[Any] = [cycle_a]
    cycle_a.append(cycle_b)
    with pytest.raises(ValueError, match="Cyclic container detected"):
        _deep_tuple(cycle_a)

    # Non-cyclic DAG (diamond graph) succeeds
    shared = [1, 2]
    dag = [shared, shared]
    assert _deep_tuple(dag) == ((1, 2), (1, 2))

    # 2. Unhashable items in stop-shingles do not discard valid stop shingles in load_baseline
    calib_json = tmp_path / "mixed_stops.json"
    calib_json.write_text(
        json.dumps({
            "version": "1.4.0",
            "corpus_calibration": {
                "total_units": -10,  # Negative units clamped to 0
                "max_index_frequency": None,  # Explicitly None
                "global_stop_shingles": [
                    {"dict": "not_hashable"},
                    ["valid", "stop"],
                    "scalar_stop",
                ],
                "shingle_frequencies": {
                    '["valid", "stop"]': 25,
                },
            },
        }),
        encoding="utf-8",
    )
    loaded = load_baseline(str(calib_json))
    assert loaded.corpus_calibration is not None
    assert loaded.corpus_calibration["total_units"] == 0  # Clamped to >= 0
    assert loaded.corpus_calibration["max_index_frequency"] is None
    stops = loaded.corpus_calibration["global_stop_shingles"]
    assert ("valid", "stop") in stops
    assert "scalar_stop" in stops
    assert len(stops) == 2

    # 3. Matcher scan_target with tfidf=True and negative total_units does not raise ValueError
    repo = tmp_path / "red_repo"
    repo.mkdir()
    code = (
        "def compute_score(a, b):\n"
        "    v1 = a + 1\n"
        "    v2 = v1 * 2\n"
        "    v3 = v2 + b\n"
        "    v4 = v3 - 5\n"
        "    return v4\n"
    )
    (repo / "r1.py").write_text(code, encoding="utf-8")
    (repo / "r2.py").write_text(code, encoding="utf-8")

    clones = scan_target(
        str(repo),
        min_lines=5,
        threshold=0.90,
        tfidf=True,
        corpus_calibration={
            "total_units": -100,
            "max_index_frequency": None,
            "global_stop_shingles": [{"unhashable": "obj"}, ["valid", "token"]],
            "shingle_frequencies": {},
        },
    )
    assert len(clones) == 1

    # 4. Non-finite values (NaN / inf / -inf / <= 0) and overflow in matcher do not crash
    for invalid_freq in [float("nan"), float("inf"), float("-inf"), 0.0, -0.5, 1e308]:
        nan_calib = {
            "total_units": 50,
            "max_index_frequency": invalid_freq,
            "global_stop_shingles": set(),
            "shingle_frequencies": {},
        }
        res_calib = scan_target(str(repo), min_lines=5, threshold=0.90, corpus_calibration=nan_calib)
        assert len(res_calib) == 1
        res_uncalib = scan_target(str(repo), min_lines=5, threshold=0.90, max_index_frequency=invalid_freq)
        assert len(res_uncalib) == 1

    # 5. Non-finite values and negative frequencies in baseline JSON
    non_finite_file = tmp_path / "non_finite_calib.json"
    non_finite_file.write_text(
        json.dumps({
            "version": "1.4.0",
            "corpus_calibration": {
                "total_units": 100,
                "max_index_frequency": "NaN",
                "global_stop_shingles": ["stop1"],
                "shingle_frequencies": {
                    "stop1": -5,  # Negative frequency filtered out
                    "stop2": 10,
                },
            },
        }),
        encoding="utf-8",
    )
    loaded_nf = load_baseline(str(non_finite_file))
    assert loaded_nf.corpus_calibration is not None
    assert loaded_nf.corpus_calibration["max_index_frequency"] == 0.25  # Fallback on NaN
    assert "stop1" not in loaded_nf.corpus_calibration["shingle_frequencies"]
    assert loaded_nf.corpus_calibration["shingle_frequencies"]["stop2"] == 10

def test_diff_aware_candidate_pruning_and_stats(tmp_path: Path) -> None:
    """Verifies that diff_files feeds diff-aware unit statistics into candidate pruning."""
    repo = tmp_path / "diff_repo"
    repo.mkdir()

    code_clone_1 = """
def process_data_alpha(items):
    res = []
    for x in items:
        if x > 10:
            res.append(x * 2)
        else:
            res.append(x + 1)
    return res
"""

    code_clone_2 = """
def process_data_beta(items):
    out = []
    for val in items:
        if val > 10:
            out.append(val * 2)
        else:
            out.append(val + 1)
    return out
"""

    code_unmod_pair = """
def internal_worker_gamma(elements):
    acc = []
    for e in elements:
        if e % 2 == 0:
            acc.append(e // 2)
        else:
            acc.append(e * 3)
    return acc
"""

    (repo / "mod.py").write_text(code_clone_1, encoding="utf-8")
    (repo / "unmod_a.py").write_text(code_clone_2, encoding="utf-8")
    (repo / "unmod_b.py").write_text(code_unmod_pair, encoding="utf-8")
    (repo / "unmod_c.py").write_text(code_unmod_pair, encoding="utf-8")

    # 1. Full scan without diff_files finds both clone pairs
    full_clones = scan_target(str(repo), min_lines=6, threshold=0.90)
    assert len(full_clones) == 2

    # 2. Diff scan with diff_files=["mod.py"]: only pairs touching mod.py are returned
    diff_clones = scan_target(
        str(repo),
        min_lines=6,
        threshold=0.90,
        diff_files=["mod.py"],
    )
    assert len(diff_clones) == 1
    pair = diff_clones[0]
    files_in_clone = {Path(pair[1]["file"]).name, Path(pair[2]["file"]).name}
    assert files_in_clone == {"mod.py", "unmod_a.py"}

    # 3. Diff scan where diff_files has no modified files in target: returns [] immediately
    empty_diff_clones = scan_target(
        str(repo),
        min_lines=6,
        threshold=0.90,
        diff_files=["non_existent_file.py"],
    )
    assert empty_diff_clones == []

    # 4. Diff-aware statistics prevent small-diff false pruning with corpus_calibration
    from pydoppelgangerhunt.parser import harvest_file_units  # pylint: disable=import-outside-toplevel
    mod_units = harvest_file_units(str(repo / "mod.py"), str(repo), min_lines=6)
    assert len(mod_units) >= 1
    shared_shingle = list(mod_units[0]["shingles"])[0]

    # Baseline total_units = 100, max_index_frequency = 0.25 (pruning cutoff is ceil(101 * 0.25) = 26).
    # If df_global = 25 and df_local in diff = 1 -> combined_df = 26 <= 26 (retained).
    # If df_local counted all local units (>= 2) -> combined_df >= 27 > 26 (would be falsely pruned).
    calib = {
        "total_units": 100,
        "max_index_frequency": 0.25,
        "global_stop_shingles": set(),
        "shingle_frequencies": {
            shared_shingle if isinstance(shared_shingle, str) else json.dumps(list(shared_shingle)): 25,
        },
    }

    calib_clones = scan_target(
        str(repo),
        min_lines=6,
        threshold=0.90,
        diff_files=["mod.py"],
        corpus_calibration=calib,
    )
    assert len(calib_clones) == 1
    pair_calib = calib_clones[0]
    assert {Path(pair_calib[1]["file"]).name, Path(pair_calib[2]["file"]).name} == {"mod.py", "unmod_a.py"}

def test_small_positive_max_index_frequency_preserved_without_lossy_rounding(tmp_path: Path) -> None:
    """Verifies that small positive max_index_frequency values (e.g. 4e-7) are not rounded to 0.0 or reset to 0.25."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        compute_corpus_calibration,
        load_baseline,
        record_baseline,
    )

    base_path = tmp_path / "small_freq_baseline.json"
    calib = compute_corpus_calibration([], max_index_frequency=4e-7)
    assert calib["max_index_frequency"] == 4e-7

    u1 = {"file": "a.py", "name": "fn1", "tokens": ["a"]}
    u2 = {"file": "b.py", "name": "fn2", "tokens": ["b"]}
    record_baseline([(1.0, u1, u2)], str(base_path), "repo", 0.85, corpus_calibration=calib)

    # Raw JSON must retain small positive float
    raw_data = json.loads(base_path.read_text(encoding="utf-8"))
    assert raw_data["corpus_calibration"]["max_index_frequency"] == 4e-7

    # Loaded baseline must retain exact 4e-7 and not fall back to 0.25
    loaded = load_baseline(str(base_path))
    assert loaded.corpus_calibration is not None
    assert loaded.corpus_calibration["max_index_frequency"] == 4e-7

def test_subnormal_and_extreme_floats_index_frequency() -> None:
    """Verifies that subnormal and extreme float frequencies are handled safely without exceptions."""
    from pydoppelgangerhunt._baseline_calibration import (  # pylint: disable=import-outside-toplevel
        _safe_index_frequency,
    )
    from pydoppelgangerhunt.matcher import _compute_max_posting_len  # pylint: disable=import-outside-toplevel

    # Subnormal and very small positive floats
    assert _safe_index_frequency(1e-300) == 1e-300
    assert _safe_index_frequency(1e-320) == 1e-320

    # Underflow to 0.0 or negative/inf/nan rejected
    assert _safe_index_frequency(0.0) is None
    assert _safe_index_frequency(-1e-5) is None
    assert _safe_index_frequency(1.00001) is None
    assert _safe_index_frequency(float("nan")) is None
    assert _safe_index_frequency(float("inf")) is None

    # Extremely small positive float in posting calculation floors to max(2, ...)
    posting_len = _compute_max_posting_len(500, 1e-300, 10)
    assert posting_len == 2

def test_diff_files_canonical_path_matching_prevents_nested_basename_collisions(tmp_path: Path) -> None:
    """Verifies that diff_files path resolution prevents nested files with identical basenames from matching."""
    repo = tmp_path / "repo_nested_diff"
    repo.mkdir()
    pkg = repo / "pkg"
    pkg.mkdir()

    root_code = (
        "def compute_root_metrics(data_items, factor_val):\n"
        "    accumulator = 0\n"
        "    for item in data_items:\n"
        "        weighted = item * factor_val + 17\n"
        "        accumulator += weighted\n"
        "    return accumulator\n"
    )
    other1_code = (
        "def compute_root_metrics(data_items, factor_val):\n"
        "    accumulator = 0\n"
        "    for item in data_items:\n"
        "        weighted = item * factor_val + 17\n"
        "        accumulator += weighted\n"
        "    return accumulator\n"
    )

    nested_code = (
        "def process_nested_payload(records, scale_num):\n"
        "    output_sum = 100\n"
        "    for entry in records:\n"
        "        temp_res = (entry + scale_num) * 3\n"
        "        output_sum += temp_res\n"
        "    return output_sum\n"
    )
    other2_code = (
        "def process_nested_payload(records, scale_num):\n"
        "    output_sum = 100\n"
        "    for entry in records:\n"
        "        temp_res = (entry + scale_num) * 3\n"
        "        output_sum += temp_res\n"
        "    return output_sum\n"
    )

    (repo / "foo.py").write_text(root_code, encoding="utf-8")
    (repo / "other1.py").write_text(other1_code, encoding="utf-8")
    (pkg / "foo.py").write_text(nested_code, encoding="utf-8")
    (repo / "other2.py").write_text(other2_code, encoding="utf-8")

    # 1. Full scan finds both clone pairs
    all_clones = scan_target(str(repo), min_lines=5, threshold=0.90)
    assert len(all_clones) == 2

    # 2. Diff scan specifying ONLY root "foo.py" must NOT match "pkg/foo.py"
    diff_root_only = scan_target(
        str(repo),
        min_lines=5,
        threshold=0.90,
        diff_files=["foo.py"],
    )
    assert len(diff_root_only) == 1
    files_touched_root = {Path(diff_root_only[0][1]["file"]).name, Path(diff_root_only[0][2]["file"]).name}
    assert files_touched_root == {"foo.py", "other1.py"}
    unit_paths_root = {diff_root_only[0][1]["file"].replace("\\", "/"), diff_root_only[0][2]["file"].replace("\\", "/")}
    assert "pkg/foo.py" not in unit_paths_root

    # 3. Diff scan specifying ONLY nested "pkg/foo.py" must NOT match root "foo.py"
    diff_nested_only = scan_target(
        str(repo),
        min_lines=5,
        threshold=0.90,
        diff_files=["pkg/foo.py"],
    )
    assert len(diff_nested_only) == 1
    files_touched_nested = {Path(diff_nested_only[0][1]["file"]).name, Path(diff_nested_only[0][2]["file"]).name}
    assert files_touched_nested == {"foo.py", "other2.py"}
    unit_paths_nested = {diff_nested_only[0][1]["file"].replace("\\", "/"), diff_nested_only[0][2]["file"].replace("\\", "/")}
    assert "pkg/foo.py" in unit_paths_nested
    assert "foo.py" not in unit_paths_nested

    # 4. Absolute paths also resolve unambiguously
    diff_abs_root = scan_target(
        str(repo),
        min_lines=5,
        threshold=0.90,
        diff_files=[str((repo / "foo.py").resolve())],
    )
    assert len(diff_abs_root) == 1
    assert "pkg/foo.py" not in {diff_abs_root[0][1]["file"].replace("\\", "/"), diff_abs_root[0][2]["file"].replace("\\", "/")}

    diff_abs_nested = scan_target(
        str(repo),
        min_lines=5,
        threshold=0.90,
        diff_files=[str((pkg / "foo.py").resolve())],
    )
    assert len(diff_abs_nested) == 1
    assert "pkg/foo.py" in {diff_abs_nested[0][1]["file"].replace("\\", "/"), diff_abs_nested[0][2]["file"].replace("\\", "/")}

    # 5. Scanning subdirectory with diff_files outside that directory returns empty
    diff_sub_mismatch = scan_target(
        str(pkg),
        repo_root=str(repo),
        min_lines=5,
        threshold=0.90,
        diff_files=["foo.py"],
    )
    assert len(diff_sub_mismatch) == 0

def test_baseline_matching_preserves_target_relative_subdirectory_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that subdirectory baselines preserve target-relative identity and cross-root baselines match."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import load_baseline  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo"
    repo.mkdir()
    src = repo / "src"
    pkg = src / "pkg"
    pkg.mkdir(parents=True)

    foo_code = (
        "def compute_summary(data_list, factor):\n"
        "    accum = 0\n"
        "    for val in data_list:\n"
        "        accum += val * factor + 5\n"
        "    return accum\n"
    )
    (pkg / "worker.py").write_text(foo_code, encoding="utf-8")
    (pkg / "worker_clone.py").write_text(foo_code, encoding="utf-8")

    sub_baseline = tmp_path / "sub_baseline.json"
    root_baseline = tmp_path / "root_baseline.json"

    # 1. Record baseline targeting subdirectory repo/src
    rec_args = [
        "pydoppelgangerhunt",
        str(src),
        "--record-baseline",
        str(sub_baseline),
        "--threshold",
        "0.90",
        "--min-lines",
        "5",
    ]
    monkeypatch.setattr("sys.argv", rec_args)
    assert main() == 0
    assert sub_baseline.exists()

    # Loaded records must be relative to src (pkg/worker.py), NOT src/pkg/worker.py
    loaded_sub = load_baseline(str(sub_baseline))
    assert len(loaded_sub.records) == 1
    rec = loaded_sub.records[0]
    assert rec["file_a"].replace("\\", "/").startswith("pkg/")
    assert not rec["file_a"].replace("\\", "/").startswith("src/")

    # 2. Scanning repo/src with --baseline sub_baseline must suppress the grandfathered clone (Exit 0)
    check_args = [
        "pydoppelgangerhunt",
        str(src),
        "--baseline",
        str(sub_baseline),
        "--threshold",
        "0.90",
        "--min-lines",
        "5",
    ]
    monkeypatch.setattr("sys.argv", check_args)
    assert main() == 0

    # 3. Record baseline targeting full repository repo
    rec_root_args = [
        "pydoppelgangerhunt",
        str(repo),
        "--record-baseline",
        str(root_baseline),
        "--threshold",
        "0.90",
        "--min-lines",
        "5",
    ]
    monkeypatch.setattr("sys.argv", rec_root_args)
    assert main() == 0
    assert root_baseline.exists()

    loaded_root = load_baseline(str(root_baseline))
    assert len(loaded_root.records) == 1
    root_rec = loaded_root.records[0]
    assert root_rec["file_a"].replace("\\", "/").startswith("src/pkg/")

    # 4. Scanning repo/src with --baseline root_baseline must ALSO suppress the grandfathered clone via Pass 6
    cross_args = [
        "pydoppelgangerhunt",
        str(src),
        "--baseline",
        str(root_baseline),
        "--threshold",
        "0.90",
        "--min-lines",
        "5",
    ]
    monkeypatch.setattr("sys.argv", cross_args)
    assert main() == 0

    # 5. Pruning root_baseline while targeting repo/src must retain the clone via boundary matching
    prune_args = [
        "pydoppelgangerhunt",
        str(src),
        "--baseline",
        str(root_baseline),
        "--prune-baseline",
        "--threshold",
        "0.90",
        "--min-lines",
        "5",
    ]
    monkeypatch.setattr("sys.argv", prune_args)
    assert main() == 0

    reloaded_root = load_baseline(str(root_baseline))
    assert len(reloaded_root.records) == 1
    assert reloaded_root.records[0]["file_a"].replace("\\", "/").startswith("src/pkg/")

def test_get_git_head_commit_behavior(tmp_path: Path) -> None:
    """Verifies get_git_head_commit resolution in git repos and outside git repos."""
    from pydoppelgangerhunt.git_diff import get_git_head_commit  # pylint: disable=import-outside-toplevel

    # Inside current git repo
    head_commit = get_git_head_commit()
    assert head_commit is not None
    assert len(head_commit) in (40, 64)
    assert all(c in "0123456789abcdef" for c in head_commit)

    # Outside git repo
    empty_dir = tmp_path / "not_a_git_repo"
    empty_dir.mkdir()
    assert get_git_head_commit(repo_root=empty_dir) is None

def test_matches_boundary_and_structural_hashes_no_suffix_fallback(tmp_path: Path) -> None:
    """Verifies that _matches_boundary_and_structural_hashes disables suffix fallback when resolver is provided."""
    from pydoppelgangerhunt.canonical_path import CanonicalPathResolver  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.baseline import _matches_boundary_and_structural_hashes  # pylint: disable=import-outside-toplevel

    resolver = CanonicalPathResolver(target_root=tmp_path / "pkg", repo_root=tmp_path)
    # Different files: worker.py in target vs pkg/worker.py in repo
    res = _matches_boundary_and_structural_hashes(
        "worker.py", "other.py", "hash1", "hash2",
        "pkg/other_pkg/worker.py", "other.py", "hash1", "hash2",
        resolver=resolver,
    )
    assert not res

def test_prune_baseline_legacy_upgrade_adds_path_basis(tmp_path: Path) -> None:
    """Verifies that pruning a legacy v1.0–v1.4 baseline infers and preserves path_basis when upgrading to v1.5.0."""
    from pydoppelgangerhunt.baseline import load_baseline, prune_baseline  # pylint: disable=import-outside-toplevel

    legacy_file_repo = tmp_path / "legacy_v1_repo_rel.json"
    legacy_data_repo = {
        "version": "1.0.0",
        "created_at": "2026-01-01T00:00:00Z",
        "target": "src",
        "threshold": 0.90,
        "clone_count": 1,
        "fingerprints": [
            {
                "fingerprint": "src/a.py:f1 <===> src/b.py:f2",
                "file_a": "src/a.py",
                "file_b": "src/b.py",
                "name_a": "f1",
                "name_b": "f2",
                "similarity": 0.95,
            }
        ],
    }
    legacy_file_repo.write_text(json.dumps(legacy_data_repo), encoding="utf-8")

    prune_res = prune_baseline(str(legacy_file_repo), active_clones=[], unstaged_modified_ranges={})
    assert prune_res.pruned_count == 1

    raw_saved = json.loads(legacy_file_repo.read_text(encoding="utf-8"))
    assert raw_saved["version"] == "1.5.0"
    assert raw_saved["path_basis"] == "repo_relative"

    loaded = load_baseline(str(legacy_file_repo))
    assert loaded.path_basis == "repo_relative"

    legacy_file_target = tmp_path / "legacy_v1_target_rel.json"
    legacy_data_target = {
        "version": "1.0.0",
        "created_at": "2026-01-01T00:00:00Z",
        "target": "src",
        "threshold": 0.90,
        "clone_count": 1,
        "fingerprints": [
            {
                "fingerprint": "a.py:f1 <===> b.py:f2",
                "file_a": "a.py",
                "file_b": "b.py",
                "name_a": "f1",
                "name_b": "f2",
                "similarity": 0.95,
            }
        ],
    }
    legacy_file_target.write_text(json.dumps(legacy_data_target), encoding="utf-8")

    prune_res_target = prune_baseline(str(legacy_file_target), active_clones=[], unstaged_modified_ranges={})
    assert prune_res_target.pruned_count == 1

    raw_saved_target = json.loads(legacy_file_target.read_text(encoding="utf-8"))
    assert raw_saved_target["version"] == "1.5.0"
    assert raw_saved_target["path_basis"] == "target_relative"

    loaded_target = load_baseline(str(legacy_file_target))
    assert loaded_target.path_basis == "target_relative"

def test_prune_baseline_preserves_legacy_repo_relative_records_across_runs(tmp_path: Path) -> None:
    """Verifies that pruning a legacy repo-relative baseline preserves coordinates without false pruning on future loads."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        compute_unit_structural_hash,
        filter_clones_by_baseline,
        load_baseline,
        prune_baseline,
    )

    repo_dir = tmp_path / "repo"
    src_dir = repo_dir / "src"
    src_dir.mkdir(parents=True)
    file_a = src_dir / "worker.py"
    file_b = src_dir / "helper.py"
    code_a = "def worker(x):\n    return x * 2 + 1\n"
    code_b = "def helper(y):\n    return y * 2 + 1\n"
    file_a.write_text(code_a, encoding="utf-8")
    file_b.write_text(code_b, encoding="utf-8")

    u1 = {"file": "worker.py", "name": "worker", "code": code_a}
    u2 = {"file": "helper.py", "name": "helper", "code": code_b}
    u1["structural_hash"] = compute_unit_structural_hash(u1)
    u2["structural_hash"] = compute_unit_structural_hash(u2)
    active_clones = [(1.0, u1, u2)]

    # Legacy baseline v1.0.0 with repo-relative paths (src/worker.py, src/helper.py) and no path_basis
    legacy_file = repo_dir / "baseline.json"
    legacy_data = {
        "version": "1.0.0",
        "created_at": "2026-01-01T00:00:00Z",
        "target": "src",
        "threshold": 0.90,
        "clone_count": 1,
        "fingerprints": [
            {
                "file_a": "src/worker.py",
                "file_b": "src/helper.py",
                "name_a": "worker",
                "name_b": "helper",
                "hash_a": u1["structural_hash"],
                "hash_b": u2["structural_hash"],
                "similarity": 1.0,
            }
        ],
    }
    legacy_file.write_text(json.dumps(legacy_data), encoding="utf-8")

    # Run 1: prune baseline with active target-relative clones
    prune_res_1 = prune_baseline(
        str(legacy_file),
        active_clones=active_clones,
        unstaged_modified_ranges={},
        repo_root=str(repo_dir),
        target="src",
    )
    assert prune_res_1.pruned_count == 0
    assert prune_res_1.retained_count == 1

    raw_saved = json.loads(legacy_file.read_text(encoding="utf-8"))
    assert raw_saved["version"] == "1.5.0"
    assert raw_saved["path_basis"] == "repo_relative"

    # Verify that future loads interpret coordinates correctly and suppress active clones
    loaded = load_baseline(str(legacy_file))
    assert loaded.path_basis == "repo_relative"
    new_clones, suppressed_count = filter_clones_by_baseline(
        active_clones,
        loaded,
        repo_root=str(repo_dir),
        target="src",
    )
    assert suppressed_count == 1
    assert len(new_clones) == 0

    # Run 2: prune baseline again - live record must NOT be pruned
    prune_res_2 = prune_baseline(
        str(legacy_file),
        active_clones=active_clones,
        unstaged_modified_ranges={},
        repo_root=str(repo_dir),
        target="src",
    )
    assert prune_res_2.pruned_count == 0
    assert prune_res_2.retained_count == 1

def test_cross_scope_baseline_matching_prevents_false_suppression(tmp_path: Path) -> None:
    """Verifies that a baseline recorded under a subdirectory does not falsely suppress same-named root files."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        BaselineFingerprints,
        filter_clones_by_baseline,
    )

    repo_dir = tmp_path / "repo"
    src_dir = repo_dir / "src"
    src_dir.mkdir(parents=True)

    # Baseline recorded under src/ with target_repo_relative="src"
    base_record = {
        "fingerprint": "service.py:run <===> worker.py:work",
        "structural_fingerprint": "service.py#hash_srv <===> worker.py#hash_wrk",
        "namespaced_structural_fingerprint": ".#hash_srv <===> .#hash_wrk",
        "pure_structural_fingerprint": "hash_srv <===> hash_wrk",
        "file_a": "service.py",
        "name_a": "run",
        "hash_a": "hash_srv",
        "file_b": "worker.py",
        "name_b": "work",
        "hash_b": "hash_wrk",
    }
    base_fps = BaselineFingerprints(
        fps={base_record["fingerprint"]},
        records=[base_record],
        target=str(src_dir),
        target_repo_relative="src",
    )

    # Active scan at repo root produces clones at repo root (outside src)
    u_root_1 = {"file": "service.py", "name": "run", "structural_hash": "hash_srv"}
    u_root_2 = {"file": "worker.py", "name": "work", "structural_hash": "hash_wrk"}
    root_clones = [(1.0, u_root_1, u_root_2)]

    remaining, supp = filter_clones_by_baseline(
        root_clones, base_fps, repo_root=str(repo_dir), target=str(repo_dir)
    )
    # The clone outside src must NOT be suppressed
    assert supp == 0
    assert len(remaining) == 1

    # But a clone at src/service.py and src/worker.py in the root scan MUST be suppressed
    u_in_src_1 = {"file": "src/service.py", "name": "run", "structural_hash": "hash_srv"}
    u_in_src_2 = {"file": "src/worker.py", "name": "work", "structural_hash": "hash_wrk"}
    src_clones = [(1.0, u_in_src_1, u_in_src_2)]

    remaining_src, supp_src = filter_clones_by_baseline(
        src_clones, base_fps, repo_root=str(repo_dir), target=str(repo_dir)
    )
    assert supp_src == 1
    assert len(remaining_src) == 0

def test_canonicalize_endpoint_path_with_path_basis() -> None:
    """Verifies that _canonicalize_endpoint_path relies on path_basis rather than prefix heuristics."""
    from pydoppelgangerhunt.baseline import _canonicalize_endpoint_path  # pylint: disable=import-outside-toplevel

    # Target-relative path coincidentally starting with offset name must be prepended
    res = _canonicalize_endpoint_path("src/module.py", "src", path_basis="target_relative")
    assert res == "src/src/module.py"

    # Repo-relative path must not be prepended even if offset is provided
    res_repo = _canonicalize_endpoint_path("src/module.py", "src", path_basis="repo_relative")
    assert res_repo == "src/module.py"

    res_worktree = _canonicalize_endpoint_path("src/module.py", "src", path_basis="worktree_relative")
    assert res_worktree == "src/module.py"

    # Normal target-relative path without coincident prefix
    res_normal = _canonicalize_endpoint_path("module.py", "src", path_basis="target_relative")
    assert res_normal == "src/module.py"

    # Empty offset
    res_no_off = _canonicalize_endpoint_path("src/module.py", None, path_basis="target_relative")
    assert res_no_off == "src/module.py"

def test_same_target_worktree_baseline_suppression(tmp_path: Path) -> None:
    """Verifies that recording and filtering a baseline on the same subdirectory in a git repo suppresses clones."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / ".git").mkdir()
    src_dir = repo_dir / "src"
    src_dir.mkdir()

    f1 = src_dir / "a.py"
    f2 = src_dir / "b.py"
    code = "def worker():\n    x = 1\n    y = 2\n    z = x + y\n    print(z)\n    return z\n"
    f1.write_text(code, encoding="utf-8")
    f2.write_text(code, encoding="utf-8")

    # Record baseline targeting src
    base_file = repo_dir / "baseline.json"
    u1 = {"file": "a.py", "name": "worker", "structural_hash": "h1"}
    u2 = {"file": "b.py", "name": "worker", "structural_hash": "h2"}
    clones = [(1.0, u1, u2)]

    pydoppelgangerhunt.record_baseline(
        clones,
        str(base_file),
        str(src_dir),
        0.80,
    )

    base_fps = load_baseline(str(base_file))
    assert getattr(base_fps, "path_basis", None) == "target_relative"

    # Active scan also targeting src
    # CLI resolves git_worktree_root as repo_dir and passes target=src_dir
    filtered, suppressed = filter_clones_by_baseline(
        clones,
        base_fps,
        repo_root=str(repo_dir),
        target=str(src_dir),
    )
    assert suppressed == 1
    assert len(filtered) == 0

def test_matches_boundary_and_structural_hashes_strict_repo_coordinates() -> None:
    """Verifies that _matches_boundary_and_structural_hashes does not conflate root and subdirectory files."""
    from pydoppelgangerhunt.baseline import _matches_boundary_and_structural_hashes  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.canonical_path import CanonicalPathResolver  # pylint: disable=import-outside-toplevel

    resolver = CanonicalPathResolver(target_root="/workspace/src", repo_root="/workspace")

    # False: Root file "foo.py" vs Subdirectory file "src/foo.py" even with identical structural hash
    assert not _matches_boundary_and_structural_hashes(
        r_fa="foo.py",
        r_fb="bar.py",
        r_ha="hash_123",
        r_hb="hash_456",
        c_fa="src/foo.py",
        c_fb="src/bar.py",
        c_ha="hash_123",
        c_hb="hash_456",
        resolver=resolver,
    )

    # True: Matching repo-relative coordinates
    assert _matches_boundary_and_structural_hashes(
        r_fa="src/foo.py",
        r_fb="src/bar.py",
        r_ha="hash_123",
        r_hb="hash_456",
        c_fa="src/foo.py",
        c_fb="src/bar.py",
        c_ha="hash_123",
        c_hb="hash_456",
        resolver=resolver,
    )

    # True: Symmetric endpoints reversed
    assert _matches_boundary_and_structural_hashes(
        r_fa="src/foo.py",
        r_fb="src/bar.py",
        r_ha="hash_123",
        r_hb="hash_456",
        c_fa="src/bar.py",
        c_fb="src/foo.py",
        c_ha="hash_456",
        c_hb="hash_123",
        resolver=resolver,
    )

    # True: Identical hashes reversed
    assert _matches_boundary_and_structural_hashes(
        r_fa="src/foo.py",
        r_fb="src/bar.py",
        r_ha="hash_same",
        r_hb="hash_same",
        c_fa="src/bar.py",
        c_fb="src/foo.py",
        c_ha="hash_same",
        c_hb="hash_same",
        resolver=resolver,
    )

def test_prune_baseline_cross_scope_isolation(tmp_path: Path) -> None:
    """Verifies prune_baseline isolates scopes and prunes subdirectory items when only root file matches."""
    repo_dir = tmp_path / "scope_repo"
    repo_dir.mkdir()
    src_dir = repo_dir / "src"
    src_dir.mkdir()

    # Record baseline for src target with worker.py
    base_file = repo_dir / "baseline.json"
    u1 = {"file": "worker.py", "name": "worker_func", "structural_hash": "h_same"}
    u2 = {"file": "worker_clone.py", "name": "worker_func", "structural_hash": "h_same"}
    clones = [(1.0, u1, u2)]

    pydoppelgangerhunt.record_baseline(
        clones,
        str(base_file),
        str(src_dir),
        0.80,
    )

    # Active scan on repo root has worker.py at ROOT (outside src/), with same name & hash
    root_u1 = {"file": "worker.py", "name": "worker_func", "structural_hash": "h_same"}
    root_u2 = {"file": "worker_clone.py", "name": "worker_func", "structural_hash": "h_same"}
    active_root_clones = [(1.0, root_u1, root_u2)]

    # Pruning baseline against root scan should NOT retain the src/ baseline item
    res = pydoppelgangerhunt.prune_baseline(
        str(base_file),
        active_root_clones,
        repo_root=str(repo_dir),
        target=str(repo_dir),
        unstaged_modified_ranges={},
    )
    assert res.pruned_count == 1
    assert res.retained_count == 0

def test_prune_baseline_cross_root_preserves_path_coordinates(tmp_path: Path) -> None:
    """Verifies prune_baseline does not rewrite target-relative paths to repo paths on cross-root prune."""
    repo_dir = tmp_path / "cross_repo"
    repo_dir.mkdir()
    src_dir = repo_dir / "src"
    src_dir.mkdir()

    base_file = repo_dir / "baseline.json"
    u1 = {"file": "worker.py", "name": "worker_func", "structural_hash": "h_orig"}
    u2 = {"file": "worker_clone.py", "name": "worker_func", "structural_hash": "h_orig"}
    clones = [(1.0, u1, u2)]

    pydoppelgangerhunt.record_baseline(
        clones,
        str(base_file),
        str(src_dir),
        0.80,
    )

    # Active scan at repo root matches src/worker.py via boundary match
    active_u1 = {"file": "src/worker.py", "name": "worker_func", "structural_hash": "h_orig"}
    active_u2 = {"file": "src/worker_clone.py", "name": "worker_func", "structural_hash": "h_orig"}
    active_clones = [(1.0, active_u1, active_u2)]

    res = pydoppelgangerhunt.prune_baseline(
        str(base_file),
        active_clones,
        repo_root=str(repo_dir),
        target=str(repo_dir),
        unstaged_modified_ranges={},
    )
    assert res.retained_count == 1
    # Check that file_a remains target-relative ("worker.py") and was not rewritten to "src/worker.py"
    data = json.loads(base_file.read_text(encoding="utf-8"))
    assert data["fingerprints"][0]["file_a"] == "worker.py"

def test_cli_default_target_baseline_suppression(tmp_path: Path) -> None:
    """Verifies _apply_baseline_and_diff_filters correctly uses target when args.target is None."""
    import argparse  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.cli import _apply_baseline_and_diff_filters  # pylint: disable=import-outside-toplevel

    repo_dir = tmp_path / "default_repo"
    repo_dir.mkdir()
    src_dir = repo_dir / "src"
    src_dir.mkdir()

    base_file = repo_dir / "baseline.json"
    u1 = {"file": "a.py", "name": "func", "structural_hash": "h1"}
    u2 = {"file": "b.py", "name": "func", "structural_hash": "h1"}
    clones = [(1.0, u1, u2)]

    pydoppelgangerhunt.record_baseline(
        clones,
        str(base_file),
        str(src_dir),
        0.80,
    )

    # Simulated args where args.target is None (omitted on CLI)
    args = argparse.Namespace(
        target=None,
        baseline=str(base_file),
        prune_baseline=False,
        diff_only=False,
        since=None,
        format="text",
    )

    # When target=str(src_dir) is passed, baseline suppresses the clone
    filtered, exit_code = _apply_baseline_and_diff_filters(
        clones,
        args,
        tool_cfg={},
        target_repo_root=str(src_dir),
        target=str(src_dir),
    )
    assert exit_code is None
    assert len(filtered) == 0

def test_compute_path_offset_single_file_target(tmp_path: Path) -> None:
    """Verifies that _compute_path_offset and _derive_target_offsets normalize file targets to their parent directory."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        _compute_path_offset,
        _derive_target_offsets,
    )

    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    src = repo / "src"
    src.mkdir(parents=True)
    file_a = src / "worker.py"
    file_a.write_text("def run():\n    pass\n", encoding="utf-8")

    # _compute_path_offset normalizes file target to parent directory
    offset = _compute_path_offset(file_a, repo)
    assert offset == "src"

    # _derive_target_offsets derives scan_offset="src" for a single-file target
    base_off, scan_off = _derive_target_offsets(
        base_target=src,
        base_target_rel="src",
        repo_root=repo,
        target=file_a,
    )
    assert base_off == "src"
    assert scan_off == "src"

    # Clone recorded with target_repo_relative="src" is suppressed when scanning single file file_a
    base_file = repo / "baseline.json"
    u1 = {"file": "worker.py", "name": "run", "structural_hash": "hash_a"}
    u2 = {"file": "worker.py", "name": "run2", "structural_hash": "hash_a"}
    clones = [(1.0, u1, u2)]

    pydoppelgangerhunt.record_baseline(
        clones,
        str(base_file),
        str(file_a),
        0.80,
        repo_root=repo,
    )
    loaded_base = pydoppelgangerhunt.load_baseline(str(base_file))
    assert loaded_base.target_repo_relative == "src"

    filtered, suppressed = pydoppelgangerhunt.filter_clones_by_baseline(
        clones,
        loaded_base,
        repo_root=str(repo),
        target=str(file_a),
    )
    assert suppressed == 1
    assert len(filtered) == 0

def test_detect_clone_path_basis() -> None:
    """Verifies that _detect_clone_path_basis distinguishes repo-relative from target-relative clone endpoints."""
    from pydoppelgangerhunt.baseline import _detect_clone_path_basis  # pylint: disable=import-outside-toplevel

    # 1. Explicit basis overrides
    assert _detect_clone_path_basis([], "src", explicit_basis="repo_relative") == "repo_relative"
    assert _detect_clone_path_basis([], "src", explicit_basis="repo") == "repo_relative"
    assert _detect_clone_path_basis([], "src", explicit_basis="worktree_relative") == "repo_relative"
    assert _detect_clone_path_basis([], "src", explicit_basis="target_relative") == "target_relative"
    assert _detect_clone_path_basis([], "src", explicit_basis="target") == "target_relative"

    # 2. No scan offset -> default target_relative
    assert _detect_clone_path_basis([], None) == "target_relative"
    assert _detect_clone_path_basis([], "") == "target_relative"

    # 3. Tuple/list clones
    c_repo = (
        0.95,
        {"file": "src/worker.py", "name": "work"},
        {"file": "src/helper.py", "name": "help"},
    )
    c_target = (
        0.95,
        {"file": "worker.py", "name": "work"},
        {"file": "helper.py", "name": "help"},
    )
    assert _detect_clone_path_basis([c_repo], "src") == "repo_relative"
    assert _detect_clone_path_basis([c_target], "src") == "target_relative"

    # 4. Dict clones
    d_repo = {
        "unit_a": {"file": "src/worker.py", "name": "work"},
        "unit_b": {"file": "src/helper.py", "name": "help"},
    }
    d_target = {
        "unit_a": {"file": "worker.py", "name": "work"},
        "unit_b": {"file": "helper.py", "name": "help"},
    }
    assert _detect_clone_path_basis([d_repo], "src") == "repo_relative"
    assert _detect_clone_path_basis([d_target], "src") == "target_relative"

def test_filter_clones_by_baseline_with_repo_relative_clones(tmp_path: Path) -> None:
    """Verifies filter_clones_by_baseline suppresses clones whether active endpoints are repo- or target-relative."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        filter_clones_by_baseline,
        record_baseline,
        load_baseline,
    )

    repo_dir = tmp_path / "repo"
    src_dir = repo_dir / "src"
    src_dir.mkdir(parents=True)

    u1_t = {"file": "worker.py", "name": "work", "structural_hash": "hash1"}
    u2_t = {"file": "helper.py", "name": "help", "structural_hash": "hash2"}
    target_clones = [(0.95, u1_t, u2_t)]

    # Record baseline for src targeting directory
    bp_path = str(repo_dir / ".baseline.json")
    record_baseline(
        target_clones,
        bp_path,
        str(src_dir),
        0.90,
        repo_root=str(repo_dir),
    )
    loaded_base = load_baseline(bp_path)

    # Scenario A: Clones harvested relative to repo_root (src/worker.py)
    u1_r = {"file": "src/worker.py", "name": "work", "structural_hash": "hash1"}
    u2_r = {"file": "src/helper.py", "name": "help", "structural_hash": "hash2"}
    repo_clones = [(0.95, u1_r, u2_r)]

    rem_repo, supp_repo = filter_clones_by_baseline(
        repo_clones,
        loaded_base,
        repo_root=str(repo_dir),
        target=str(src_dir),
    )
    assert supp_repo == 1
    assert len(rem_repo) == 0

    # Scenario B: Clones harvested relative to target (worker.py)
    rem_target, supp_target = filter_clones_by_baseline(
        target_clones,
        loaded_base,
        repo_root=str(repo_dir),
        target=str(src_dir),
    )
    assert supp_target == 1
    assert len(rem_target) == 0

    # Scenario C: Explicit clone_basis override
    rem_exp, supp_exp = filter_clones_by_baseline(
        repo_clones,
        loaded_base,
        repo_root=str(repo_dir),
        target=str(src_dir),
        clone_basis="repo_relative",
    )
    assert supp_exp == 1
    assert len(rem_exp) == 0

def test_prune_baseline_with_repo_relative_clones(tmp_path: Path) -> None:
    """Verifies prune_baseline correctly matches and retains records when active clones are repo-relative."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        prune_baseline,
        record_baseline,
        load_baseline,
    )

    repo_dir = tmp_path / "repo_prune"
    src_dir = repo_dir / "src"
    src_dir.mkdir(parents=True)

    u1_t = {"file": "worker.py", "name": "work", "structural_hash": "hash1"}
    u2_t = {"file": "helper.py", "name": "help", "structural_hash": "hash2"}
    u3_t = {"file": "dead.py", "name": "old_func", "structural_hash": "hash_dead"}
    initial_clones = [(0.95, u1_t, u2_t), (0.90, u1_t, u3_t)]

    bp_path = str(repo_dir / ".baseline.json")
    record_baseline(
        initial_clones,
        bp_path,
        str(src_dir),
        0.90,
        repo_root=str(repo_dir),
    )

    # Active clones only contain the active pair, but formatted as repo-relative: "src/worker.py"
    u1_r = {"file": "src/worker.py", "name": "work", "structural_hash": "hash1"}
    u2_r = {"file": "src/helper.py", "name": "help", "structural_hash": "hash2"}
    active_repo_clones = [(0.95, u1_r, u2_r)]

    prune_res = prune_baseline(
        bp_path,
        active_repo_clones,
        repo_root=str(repo_dir),
        target=str(src_dir),
    )
    # The active clone must be retained, and the orphaned clone (dead.py) must be pruned
    assert prune_res.retained_count == 1
    assert prune_res.pruned_count == 1

    reloaded = load_baseline(bp_path)
    assert len(reloaded.records) == 1
    # File paths in baseline must remain target_relative if base_basis was target_relative
    assert reloaded.records[0]["file_a"] in ("worker.py", "helper.py")

def test_record_baseline_single_file_in_git_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that record_baseline captures recorded_commit for a single-file target in a Git worktree."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        record_baseline,
        load_baseline,
    )

    repo_dir = tmp_path / "git_single_file_repo"
    src_dir = repo_dir / "src"
    src_dir.mkdir(parents=True)
    target_file = src_dir / "worker.py"
    target_file.write_text("def work(): pass\n", encoding="utf-8")

    norm_repo = str(repo_dir).replace("\\", "/")
    head_hash = "abcdef0123456789abcdef0123456789abcdef01"

    def mock_run_git(args: Any, cwd: Any = None) -> Any:
        if cwd is not None and not Path(cwd).is_dir():
            raise NotADirectoryError(f"Cwd must be a directory, got: {cwd}")
        if args == ["rev-parse", "--show-toplevel"]:
            return norm_repo + "\n"
        if args == ["rev-parse", "HEAD"]:
            return head_hash + "\n"
        return None

    monkeypatch.setattr("pydoppelgangerhunt.git_diff._run_git_command", mock_run_git)

    u1 = {"file": "worker.py", "name": "work", "structural_hash": "h1"}
    u2 = {"file": "worker.py", "name": "work2", "structural_hash": "h2"}
    clones = [(0.95, u1, u2)]

    bp_path = str(repo_dir / ".single_baseline.json")
    # Target is the single file path target_file, with repo_root=None (probes from target)
    record_baseline(
        clones,
        bp_path,
        str(target_file),
        0.90,
    )

    loaded = load_baseline(bp_path)
    assert loaded.recorded_commit == head_hash

def test_cli_record_baseline_subdirectory_persists_target_repo_relative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that CLI --record-baseline on a subdirectory records target_repo_relative."""
    from pydoppelgangerhunt.cli import main  # pylint: disable=import-outside-toplevel

    repo_dir = tmp_path / "cli_git_repo"
    src_dir = repo_dir / "src"
    src_dir.mkdir(parents=True)
    f1 = src_dir / "a.py"
    f2 = src_dir / "b.py"
    code = "def shared():\n    x = 10\n    y = 20\n    return x + y\n"
    f1.write_text(code, encoding="utf-8")
    f2.write_text(code.replace("shared", "shared2"), encoding="utf-8")

    norm_repo = str(repo_dir).replace("\\", "/")
    head_hash = "1234567890abcdef1234567890abcdef12345678"

    def mock_run_git(args: Any, cwd: Any = None) -> Any:
        if cwd is not None and not Path(cwd).is_dir():
            raise NotADirectoryError(f"Cwd must be a directory, got: {cwd}")
        if args == ["rev-parse", "--show-toplevel"]:
            return norm_repo + "\n"
        if args == ["rev-parse", "HEAD"]:
            return head_hash + "\n"
        return None

    monkeypatch.setattr("pydoppelgangerhunt.git_diff._run_git_command", mock_run_git)

    baseline_out = repo_dir / "sub_baseline.json"
    exit_code = main([
        str(src_dir),
        "--record-baseline", str(baseline_out),
        "--min-lines", "3",
        "--min-tokens", "5",
        "--threshold", "0.80",
    ])
    assert exit_code == 0
    assert baseline_out.exists()

    raw_data = json.loads(baseline_out.read_text(encoding="utf-8"))
    assert raw_data.get("target_repo_relative") == "src"
    assert raw_data.get("recorded_commit") == head_hash
    assert raw_data.get("path_basis") == "target_relative"
    assert len(raw_data.get("fingerprints", [])) == 1
    rec = raw_data["fingerprints"][0]
    assert rec.get("file_a") == "a.py"
    assert rec.get("file_b") == "b.py"

    # Subsequent scan with --baseline must suppress the grandfathered clone
    exit_filter = main([
        str(src_dir),
        "--baseline", str(baseline_out),
        "--min-lines", "3",
        "--min-tokens", "5",
        "--threshold", "0.80",
    ])
    assert exit_filter == 0

    # Subsequent scan with --prune-baseline must retain the active clone
    exit_prune = main([
        str(src_dir),
        "--baseline", str(baseline_out),
        "--prune-baseline",
        "--min-lines", "3",
        "--min-tokens", "5",
        "--threshold", "0.80",
    ])
    assert exit_prune == 0
    pruned_data = json.loads(baseline_out.read_text(encoding="utf-8"))
    assert len(pruned_data.get("fingerprints", [])) == 1
    assert pruned_data["fingerprints"][0].get("file_a") == "a.py"

def test_run_git_command_normalizes_file_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that _run_git_command normalizes cwd when pointing to an existing file."""
    import subprocess  # pylint: disable=import-outside-toplevel
    from unittest import mock  # pylint: disable=import-outside-toplevel
    from typing import List, Optional  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.git_diff import _run_git_command  # pylint: disable=import-outside-toplevel

    f = tmp_path / "dummy.py"
    f.write_text("print('hello')", encoding="utf-8")

    captured_cwds: List[Optional[str]] = []

    def mock_subprocess_run(*args: Any, **kwargs: Any) -> Any:
        captured_cwds.append(kwargs.get("cwd"))
        proc = mock.MagicMock()
        proc.returncode = 0
        proc.stdout = "ok\n"
        return proc

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
    res = _run_git_command(["status"], cwd=str(f))
    assert res == "ok\n"
    assert len(captured_cwds) == 1
    # Effective cwd must be the directory containing dummy.py, not dummy.py itself
    assert captured_cwds[0] == str(tmp_path)

def test_record_baseline_normalizes_repo_relative_clones_to_target_relative(tmp_path: Path) -> None:
    """Verifies that record_baseline normalizes repo-relative clones to target-relative endpoints."""
    repo = tmp_path / "repo"
    src = repo / "src"
    src.mkdir(parents=True)
    (src / "foo.py").write_text("def f():\n    return 42\n", encoding="utf-8")
    (src / "bar.py").write_text("def g():\n    return 42\n", encoding="utf-8")

    baseline_file = repo / "baseline.json"
    u1 = {"file": "src/foo.py", "name": "f", "structural_hash": "a1b2c3d4e5f60718"}
    u2 = {"file": "src/bar.py", "name": "g", "structural_hash": "a1b2c3d4e5f60718"}
    clones = [(0.95, u1, u2)]

    bp = record_baseline(
        clones,
        str(baseline_file),
        target=str(src),
        threshold=0.90,
        repo_root=str(repo),
    )
    assert Path(bp).exists()
    data = json.loads(Path(bp).read_text(encoding="utf-8"))
    assert data["path_basis"] == "target_relative"
    assert data["target_repo_relative"] == "src"
    rec = data["fingerprints"][0]
    # Endpoints in baseline must be target-relative
    assert rec["file_a"] == "foo.py"
    assert rec["file_b"] == "bar.py"
    assert rec["namespace_a"] == "."
    assert rec["namespace_b"] == "."

    # 1. Verify suppression when caller provides repo-relative clones (e.g. from scan_target with git root)
    base_fps = load_baseline(str(baseline_file))
    rem_clones, suppressed = filter_clones_by_baseline(
        clones,
        base_fps,
        repo_root=str(repo),
        target=str(src),
    )
    assert suppressed == 1
    assert len(rem_clones) == 0

    # 2. Verify suppression when caller provides target-relative clones (e.g. from CLI scan)
    target_clones = [
        (0.95, {"file": "foo.py", "name": "f", "structural_hash": "a1b2c3d4e5f60718"},
               {"file": "bar.py", "name": "g", "structural_hash": "a1b2c3d4e5f60718"})
    ]
    rem_target, supp_target = filter_clones_by_baseline(
        target_clones,
        base_fps,
        repo_root=str(repo),
        target=str(src),
        clone_basis="target_relative",
    )
    assert supp_target == 1
    assert len(rem_target) == 0

def test_detect_clone_path_basis_filesystem_disambiguation(tmp_path: Path) -> None:
    """Verifies that _detect_clone_path_basis disambiguates ambiguous prefixes via filesystem probes."""
    from pydoppelgangerhunt.baseline import _detect_clone_path_basis  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo"
    src = repo / "src"
    nested = src / "src" / "foo.py"
    nested.parent.mkdir(parents=True)
    nested.write_text("x = 1\n", encoding="utf-8")

    # Candidate unit file is 'src/foo.py'. Under target repo/src, this refers to repo/src/src/foo.py
    # Under repo, repo/src/foo.py does NOT exist.
    clones_target = [
        (0.90, {"file": "src/foo.py", "name": "u1"}, {"file": "src/foo.py", "name": "u2"})
    ]
    basis_detected = _detect_clone_path_basis(
        clones_target,
        scan_offset="src",
        repo_root=str(repo),
        target=str(src),
    )
    assert basis_detected == "target_relative"

    # Now create real repo/src/real.py
    real_file = src / "real.py"
    real_file.write_text("y = 2\n", encoding="utf-8")
    # repo/src/real.py exists under repo, but src/src/real.py does not exist under src
    clones_repo = [
        (0.90, {"file": "src/real.py", "name": "v1"}, {"file": "src/real.py", "name": "v2"})
    ]
    basis_repo_detected = _detect_clone_path_basis(
        clones_repo,
        scan_offset="src",
        repo_root=str(repo),
        target=str(src),
    )
    assert basis_repo_detected == "repo_relative"

def test_detect_clone_path_basis_ambiguous_probes_retains_target_relative(tmp_path: Path) -> None:
    """Verifies that _detect_clone_path_basis retains target-relative convention when both probes succeed."""
    from pydoppelgangerhunt.baseline import _detect_clone_path_basis  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo_ambig"
    src = repo / "src"
    # Create BOTH repo/src/ambig.py AND repo/src/src/ambig.py
    top_file = src / "ambig.py"
    top_file.parent.mkdir(parents=True, exist_ok=True)
    top_file.write_text("a = 1\n", encoding="utf-8")

    nested_file = src / "src" / "ambig.py"
    nested_file.parent.mkdir(parents=True, exist_ok=True)
    nested_file.write_text("b = 2\n", encoding="utf-8")

    clones = [
        (0.95, {"file": "src/ambig.py", "name": "u1"}, {"file": "src/ambig.py", "name": "u2"})
    ]

    # Without explicit basis: ambiguous filesystem probes retain target-relative harvest convention
    ambig_basis = _detect_clone_path_basis(
        clones,
        scan_offset="src",
        repo_root=str(repo),
        target=str(src),
    )
    assert ambig_basis == "target_relative"

    # With explicit basis: explicit basis is honored
    assert _detect_clone_path_basis(
        clones,
        scan_offset="src",
        explicit_basis="repo_relative",
        repo_root=str(repo),
        target=str(src),
    ) == "repo_relative"
    assert _detect_clone_path_basis(
        clones,
        scan_offset="src",
        explicit_basis="target_relative",
        repo_root=str(repo),
        target=str(src),
    ) == "target_relative"

def test_detect_clone_path_basis_notebook_anchors(tmp_path: Path) -> None:
    """Verifies that _detect_clone_path_basis strips notebook anchors before probing filesystem."""
    from pydoppelgangerhunt.baseline import _detect_clone_path_basis  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo_nb"
    src = repo / "src"
    nb = src / "analysis.ipynb"
    nb.parent.mkdir(parents=True)
    nb.write_text("{}", encoding="utf-8")

    # Clones with #cell_1 fragment anchor referencing repo-relative path repo/src/analysis.ipynb
    clones = [
        (0.90, {"file": "src/analysis.ipynb#cell_1", "name": "u1"}, {"file": "src/analysis.ipynb#cell_2", "name": "u2"})
    ]
    basis = _detect_clone_path_basis(
        clones,
        scan_offset="src",
        repo_root=str(repo),
        target=str(src),
    )
    assert basis == "repo_relative"

def test_detect_clone_path_basis_nonexistent_directory_target(tmp_path: Path) -> None:
    """Verifies that _detect_clone_path_basis preserves non-existent directory targets without collapsing to parent."""
    from pydoppelgangerhunt.baseline import _detect_clone_path_basis  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo_virtual"
    repo.mkdir()
    target_virtual_dir = repo / "virtual_subpkg"
    # virtual_subpkg does NOT exist on disk as a directory
    assert not target_virtual_dir.exists()

    clones = [
        (0.90, {"file": "mod.py", "name": "u1"}, {"file": "mod.py", "name": "u2"})
    ]
    basis = _detect_clone_path_basis(
        clones,
        scan_offset="virtual_subpkg",
        repo_root=str(repo),
        target=str(target_virtual_dir),
    )
    assert basis == "target_relative"

def test_probe_directory_normalization_case_insensitive(tmp_path: Path) -> None:
    """Verifies that probe directory and offset resolution normalize non-existent files with uppercase extensions."""
    from pydoppelgangerhunt.baseline import _compute_path_offset, _derive_target_offsets  # pylint: disable=import-outside-toplevel

    repo = tmp_path / "repo_case"
    repo.mkdir()
    # Non-existent files with uppercase extensions
    sub_file = str(repo / "src" / "worker.PY")
    offset = _compute_path_offset(sub_file, str(repo))
    assert offset == "src"

    b_offset, s_offset = _derive_target_offsets(
        base_target=str(repo / "src" / "mod.IPYNB"),
        base_target_rel=None,
        repo_root=str(repo),
        target=str(repo / "src" / "other.PY"),
    )
    assert b_offset == "src"
    assert s_offset == "src"

def test_record_baseline_resolves_absolute_endpoints(tmp_path: Path) -> None:
    """Verifies record_baseline resolves absolute file paths to target-relative paths in baseline."""
    repo = tmp_path / "repo"
    src = repo / "src"
    src.mkdir(parents=True)
    f1 = src / "a.py"
    f2 = src / "b.py"
    f1.write_text("def foo():\n    pass\n", encoding="utf-8")
    f2.write_text("def foo():\n    pass\n", encoding="utf-8")

    u1 = {"file": str(f1.resolve()), "name": "foo", "start": 1, "end": 2, "source": "def foo(): pass"}
    u2 = {"file": str(f2.resolve()), "name": "foo", "start": 1, "end": 2, "source": "def foo(): pass"}
    clones = [(1.0, u1, u2)]

    base_file = tmp_path / "baseline.json"
    record_baseline(
        clones,
        str(base_file),
        target=str(src),
        repo_root=str(repo),
        threshold=0.9,
    )

    with open(base_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["path_basis"] == "target_relative"
    rec = data["fingerprints"][0]
    assert rec["file_a"] == "a.py"
    assert rec["file_b"] == "b.py"

    loaded = load_baseline(str(base_file))
    suppressed, count = filter_clones_by_baseline(
        clones,
        loaded,
        target=str(src),
        repo_root=str(repo),
    )
    assert count == 1
    assert len(suppressed) == 0

def test_prune_baseline_inactive_first_record_no_unbound_local(tmp_path: Path) -> None:
    """Verifies that prune_baseline does not raise UnboundLocalError when the first record is inactive and dirty."""
    from pydoppelgangerhunt.baseline import prune_baseline  # pylint: disable=import-outside-toplevel

    base_json = tmp_path / "baseline.json"
    base_json.write_text(
        json.dumps({
            "version": "1.5.0",
            "clone_count": 2,
            "fingerprints": [
                {
                    "file_a": "pkg/inactive_a.py",
                    "file_b": "pkg/inactive_b.py",
                    "name_a": "fn_a",
                    "name_b": "fn_b",
                    "fingerprint": "pkg/inactive_a.py:fn_a <===> pkg/inactive_b.py:fn_b",
                    "structural_fingerprint": "pkg/inactive_a.py#hash1 <===> pkg/inactive_b.py#hash2",
                },
                {
                    "file_a": "pkg/active_a.py",
                    "file_b": "pkg/active_b.py",
                    "name_a": "fn_active_a",
                    "name_b": "fn_active_b",
                    "fingerprint": "pkg/active_a.py:fn_active_a <===> pkg/active_b.py:fn_active_b",
                    "structural_fingerprint": "pkg/active_a.py#hash_act_1 <===> pkg/active_b.py#hash_act_2",
                },
            ],
        }),
        encoding="utf-8",
    )
    # The first record is NOT in active_clones, but pkg/inactive_a.py is dirty in unstaged_modified_ranges
    u1 = {"file": "pkg/active_a.py", "name": "fn_active_a", "structural_hash": "hash_act_1"}
    u2 = {"file": "pkg/active_b.py", "name": "fn_active_b", "structural_hash": "hash_act_2"}
    prune_res = prune_baseline(
        str(base_json),
        [(1.0, u1, u2)],
        unstaged_modified_ranges={"pkg/inactive_a.py": [(1, 10)]},
    )
    # The inactive dirty record is retained (skipped dirty), and active record is retained
    assert prune_res.retained_count == 2
    assert prune_res.pruned_count == 0

    # Also test legacy string format as first record
    base_json_legacy = tmp_path / "baseline_legacy_str.json"
    base_json_legacy.write_text(
        json.dumps({
            "version": "1.4.0",
            "clone_count": 1,
            "fingerprints": [
                "pkg/legacy_a.py:fn_leg_a <===> pkg/legacy_b.py:fn_leg_b",
            ],
        }),
        encoding="utf-8",
    )
    prune_res_legacy = prune_baseline(
        str(base_json_legacy),
        [],
        unstaged_modified_ranges={"pkg/legacy_a.py": [(1, 10)]},
    )
    assert prune_res_legacy.retained_count == 1
    assert prune_res_legacy.pruned_count == 0

def test_prune_baseline_upgrades_legacy_target_repo_relative(tmp_path: Path) -> None:
    """Verifies that prune_baseline correctly populates target_repo_relative for legacy baselines."""
    repo_dir = tmp_path / "myrepo"
    src_dir = repo_dir / "src"
    src_dir.mkdir(parents=True)
    base_file = repo_dir / "baseline.json"

    base_file.write_text(
        json.dumps({
            "version": "1.4.0",
            "target": "src",
            "clone_count": 1,
            "fingerprints": [{
                "file_a": "service.py",
                "file_b": "worker.py",
                "name_a": "fn_a",
                "name_b": "fn_b",
                "structural_hash_a": "hash1",
                "structural_hash_b": "hash2",
                "structural_fingerprint": "service.py#hash1 <===> worker.py#hash2",
            }],
        }),
        encoding="utf-8",
    )

    active = [(1.0, {
        "file": "service.py",
        "name": "fn_a",
        "structural_hash": "hash1",
    }, {
        "file": "worker.py",
        "name": "fn_b",
        "structural_hash": "hash2",
    })]

    res = prune_baseline(
        str(base_file),
        active,
        repo_root=str(repo_dir),
        target=str(src_dir),
    )
    assert res.retained_count == 1
    data = json.loads(base_file.read_text(encoding="utf-8"))
    assert data.get("target_repo_relative") == "src"

def test_match_clone_record_preserves_empty_root_namespace() -> None:
    """Verifies that _match_clone_record does not drop empty string root namespaces in Pass 4."""
    from pydoppelgangerhunt.baseline import _match_clone_record

    rec = {
        "file_a": "main.py",
        "file_b": "pkg/mod.py",
        "namespace_a": "",
        "namespace_b": "pkg",
        "pure_structural_fingerprint": "h1 <===> h2",
        "name_a": "run",
        "name_b": "worker",
    }
    unconsumed = [rec]
    c_keys = {
        "file_a": "renamed_main.py",
        "file_b": "pkg/renamed_mod.py",
        "name_a": "run",
        "name_b": "worker",
        "hash_a": "h1",
        "hash_b": "h2",
        "pure_sfp": "h1 <===> h2",
    }
    matched = _match_clone_record(c_keys, unconsumed)
    assert matched is rec

def test_numeric_sanitizers_reject_booleans() -> None:
    """Verifies that _safe_total_units, _safe_int, _safe_index_frequency, and _sanitize_shingle_frequency_dict reject booleans."""
    from pydoppelgangerhunt._baseline_calibration import (
        _safe_index_frequency,
        _safe_int,
        _safe_total_units,
        _sanitize_shingle_frequency_dict,
    )

    assert _safe_total_units(True) == 0
    assert _safe_total_units(False) == 0
    assert _safe_int(True, min_val=1) is None
    assert _safe_int(False, min_val=0) is None
    assert _safe_index_frequency(True) is None
    assert _safe_index_frequency(False) is None

    # Test _sanitize_shingle_frequency_dict explicitly ignores booleans
    raw_freqs = {"valid": 5, "bool_t": True, "bool_f": False, "str_num": "4", "neg": -2, "zero": 0}
    sanitized = _sanitize_shingle_frequency_dict(raw_freqs, key_transform=lambda k: k)
    assert sanitized == {"valid": 5, "str_num": 4}

def test_extract_record_endpoint_data_structural_hash_fallbacks() -> None:
    """Verifies that _extract_record_endpoint_data extracts structural_hash_a/b and structural_hash."""
    from pydoppelgangerhunt.baseline import _extract_record_endpoint_data

    # structural_hash_a and structural_hash_b
    rec1 = {"file_a": "a.py", "file_b": "b.py", "structural_hash_a": "sha", "structural_hash_b": "shb"}
    assert _extract_record_endpoint_data(rec1) == ("a.py", "", "sha", "b.py", "", "shb")

    # structural_hash common fallback
    rec2 = {"file_a": "a.py", "file_b": "b.py", "structural_hash": "sh_common"}
    assert _extract_record_endpoint_data(rec2) == ("a.py", "", "sh_common", "b.py", "", "sh_common")

    # hash_a/hash_b priority over structural_hash_a/b
    rec3 = {
        "file_a": "a.py",
        "file_b": "b.py",
        "hash_a": "ha",
        "hash_b": "hb",
        "structural_hash_a": "sha",
        "structural_hash_b": "shb",
    }
    assert _extract_record_endpoint_data(rec3) == ("a.py", "", "ha", "b.py", "", "hb")

def test_load_baseline_failure_diagnostic_logging(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Verifies that load_baseline logs diagnostic debug message on load failure."""
    import logging
    invalid_file = tmp_path / "corrupt_baseline.json"
    invalid_file.write_text("{invalid json", encoding="utf-8")

    with caplog.at_level(logging.DEBUG):
        base = load_baseline(str(invalid_file))
        assert len(base) == 0

    assert any("Failed to load baseline at" in record.message for record in caplog.records)

def test_matches_boundary_and_structural_hashes_identical_hashes_swapped_endpoints() -> None:
    """Verifies that _matches_boundary_and_structural_hashes matches swapped endpoints with identical hashes when resolver is None."""
    from pydoppelgangerhunt.baseline import _matches_boundary_and_structural_hashes  # pylint: disable=import-outside-toplevel

    # Both units share identical structural hash 'common_hash'
    # Baseline recorded as r_fa='dir1/mod.py', r_fb='dir2/mod.py'
    # Candidate scan harvested as c_fa='dir2/mod.py', c_fb='dir1/mod.py' (swapped orientation)
    assert _matches_boundary_and_structural_hashes(
        r_fa="dir1/mod.py",
        r_fb="dir2/mod.py",
        r_ha="common_hash",
        r_hb="common_hash",
        c_fa="dir2/mod.py",
        c_fb="dir1/mod.py",
        c_ha="common_hash",
        c_hb="common_hash",
        resolver=None,
    )

def test_extract_record_endpoint_data_intra_file_clone_hash_order() -> None:
    """Verifies that _extract_record_endpoint_data does not invert hashes for intra-file clone pairs."""
    from pydoppelgangerhunt.baseline import _extract_record_endpoint_data  # pylint: disable=import-outside-toplevel

    # Intra-file clone where file_a == file_b == "worker.py"
    # Structural fingerprint formatted as "worker.py#hash_a <===> worker.py#hash_b"
    item = {
        "file_a": "worker.py",
        "file_b": "worker.py",
        "structural_fingerprint": "worker.py#hash_a <===> worker.py#hash_b",
    }
    fa, _, ha, fb, _, hb = _extract_record_endpoint_data(item)
    assert fa == "worker.py"
    assert fb == "worker.py"
    assert ha == "hash_a"
    assert hb == "hash_b"

    # Also verify when file_a and file_b are not provided upfront
    item_no_files = {
        "structural_fingerprint": "worker.py#hash_a <===> worker.py#hash_b",
    }
    fa2, _, ha2, fb2, _, hb2 = _extract_record_endpoint_data(item_no_files)
    assert fa2 == "worker.py"
    assert fb2 == "worker.py"
    assert ha2 == "hash_a"
    assert hb2 == "hash_b"

def test_is_absolute_path_str_drive_strictness() -> None:
    """Verifies that _is_absolute_path_str distinguishes drive-absolute from drive-relative paths."""
    from pydoppelgangerhunt.baseline import _is_absolute_path_str  # pylint: disable=import-outside-toplevel

    assert _is_absolute_path_str("C:/foo.py") is True
    assert _is_absolute_path_str(r"C:\foo.py") is True
    assert _is_absolute_path_str("/foo.py") is True
    assert _is_absolute_path_str(r"\foo.py") is True
    assert _is_absolute_path_str("//server/share/foo.py") is True
    assert _is_absolute_path_str("C:foo.py") is False
    assert _is_absolute_path_str("d:sub/foo.py") is False
    assert _is_absolute_path_str("foo.py") is False
    assert _is_absolute_path_str("") is False

def test_match_clone_record_pass5_heuristics_and_adversarial_ordering() -> None:
    """Verifies that _match_clone_record honors pass precedence and Pass 5 heuristics."""
    from pydoppelgangerhunt.baseline import _match_clone_record  # pylint: disable=import-outside-toplevel

    # Pass 5 candidate: cross-namespace, distinct hashes (h1 != h2), matching names
    rec_pass5 = {
        "pure_structural_fingerprint": "hash_alpha <===> hash_beta",
        "hash_a": "hash_alpha",
        "hash_b": "hash_beta",
        "namespace_a": "pkg_old",
        "namespace_b": "pkg_old",
        "name_a": "worker_func",
        "name_b": "worker_func",
    }

    # Pass 3 candidate: same namespace (pkg_new), matching namespaced structural fingerprint
    rec_pass3 = {
        "namespaced_structural_fingerprint": "pkg_new#hash_alpha <===> pkg_new#hash_beta",
        "pure_structural_fingerprint": "hash_alpha <===> hash_beta",
        "hash_a": "hash_alpha",
        "hash_b": "hash_beta",
        "namespace_a": "pkg_new",
        "namespace_b": "pkg_new",
        "name_a": "worker_func",
        "name_b": "worker_func",
    }

    # Query keys matching pkg_new namespace and hash_alpha / hash_beta
    query_keys = {
        "fp": "nomatch",
        "sfp": "nomatch",
        "ns_sfp": "pkg_new#hash_alpha <===> pkg_new#hash_beta",
        "pure_sfp": "hash_alpha <===> hash_beta",
        "namespaces": ["pkg_new", "pkg_new"],
        "names": ["worker_func", "worker_func"],
    }

    # 1. Adversarial ordering: rec_pass5 appears first, but rec_pass3 must win due to Pass 3 priority
    matched = _match_clone_record(query_keys, [rec_pass5, rec_pass3])
    assert matched is rec_pass3

    # 2. When Pass 3 is absent, Pass 5 matches cross-namespace moved clone because hashes are distinct
    matched_cross = _match_clone_record(query_keys, [rec_pass5])
    assert matched_cross is rec_pass5

    # 3. Pass 5 rejects cross-namespace matching when structural hashes are identical (h_a == h_b boilerplate)
    rec_boilerplate = {
        "pure_structural_fingerprint": "hash_dup <===> hash_dup",
        "hash_a": "hash_dup",
        "hash_b": "hash_dup",
        "namespace_a": "other_pkg",
        "namespace_b": "other_pkg",
        "name_a": "worker_func",
        "name_b": "worker_func",
    }
    query_boilerplate = {
        "fp": "nomatch",
        "sfp": "nomatch",
        "ns_sfp": "target_pkg#hash_dup <===> target_pkg#hash_dup",
        "pure_sfp": "hash_dup <===> hash_dup",
        "namespaces": ["target_pkg", "target_pkg"],
        "names": ["worker_func", "worker_func"],
    }
    matched_boiler = _match_clone_record(query_boilerplate, [rec_boilerplate])
    assert matched_boiler is None

def test_extract_record_endpoint_data_asymmetric_structural_hash() -> None:
    """Verifies that _extract_record_endpoint_data parses structural_fingerprint when ha or hb is missing."""
    from pydoppelgangerhunt.baseline import _extract_record_endpoint_data  # pylint: disable=import-outside-toplevel

    # Item with only hash_a provided, missing hash_b
    item_missing_hb = {
        "file_a": "foo.py",
        "file_b": "bar.py",
        "hash_a": "hash_alpha",
        "structural_fingerprint": "bar.py#hash_beta <===> foo.py#hash_alpha",
    }
    fa, _, ha, fb, _, hb = _extract_record_endpoint_data(item_missing_hb)
    assert fa == "foo.py"
    assert fb == "bar.py"
    assert ha == "hash_alpha"
    assert hb == "hash_beta"

    # Item with only hash_b provided, missing hash_a
    item_missing_ha = {
        "file_a": "foo.py",
        "file_b": "bar.py",
        "hash_b": "hash_beta",
        "structural_fingerprint": "bar.py#hash_beta <===> foo.py#hash_alpha",
    }
    fa2, _, ha2, fb2, _, hb2 = _extract_record_endpoint_data(item_missing_ha)
    assert fa2 == "foo.py"
    assert fb2 == "bar.py"
    assert ha2 == "hash_alpha"
    assert hb2 == "hash_beta"

def test_extract_record_endpoint_data_defensive_path_normalization() -> None:
    """Verifies that _extract_record_endpoint_data normalizes un-normalized Windows backslashes."""
    from pydoppelgangerhunt.baseline import _extract_record_endpoint_data  # pylint: disable=import-outside-toplevel

    item = {
        "file_a": r"pkg\worker.py",
        "file_b": r"pkg\sub\util.py",
        "name_a": "run",
        "name_b": "helper",
        "structural_fingerprint": "pkg/sub/util.py#hb <===> pkg/worker.py#ha",
    }
    fa, na, ha, fb, nb, hb = _extract_record_endpoint_data(item)
    assert fa == "pkg/worker.py"
    assert fb == "pkg/sub/util.py"
    assert na == "run"
    assert nb == "helper"
    assert ha == "ha"
    assert hb == "hb"

    item_sfp_backslashes = {
        "file_a": "pkg/a.py",
        "file_b": "pkg/b.py",
        "structural_fingerprint": r"pkg\b.py#hb <===> pkg\a.py#ha",
    }
    fa2, _, ha2, fb2, _, hb2 = _extract_record_endpoint_data(item_sfp_backslashes)
    assert fa2 == "pkg/a.py"
    assert fb2 == "pkg/b.py"
    assert ha2 == "ha"
    assert hb2 == "hb"

def test_filter_clones_by_baseline_records_o1_consumed_tracking() -> None:
    """Verifies that _filter_clones_by_baseline_records tracks consumed records in O(1) without mutating inputs."""
    from pydoppelgangerhunt.baseline import _filter_clones_by_baseline_records  # pylint: disable=import-outside-toplevel

    u1 = {"file": "mod.py", "name": "f1", "structural_hash": "h1"}
    u2 = {"file": "mod.py", "name": "f2", "structural_hash": "h2"}
    clone = (1.0, u1, u2)

    rec = {
        "file_a": "mod.py",
        "name_a": "f1",
        "hash_a": "h1",
        "file_b": "mod.py",
        "name_b": "f2",
        "hash_b": "h2",
        "fingerprint": "mod.py:f1 <===> mod.py:f2",
        "structural_fingerprint": "mod.py#h1 <===> mod.py#h2",
    }
    records = [rec]

    # Two identical clones; only 1 should be suppressed
    active_clones = [clone, clone]
    remaining, suppressed = _filter_clones_by_baseline_records(
        active_clones,
        records,
        resolver=None,
        base_offset=None,
        scan_offset=None,
        base_basis="target_relative",
        active_clone_basis="target_relative",
    )
    assert suppressed == 1
    assert len(remaining) == 1
    assert remaining[0] == clone
    # Original records sequence was not mutated
    assert len(records) == 1
    assert records[0] is rec

    # Test empty records fast-path
    rem_empty, supp_empty = _filter_clones_by_baseline_records(
        active_clones,
        [],
        resolver=None,
        base_offset=None,
        scan_offset=None,
        base_basis="target_relative",
        active_clone_basis="target_relative",
    )
    assert supp_empty == 0
    assert len(rem_empty) == 2

def test_baseline_lexical_relative_to_case_folding() -> None:
    """Verifies that direct lexical_relative_to invocations in baseline logic fold case on Windows."""
    from pydoppelgangerhunt.baseline import _prepare_clone_candidate_context  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.canonical_path import CanonicalPathResolver  # pylint: disable=import-outside-toplevel

    resolver = CanonicalPathResolver(target_root="c:/repo/sub", repo_root="c:/repo", case_fold=True)

    c_keys = {
        "file_a": "c:/repo/Sub/pkg/a.py",
        "file_b": "c:/repo/Sub/pkg/b.py",
        "name_a": "fn_a",
        "name_b": "fn_b",
        "hash_a": "h_a",
        "hash_b": "h_b",
    }
    ctx = _prepare_clone_candidate_context(
        c_keys,
        resolver=resolver,
        base_offset="sub",
        scan_offset="sub",
        clone_basis="target_relative",
    )
    assert ctx is not None

def test_get_rec_fingerprint_value_explicit_keys() -> None:
    """Verifies that _get_rec_fingerprint_value maps all fingerprint keys explicitly."""
    from pydoppelgangerhunt.baseline import _get_rec_fingerprint_value  # pylint: disable=import-outside-toplevel

    rec = {
        "file_a": "pkg/a.py",
        "file_b": "pkg/b.py",
        "name_a": "fn_a",
        "name_b": "fn_b",
        "hash_a": "ha",
        "hash_b": "hb",
        "fingerprint": "pkg/a.py:fn_a <===> pkg/b.py:fn_b",
        "structural_fingerprint": "pkg/a.py#ha <===> pkg/b.py#hb",
        "namespaced_structural_fingerprint": "pkg#ha <===> pkg#hb",
    }
    # When base_offset is present, derives from _get_rec_repo_data
    assert _get_rec_fingerprint_value(rec, "structural_fingerprint", "root", None) == "root/pkg/a.py#ha <===> root/pkg/b.py#hb"
    assert _get_rec_fingerprint_value(rec, "namespaced_structural_fingerprint", "root", None) == "root/pkg#ha <===> root/pkg#hb"
    assert _get_rec_fingerprint_value(rec, "fingerprint", "root", None) == "root/pkg/a.py:fn_a <===> root/pkg/b.py:fn_b"
    assert _get_rec_fingerprint_value(rec, "fp", "root", None) == "root/pkg/a.py:fn_a <===> root/pkg/b.py:fn_b"
    assert _get_rec_fingerprint_value(rec, "unknown", "root", None) == "root/pkg/a.py#ha <===> root/pkg/b.py#hb"

    # When base_offset is None and key exists, returns direct cached string
    assert _get_rec_fingerprint_value(rec, "fingerprint", None, None) == rec["fingerprint"]
    assert _get_rec_fingerprint_value(rec, "structural_fingerprint", None, None) == rec["structural_fingerprint"]
    assert _get_rec_fingerprint_value(rec, "namespaced_structural_fingerprint", None, None) == rec["namespaced_structural_fingerprint"]

def test_match_clone_record_pass1_short_circuits_without_base_offset() -> None:
    """Verifies that Pass 1 matches direct fingerprint when base_offset is None."""
    from pydoppelgangerhunt.baseline import _match_clone_record  # pylint: disable=import-outside-toplevel

    rec = {
        "fingerprint": "a.py:f1 <===> b.py:f2",
        "structural_fingerprint": "a.py#h1 <===> b.py#h2",
        "file_a": "a.py",
        "name_a": "f1",
        "file_b": "b.py",
        "name_b": "f2",
        "hash_a": "h1",
        "hash_b": "h2",
    }
    c_keys = {
        "file_a": "a.py",
        "file_b": "b.py",
        "name_a": "f1",
        "name_b": "f2",
        "hash_a": "h1",
        "hash_b": "h2",
        "fp": "a.py:f1 <===> b.py:f2",
        "sfp": "a.py#h1 <===> b.py#h2",
    }
    matched = _match_clone_record(c_keys, [rec], base_offset=None)
    assert matched is rec

def test_match_clone_record_pass5_and_pass6_asymmetric_hash_recovery() -> None:
    """Verifies that Pass 5 and Pass 6 recover missing structural hashes when only one hash is populated."""
    from pydoppelgangerhunt.baseline import _match_clone_record, _match_structural_and_boundary_passes  # pylint: disable=import-outside-toplevel

    # Pass 5: rec has hash_a but missing hash_b (only in structural_fingerprint)
    rec_pass5 = {
        "pure_structural_fingerprint": "ha_unique <===> hb_unique",
        "structural_fingerprint": "old_ns/mod.py#ha_unique <===> old_ns/other.py#hb_unique",
        "hash_a": "ha_unique",
        # hash_b is intentionally omitted
        "name_a": "run",
        "name_b": "run",
    }
    query_pass5 = {
        "file_a": "new_ns/mod.py",
        "file_b": "new_ns/other.py",
        "name_a": "run",
        "name_b": "run",
        "hash_a": "ha_unique",
        "hash_b": "hb_unique",
        "pure_sfp": "ha_unique <===> hb_unique",
        "namespaces": ["new_ns", "new_ns"],
        "names": ["run", "run"],
    }
    matched5 = _match_clone_record(query_pass5, [rec_pass5])
    assert matched5 is rec_pass5

    # Pass 6: boundary matching where hash_a was present but hash_b was missing
    rec_pass6 = {
        "file_a": "repo_sub/mod.py",
        "file_b": "repo_sub/util.py",
        "structural_fingerprint": "repo_sub/mod.py#h_x <===> repo_sub/util.py#h_y",
        "hash_a": "h_x",
        # hash_b is omitted
        "name_a": "work",
        "name_b": "work",
    }
    matched6 = _match_structural_and_boundary_passes(
        [rec_pass6],
        c_pure_sfp="h_x <===> h_y",
        c_namespaces=["other", "other"],
        c_names=["work", "work"],
        c_repo_fa="repo_sub/mod.py",
        c_repo_fb="repo_sub/util.py",
        c_ha="h_x",
        c_hb="h_y",
    )
    assert matched6 is rec_pass6

def test_match_clone_record_pass6_oriented_endpoint_hashes() -> None:
    """Verifies Pass 6 correctly associates oriented hashes when rec endpoint ordering is reversed relative to structural_fingerprint."""
    from pydoppelgangerhunt.baseline import _match_structural_and_boundary_passes  # pylint: disable=import-outside-toplevel

    # rec has file_a as b.py and file_b as a.py, but structural_fingerprint is "dir/a.py#h_a <===> dir/b.py#h_b"
    # hash_a and hash_b are omitted in the record dict, so they must be derived from structural_fingerprint
    # and oriented to match file_a (b.py -> h_b) and file_b (a.py -> h_a)
    rec_pass6_rev = {
        "file_a": "dir/b.py",
        "file_b": "dir/a.py",
        "structural_fingerprint": "dir/a.py#h_a <===> dir/b.py#h_b",
        "name_a": "fn_b",
        "name_b": "fn_a",
    }
    # Query clone where candidate has repo_fa="dir/b.py", ha="h_b" and repo_fb="dir/a.py", hb="h_a"
    matched = _match_structural_and_boundary_passes(
        [rec_pass6_rev],
        c_pure_sfp="h_a <===> h_b",
        c_namespaces=["other", "other"],
        c_names=["fn_a", "fn_b"],
        c_repo_fa="dir/b.py",
        c_repo_fb="dir/a.py",
        c_ha="h_b",
        c_hb="h_a",
    )
    assert matched is rec_pass6_rev

def test_match_clone_record_pass1_derives_missing_structural_fingerprint() -> None:
    """Verifies Pass 1 derives structural_fingerprint when omitted from record and verifies matching structural hashes."""
    from pydoppelgangerhunt.baseline import _match_clone_record  # pylint: disable=import-outside-toplevel

    # Legacy record has fingerprint and endpoint hashes, but structural_fingerprint was omitted
    rec_legacy = {
        "fingerprint": "pkg/mod.py:run <===> pkg/util.py:run",
        "file_a": "pkg/mod.py",
        "file_b": "pkg/util.py",
        "name_a": "run",
        "name_b": "run",
        "hash_a": "h_mod",
        "hash_b": "h_util",
        # structural_fingerprint omitted
    }
    # Query clone with matching symbol fingerprint AND matching structural hashes
    query = {
        "file_a": "pkg/mod.py",
        "file_b": "pkg/util.py",
        "name_a": "run",
        "name_b": "run",
        "hash_a": "h_mod",
        "hash_b": "h_util",
        "fp": "pkg/mod.py:run <===> pkg/util.py:run",
        "sfp": "pkg/mod.py#h_mod <===> pkg/util.py#h_util",
    }
    matched = _match_clone_record(query, [rec_legacy], base_offset=None)
    assert matched is rec_legacy

def test_record_baseline_flat_dictionary_records(tmp_path: Path) -> None:
    """Verifies that record_baseline correctly extracts file_a/b, name_a/b, and hash_a/b from flat dict records."""
    baseline_file = tmp_path / "baseline.json"
    flat_record = {
        "similarity": 0.95,
        "file_a": "pkg/mod_a.py",
        "file_b": "pkg/mod_b.py",
        "name_a": "compute_metric",
        "name_b": "calculate_metric",
        "hash_a": "aaaa1111bbbb2222",
        "hash_b": "cccc3333dddd4444",
    }
    record_baseline([flat_record], str(baseline_file), target=str(tmp_path), threshold=0.85)

    data = json.loads(baseline_file.read_text(encoding="utf-8"))
    assert data["clone_count"] == 1
    fp_rec = data["fingerprints"][0]
    assert fp_rec["file_a"] == "pkg/mod_a.py"
    assert fp_rec["file_b"] == "pkg/mod_b.py"
    assert fp_rec["name_a"] == "compute_metric"
    assert fp_rec["name_b"] == "calculate_metric"
    assert fp_rec["hash_a"] == "aaaa1111bbbb2222"
    assert fp_rec["hash_b"] == "cccc3333dddd4444"
    assert "pkg/mod_a.py:compute_metric" in fp_rec["fingerprint"]
    assert "pkg/mod_b.py:calculate_metric" in fp_rec["fingerprint"]
    assert "pkg/mod_a.py#aaaa1111bbbb2222" in fp_rec["structural_fingerprint"]
    assert "pkg/mod_b.py#cccc3333dddd4444" in fp_rec["structural_fingerprint"]


def test_load_baseline_normalizes_absent_and_zero_max_index_frequency(tmp_path: Path) -> None:
    """Verifies absent max_index_frequency defaults to 0.25 while explicit 0 disables pruning."""
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "fingerprints": [],
                "corpus_calibration": {"total_units": 50, "shingle_frequencies": {"a": 2}},
            }
        ),
        encoding="utf-8",
    )
    loaded_legacy = load_baseline(str(legacy_path))
    assert loaded_legacy.corpus_calibration is not None
    assert loaded_legacy.corpus_calibration["max_index_frequency"] == 0.25

    zero_path = tmp_path / "zero.json"
    zero_path.write_text(
        json.dumps(
            {
                "version": "1.5.0",
                "fingerprints": [],
                "corpus_calibration": {
                    "total_units": 50,
                    "max_index_frequency": 0,
                    "shingle_frequencies": {"a": 2},
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_zero = load_baseline(str(zero_path))
    assert loaded_zero.corpus_calibration is not None
    assert loaded_zero.corpus_calibration["max_index_frequency"] is None


def test_load_baseline_preserves_tampered_config_hash_for_verification(tmp_path: Path) -> None:
    """Verifies an explicit corrupted config_hash is not silently re-signed during load_baseline."""
    tampered = "a" * 64
    path = tmp_path / "tampered.json"
    path.write_text(
        json.dumps(
            {
                "version": "1.5.0",
                "config_hash": tampered,
                "fingerprints": [],
                "corpus_calibration": {
                    "total_units": 10,
                    "config_hash": tampered,
                    "shingle_frequencies": {},
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_baseline(str(path))
    assert loaded.config_hash == tampered
    assert loaded.corpus_calibration is not None
    assert loaded.corpus_calibration["config_hash"] == tampered


def test_baseline_windows_case_folding_and_endpoint_colon_splitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies case-folded baseline filtering without base_offset and colon-safe endpoint splitting."""
    import sys  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt import baseline  # pylint: disable=import-outside-toplevel

    assert baseline._split_fingerprint_endpoint("2026-01-01T12:00/mod.py:outer:inner") == (
        "2026-01-01T12:00/mod.py",
        "outer:inner",
    )
    assert baseline._derive_target_offsets(None, ".", None, None) == (None, None)

    monkeypatch.setattr(sys, "platform", "win32")
    rec = {
        "file_a": "Pkg/Alpha.py",
        "file_b": "Pkg/Beta.py",
        "name_a": "orig_a",
        "name_b": "orig_b",
        "hash_a": "h111",
        "hash_b": "h222",
        "fingerprint": "Pkg/Alpha.py:orig_a <===> Pkg/Beta.py:orig_b",
        "structural_fingerprint": "Pkg/Alpha.py#h111 <===> Pkg/Beta.py#h222",
        "namespaced_structural_fingerprint": "Pkg#h111 <===> Pkg#h222",
        "pure_structural_fingerprint": "h111 <===> h222",
    }
    bf = baseline.BaselineFingerprints({rec["fingerprint"]}, records=[rec])
    rem, suppressed = baseline.filter_clones_by_baseline(
        [
            (
                1.0,
                {"file": "pkg/alpha.py", "name": "renamed_a", "structural_hash": "h111"},
                {"file": "pkg/beta.py", "name": "renamed_b", "structural_hash": "h222"},
            )
        ],
        bf,
    )
    assert suppressed == 1
    assert rem == []

    # Negative control: when case folding is disabled (case-sensitive POSIX), casing mismatch does not match
    from pydoppelgangerhunt import canonical_path, config  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.fixer.binding import _is_same_file_path  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(canonical_path, "is_case_fold_platform", lambda: False)
    monkeypatch.setattr(config, "is_case_fold_platform", lambda: False)
    monkeypatch.setattr(baseline, "is_case_fold_platform", lambda: False)
    rem_cs, supp_cs = baseline.filter_clones_by_baseline(
        [
            (
                1.0,
                {"file": "pkg/alpha.py", "name": "renamed_a", "structural_hash": "h111"},
                {"file": "pkg/beta.py", "name": "renamed_b", "structural_hash": "h222"},
            )
        ],
        bf,
    )
    assert supp_cs == 0 and len(rem_cs) == 1
    assert not _is_same_file_path("./Sub/Module.ipynb#cell1", "sub/module.ipynb#cell_1")


def test_build_baseline_path_resolver_respects_explicit_enclosing_repo_root(tmp_path: Path) -> None:
    """Verifies explicit repo_root is preserved when both baseline_target and target are nested inside it."""
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        _build_baseline_path_resolver,
    )

    repo = tmp_path / "repo"
    sub_a = repo / "a"
    sub_b = sub_a / "b"
    sub_b.mkdir(parents=True)
    resolver = _build_baseline_path_resolver(
        root=repo,
        baseline_target=sub_a,
        target=sub_b,
    )
    assert resolver is not None
    assert resolver.repo_resolved == repo.resolve()


def test_baseline_malformed_fingerprints_atomic_writes_and_repo_root_forwarding(
    tmp_path: Path,
) -> None:
    """Verifies malformed fingerprint handling, atomic finite JSON writes, scope clearing, and prune repo_root."""
    from pydoppelgangerhunt._baseline_calibration import (  # pylint: disable=import-outside-toplevel
        _safe_bool,
        normalize_calibration_max_index_frequency,
    )
    from pydoppelgangerhunt.baseline import (  # pylint: disable=import-outside-toplevel
        load_baseline,
        prune_baseline,
        record_baseline,
    )

    # 1. Non-list fingerprints in prune_baseline and unhashable fields in load_baseline
    null_fp_file = tmp_path / "null_fps.json"
    null_fp_file.write_text(json.dumps({"fingerprints": None}), encoding="utf-8")
    assert prune_baseline(str(null_fp_file), active_clones=[]) == (0, 0)
    assert len(load_baseline(str(null_fp_file))) == 0

    mixed_fp_file = tmp_path / "mixed_fps.json"
    mixed_fp_file.write_text(
        json.dumps(
            {
                "fingerprints": [
                    {"fingerprint": "a.py:f1 <===> b.py:f2", "structural_fingerprint": ["bad"]},
                    {"fingerprint": "c.py:g1 <===> d.py:g2", "structural_fingerprint": "c.py#1 <===> d.py#2"},
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded_mixed = load_baseline(str(mixed_fp_file))
    assert "c.py:g1 <===> d.py:g2" in loaded_mixed
    assert "c.py#1 <===> d.py#2" in loaded_mixed
    assert "a.py:f1 <===> b.py:f2" in loaded_mixed

    # 2. Non-finite floats are rejected before overwriting existing baseline file
    out_file = tmp_path / "atomic_base.json"
    u1 = {"file": "a.py", "name": "f1", "tokens": ["A"] * 5}
    u2 = {"file": "b.py", "name": "f2", "tokens": ["A"] * 5}
    record_baseline([(0.95, u1, u2)], str(out_file), target=tmp_path, threshold=0.9)
    original_content = out_file.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        record_baseline([(float("nan"), u1, u2)], str(out_file), target=tmp_path, threshold=0.9)
    assert out_file.read_text(encoding="utf-8") == original_content
    assert list(tmp_path.glob("*.tmp")) == []

    # 3. target == repo_root clears stale calibration scope
    repo_dir = tmp_path / "repo_root_scope"
    repo_dir.mkdir()
    scoped_file = tmp_path / "root_scope_base.json"
    record_baseline(
        [(1.0, u1, u2)],
        str(scoped_file),
        target=repo_dir,
        repo_root=repo_dir,
        threshold=0.9,
        corpus_calibration={"total_units": 5, "scope": "stale/sub"},
    )
    saved_doc = json.loads(scoped_file.read_text(encoding="utf-8"))
    assert "target_repo_relative" not in saved_doc
    assert saved_doc["corpus_calibration"].get("scope") is None
    assert saved_doc["corpus_calibration"].get("target_repo_relative") is None

    # 4. prune_baseline passes target's resolved repo root rather than None/CWD
    captured_roots: List[Any] = []

    def _capture_root(r: Optional[str]) -> Dict[str, List[Tuple[int, int]]]:
        captured_roots.append(r)
        return {}

    with mock.patch(
        "pydoppelgangerhunt.baseline._resolve_unstaged_modified_ranges",
        side_effect=_capture_root,
    ):
        prune_baseline(str(scoped_file), active_clones=[], target=str(repo_dir))
    assert len(captured_roots) == 1
    assert captured_roots[0] is not None
    assert Path(captured_roots[0]).resolve() == repo_dir.resolve()

    # 5. Calibration scalar normalization guards NaN bools and string zero frequency
    assert _safe_bool(float("nan")) is False
    assert _safe_bool(float("inf")) is False
    assert normalize_calibration_max_index_frequency({"max_index_frequency": "0"}) is None
    assert normalize_calibration_max_index_frequency({"max_index_frequency": "0.0"}) is None


def test_structural_fingerprint_hash_alignment_across_case_and_reversed_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies structural fingerprint hash backfill aligns reversed and case-differing paths consistently."""
    # pylint: disable=import-outside-toplevel,protected-access
    import sys
    from pydoppelgangerhunt.baseline import (
        _extract_record_endpoint_data,
        _extract_record_structural_hashes,
        load_baseline,
        prune_baseline,
    )

    monkeypatch.setattr(sys, "platform", "win32")
    rec_case = {
        "file_a": "PkgB/Beta.py",
        "file_b": "PkgA/Alpha.py",
        "name_a": "fb",
        "name_b": "fa",
        "structural_fingerprint": "pkga/alpha.py#1111 <===> pkgb/beta.py#2222",
    }
    ep_case = _extract_record_endpoint_data(rec_case)
    assert (ep_case[2], ep_case[5]) == ("2222", "1111")
    assert _extract_record_structural_hashes(rec_case) == ("2222", "1111")

    base_path = tmp_path / "case_base.json"
    base_path.write_text(json.dumps({"version": "1.3.0", "fingerprints": [rec_case]}), encoding="utf-8")
    loaded = load_baseline(str(base_path))
    u1 = {"file": "PkgB/Beta.py", "name": "fb", "structural_hash": "2222"}
    u2 = {"file": "PkgA/Alpha.py", "name": "fa", "structural_hash": "1111"}
    rem, suppressed = filter_clones_by_baseline([(1.0, u1, u2)], loaded)
    assert rem == [] and suppressed == 1
    prune_res = prune_baseline(str(base_path), [(1.0, u1, u2)], unstaged_modified_ranges={})
    assert (prune_res.pruned_count, prune_res.retained_count) == (0, 1)

    rec_partial = {
        "file_a": "b.py",
        "file_b": "a.py",
        "hash_a": "2222",
        "structural_fingerprint": "a.py#1111 <===> b.py#2222",
    }
    ep_partial = _extract_record_endpoint_data(rec_partial)
    assert (ep_partial[2], ep_partial[5]) == ("2222", "1111")
    assert _extract_record_structural_hashes(rec_partial) == ("2222", "1111")

    # Negative control: renamed endpoint with mismatched structural hash does not suppress
    u_wrong = {"file": "PkgB/Beta.py", "name": "fb_renamed", "structural_hash": "9999"}
    rem_neg, supp_neg = filter_clones_by_baseline([(1.0, u_wrong, u2)], loaded)
    assert len(rem_neg) == 1 and supp_neg == 0

    # Relative directory fallback stays absolute even when Path.resolve raises PermissionError
    from pydoppelgangerhunt.canonical_path import _normalize_root_directory

    with mock.patch.object(Path, "resolve", side_effect=PermissionError("Access is denied")):
        _, resolved_dir, _ = _normalize_root_directory("packages/subpkg", is_windows=(sys.platform == "win32"))
    assert resolved_dir.is_absolute()


def test_subdir_prune_retention_cross_platform_baseline_and_empty_resolver_equivalence(
    tmp_path: Path,
) -> None:
    """Verifies subdir prune retains out-of-scope records, Windows baselines match on POSIX, and empty paths are non-equivalent."""
    # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt import baseline, canonical_path, config

    # 1. Subdirectory prune_baseline retains live sibling records while pruning dead in-scope records
    repo = tmp_path / "mono"
    (repo / "pkg_a").mkdir(parents=True)
    (repo / "pkg_b").mkdir(parents=True)
    bl = repo / "baseline.json"
    ua1 = {"file": "pkg_a/f1.py", "name": "f1", "structural_hash": "ha1"}
    ua2 = {"file": "pkg_a/f2.py", "name": "f2", "structural_hash": "ha1"}
    ua3 = {"file": "pkg_a/old1.py", "name": "old1", "structural_hash": "ha2"}
    ua4 = {"file": "pkg_a/old2.py", "name": "old2", "structural_hash": "ha2"}
    ub1 = {"file": "pkg_b/g1.py", "name": "g1", "structural_hash": "hb1"}
    ub2 = {"file": "pkg_b/g2.py", "name": "g2", "structural_hash": "hb1"}
    baseline.record_baseline(
        [(1.0, ua1, ua2), (1.0, ua3, ua4), (1.0, ub1, ub2)],
        str(bl),
        str(repo),
        0.9,
        repo_root=str(repo),
    )
    res = baseline.prune_baseline(
        str(bl),
        [(1.0, ua1, ua2)],
        unstaged_modified_ranges={},
        repo_root=str(repo),
        target=str(repo / "pkg_a"),
    )
    assert (res.pruned_count, res.retained_count) == (1, 2)

    # 2. Windows-recorded mixed-case baseline suppresses matching mixed-case clones on POSIX CI,
    #    while negative control with different casing still fails to suppress on case-sensitive POSIX
    bl_win = tmp_path / "win_baseline.json"
    u1 = {"file": "Pkg/Alpha.py", "name": "orig_a", "structural_hash": "h_same"}
    u2 = {"file": "Pkg/Beta.py", "name": "orig_b", "structural_hash": "h_same"}
    with mock.patch.object(canonical_path, "is_case_fold_platform", return_value=True), \
         mock.patch.object(config, "is_case_fold_platform", return_value=True), \
         mock.patch.object(baseline, "is_case_fold_platform", return_value=True):
        baseline.record_baseline([(1.0, u1, u2)], str(bl_win), str(tmp_path), 0.9, repo_root=str(tmp_path))

    with mock.patch.object(canonical_path, "is_case_fold_platform", return_value=False), \
         mock.patch.object(config, "is_case_fold_platform", return_value=False), \
         mock.patch.object(baseline, "is_case_fold_platform", return_value=False):
        bf = baseline.load_baseline(str(bl_win))
        _, s1 = baseline.filter_clones_by_baseline(
            [(0.95, {"file": "Pkg/Alpha.py", "name": "orig_a", "structural_hash": "h_edit"}, u2)],
            bf,
        )
        _, s2 = baseline.filter_clones_by_baseline(
            [
                (
                    1.0,
                    {"file": "Pkg/Alpha.py", "name": "ren_a", "structural_hash": "h_same"},
                    {"file": "Pkg/Beta.py", "name": "ren_b", "structural_hash": "h_same"},
                )
            ],
            bf,
        )
        _, s3 = baseline.filter_clones_by_baseline(
            [
                (
                    1.0,
                    {"file": "Pkg/Alpha2.py", "name": "orig_a", "structural_hash": "h_same"},
                    {"file": "Pkg/Beta2.py", "name": "orig_b", "structural_hash": "h_same"},
                )
            ],
            bf,
        )
        _, s_neg = baseline.filter_clones_by_baseline(
            [
                (
                    1.0,
                    {"file": "pkg/alpha.py", "name": "ren_a", "structural_hash": "h_same"},
                    {"file": "pkg/beta.py", "name": "ren_b", "structural_hash": "h_same"},
                )
            ],
            bf,
        )
    assert (s1, s2, s3) == (1, 1, 1)
    assert s_neg == 0

    # 3. CanonicalPathResolver.equivalent rejects whitespace, NUL, and "./" against roots
    resolver = canonical_path.CanonicalPathResolver(
        target_root="/repo/pkg", repo_root="/repo", case_fold=False, is_windows=False
    )
    assert resolver.equivalent("   ", "/repo") is False
    assert resolver.equivalent("   ", "/repo/pkg") is False
    assert resolver.equivalent("./", "/repo") is False
    assert resolver.equivalent("\x00", "/repo") is False
    assert resolver.equivalent("/repo/pkg/a.py", "a.py") is True

    # 4. Legacy fingerprint-only records retain base_offset and absolute-path in-scope records are pruned
    with mock.patch.object(canonical_path, "is_case_fold_platform", return_value=False), \
         mock.patch.object(config, "is_case_fold_platform", return_value=False), \
         mock.patch.object(baseline, "is_case_fold_platform", return_value=False):
        fp_val = baseline._get_rec_fingerprint_value(  # pylint: disable=protected-access
            {"fingerprint": "Pkg/A.py:f1 <===> Pkg/B.py:f2"},
            "fingerprint",
            base_offset="sub",
            path_basis="target_relative",
        )
        assert fp_val == "sub/Pkg/A.py:f1 <===> sub/Pkg/B.py:f2"

    abs_repo = tmp_path / "abs_prune_repo"
    (abs_repo / "pkg_a").mkdir(parents=True)
    (abs_repo / "pkg_b").mkdir(parents=True)
    abs_bl = abs_repo / "baseline.json"
    abs_bl.write_text(
        json.dumps(
            {
                "version": "1.5.0",
                "path_basis": "repo_relative",
                "fingerprints": [
                    {
                        "file_a": (abs_repo / "pkg_a" / "dead1.py").as_posix(),
                        "file_b": (abs_repo / "pkg_a" / "dead2.py").as_posix(),
                        "name_a": "dead1",
                        "name_b": "dead2",
                        "structural_hash_a": "h_a1",
                        "structural_hash_b": "h_a2",
                    },
                    {
                        "file_a": (abs_repo / "pkg_b" / "live1.py").as_posix(),
                        "file_b": (abs_repo / "pkg_b" / "live2.py").as_posix(),
                        "name_a": "live1",
                        "name_b": "live2",
                        "structural_hash_a": "h_b1",
                        "structural_hash_b": "h_b2",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    pruned_abs, kept_abs = baseline.prune_baseline(
        str(abs_bl), [], target=str(abs_repo / "pkg_a"), repo_root=str(abs_repo)
    )
    assert (pruned_abs, kept_abs) == (1, 1)
