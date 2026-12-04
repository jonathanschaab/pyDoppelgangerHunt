"""Unit tests for fixer variable scoping, control flow hazards, walrus, and pattern matching."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any, Dict
from unittest import mock

import pytest

from pydoppelgangerhunt import (
    analyze_unit_variable_scope,
    generate_refactoring_patch,
    inspect_single_unit_scope,
    synthesize_shared_helper_code,
)
from pydoppelgangerhunt.fixer._df_block_flow import (  # pylint: disable=protected-access
    _analyze_block_assignment,
    _block_terminates,
)
from pydoppelgangerhunt.fixer._df_with_rules import (  # pylint: disable=protected-access
    _extract_deleted_names,
    _walrus_assignment_in_expr,
)
from pydoppelgangerhunt.fixer.scope import (  # pylint: disable=protected-access
    _inspect_unit_scope,
    _normalize_receiver_attr_name,
    _normalize_receiver_attrs,
    _unfold_receiver_attribute,
)
from pydoppelgangerhunt.parser import harvest_file_units


def test_fixer_control_flow_and_side_effect_safety(tmp_path: Path) -> None:
    """Verifies control flow hazard detection, multi-value returns, and import propagation."""
    # 1. Test naked break and continue detection in compound block
    file_ctrl = tmp_path / "ctrl_hazards.py"
    file_ctrl.write_text(
        "def outer_loop(items):\n"
        "    for x in items:\n"
        "        if x < 0:\n"
        "            break\n"
        "        if x == 0:\n"
        "            continue\n",
        encoding="utf-8",
    )
    # Unit representing the if block with break
    u_break = {
        "file": str(file_ctrl),
        "start": 3,
        "end": 4,
        "name": "outer_loop:If",
        "kind": "compound_block",
    }
    scope_break = analyze_unit_variable_scope(u_break, repo_root=str(tmp_path))
    assert "naked_break" in scope_break["control_flow_hazards"]
    assert scope_break["is_control_flow_safe"] is False

    helper_break = synthesize_shared_helper_code(u_break, u_break, repo_root=str(tmp_path))
    assert "WARNING: Non-local control flow hazard detected" in helper_break
    assert "naked_break" in helper_break

    # Unit representing the for loop with internal break
    u_loop = {
        "file": str(file_ctrl),
        "start": 2,
        "end": 6,
        "name": "outer_loop:For",
        "kind": "compound_block",
    }
    scope_loop = analyze_unit_variable_scope(u_loop, repo_root=str(tmp_path))
    # Inside loop, break and continue are enclosed, so not naked
    assert "naked_break" not in scope_loop["control_flow_hazards"]
    assert "naked_continue" not in scope_loop["control_flow_hazards"]

    # 2. Test embedded return in compound block
    file_ret = tmp_path / "embedded_ret.py"
    file_ret.write_text(
        "def compute(val: int) -> int:\n"
        "    if val < 0:\n"
        "        return -1\n"
        "    return val * 2\n",
        encoding="utf-8",
    )
    u_emb_ret = {
        "file": str(file_ret),
        "start": 2,
        "end": 3,
        "name": "compute:If",
        "kind": "compound_block",
    }
    scope_emb_ret = analyze_unit_variable_scope(u_emb_ret, repo_root=str(tmp_path))
    assert "embedded_return" in scope_emb_ret["control_flow_hazards"]
    assert scope_emb_ret["is_control_flow_safe"] is False

    helper_emb_ret = synthesize_shared_helper_code(u_emb_ret, u_emb_ret, repo_root=str(tmp_path))
    assert "embedded_return" in helper_emb_ret

    # 3. Test generator yield detection
    file_gen = tmp_path / "gen_func.py"
    file_gen.write_text(
        "def number_stream(n: int):\n"
        "    for i in range(n):\n"
        "        yield i\n",
        encoding="utf-8",
    )
    u_gen = {"file": str(file_gen), "start": 1, "end": 3, "name": "number_stream", "kind": "function"}
    scope_gen = analyze_unit_variable_scope(u_gen, repo_root=str(tmp_path))
    assert scope_gen["has_yield"] is True
    assert "generator_yield" in scope_gen["control_flow_hazards"]
    helper_gen = synthesize_shared_helper_code(u_gen, u_gen, repo_root=str(tmp_path))
    assert "-> Iterator[Any]:" in helper_gen

    # 4. Test multiple local reassignments and tuple return synthesis
    file_mut = tmp_path / "mut_locals.py"
    file_mut.write_text(
        "def process_batch(items, delta: int):\n"
        "    total = 0\n"
        "    count = 0\n"
        "    total += delta\n"
        "    count += 1\n"
        "    return total, count\n",
        encoding="utf-8",
    )
    # Unit representing the two reassignments in lines 4-5
    u_mut = {
        "file": str(file_mut),
        "start": 4,
        "end": 5,
        "name": "process_batch:stmts_4-5",
        "kind": "sliding_window",
    }
    scope_mut = analyze_unit_variable_scope(u_mut, repo_root=str(tmp_path))
    assert "total" in scope_mut["outputs"]
    assert "count" in scope_mut["outputs"]
    assert len(scope_mut["outputs"]) >= 2

    helper_mut = synthesize_shared_helper_code(u_mut, u_mut, repo_root=str(tmp_path))
    assert "Tuple[" in helper_mut
    assert "return total, count" in helper_mut
    assert "Call site:" in helper_mut
    assert "total, count = _shared_process_batch(...)" in helper_mut

    # 5. Test multi-value return in whole function (return a, b)
    u_fn_ret = {
        "file": str(file_mut),
        "start": 1,
        "end": 6,
        "name": "process_batch",
        "kind": "function",
    }
    scope_fn_ret = analyze_unit_variable_scope(u_fn_ret, repo_root=str(tmp_path))
    assert "total" in scope_fn_ret["outputs"]
    assert "count" in scope_fn_ret["outputs"]

    # 6. Test local import tracking and include_imports
    file_imp = tmp_path / "local_imports.py"
    file_imp.write_text(
        "def parse_config(path: str) -> dict:\n"
        "    import json\n"
        "    from collections import deque\n"
        "    with open(path) as fh:\n"
        "        return json.load(fh)\n",
        encoding="utf-8",
    )
    u_imp = {"file": str(file_imp), "start": 1, "end": 5, "name": "parse_config", "kind": "function"}
    scope_imp = analyze_unit_variable_scope(u_imp, repo_root=str(tmp_path))
    assert "import json" in scope_imp["local_imports"]
    assert "from collections import deque" in scope_imp["local_imports"]

    helper_with_imports = synthesize_shared_helper_code(
        u_mut, u_mut, include_imports=True, repo_root=str(tmp_path)
    )
    assert "from typing import" in helper_with_imports
    assert "Tuple" in helper_with_imports

    # 7. Test missing import propagation in generate_refactoring_patch
    file_target = tmp_path / "patch_target.py"
    file_target.write_text(
        '"""Target module docstring."""\n\n'
        'from __future__ import annotations\n\n'
        'def run_step(a: int, b: int) -> tuple[int, int]:\n'
        '    a += b\n'
        '    b += 1\n'
        '    return a, b\n',
        encoding="utf-8",
    )
    u_patch1 = {
        "file": str(file_target),
        "start": 6,
        "end": 7,
        "name": "run_step:stmts",
        "kind": "sliding_window",
    }
    patch = generate_refactoring_patch([(0.95, u_mut, u_patch1)], repo_root=str(tmp_path))
    assert "+from typing import" in patch
    assert "Tuple" in patch

def test_conditional_variable_escape_prevention(tmp_path: Path) -> None:
    """Test that conditionally assigned variables are safely initialized to avoid runtime UnboundLocalError."""
    from pydoppelgangerhunt.fixer import analyze_unit_variable_scope, synthesize_shared_helper_code  # pylint: disable=import-outside-toplevel

    code = (
        "def compute_summary(flag: bool):\n"
        "    if flag:\n"
        "        metric = 42\n"
        "    return flag\n"
    )
    src_file = tmp_path / "cond_src.py"
    src_file.write_text(code, encoding="utf-8")

    u_block = {"file": str(src_file), "start": 2, "end": 3, "name": "compute_summary:If", "kind": "compound_block"}
    scope = analyze_unit_variable_scope(u_block, repo_root=str(tmp_path))
    assert "metric" in scope["conditional_outputs"]
    assert "flag" in scope["inputs"]

    helper_code = synthesize_shared_helper_code(u_block, u_block, repo_root=str(tmp_path))
    assert "metric = None" in helper_code
    assert "Optional" in helper_code

    # Execute synthesized helper dynamically in namespace to verify no UnboundLocalError occurs when flag=False
    namespace: Dict[str, Any] = {}
    exec(helper_code, namespace)  # nosec
    helper_fn = namespace["_shared_compute_summary"]
    assert helper_fn(False) is None
    assert helper_fn(True) == 42

def test_async_coroutine_context_synthesis(tmp_path: Path) -> None:
    """Test that extracted blocks with await or async context synthesize async def and await call sites."""
    from pydoppelgangerhunt.fixer import analyze_unit_variable_scope, synthesize_shared_helper_code  # pylint: disable=import-outside-toplevel

    code = (
        "async def process_item(item_id: int):\n"
        "    async with acquire_lock(item_id):\n"
        "        data = await fetch_remote(item_id)\n"
        "        return data\n"
    )
    src_file = tmp_path / "async_src.py"
    src_file.write_text(code, encoding="utf-8")

    u_async = {"file": str(src_file), "start": 2, "end": 3, "name": "process_item:AsyncWith", "kind": "compound_block"}
    scope = analyze_unit_variable_scope(u_async, repo_root=str(tmp_path))
    assert scope["is_async"] is True
    assert "item_id" in scope["inputs"]

    helper_code = synthesize_shared_helper_code(u_async, u_async, repo_root=str(tmp_path))
    assert helper_code.startswith("async def _shared_process_item")
    assert "await _shared_process_item" in helper_code
    # Must compile cleanly as an async function without SyntaxError
    compiled = compile(helper_code, "<test_async_helper>", "exec")
    assert compiled is not None

def test_global_and_nonlocal_scope_preservation(tmp_path: Path) -> None:
    """Test that variables altered via global/nonlocal preserve scope modifiers and avoid return-tuple leakage."""
    from pydoppelgangerhunt.fixer import analyze_unit_variable_scope, synthesize_shared_helper_code  # pylint: disable=import-outside-toplevel

    code = (
        "def enclosing():\n"
        "    captured_scale = 1\n"
        "    def outer():\n"
        "        global global_metric\n"
        "        nonlocal captured_scale\n"
        "        global_metric += 1\n"
        "        captured_scale *= 2\n"
    )
    src_file = tmp_path / "scope_mod_src.py"
    src_file.write_text(code, encoding="utf-8")

    u_scope = {
        "file": str(src_file),
        "start": 4,
        "end": 7,
        "name": "outer:compound",
        "kind": "compound_block",
    }
    scope = analyze_unit_variable_scope(u_scope, repo_root=str(tmp_path))
    assert "global_metric" in scope["globals"]
    assert "captured_scale" in scope["nonlocals"]

    helper_code = synthesize_shared_helper_code(u_scope, u_scope, repo_root=str(tmp_path))
    # Synthesis must be declined for nonlocal-dependent units to avoid compile-time SyntaxError
    assert helper_code == ""

    # Global-only units must preserve global modifiers and avoid return-tuple leakage
    code_glob = (
        "def outer():\n"
        "    global global_metric\n"
        "    global_metric += 1\n"
    )
    src_glob = tmp_path / "scope_glob_src.py"
    src_glob.write_text(code_glob, encoding="utf-8")
    u_glob = {"file": str(src_glob), "start": 2, "end": 3, "name": "outer:compound", "kind": "compound_block"}
    helper_glob = synthesize_shared_helper_code(u_glob, u_glob, repo_root=str(tmp_path))
    assert "global global_metric" in helper_glob
    assert "return" not in helper_glob

def test_synthesize_helper_with_pragma_and_import_preservation(tmp_path: Path) -> None:
    """Verifies that synthesize_shared_helper_code and local import capture preserve pragmas."""
    from pydoppelgangerhunt.fixer import (  # pylint: disable=import-outside-toplevel
        analyze_unit_variable_scope,
        synthesize_shared_helper_code,
    )

    f1 = tmp_path / "mod_a.py"
    f2 = tmp_path / "mod_b.py"

    code_a = (
        "def process_a(val):\n"
        "    from typing_extensions import Buffer  # type: ignore\n"
        "    # Step 1: calculate\n"
        "    result = val * 10  # type: ignore[operator]\n"
        "    return result\n"
    )
    code_b = (
        "def process_b(val):\n"
        "    # Step 1: calculate\n"
        "    result = val * 10  # type: ignore[operator]\n"
        "    return result\n"
    )
    f1.write_text(code_a, encoding="utf-8")
    f2.write_text(code_b, encoding="utf-8")

    u1 = {"file": str(f1), "start": 1, "end": 5, "name": "process_a", "kind": "function"}
    u2 = {"file": str(f2), "start": 1, "end": 5, "name": "process_b", "kind": "function"}

    # Scope analysis captures local import with # type: ignore intact
    scope = analyze_unit_variable_scope(u1, repo_root=str(tmp_path))
    assert any("# type: ignore" in imp for imp in scope.get("local_imports", []))

    # Shared helper synthesis preserves comments and # type: ignore pragma
    helper = synthesize_shared_helper_code(u1, u2, preserve_pragmas=True, repo_root=str(tmp_path))
    assert "# type: ignore[operator]" in helper

def test_mixed_binding_preserves_cls_argument(tmp_path: Path) -> None:
    """Verifies non-receiver cls parameters stay instance-bound and mixed-receiver subroutines report mixed."""
    f = tmp_path / "factory.py"
    code = (
        "class WidgetFactory:\n"
        "    def build_item(self, cls: type, item_id: int) -> object:\n"
        "        self.count += 1\n"
        "        return cls(self.prefix, item_id)\n"
    )
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 2, "end": 4, "name": "build_item", "kind": "function", "enclosing_class": "WidgetFactory"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert scope.get("binding_kind") == "instance"
    assert scope.get("has_instance_binding") is True
    assert scope.get("has_class_binding") is False
    assert scope.get("inputs") == ["self", "cls", "item_id"]

    # A subroutine referencing both instance and class receivers has genuine mixed binding.
    sub_f = tmp_path / "mixed_sub.py"
    sub_code = (
        "def run(self, cls, item_id):\n"
        "    self.count += 1\n"
        "    out = cls.prefix + item_id\n"
        "    return out\n"
    )
    sub_f.write_text(sub_code, encoding="utf-8")
    u_sub = {"file": str(sub_f), "start": 2, "end": 3, "kind": "subroutine"}
    sub_scope = analyze_unit_variable_scope(u_sub, repo_root=str(tmp_path))
    assert sub_scope.get("binding_kind") == "mixed"
    assert sub_scope.get("has_instance_binding") is True
    assert sub_scope.get("has_class_binding") is True

def test_closure_returns_not_classified_as_control_flow_hazards(tmp_path: Path) -> None:
    """Verifies that whole closure units with return statements are not flagged as embedded_return hazards."""
    code = (
        "def factory_calc(multiplier: int):\n"
        "    def step_fn(val: int) -> int:\n"
        "        offset = 10\n"
        "        return val * multiplier + offset\n"
        "    return step_fn\n"
    )
    f = tmp_path / "factory.py"
    f.write_text(code, encoding="utf-8")
    u = {
        "file": str(f),
        "start": 2,
        "end": 4,
        "name": "factory_calc:step_fn",
        "kind": "closure",
    }
    info = _inspect_unit_scope(u, repo_root=str(tmp_path))
    assert info["is_control_flow_safe"] is True
    assert "embedded_return" not in info["control_flow_hazards"]

    helper = synthesize_shared_helper_code(u, u, repo_root=str(tmp_path))
    assert "WARNING: Non-local control flow hazard" not in helper

def test_nested_closure_control_flow_and_returns_do_not_leak_to_outer(tmp_path: Path) -> None:
    """Verifies that returns, yields, and awaits in nested closures do not leak into outer function scope."""
    code = (
        "def outer_factory(base: int):\n"
        "    multiplier = 2\n"
        "    async def inner_worker(val: int) -> int:\n"
        "        await do_async_op()\n"
        "        if val < 0:\n"
        "            return 0\n"
        "        return val * multiplier\n"
        "    return inner_worker\n"
    )
    f = tmp_path / "factory.py"
    f.write_text(code, encoding="utf-8")
    units = harvest_file_units(str(f), str(tmp_path), min_lines=2, min_tokens=1, harvest_closures=True)
    outer_u = next(u for u in units if u["name"] == "outer_factory")
    scope = analyze_unit_variable_scope(outer_u, repo_root=str(tmp_path))

    # Outer factory must be synchronous, non-generator, and only return inner_worker
    assert scope["is_async"] is False
    assert scope["has_yield"] is False
    assert scope["outputs"] == ["inner_worker"]

def test_lambda_parameter_scoping_no_leakage(tmp_path: Path) -> None:
    """Verifies that parameters of lambda expressions do not leak into outer inputs."""
    code = (
        "def transform_items(items: list[int]) -> list[int]:\n"
        "    return sorted(items, key=lambda x: x.val)\n"
    )
    f = tmp_path / "lambda_mod.py"
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 1, "end": 2, "name": "transform_items"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "items" in scope["inputs"]
    assert "x" not in scope["inputs"]

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Pattern matching requires Python 3.10+")
def test_match_pattern_bound_variables_not_treated_as_inputs(tmp_path: Path) -> None:
    """Verifies that pattern-bound variables in match statements are recognized as stores, not inputs."""
    code = (
        "def process_data(data: list) -> int:\n"
        "    match data:\n"
        "        case [head, *tail]:\n"
        "            total = head + len(tail)\n"
        "            return total\n"
        "        case _:\n"
        "            return 0\n"
    )
    f = tmp_path / "matcher_unit.py"
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 1, "end": 7, "name": "process_data", "kind": "function"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))

    assert "data" in scope["inputs"]
    assert "head" not in scope["inputs"]
    assert "tail" not in scope["inputs"]
    assert "total" in scope["outputs"]

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Pattern matching requires Python 3.10+")
def test_match_definite_assignment_requires_irrefutable_default() -> None:
    """Verifies that match block assignments require an irrefutable pattern to be definite."""
    code_no_default = (
        "match x:\n"
        "    case 1:\n"
        "        val = 10\n"
        "    case 2:\n"
        "        val = 20\n"
    )
    tree1 = ast.parse(code_no_default)
    def1, cond1 = _analyze_block_assignment(tree1.body)
    assert "val" not in def1
    assert "val" in cond1

    code_with_default = (
        "match x:\n"
        "    case 1:\n"
        "        val = 10\n"
        "    case _:\n"
        "        val = 20\n"
    )
    tree2 = ast.parse(code_with_default)
    def2, cond2 = _analyze_block_assignment(tree2.body)
    assert "val" in def2
    assert "val" not in cond2

def test_inner_function_decorators_and_defaults_lexical_scoping(tmp_path: Path) -> None:
    """Verifies that variables in inner function decorators and defaults are captured into outer inputs."""
    code = (
        "def make_pipeline(outer_mult: int, threshold: int) -> object:\n"
        "    @transform_decorator\n"
        "    def step(x: int = threshold) -> int:\n"
        "        return x * outer_mult\n"
        "    return step\n"
    )
    f = tmp_path / "pipeline.py"
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 1, "end": 5, "name": "make_pipeline", "kind": "function"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))

    assert "outer_mult" in scope["inputs"]
    assert "threshold" in scope["inputs"]
    assert "transform_decorator" in scope["inputs"]
    assert "x" not in scope["inputs"]

def test_aug_assign_compound_block_inputs_and_outputs(tmp_path: Path) -> None:
    """Verifies that AugAssign targets without prior assignment in the block are tracked as both inputs and outputs."""
    code = (
        "def compute_a(items: list) -> int:\n"
        "    total = 0\n"
        "    total += len(items)\n"
        "    return total\n\n"
        "def compute_b(items: list) -> int:\n"
        "    total = 0\n"
        "    total += len(items)\n"
        "    return total\n"
    )
    f = tmp_path / "calc.py"
    f.write_text(code, encoding="utf-8")

    u1 = {"file": str(f), "start": 3, "end": 3, "name": "aug_a", "kind": "compound_block"}
    u2 = {"file": str(f), "start": 8, "end": 8, "name": "aug_b", "kind": "compound_block"}

    scope = analyze_unit_variable_scope(u1, repo_root=str(tmp_path))
    assert "total" in scope["inputs"]
    assert "total" in scope["outputs"]
    assert "items" in scope["inputs"]

    helper = synthesize_shared_helper_code(u1, u2, repo_root=str(tmp_path))
    assert "total: Any" in helper
    assert "return total" in helper

    patch = generate_refactoring_patch([(1.0, u1, u2)], repo_root=str(tmp_path), replace_clones=True)
    assert "total = _shared_aug_a" in patch
    assert "total," in patch or "(total," in patch or "(items, total)" in patch or "(total)" in patch

def test_comprehension_token_span_and_bare_call_replacement(tmp_path: Path) -> None:
    """Verifies that comprehension units return the evaluated expression and replace exact token spans."""
    code = (
        "def make_lists(items: list):\n"
        "    a_list = [k * 2 for k in items if k > 0]\n"
        "    b_list = [k * 2 for k in items if k > 0]\n"
        "    return a_list, b_list\n"
    )
    f = tmp_path / "comps.py"
    f.write_text(code, encoding="utf-8")

    units = harvest_file_units(str(f), repo_root=str(tmp_path), min_lines=1, min_tokens=5, comprehensions=True)
    comps = [u for u in units if u["kind"] == "comprehension"]
    assert len(comps) == 2
    c1, c2 = comps[0], comps[1]

    scope = analyze_unit_variable_scope(c1, repo_root=str(tmp_path))
    assert "items" in scope["inputs"]
    assert "k" not in scope["inputs"]
    assert "k" not in scope["outputs"]

    helper = synthesize_shared_helper_code(c1, c2, repo_root=str(tmp_path))
    assert "return [k * 2 for k in items if k > 0]" in helper
    assert "return k" not in helper

    patch = generate_refactoring_patch([(1.0, c1, c2)], repo_root=str(tmp_path), replace_clones=True)
    assert "a_list = _shared_" in patch
    assert "b_list = _shared_" in patch

def test_annassign_without_value_not_treated_as_definite_assignment(tmp_path: Path) -> None:
    """Verifies that type annotations without values do not prevent conditional output initialization."""
    from pydoppelgangerhunt.fixer import synthesize_shared_helper_code  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.fixer._df_block_flow import (  # pylint: disable=import-outside-toplevel
        _analyze_block_assignment,
    )

    tree = ast.parse("res: int\nif flag:\n    res = 42\n")
    definite, conditional = _analyze_block_assignment(tree.body)
    assert "res" not in definite
    assert "res" in conditional

    code = "res: int\nif flag:\n    res = 42\n"
    f = tmp_path / "ann.py"
    f.write_text(code, encoding="utf-8")
    u1 = {"file": "ann.py", "start": 1, "end": 3, "name": "block", "kind": "compound_block"}
    helper = synthesize_shared_helper_code(u1, u1, repo_root=str(tmp_path))
    assert "res = None" in helper

def test_comprehension_multi_generator_scoping(tmp_path: Path) -> None:
    """Verifies that multi-generator comprehensions do not leak inner loop variables into inputs."""
    code = "matrix = [[1, 2], [3, 4]]\nflat = [x for row in matrix for x in row]\n"
    f = tmp_path / "comp_matrix.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "comp_matrix.py",
        "start": 2,
        "end": 2,
        "start_col": 7,
        "end_col": 41,  # Byte length of line 2 ("flat = [x for row in matrix for x in row]") without trailing newline
        "name": "flat_comp",
        "kind": "comprehension",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "matrix" in scope["inputs"]
    assert "row" not in scope["inputs"]
    assert "x" not in scope["inputs"]

def test_walrus_operator_comprehension_enclosing_scope(tmp_path: Path) -> None:
    """Verifies that walrus expressions in comprehensions register as stores in the enclosing scope."""
    code = "def process_data(items):\n    squared = [val := x * 2 for x in items]\n    return squared, val\n"
    f = tmp_path / "walrus.py"
    f.write_text(code, encoding="utf-8")

    u = {"file": "walrus.py", "start": 1, "end": 3, "name": "process_data", "kind": "function"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "val" in scope["locals"]
    assert "val" in scope["outputs"]
    assert "items" in scope["inputs"]
    assert "val" not in scope["inputs"]

def test_async_comprehension_detected_as_async(tmp_path: Path) -> None:
    """Verifies that an async comprehension correctly tags its unit scope as async."""
    code = "async def fetch():\n    results = [x async for x in aiter]\n    return results\n"
    f = tmp_path / "async_comp.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "async_comp.py",
        "start": 2,
        "end": 2,
        "start_col": 14,
        "end_col": 38,
        "name": "async_listcomp",
        "kind": "comprehension",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert scope["is_async"] is True

def test_except_handler_as_err_variable_not_treated_as_input_or_output(tmp_path: Path) -> None:
    """Verifies that 'except Exception as err:' does not leak 'err' into inputs or subroutine outputs."""
    code = (
        "def run_task():\n"
        "    try:\n"
        "        action()\n"
        "    except Exception as err:\n"
        "        logger.error(err)\n"
    )
    f = tmp_path / "except_scope.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "except_scope.py",
        "start": 2,
        "end": 5,
        "name": "run_task:try_block",
        "kind": "compound_block",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "err" not in scope["inputs"]
    assert "err" not in scope["outputs"]
    assert "logger" in scope["inputs"]

def test_nested_closure_comprehension_owner_attribution(tmp_path: Path) -> None:
    """Verifies that comprehensions inside nested closures are accurately attributed to their lexical parent path."""
    code = (
        "def outer():\n"
        "    def inner():\n"
        "        return [x for x in [1, 2, 3]]\n"
        "    return inner\n"
    )
    f = tmp_path / "nested_comp.py"
    f.write_text(code, encoding="utf-8")

    units = harvest_file_units(
        str(f),
        repo_root=str(tmp_path),
        min_lines=1,
        min_tokens=1,
        harvest_closures=True,
        comprehensions=True,
    )
    comp_units = [u for u in units if u.get("kind") == "comprehension"]
    assert len(comp_units) == 1
    assert comp_units[0]["name"].startswith("outer:inner:listcomp_L")

def test_attribute_del_tracked_as_attribute_written(tmp_path: Path) -> None:
    """Verifies that 'del self.attr' is tracked in attrs_written and triggers instance binding."""
    code = (
        "class CacheManager:\n"
        "    def clear_cache(self):\n"
        "        del self._cache\n"
    )
    f = tmp_path / "del_attr.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "del_attr.py",
        "start": 2,
        "end": 3,
        "name": "CacheManager:clear_cache",
        "kind": "function",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "self._cache" in scope["attrs_written"]
    assert scope["has_instance_binding"] is True
    assert scope["binding_kind"] == "instance"

def test_deleted_variable_not_treated_as_subroutine_output(tmp_path: Path) -> None:
    """Verifies that a locally deleted variable ('del x') is not returned in subroutine outputs."""
    code = (
        "def do_calc():\n"
        "    x = 10\n"
        "    del x\n"
        "    y = 20\n"
    )
    f = tmp_path / "del_var.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "del_var.py",
        "start": 2,
        "end": 4,
        "name": "do_calc:stmts",
        "kind": "sliding_window",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "x" not in scope["outputs"]
    assert "y" in scope["outputs"]

def test_local_import_not_treated_as_free_var_input_or_subroutine_output(tmp_path: Path) -> None:
    """Verifies that locally imported modules and functions are not treated as inputs or subroutine outputs."""
    code = (
        "def compute(val):\n"
        "    import math\n"
        "    from os.path import join\n"
        "    res = math.sqrt(val)\n"
        "    path = join('dir', str(res))\n"
    )
    f = tmp_path / "local_import.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "local_import.py",
        "start": 2,
        "end": 5,
        "name": "compute:stmts",
        "kind": "sliding_window",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "math" not in scope["inputs"]
    assert "join" not in scope["inputs"]
    assert "val" in scope["inputs"]
    assert "math" not in scope["outputs"]
    assert "join" not in scope["outputs"]
    assert "res" in scope["outputs"]
    assert "path" in scope["outputs"]

def test_for_loop_iter_evaluated_before_target_binding(tmp_path: Path) -> None:
    """Verifies that variables referenced in loop iterators are evaluated before target assignment."""
    code = (
        "def process(items):\n"
        "    for item in transform(items, item):\n"
        "        print(item)\n"
    )
    f = tmp_path / "for_order.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "for_order.py",
        "start": 2,
        "end": 3,
        "name": "process:for_loop",
        "kind": "compound_block",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "item" in scope["inputs"]
    assert "transform" in scope["inputs"]
    assert "items" in scope["inputs"]

def test_annassign_type_annotation_does_not_leak_into_inputs(tmp_path: Path) -> None:
    """Verifies that type annotations on local variables are not treated as runtime inputs."""
    code = (
        "def run():\n"
        "    data: CustomType = fetch_data()\n"
        "    entries: List[str] = parse(data)\n"
        "    return entries\n"
    )
    f = tmp_path / "ann_leak.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "ann_leak.py",
        "start": 1,
        "end": 4,
        "name": "run",
        "kind": "function",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "CustomType" not in scope["inputs"]
    assert "List" not in scope["inputs"]
    assert "fetch_data" in scope["inputs"]
    assert "parse" in scope["inputs"]
    assert "entries" in scope["outputs"]

def test_while_test_walrus_treated_as_definite_assignment(tmp_path: Path) -> None:
    """Verifies that walrus expressions in while loop tests are marked as definite assignments."""
    code = (
        "def drain_stream(stream):\n"
        "    while (chunk := stream.read(1024)):\n"
        "        process(chunk)\n"
        "    return chunk\n"
    )
    f = tmp_path / "while_walrus.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "while_walrus.py",
        "start": 2,
        "end": 3,
        "name": "drain_stream:while_loop",
        "kind": "compound_block",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "chunk" in scope["definite_stores"]

def test_nested_function_walrus_does_not_leak_to_outer_scope(tmp_path: Path) -> None:
    """Verifies that walrus expressions inside nested functions do not register in outer unit stores."""
    code = (
        "def outer(data):\n"
        "    def inner():\n"
        "        if (inner_val := process(data)):\n"
        "            return inner_val\n"
        "    return inner()\n"
    )
    f = tmp_path / "nested_walrus.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "nested_walrus.py",
        "start": 1,
        "end": 5,
        "name": "outer",
        "kind": "function",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "inner_val" not in scope["locals"]
    assert "inner_val" not in scope["outputs"]

def test_assign_rhs_evaluation_order_captures_inputs(tmp_path: Path) -> None:
    """Verifies that Assign statements visit RHS values before LHS targets, capturing free variables."""
    code = (
        "def compute(item: int):\n"
        "    total = total + item\n"
        "    a, b = b, a\n"
        "    return total, a, b\n"
    )
    f = tmp_path / "assign_order.py"
    f.write_text(code, encoding="utf-8")

    u_sub = {
        "file": str(f),
        "start": 2,
        "end": 3,
        "name": "compute:sub",
        "kind": "compound_block",
    }
    scope = analyze_unit_variable_scope(u_sub, repo_root=str(tmp_path))
    assert "total" in scope["inputs"]
    assert "b" in scope["inputs"]
    assert "a" in scope["inputs"]
    assert "item" in scope["inputs"]

def test_scope_hierarchy_visitor_decorator_and_default_isolation(tmp_path: Path) -> None:
    """Verifies that decorator expressions and default arguments are scoped in enclosing outer frames."""
    code = (
        "@wrap([x for x in outer_list])\n"
        "class Service:\n"
        "    @route([y for y in class_list])\n"
        "    def handle(self, val=[z for z in def_list]):\n"
        "        pass\n"
    )
    f = tmp_path / "hierarchy.py"
    f.write_text(code, encoding="utf-8")

    units = harvest_file_units(str(f), repo_root=str(tmp_path), min_lines=1, min_tokens=1, comprehensions=True)
    comps = {u["name"]: u for u in units if u["kind"] == "comprehension"}

    outer_c = comps.get("module:listcomp_L1")
    assert outer_c is not None
    assert outer_c.get("enclosing_class") is None

    class_c = comps.get("Service:listcomp_L3")
    assert class_c is not None
    assert class_c.get("enclosing_class") == "Service"
    assert "handle" not in class_c["name"]

    def_c = comps.get("Service:listcomp_L4")
    assert def_c is not None
    assert def_c.get("enclosing_class") == "Service"
    assert "handle" not in def_c["name"]

def test_analyze_block_assignment_short_circuit_walrus() -> None:
    """Verifies that short-circuit walrus expressions are correctly identified as conditional."""
    code_and = "if cond and (x := 1):\n    pass\n"
    d1, c1 = _analyze_block_assignment(ast.parse(code_and).body)
    assert "x" in c1
    assert "x" not in d1

    code_or = "if cond or (x := 1):\n    pass\n"
    d2, c2 = _analyze_block_assignment(ast.parse(code_or).body)
    assert "x" in c2
    assert "x" not in d2

    code_ifexp = "val = (x := 1) if cond else 0\n"
    d3, c3 = _analyze_block_assignment(ast.parse(code_ifexp).body)
    assert "val" in d3
    assert "x" in c3
    assert "x" not in d3

def test_analyze_block_assignment_unconditional_walrus() -> None:
    """Verifies that unconditionally evaluated walrus expressions are identified as definite."""
    code_assign = "val = (x := 1)\n"
    d1, c1 = _analyze_block_assignment(ast.parse(code_assign).body)
    assert "val" in d1
    assert "x" in d1
    assert "x" not in c1

    code_head = "if (x := 1) and cond:\n    pass\n"
    d2, c2 = _analyze_block_assignment(ast.parse(code_head).body)
    assert "x" in d2
    assert "x" not in c2

def test_analyze_block_assignment_with_target_variables() -> None:
    """Verifies that with/async with optional_vars targets are captured as definite assignments."""
    code_with = "with open('file') as fh:\n    data = fh.read()\n"
    d, _ = _analyze_block_assignment(ast.parse(code_with).body)
    assert "fh" in d

def test_analyze_block_assignment_try_finally_definite() -> None:
    """Verifies that statements in finally: blocks are recognized as definite assignments."""
    code_try = "try:\n    risky()\nfinally:\n    cleaned = True\n"
    d, _ = _analyze_block_assignment(ast.parse(code_try).body)
    assert "cleaned" in d

def test_nested_closure_shadowed_self_param_isolation(tmp_path: Path) -> None:
    """Verifies that local functions taking a parameter named 'self' do not leak receiver attributes."""
    code = (
        "class Service:\n"
        "    def process(self, data: int) -> int:\n"
        "        def inner(self, v: int) -> int:\n"
        "            return self.shadowed + v\n"
        "        return inner(self, data)\n"
    )
    f = tmp_path / "shadowed_self.py"
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 2, "end": 5, "name": "process", "kind": "function"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))

    assert "self.shadowed" not in scope["attrs_read"]
    assert "self.shadowed" not in scope["instance_attrs"]

def test_nonlocal_variable_mutation_recorded_in_stores(tmp_path: Path) -> None:
    """Verifies that nonlocal mutations within inner closures are recorded in unit stores and outputs."""
    code = (
        "def outer(limit: int) -> int:\n"
        "    total = 0\n"
        "    def increment(step: int) -> None:\n"
        "        nonlocal total\n"
        "        total += step\n"
        "    increment(limit)\n"
        "    return total\n"
    )
    f = tmp_path / "nonlocal_stores.py"
    f.write_text(code, encoding="utf-8")
    u_block = {
        "file": str(f),
        "start": 3,
        "end": 6,
        "name": "outer:sub",
        "kind": "compound_block",
    }
    raw_info = _inspect_unit_scope(u_block, repo_root=str(tmp_path))
    assert "total" in raw_info["stores"]
    assert "total" in raw_info["outputs"]

    scope = analyze_unit_variable_scope(u_block, repo_root=str(tmp_path))
    assert "total" in scope["outputs"]
    assert "total" in scope["nonlocals"]

def test_ast_delete_in_block_assignment() -> None:
    """Verifies that ast.Delete discards variables from definite stores unless reassigned."""
    tree1 = ast.parse("x = 1\ny = 2\ndel x\n")
    d1, _ = _analyze_block_assignment(tree1.body)
    assert "x" not in d1
    assert "y" in d1

    tree2 = ast.parse("x = 1\ndel x\nx = 3\n")
    d2, _ = _analyze_block_assignment(tree2.body)
    assert "x" in d2

    tree_del_tuple = ast.parse("a = 1\nb = 2\ndel a, b\n")
    d3, _ = _analyze_block_assignment(tree_del_tuple.body)
    assert "a" not in d3
    assert "b" not in d3

def test_inner_closure_delete_isolation(tmp_path: Path) -> None:
    """Verifies that del on an inner closure local variable does not delete outer variables of the same name."""
    code = (
        "def compute() -> int:\n"
        "    x = 10\n"
        "    def inner_cleanup() -> None:\n"
        "        x = 20\n"
        "        del x\n"
        "    inner_cleanup()\n"
        "    return x\n"
    )
    f = tmp_path / "inner_del.py"
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 1, "end": 7, "name": "compute", "kind": "function"}
    raw_info = _inspect_unit_scope(u, repo_root=str(tmp_path))
    assert "x" not in raw_info.get("deleted_names", set())

    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "x" in scope["outputs"]

def test_if_else_terminating_branch_definite_assignment(tmp_path: Path) -> None:
    """Verifies that if-else with a terminating branch correctly tracks definite assignment."""
    code = (
        "def parse_or_raise(flag: bool, num: int) -> int:\n"
        "    if flag:\n"
        "        val = num * 2\n"
        "    else:\n"
        "        raise ValueError('invalid flag')\n"
        "    return val\n"
    )
    f = tmp_path / "terminating_else.py"
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 1, "end": 6, "name": "parse_or_raise", "kind": "function"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "val" in scope["definite_stores"]
    assert "val" not in scope["conditional_outputs"]

    helper = synthesize_shared_helper_code(u, u, repo_root=str(tmp_path))
    assert "Optional[" not in helper
    assert "val = None" not in helper

def test_if_terminating_no_else_conditional_isolation(tmp_path: Path) -> None:
    """Verifies that if-body assignments in a terminating if block do not leak into conditional outputs."""
    code = (
        "def guard_step(error: bool, data: str) -> str:\n"
        "    if error:\n"
        "        err_msg = f'Failed on {data}'\n"
        "        raise RuntimeError(err_msg)\n"
        "    res = data.upper()\n"
        "    return res\n"
    )
    f = tmp_path / "terminating_guard.py"
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 1, "end": 6, "name": "guard_step", "kind": "function"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "err_msg" not in scope["conditional_outputs"]
    assert "res" in scope["definite_stores"]
    assert "res" not in scope["conditional_outputs"]

def test_with_block_definite_assignment(tmp_path: Path) -> None:
    """Verifies that sequential assignments inside with blocks are recorded as definite stores."""
    code = (
        "def read_record(path: str) -> str:\n"
        "    with open(path, 'r', encoding='utf-8') as fh:\n"
        "        content = fh.read()\n"
        "    return content\n"
    )
    f = tmp_path / "with_block.py"
    f.write_text(code, encoding="utf-8")
    u = {"file": str(f), "start": 1, "end": 4, "name": "read_record", "kind": "function"}
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert "content" in scope["definite_stores"]
    assert "content" not in scope["conditional_outputs"]

def test_try_terminating_handlers_definite_assignment(tmp_path: Path) -> None:
    """Verifies that try-except with terminating handlers or dual assignments tracks definite assignment."""
    code1 = (
        "def safe_convert(s: str) -> int:\n"
        "    try:\n"
        "        val = int(s)\n"
        "    except ValueError:\n"
        "        return 0\n"
        "    return val\n"
    )
    f1 = tmp_path / "try_term.py"
    f1.write_text(code1, encoding="utf-8")
    u1 = {"file": str(f1), "start": 1, "end": 6, "name": "safe_convert", "kind": "function"}
    scope1 = analyze_unit_variable_scope(u1, repo_root=str(tmp_path))
    assert "val" in scope1["definite_stores"]
    assert "val" not in scope1["conditional_outputs"]

    code2 = (
        "def fallback_convert(s: str) -> int:\n"
        "    try:\n"
        "        val = int(s)\n"
        "    except ValueError:\n"
        "        val = -1\n"
        "    return val\n"
    )
    f2 = tmp_path / "try_fallback.py"
    f2.write_text(code2, encoding="utf-8")
    u2 = {"file": str(f2), "start": 1, "end": 6, "name": "fallback_convert", "kind": "function"}
    scope2 = analyze_unit_variable_scope(u2, repo_root=str(tmp_path))
    assert "val" in scope2["definite_stores"]
    assert "val" not in scope2["conditional_outputs"]

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Pattern matching requires Python 3.10+")
def test_match_terminating_case_definite_assignment() -> None:
    """Verifies that Match with a terminating case preserves definite assignment across non-terminating branches."""
    code = (
        "match cmd:\n"
        "    case 'start':\n"
        "        res = 1\n"
        "    case 'stop':\n"
        "        res = 2\n"
        "    case _:\n"
        "        raise ValueError('unknown')\n"
    )
    tree = ast.parse(code)
    def_assigned, _ = _analyze_block_assignment(tree.body)
    assert "res" in def_assigned

def test_extract_deleted_names_inside_except_handler() -> None:
    """Verifies that _extract_deleted_names extracts deletions inside except handlers and preserves inner closures."""
    code = (
        "try:\n"
        "    val = 10\n"
        "except ValueError:\n"
        "    del err_val\n"
        "    def inner():\n"
        "        del inner_scoped\n"
    )
    tree = ast.parse(code)
    dels = _extract_deleted_names(tree.body)
    assert "err_val" in dels
    assert "inner_scoped" not in dels

def test_try_finally_deletion_discards_from_definite() -> None:
    """Verifies that _analyze_block_assignment discards variables deleted in finally blocks."""
    code = (
        "x = 10\n"
        "y = 20\n"
        "try:\n"
        "    z = 30\n"
        "finally:\n"
        "    del x\n"
    )
    tree = ast.parse(code)
    definite, _ = _analyze_block_assignment(tree.body)
    assert "x" not in definite
    assert "y" in definite

def test_chained_comparison_walrus_short_circuit() -> None:
    """Verifies that _walrus_assignment_in_expr treats chained comparison tails as conditional."""
    code = "res = (a < (b := 1) < (c := 2))"
    tree = ast.parse(code)
    assign_stmt = tree.body[0]
    assert isinstance(assign_stmt, ast.Assign)
    definite, conditional = _walrus_assignment_in_expr(assign_stmt.value)
    assert "b" in definite
    assert "c" in conditional

def test_subroutine_with_local_function_scope_isolation(tmp_path: Path) -> None:
    """Verifies that compound blocks with local helper functions isolate arguments and returns."""
    code = (
        "def outer(val):\n"
        "    def helper(a):\n"
        "        return a * 2\n"
        "    result = helper(val)\n"
        "    return result\n"
    )
    f = tmp_path / "sub_fn.py"
    f.write_text(code, encoding="utf-8")
    u_block = {
        "file": str(f),
        "start": 2,
        "end": 4,
        "name": "outer:2-4",
        "kind": "compound_block",
    }
    scope = analyze_unit_variable_scope(u_block, repo_root=str(tmp_path))
    assert "val" in scope["inputs"]
    assert "a" not in scope["inputs"]
    assert "helper" not in scope["inputs"]
    assert "result" in scope["outputs"]
    assert "helper" in scope["outputs"]
    assert scope["is_control_flow_safe"] is True
    assert "embedded_return" not in scope["control_flow_hazards"]

def test_with_block_unconditional_termination_and_deletion() -> None:
    """Verifies that terminating with blocks are recognized and deleted names in with blocks are discarded."""
    term_code = "def f():\n    with lock:\n        return val\n    x = 1\n"
    tree_term = ast.parse(term_code)
    assert _block_terminates(tree_term.body[0].body) is True  # type: ignore[attr-defined]

    del_code = "x = 1\nwith lock:\n    del x\n"
    tree_del = ast.parse(del_code)
    definite, conditional = _analyze_block_assignment(tree_del.body)
    assert "x" not in definite
    assert "x" not in conditional

def test_loop_block_deletion_promoted_to_conditional() -> None:
    """Verifies that variable deletions inside for and while loops are discarded from definite."""
    for_code = "x = 1\nfor i in items:\n    del x\n"
    tree_for = ast.parse(for_code)
    def_for, cond_for = _analyze_block_assignment(tree_for.body)
    assert "x" not in def_for
    assert "x" in cond_for

    while_code = "x = 1\nwhile cond:\n    del x\n"
    tree_while = ast.parse(while_code)
    def_while, cond_while = _analyze_block_assignment(tree_while.body)
    assert "x" not in def_while
    assert "x" in cond_while

def test_walrus_assignment_in_call_keywords_and_targets() -> None:
    """Verifies walrus expressions inside function call keywords and assignment/augassign targets."""
    call_stmt = ast.parse("fn(x=(y := 1), **(z := {}))").body[0]
    assert isinstance(call_stmt, ast.Expr)
    expr_call = call_stmt.value
    def_call, _ = _walrus_assignment_in_expr(expr_call)
    assert "y" in def_call
    assert "z" in def_call

    assign_code = "data[(k := 1)] = val\n"
    tree_assign = ast.parse(assign_code)
    def_assign, _ = _analyze_block_assignment(tree_assign.body)
    assert "k" in def_assign

    augassign_code = "data[(m := 2)] += val\n"
    tree_augassign = ast.parse(augassign_code)
    def_augassign, _ = _analyze_block_assignment(tree_augassign.body)
    assert "m" in def_augassign

def test_if_else_single_and_dual_branch_deletion() -> None:
    """Verifies that if/else deletions in only one branch demote to conditional, while both branches discard."""
    code_single = "x = 1\nif cond:\n    del x\nelse:\n    y = 2\n"
    d_single, c_single = _analyze_block_assignment(ast.parse(code_single).body)
    assert "x" not in d_single
    assert "x" in c_single
    assert "y" in c_single

    code_both = "x = 1\nif cond:\n    del x\nelse:\n    del x\n"
    d_both, c_both = _analyze_block_assignment(ast.parse(code_both).body)
    assert "x" not in d_both
    assert "x" not in c_both

def test_with_and_finally_conditional_deletion_demotion() -> None:
    """Verifies that deletions under conditional sub-blocks within with and finally demote to conditional."""
    code_with = "x = 1\nwith lock:\n    if cond:\n        del x\n"
    d_with, c_with = _analyze_block_assignment(ast.parse(code_with).body)
    assert "x" not in d_with
    assert "x" in c_with

    code_fin_cond = "x = 1\ntry:\n    pass\nfinally:\n    if cond:\n        del x\n"
    d_fin, c_fin = _analyze_block_assignment(ast.parse(code_fin_cond).body)
    assert "x" not in d_fin
    assert "x" in c_fin

    code_fin_uncond = "x = 1\ntry:\n    pass\nfinally:\n    del x\n"
    d_fin_u, c_fin_u = _analyze_block_assignment(ast.parse(code_fin_uncond).body)
    assert "x" not in d_fin_u
    assert "x" not in c_fin_u

def test_undefined_variable_deletion_does_not_create_conditional() -> None:
    """Verifies that deleting a variable that was never defined does not add it to conditional stores."""
    code = "if cond:\n    del z\n"
    d, c = _analyze_block_assignment(ast.parse(code).body)
    assert "z" not in d
    assert "z" not in c

def test_conditional_output_which_is_also_input_not_overwritten_with_none(tmp_path: Path) -> None:
    """Verifies that when a conditional output is also an input parameter, it is not initialized to None."""
    code1 = (
        "def compute(flag, total):\n"
        "    if flag:\n"
        "        total = total + 10\n"
        "    return total\n"
    )
    f1 = tmp_path / "mod1.py"
    f1.write_text(code1, encoding="utf-8")
    u1 = {"file": str(f1), "start": 2, "end": 3, "name": "compute:If", "kind": "compound_block"}
    helper = synthesize_shared_helper_code(u1, u1, repo_root=str(tmp_path))
    assert "total = None" not in helper
    assert "total: Any" in helper or "total" in helper

def test_subroutine_nonterminal_embedded_return_hazard_rejected(tmp_path: Path) -> None:
    """Verifies that subroutine compound blocks with non-terminal returns are rejected as hazards."""
    src = (
        "def func_a(x: int) -> int:\n"
        "    if x < 0:\n"
        "        return 0\n"
        "    y = x * 2\n"
        "    return y\n"
        "\n"
        "def func_b(x: int) -> int:\n"
        "    if x < 0:\n"
        "        return 0\n"
        "    y = x * 2\n"
        "    return y\n"
    )
    f = tmp_path / "hazard.py"
    f.write_text(src, encoding="utf-8")

    u1 = {"name": "func_a:blk", "file": "hazard.py", "start": 2, "end": 4, "kind": "compound_block"}
    u2 = {"name": "func_b:blk", "file": "hazard.py", "start": 8, "end": 10, "kind": "compound_block"}

    patch = generate_refactoring_patch(
        [(1.0, u1, u2)],
        repo_root=str(tmp_path),
        replace_clones=True,
    )
    assert patch == ""

def test_type2_arity_mismatch_skips_delegation(tmp_path: Path) -> None:
    """Verifies that clone pairs with differing input or output variable arities skip replacement."""
    src = (
        "def compute_first(a: int, b: int) -> int:\n"
        "    res = a * b + 1\n"
        "    return res\n"
        "\n"
        "def compute_second(a: int) -> int:\n"
        "    res = a * 10 + 1\n"
        "    return res\n"
    )
    f = tmp_path / "arity.py"
    f.write_text(src, encoding="utf-8")

    u1 = {"name": "compute_first", "file": "arity.py", "start": 1, "end": 3, "kind": "function"}
    u2 = {"name": "compute_second", "file": "arity.py", "start": 5, "end": 7, "kind": "function"}

    real_scope = analyze_unit_variable_scope

    def fake_scope(unit: Dict[str, Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
        res = real_scope(unit, *args, **kwargs)
        if unit.get("name") == "compute_second":
            res["inputs"] = ["a"]
        return res

    with mock.patch("pydoppelgangerhunt.fixer.analyze_unit_variable_scope", side_effect=fake_scope):
        patch = generate_refactoring_patch(
            [(0.90, u1, u2)],
            repo_root=str(tmp_path),
            replace_clones=True,
        )
        assert patch == ""

def test_partially_overlapping_inputs_preserves_full_signature(tmp_path: Path) -> None:
    """Verifies that Type-2 clone pairs with partially overlapping parameter names preserve all inputs."""
    code1 = (
        "def compute_delta(x: int, y: int, timeout: float = 1.0) -> int:\n"
        "    return x * 2 + y\n"
    )
    code2 = (
        "def compute_delta_v2(a: int, b: int, timeout: float = 1.0) -> int:\n"
        "    return a * 2 + b\n"
    )
    f1 = tmp_path / "calc1.py"
    f2 = tmp_path / "calc2.py"
    f1.write_text(code1, encoding="utf-8")
    f2.write_text(code2, encoding="utf-8")

    u1 = {"file": "calc1.py", "start": 1, "end": 2, "name": "compute_delta", "kind": "function"}
    u2 = {"file": "calc2.py", "start": 1, "end": 2, "name": "compute_delta_v2", "kind": "function"}

    scope = analyze_unit_variable_scope(u1, u2, repo_root=str(tmp_path))
    assert scope["inputs"] == ["x", "y", "timeout"]

    helper = synthesize_shared_helper_code(u1, u2, repo_root=str(tmp_path))
    assert "def _shared_compute_delta_compute_delta_v2(x: int, y: int, timeout: float = 1.0) -> int:" in helper
    assert "return x * 2 + y" in helper

    patch = generate_refactoring_patch([(1.0, u1, u2)], repo_root=str(tmp_path), replace_clones=True)
    assert "return _shared_compute_delta_compute_delta_v2(x, y, timeout)" in patch
    assert "return _shared_compute_delta_compute_delta_v2(a, b, timeout)" in patch

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Pattern matching requires Python 3.10+")
def test_is_irrefutable_pattern_and_case() -> None:
    """Verifies that _is_irrefutable_case identifies wildcard, as, and alternative irrefutable patterns."""
    from pydoppelgangerhunt.fixer._df_closures import _is_irrefutable_case  # pylint: disable=import-outside-toplevel

    code = (
        "match x:\n"
        "    case _:\n"
        "        pass\n"
        "    case val:\n"
        "        pass\n"
        "    case _ as y:\n"
        "        pass\n"
        "    case 1 | _:\n"
        "        pass\n"
        "    case (1 | _) as y:\n"
        "        pass\n"
        "    case 1 as y:\n"
        "        pass\n"
        "    case 1 | 2:\n"
        "        pass\n"
        "    case _ if False:\n"
        "        pass\n"
        "    case [a, b]:\n"
        "        pass\n"
    )
    tree = ast.parse(code)
    cases = tree.body[0].cases  # type: ignore[attr-defined]

    # case _:
    assert _is_irrefutable_case(cases[0]) is True
    # case val:
    assert _is_irrefutable_case(cases[1]) is True
    # case _ as y:
    assert _is_irrefutable_case(cases[2]) is True
    # case 1 | _:
    assert _is_irrefutable_case(cases[3]) is True
    # case (1 | _) as y:
    assert _is_irrefutable_case(cases[4]) is True
    # case 1 as y:
    assert _is_irrefutable_case(cases[5]) is False
    # case 1 | 2:
    assert _is_irrefutable_case(cases[6]) is False
    # case _ if False:
    assert _is_irrefutable_case(cases[7]) is False
    # case [a, b]:
    assert _is_irrefutable_case(cases[8]) is False

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Pattern matching requires Python 3.10+")
def test_match_pattern_stores_deletion_and_as_pattern_definite_assignment() -> None:
    """Verifies that variable deletions inside match bodies discard pattern-bound stores, and as-patterns are definite."""
    code = (
        "match x:\n"
        "    case (a, b):\n"
        "        del a\n"
        "        res = 1\n"
        "    case _ as fallback:\n"
        "        res = 2\n"
    )
    tree = ast.parse(code)
    definite, conditional = _analyze_block_assignment(tree.body)

    # res is assigned in all non-terminating branches of an irrefutable match
    assert "res" in definite
    assert "res" not in conditional

    # a was bound by pattern but deleted in case 1 body
    assert "a" not in definite
    assert "a" not in conditional

    # b and fallback were conditionally bound in respective branches
    assert "b" in conditional
    assert "b" not in definite
    assert "fallback" in conditional
    assert "fallback" not in definite

@pytest.mark.skipif(sys.version_info < (3, 10), reason="Pattern matching requires Python 3.10+")
def test_match_guard_walrus_definite_in_case_body() -> None:
    """Verifies that walrus variables defined in match guards are definite inside the case body and spill conditionally on guard failure."""
    code = (
        "match x:\n"
        "    case items if (n := len(items)) > 0:\n"
        "        del n\n"
        "        res = 1\n"
        "    case _:\n"
        "        res = 2\n"
    )
    tree = ast.parse(code)
    definite, conditional = _analyze_block_assignment(tree.body)

    # Verify Python runtime semantics: when x = [1], del n removes n; when x = [], the guard
    # binds n = 0 and evaluates False, entering case _ with n still bound.
    ns_nonempty: dict[str, object] = {"x": [1]}
    exec(compile(code, "<match_guard_nonempty>", "exec"), ns_nonempty)  # nosec B102  # pylint: disable=exec-used
    assert "n" not in ns_nonempty

    ns_empty: dict[str, object] = {"x": []}
    exec(compile(code, "<match_guard_empty>", "exec"), ns_empty)  # nosec B102  # pylint: disable=exec-used
    assert ns_empty["n"] == 0

    # res is definitely assigned across the whole match; n is conditionally bound across fallthrough
    assert "res" in definite
    assert "n" not in definite
    assert "n" in conditional

    # Inside the guarded case body itself, n is definite prior to use/deletion, so n is not a free input
    scope_info = inspect_single_unit_scope(
        {
            "file": "virtual.py",
            "name": "guarded_match",
            "kind": "compound_block",
            "start": 1,
            "end": 7,
            "source_code": (
                "match x:\n"
                "    case items if (n := len(items)) > 0:\n"
                "        used = n\n"
                "        del n\n"
                "        res = used\n"
                "    case _:\n"
                "        res = 2\n"
            ),
        }
    )
    assert "n" not in scope_info["inputs"]

    scope_without_walrus = inspect_single_unit_scope(
        {
            "file": "virtual.py",
            "name": "unguarded_match",
            "kind": "compound_block",
            "start": 1,
            "end": 7,
            "source_code": (
                "match x:\n"
                "    case items if len(items) > 0:\n"
                "        used = n\n"
                "        del n\n"
                "        res = used\n"
                "    case _:\n"
                "        res = 2\n"
            ),
        }
    )
    assert "n" in scope_without_walrus["inputs"]

    # When case _ also binds n without deleting it in case 1, n is definite across the entire match
    definite_all, _ = _analyze_block_assignment(
        ast.parse(
            "match x:\n"
            "    case items if (n := len(items)) > 0:\n"
            "        res = n\n"
            "    case _:\n"
            "        n = 0\n"
            "        res = 2\n"
        ).body
    )
    assert "n" in definite_all


def test_unfold_receiver_attribute_custom_receivers() -> None:
    """Verifies that _unfold_receiver_attribute supports custom receiver names."""
    tree_this = ast.parse("this.config.timeout")
    expr_this = getattr(tree_this.body[0], "value")
    assert _unfold_receiver_attribute(expr_this, receiver_names=("this",)) == "this.config.timeout"
    assert _unfold_receiver_attribute(expr_this) is None  # Defaults to self/cls

    tree_klass = ast.parse("klass.cache.enabled")
    expr_klass = getattr(tree_klass.body[0], "value")
    assert _unfold_receiver_attribute(expr_klass, receiver_names=("klass",)) == "klass.cache.enabled"
    assert _unfold_receiver_attribute(expr_klass) is None


def test_normalize_receiver_attr_name_and_set() -> None:
    """Verifies that receiver attribute normalization maps different prefixes to canonical <rec>."""
    assert _normalize_receiver_attr_name("self.total") == "<rec>.total"
    assert _normalize_receiver_attr_name("cls.count") == "<rec>.count"
    assert _normalize_receiver_attr_name("this.total", receiver_param="this") == "<rec>.total"
    assert _normalize_receiver_attr_name("klass.count", receiver_param="klass") == "<rec>.count"
    assert _normalize_receiver_attr_name("other.total", receiver_param="this") == "other.total"

    attrs1 = ["self.x", "self.y.z"]
    attrs2 = ["this.x", "this.y.z"]
    assert _normalize_receiver_attrs(attrs1) == {"<rec>.x", "<rec>.y.z"}
    assert _normalize_receiver_attrs(attrs2, receiver_param="this") == {"<rec>.x", "<rec>.y.z"}


def test_scope_inspection_custom_receiver_attributes(tmp_path: Path) -> None:
    """Verifies that scope inspection populates attrs_read, instance_attrs, and class_attrs for custom receivers."""
    code = (
        "class Worker:\n"
        "    def run(this, val: int) -> int:\n"
        "        this.total = this.multiplier * val\n"
        "        return this.total\n"
        "\n"
        "    @classmethod\n"
        "    def tally(klass, delta: int) -> int:\n"
        "        klass.count += delta\n"
        "        return klass.count\n"
    )
    f = tmp_path / "worker.py"
    f.write_text(code, encoding="utf-8")

    u_inst = {
        "file": str(f),
        "start": 2,
        "end": 4,
        "name": "run",
        "kind": "function",
        "receiver_param": "this",
        "receiver_kind": "instance",
    }
    s_inst = analyze_unit_variable_scope(u_inst, repo_root=str(tmp_path))
    assert s_inst["has_instance_binding"] is True
    assert s_inst["has_class_binding"] is False
    assert s_inst["has_receiver_access"] is True
    assert "this.multiplier" in s_inst["attrs_read"]
    assert "this.total" in s_inst["attrs_written"]
    assert "this.multiplier" in s_inst["instance_attrs"]
    assert s_inst["inputs"][0] == "this"

    u_cls = {
        "file": str(f),
        "start": 7,
        "end": 9,
        "name": "tally",
        "kind": "function",
        "receiver_param": "klass",
        "receiver_kind": "class",
    }
    s_cls = analyze_unit_variable_scope(u_cls, repo_root=str(tmp_path))
    assert s_cls["has_class_binding"] is True
    assert s_cls["has_instance_binding"] is False
    assert s_cls["has_receiver_access"] is True
    assert "klass.count" in s_cls["attrs_read"]
    assert "klass.count" in s_cls["class_attrs"]
    assert s_cls["inputs"][0] == "klass"


def test_inspect_unit_scope_deterministic_set_outputs() -> None:
    """Verifies that analyze_unit_variable_scope rejects multi-item sets to prevent
    unpositional output pairing, while single-item sets are supported."""
    code = (
        "def worker():\n"
        "    for i in range(10):\n"
        "        z = i\n"
        "        a = i * 2\n"
        "        yield a\n"
    )
    tree = ast.parse(code)
    u_sub = {
        "file": "test_mod.py",
        "start": 2,
        "end": 5,
        "kind": "compound_block",
        "outputs": {"z", "a", "m", "b"},
        "source_text": code,
    }
    scope = analyze_unit_variable_scope(u_sub, tree1=tree)
    # Multi-item set outputs fail closed to empty list and mark outputs_ambiguous
    assert scope["outputs"] == []
    assert scope.get("outputs_ambiguous") is True

    u_sub2 = {
        "file": "test_mod.py",
        "start": 2,
        "end": 5,
        "kind": "compound_block",
        "precomputed_outputs": {"z", "a", "m", "b"},
        "source_text": code,
    }
    scope2 = analyze_unit_variable_scope(u_sub2, tree1=tree)
    assert scope2["outputs"] == []
    assert scope2.get("outputs_ambiguous") is True

    u_sub_single = {
        "file": "test_mod.py",
        "start": 2,
        "end": 5,
        "kind": "compound_block",
        "outputs": {"single_var"},
        "source_text": code,
    }
    scope_single = analyze_unit_variable_scope(u_sub_single, tree1=tree)
    assert scope_single["outputs"] == ["single_var"]
    assert scope_single.get("outputs_ambiguous") is False


def test_nested_generator_yield_assignment_does_not_mark_outer_unit() -> None:
    """Verifies that an inner/nested generator containing 'x = yield' does not mark
    has_yield_assignment on the outer unit."""
    code = (
        "def outer():\n"
        "    def inner():\n"
        "        val = yield 42\n"
        "        return val\n"
        "    return inner\n"
    )
    tree = ast.parse(code)
    unit = {
        "file": "test_mod.py",
        "start": 1,
        "end": 5,
        "kind": "function",
        "name": "outer",
        "source_text": code,
    }
    scope = analyze_unit_variable_scope(unit, tree1=tree)
    assert scope.get("has_yield_assignment") is False
    assert scope.get("has_yield") is False

    # Also test that 'yield from' return assignment does not trigger has_yield_assignment
    code_sub = (
        "def run():\n"
        "    def sub_gen():\n"
        "        received = yield 10\n"
        "        return received\n"
        "    y = yield from sub_gen()\n"
    )
    tree_sub = ast.parse(code_sub)
    u_sub = {
        "file": "test_mod.py",
        "start": 2,
        "end": 5,
        "kind": "compound_block",
        "source_text": code_sub,
    }
    scope_sub = analyze_unit_variable_scope(u_sub, tree1=tree_sub)
    assert scope_sub.get("has_yield_assignment") is False


def test_generator_expression_yield_does_not_set_yield_assignment() -> None:
    """Verifies that yields inside GeneratorExp do not trigger has_yield_assignment."""
    from pydoppelgangerhunt.fixer.scope import (  # pylint: disable=import-outside-toplevel
        _ScopeVisitor,
    )

    # Directly construct synthetic AST node to verify resilience against partial/injected ASTs
    gen_node = ast.Assign(
        targets=[ast.Name(id="g", ctx=ast.Store())],
        value=ast.GeneratorExp(
            elt=ast.Yield(value=ast.Constant(value=42)),
            generators=[
                ast.comprehension(
                    target=ast.Name(id="i", ctx=ast.Store()),
                    iter=ast.List(elts=[], ctx=ast.Load()),
                    ifs=[],
                    is_async=0,
                )
            ],
        ),
    )
    visitor = _ScopeVisitor()
    visitor.visit(gen_node)
    assert visitor.has_yield_assignment is False

    visitor_assign = _ScopeVisitor()
    tree_assign = ast.parse("def f():\n    x = yield 100\n")
    visitor_assign.visit(tree_assign.body[0].body[0])  # type: ignore[attr-defined]
    assert visitor_assign.has_yield_assignment is True


def test_sync_outer_containing_nested_async_comprehension(tmp_path: Path) -> None:
    """Verifies that an async comprehension inside a nested async def does not
    mark the outer sync function as is_async."""
    code = (
        "def outer(y):\n"
        "    async def inner():\n"
        "        return [x async for x in y]\n"
        "    return inner\n"
    )
    f = tmp_path / "outer_sync.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "outer_sync.py",
        "start": 1,
        "end": 4,
        "name": "outer",
        "kind": "function",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert scope["is_async"] is False


def test_nested_async_comprehension_detected_as_async(tmp_path: Path) -> None:
    """Verifies that nested async comprehensions correctly set is_async = True."""
    code = (
        "async def process_matrix(matrix):\n"
        "    return [[x async for x in row] for row in matrix]\n"
    )
    f = tmp_path / "nested_async_comp.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "nested_async_comp.py",
        "start": 2,
        "end": 2,
        "start_col": 11,
        "end_col": 53,
        "name": "nested_comp",
        "kind": "comprehension",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert scope["is_async"] is True


def test_nested_async_comprehension_in_subroutine(tmp_path: Path) -> None:
    """Verifies that nested async comprehensions in a subroutine parse correctly and set is_async."""
    code = (
        "res = [[x async for x in row] for row in matrix]\n"
        "total = len(res)\n"
    )
    f = tmp_path / "subroutine_nested_async.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "subroutine_nested_async.py",
        "start": 1,
        "end": 2,
        "name": "subroutine",
        "kind": "subroutine",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert scope["is_async"] is True


def test_sync_comprehension_inside_async_def_not_is_async(tmp_path: Path) -> None:
    """Verifies that pure synchronous comprehensions inside async functions
    are not falsely marked as is_async=True."""
    code = (
        "async def fetch_all(items):\n"
        "    doubled = [x * 2 for x in items]\n"
        "    return doubled\n"
    )
    f = tmp_path / "async_fn.py"
    f.write_text(code, encoding="utf-8")

    u = {
        "file": "async_fn.py",
        "start": 2,
        "end": 2,
        "name": "fetch_all:doubled",
        "kind": "comprehension",
    }
    scope = analyze_unit_variable_scope(u, repo_root=str(tmp_path))
    assert scope["is_async"] is False


def test_harvest_file_units_sync_and_async_comprehension(tmp_path: Path) -> None:
    """Verifies harvest_file_units accurately assigns is_async to comprehensions."""
    code = (
        "async def run(items, aiter):\n"
        "    sync_comp = [x * 2 for x in items]\n"
        "    async_comp = [x async for x in aiter]\n"
    )
    f = tmp_path / "comps.py"
    f.write_text(code, encoding="utf-8")
    units = harvest_file_units(str(f), repo_root=str(tmp_path), comprehensions=True)
    comp_units = [u for u in units if u.get("kind") == "comprehension"]
    sync_units = [u for u in comp_units if u.get("start") == 2]
    async_units = [u for u in comp_units if u.get("start") == 3]
    assert len(sync_units) >= 1
    assert sync_units[0]["is_async"] is False
    assert len(async_units) >= 1
    assert async_units[0]["is_async"] is True


def test_unit_ast_has_async_or_yield_lambda_exclusion_and_single_line() -> None:
    """Verifies that lambda generator expressions do not mark enclosing subroutine as generator,
    and single-line enclosing async functions are not skipped."""
    from pydoppelgangerhunt.fixer.binding import (  # pylint: disable=protected-access
        _unit_ast_has_async_or_yield,
    )

    # 1. Generator lambda inside subroutine
    code1 = "def f(x):\n    cb = lambda: (yield x)\n    return cb\n"
    tree1 = ast.parse(code1)
    has_yield1, has_await1 = _unit_ast_has_async_or_yield(tree1, 2, 3)
    assert has_yield1 is False
    assert has_await1 is False

    # 2. Single-line enclosing async def
    code2 = "async def f(): a = await g(); b = 1\n"
    tree2 = ast.parse(code2)
    has_yield2, has_await2 = _unit_ast_has_async_or_yield(tree2, 1, 1)
    assert has_await2 is True
    assert has_yield2 is False


def test_unit_ast_has_async_or_yield_single_line_class_method() -> None:
    """Verifies that single-line methods inside a class are traversed to detect await/yield."""
    from pydoppelgangerhunt.fixer.binding import (  # pylint: disable=protected-access
        _unit_ast_has_async_or_yield,
    )

    code = (
        "class Worker:\n"
        "    async def run(self): a = await fetch(); return a\n"
    )
    tree = ast.parse(code)
    has_yield, has_await = _unit_ast_has_async_or_yield(tree, 2, 2)
    assert has_await is True
    assert has_yield is False


def test_unit_ast_has_async_or_yield_nested_functions_and_classes() -> None:
    """Verifies that nested functions or classes within unit bounds do not leak yield/await to outer scope."""
    from pydoppelgangerhunt.fixer.binding import (  # pylint: disable=protected-access
        _unit_ast_has_async_or_yield,
    )

    # 1. Module-level block containing inner generator function
    code1 = (
        "total = 0\n"
        "def inner_gen():\n"
        "    yield 1\n"
        "total += 1\n"
    )
    tree1 = ast.parse(code1)
    has_yield1, has_await1 = _unit_ast_has_async_or_yield(tree1, 1, 4)
    assert has_yield1 is False
    assert has_await1 is False

    # 2. Function containing nested generator function
    code2 = (
        "def process(items):\n"
        "    def inner_gen():\n"
        "        for x in items:\n"
        "            yield x\n"
        "    return list(inner_gen())\n"
    )
    tree2 = ast.parse(code2)
    has_yield2, has_await2 = _unit_ast_has_async_or_yield(tree2, 1, 5)
    assert has_yield2 is False
    assert has_await2 is False

    # 3. Function containing nested class with generator method
    code3 = (
        "def factory():\n"
        "    class Inner:\n"
        "        def gen(self):\n"
        "            yield 42\n"
        "    return Inner()\n"
    )
    tree3 = ast.parse(code3)
    has_yield3, has_await3 = _unit_ast_has_async_or_yield(tree3, 1, 5)
    assert has_yield3 is False
    assert has_await3 is False


def test_unit_ast_has_async_or_yield_coinciding_subroutine_and_same_line_class() -> None:
    """Verifies that subroutine units coinciding with an inner def do not select the inner def
    as their enclosing scope, and same-line class+method tie-breaks to the inner method."""
    from pydoppelgangerhunt.fixer.binding import (  # pylint: disable=protected-access
        _populate_unit_receiver_metadata,
        _unit_ast_has_async_or_yield,
    )

    # 1. Subroutine unit inside async def outer() whose [u_start, u_end] coincides
    # with a nested synchronous generator def inner_gen():
    code_sub = (
        "async def outer(x):\n"
        "    def inner_gen():\n"
        "        yield x\n"
        "    return inner_gen\n"
    )
    tree_sub = ast.parse(code_sub)
    has_yield, has_await = _unit_ast_has_async_or_yield(
        tree_sub, 2, 3, is_subroutine=True
    )
    assert has_yield is False
    assert has_await is False

    unit_sub: Dict[str, Any] = {
        "start": 2,
        "end": 3,
        "kind": "compound_block",
        "name": "outer_sub",
    }
    _populate_unit_receiver_metadata(unit_sub, source_text=code_sub, tree=tree_sub)
    assert unit_sub.get("enclosing_is_async") is True
    assert not unit_sub.get("is_async")
    assert not unit_sub.get("has_yield")


    # 2. Same-span ClassDef and AsyncFunctionDef (e.g. synthetic/transformed AST with span == 0):
    tree_same_span = ast.parse(
        "class OneLine:\n    async def run(self): return await fetch()\n"
    )
    for n in ast.walk(tree_same_span):
        if hasattr(n, "lineno"):
            setattr(n, "lineno", 1)
            setattr(n, "end_lineno", 1)
    cls_node = tree_same_span.body[0]
    assert isinstance(cls_node, ast.ClassDef)
    fn_node = cls_node.body[0]
    setattr(cls_node, "col_offset", 0)
    setattr(fn_node, "col_offset", 15)
    y_one, a_one = _unit_ast_has_async_or_yield(tree_same_span, 1, 1)
    assert y_one is False
    assert a_one is True


@pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="PEP 695 syntax requires Python 3.12+",
)
def test_scope_visitor_pep695_type_params_and_type_alias(tmp_path: Path) -> None:
    """Verifies that _ScopeVisitor binds PEP 695 type_params and excludes TypeAlias names from outputs."""
    src = (
        "def first[T](items: list[T], cast_fn) -> T:\n"
        "    type Pair[U] = tuple[U, T]\n"
        "    def wrap[V](val: V) -> tuple[V, T]:\n"
        "        type Tree = list[Tree]\n"
        "        return (val, items[0])\n"
        "    class Box[W]:\n"
        "        kind = W\n"
        "    out = cast_fn(T, items[0])\n"
        "    return out\n"
    )
    f = tmp_path / "pep695_mod.py"
    f.write_text(src, encoding="utf-8")

    # 1. Whole generic function unit
    u_fn = {
        "file": str(f),
        "start": 1,
        "end": 9,
        "kind": "function",
        "name": "first",
    }
    scope_fn = _inspect_unit_scope(u_fn, repo_root=str(tmp_path))
    assert scope_fn["inputs"] == ["items", "cast_fn"]
    assert "T" not in scope_fn["free_vars"]
    assert "Tree" not in scope_fn["free_vars"]

    # 2. Subroutine inside generic function containing TypeAlias, generic inner def, and generic class
    u_sub = {
        "file": str(f),
        "start": 2,
        "end": 8,
        "kind": "subroutine",
        "name": "first_sub",
    }
    scope_sub = _inspect_unit_scope(u_sub, repo_root=str(tmp_path))
    assert "U" not in scope_sub["inputs"]
    assert "V" not in scope_sub["inputs"]
    assert "W" not in scope_sub["inputs"]
    assert "Tree" not in scope_sub["inputs"]
    assert "Pair" not in scope_sub["outputs"]
    assert "out" in scope_sub["outputs"]

    # 3. Subroutine defining a TypeAlias that IS referenced downstream in the enclosing function
    src_ds = (
        "def second[T](items: list[T]) -> object:\n"
        "    type DownstreamAlias = list[T]\n"
        "    val = items[0]\n"
        "    return val, DownstreamAlias\n"
    )
    f_ds = tmp_path / "pep695_ds.py"
    f_ds.write_text(src_ds, encoding="utf-8")
    u_ds = {
        "file": str(f_ds),
        "start": 2,
        "end": 3,
        "kind": "subroutine",
        "name": "second_sub",
    }
    scope_ds = _inspect_unit_scope(u_ds, repo_root=str(tmp_path))
    assert "DownstreamAlias" in scope_ds["outputs"]
    assert "val" in scope_ds["outputs"]
    assert scope_fn["type_params"] == ["T"]

    src_bound = (
        "def bounded[T: CustomBound](items: list[T]) -> T:\n"
        "    return items[0]\n"
    )
    f_bound = tmp_path / "pep695_bound.py"
    f_bound.write_text(src_bound, encoding="utf-8")
    u_bound = {
        "file": str(f_bound),
        "start": 1,
        "end": 2,
        "kind": "function",
        "name": "bounded",
    }
    scope_bound = _inspect_unit_scope(u_bound, repo_root=str(tmp_path))
    assert "CustomBound" not in scope_bound["inputs"]
    assert "CustomBound" not in scope_bound["free_vars"]
    assert scope_bound["type_params"] == ["T: CustomBound"]
    assert scope_bound["type_param_free_vars"] == ["CustomBound"]
    combined_bound = analyze_unit_variable_scope(u_bound, repo_root=str(tmp_path))
    assert combined_bound["type_param_free_vars"] == ["CustomBound"]

    # 4. Nested generic function default argument evaluated outside type_params
    src_def = (
        "def outer():\n"
        "    def inner[V](x: V = V) -> V:\n"
        "        return x\n"
        "    return inner\n"
    )
    f_def = tmp_path / "pep695_def.py"
    f_def.write_text(src_def, encoding="utf-8")
    u_def = {
        "file": str(f_def),
        "start": 2,
        "end": 3,
        "kind": "compound_block",
        "is_subroutine": True,
        "name": "outer_sub",
    }
    scope_def = _inspect_unit_scope(u_def, repo_root=str(tmp_path))
    assert "V" in scope_def["inputs"]


def test_merge_type_params_variants() -> None:
    """Verifies _merge_type_params merges matching/conflicting bounds, defaults, and parameter kinds."""
    from pydoppelgangerhunt.fixer.scope import _merge_type_params

    assert _merge_type_params(["T: int"], ["T: int"]) == ["T: int"]
    assert _merge_type_params(["T: int"], ["T: str"]) == ["T"]
    assert _merge_type_params(["*Ts = *tuple[int, ...]"], ["*Ts = *tuple[str, ...]"]) == ["*Ts"]
    assert _merge_type_params(["**P = [int]"], ["**P"]) == ["**P"]
    assert _merge_type_params(["T"], ["*T"]) == ["T"]
    assert _merge_type_params(["T = int"], ["U"]) == ["U", "T = int"]
    assert _merge_type_params(["T"], []) == ["T"]
    assert _merge_type_params([], ["U"]) == ["U"]


def test_subroutine_local_import_pruned_via_downstream_read_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies subroutines with local imports query downstream reads and prune unread import bindings."""
    import pydoppelgangerhunt.fixer.scope as scope_mod

    calls: list[set[str]] = []

    def _spy_downstream(*args: Any, **kwargs: Any) -> set[str]:
        calls.append(set(kwargs.get("candidates") or ()))
        return set()

    monkeypatch.setattr(scope_mod, "collect_downstream_read_names", _spy_downstream)

    src = (
        "def compute(x: int) -> float:\n"
        "    import math\n"
        "    res = math.sqrt(x)\n"
        "    return res\n"
    )
    f = tmp_path / "local_imp.py"
    f.write_text(src, encoding="utf-8")
    u = {
        "file": str(f),
        "start": 2,
        "end": 3,
        "kind": "subroutine",
        "name": "compute_sub",
    }
    scope = _inspect_unit_scope(u, repo_root=str(tmp_path))
    assert calls == [{"math"}]
    assert "math" not in scope["outputs"]
    assert "res" in scope["outputs"]


def test_scope_visitor_comprehension_subscript_target(tmp_path: Path) -> None:
    """Verifies that _ScopeVisitor records ast.Load identifiers inside comprehension generator targets."""
    src = (
        "def populate(items, arr, idx):\n"
        "    res = [arr[idx] for arr[idx] in items]\n"
        "    return res\n"
    )
    f = tmp_path / "comp_sub.py"
    f.write_text(src, encoding="utf-8")
    u = {"file": str(f), "start": 2, "end": 2, "kind": "comprehension", "name": "populate_comp"}
    scope = _inspect_unit_scope(u, repo_root=str(tmp_path))
    assert "arr" in scope["inputs"]
    assert "idx" in scope["inputs"]
    assert "items" in scope["inputs"]

    if sys.version_info >= (3, 12):
        u_inmem = {
            "start": 2,
            "end": 3,
            "kind": "compound_block",
            "is_subroutine": True,
            "source_lines": ["    type LocalAlias = int\n", "    val = 1\n"],
        }
        scope_inmem = _inspect_unit_scope(u_inmem)
        assert "LocalAlias" in scope_inmem["outputs"]
        assert "val" in scope_inmem["outputs"]


def test_scope_visitor_comprehension_non_async_generator_and_loop_orelse() -> None:
    """Verifies comprehension eagerness, generator async isolation, loop orelse break/continue, and class annotations."""
    from pydoppelgangerhunt.fixer.scope import (  # pylint: disable=import-outside-toplevel
        inspect_single_unit_scope,
    )

    # 1. List comprehension inside def is eager, while generator expression is deferred and non-async
    src_gen = (
        "def make_gen(items):\n"
        "    return (x async for x in items)\n"
    )
    sc_gen = inspect_single_unit_scope(
        {"file": "g.py", "name": "make_gen", "kind": "function", "start": 1, "end": 2, "source_text": src_gen}
    )
    assert sc_gen["is_async"] is False

    # 2. break inside loop orelse triggers naked_break hazard
    src_orelse = (
        "for i in range(3):\n"
        "    pass\n"
        "else:\n"
        "    break\n"
    )
    sc_orelse = inspect_single_unit_scope(
        {"file": "o.py", "name": "blk", "kind": "for_loop", "start": 1, "end": 4, "source_text": src_orelse}
    )
    assert "naked_break" in sc_orelse["control_flow_hazards"]

    # 3. Class-body bare AnnAssign annotation captures referenced variable as input
    src_cls_ann = (
        "def outer(MyType):\n"
        "    class Holder:\n"
        "        field: MyType\n"
        "    return Holder\n"
    )
    sc_cls_ann = inspect_single_unit_scope(
        {"file": "c.py", "name": "blk", "kind": "class", "start": 2, "end": 3, "source_text": src_cls_ann}
    )
    assert "MyType" in sc_cls_ann["inputs"]

    # 4. Nested global mutation is tracked in nested_globals and rejects cross-file extraction
    src_nested_g = (
        "def outer(x):\n"
        "    def inner():\n"
        "        global SHARED_COUNTER\n"
        "        SHARED_COUNTER += x\n"
        "    return inner\n"
    )
    sc_ng = inspect_single_unit_scope(
        {"file": "ng.py", "name": "outer", "kind": "function", "start": 1, "end": 5, "source_text": src_nested_g}
    )
    assert "SHARED_COUNTER" in sc_ng["nested_globals"]

    # 5. Private __mangled names in keyword args, global, and AnnAssign are detected symmetrically
    for mangled_body, end_ln in (
        ("        return fn(__token=42)\n", 3),
        ("        global __secret\n        return __secret\n", 4),
        ("        __flag: int = 1\n        return __flag\n", 4),
    ):
        mangled_src = f"class Box:\n    def m(self, fn):\n{mangled_body}"
        sc_m = inspect_single_unit_scope(
            {"file": "m.py", "name": "m", "kind": "method", "start": 2, "end": end_ln, "source_text": mangled_src}
        )
        assert sc_m["has_mangled_names"] is True

    # 6. Conditional output inside with preserves pre-bound input rather than treating it as definite
    src_with_out = (
        "def run(cm, flag):\n"
        "    x = 0\n"
        "    with cm():\n"
        "        if flag:\n"
        "            x = 1\n"
        "    return x\n"
    )
    sc_wo = inspect_single_unit_scope(
        {"file": "w.py", "name": "blk", "kind": "basic_block", "start": 3, "end": 5, "source_text": src_with_out}
    )
    assert "x" in sc_wo["inputs"]
    assert "x" in sc_wo["outputs"]
    assert "x" not in sc_wo["definite_stores"]


def test_stale_source_code_against_sliced_source_lines_fails_closed() -> None:
    """Verifies contradictory source_code against pre-sliced source_lines emits stale_source_code."""
    from pydoppelgangerhunt.fixer.scope import (  # pylint: disable=import-outside-toplevel
        inspect_single_unit_scope,
    )

    sc = inspect_single_unit_scope(
        {
            "file": "ghost.py",
            "name": "calc",
            "kind": "function",
            "start": 1,
            "end": 2,
            "source_lines": ["def calc(a, b):\n", "    return a + b\n"],
            "source_lines_is_sliced": True,
            "source_code": "def calc(c, d):\n    return c * d\n",
        }
    )
    assert "stale_source_code" in sc["control_flow_hazards"]
    assert sc["is_control_flow_safe"] is False


def test_sync_lambda_and_sync_generator_effective_async_resolution() -> None:
    """Verifies sync lambdas inside async defs and standalone sync generators resolve is_async=False."""
    from pydoppelgangerhunt.fixer.scope import (  # pylint: disable=import-outside-toplevel
        inspect_single_unit_scope,
    )

    src_lam = (
        "async def outer(x):\n"
        "    fn = lambda y: x + y\n"
        "    return fn\n"
    )
    sc_lam = inspect_single_unit_scope(
        {
            "file": "lam.py",
            "name": "outer:<lambda>",
            "kind": "closure",
            "start": 2,
            "end": 2,
            "start_col": 9,
            "end_col": 24,
            "source_text": src_lam,
        }
    )
    assert sc_lam["is_async"] is False

    src_gen = "def gen(xs):\n    for x in xs:\n        yield x\n"
    sc_gen = inspect_single_unit_scope(
        {"file": "sg.py", "name": "gen", "kind": "function", "start": 1, "end": 3, "source_text": src_gen}
    )
    assert sc_gen["is_async"] is False
    assert sc_gen["has_yield"] is True


def test_shadowed_builtins_preserved_in_params_stores_outputs_and_closures() -> None:
    """Verifies shadowed builtin names stay in params/inputs/outputs/closures while unshadowed builtins stay filtered."""
    src_param = "def fetch_a(id: int):\n    return db.get(id) + len(db)\n"
    sc_param = _inspect_unit_scope(
        {"start": 1, "end": 2, "kind": "function", "source_text": src_param}
    )
    assert sc_param["inputs"] == ["id", "db"]
    assert [p["name"] for p in sc_param["param_details"]] == ["id"]
    assert "len" not in sc_param["inputs"]

    src_clos = (
        "def outer(record):\n"
        "    id = 0\n"
        "    def cb():\n"
        "        return id\n"
        "    id = record['id']\n"
        "    res = cb()\n"
        "    return res\n"
    )
    sc_clos = _inspect_unit_scope(
        {
            "start": 5,
            "end": 6,
            "kind": "basic_block",
            "source_text": src_clos,
            "closure_strictness": "pedantic",
        }
    )
    assert sc_clos["outputs"] == ["id", "res"]
    assert sc_clos["is_control_flow_safe"] is False
    assert "severed_closure_cell" in sc_clos["control_flow_hazards"]


def test_subroutine_single_function_def_not_unwrapped_for_closure_analysis() -> None:
    """Verifies subroutine units containing a single nested def preserve FunctionDef in candidate_stmts."""
    src = (
        "def outer():\n"
        "    x = 1\n"
        "    def inner():\n"
        "        return x\n"
        "    x = 2\n"
        "    return inner\n"
    )
    sc = _inspect_unit_scope(
        {
            "start": 3,
            "end": 4,
            "kind": "basic_block",
            "is_subroutine": True,
            "source_text": src,
            "closure_strictness": "pedantic",
        }
    )
    assert sc["is_control_flow_safe"] is False
    assert "severed_closure_cell" in sc["control_flow_hazards"]


def test_conditional_live_in_checks_read_before_write_and_nested_globals_and_outputs() -> None:
    """Verifies conditional live-in hazard checks, unshadowed nested globals, reassigned except vars, and downstream imports."""
    src_cond = (
        "def outer(flag):\n"
        "    if flag:\n"
        "        x = 10\n"
        "    if flag:\n"
        "        y = x + 1\n"
        "    return 0\n"
    )
    sc_cond = _inspect_unit_scope(
        {"start": 4, "end": 5, "kind": "compound_block", "source_text": src_cond}
    )
    assert sc_cond["is_control_flow_safe"] is False
    assert "conditional_live_in" in sc_cond["closure_hazard_reasons"]

    src_ng = (
        "COUNTER = 0\n"
        "def f1(x):\n"
        "    def bump():\n"
        "        global COUNTER\n"
        "        COUNTER += x\n"
        "    bump()\n"
        "    return COUNTER\n"
    )
    sc_ng = _inspect_unit_scope(
        {"start": 2, "end": 7, "kind": "function", "source_text": src_ng}
    )
    assert sc_ng["inputs"] == ["x"]
    assert sc_ng["free_vars"] == []

    src_exc = (
        "def f():\n"
        "    try:\n"
        "        res = risky()\n"
        "    except ValueError as e:\n"
        "        res = 0\n"
        "    e = res + 1\n"
        "    return res, e\n"
    )
    sc_exc = _inspect_unit_scope(
        {"start": 2, "end": 6, "kind": "compound_block", "source_text": src_exc}
    )
    assert sc_exc["outputs"] == ["res", "e"]

    src_imp = (
        "def f(x):\n"
        "    import math\n"
        "    y = math.sqrt(x)\n"
        "    return math.cos(y)\n"
    )
    sc_imp = _inspect_unit_scope(
        {"start": 2, "end": 3, "kind": "basic_block", "source_text": src_imp}
    )
    assert sc_imp["outputs"] == ["math", "y"]


def test_kwonly_receiver_order_explicit_col_freshness_and_mangled_checks() -> None:
    """Verifies kwonly self ordering, explicit-column freshness rejection, and mangling checks on lambdas/class kwargs."""
    src_kw = "def f1(a, *, self=None):\n    return a, self\n"
    sc_kw = _inspect_unit_scope(
        {"start": 1, "end": 2, "kind": "function", "source_text": src_kw}
    )
    assert sc_kw["inputs"] == ["a", "self"]

    src_stale = "y = (a + b) + c\n"
    sc_stale = _inspect_unit_scope(
        {
            "start": 1,
            "end": 1,
            "start_col": 4,
            "end_col": 15,
            "kind": "complex_expr",
            "source_text": src_stale,
            "source_code": "a + b",
        }
    )
    assert sc_stale["is_control_flow_safe"] is False
    assert "stale_source_code" in sc_stale["control_flow_hazards"]

    sc_cls_kw = _inspect_unit_scope(
        {"start": 1, "end": 2, "kind": "basic_block", "source_text": "class Sub(Base, __flag=True):\n    pass\n"}
    )
    assert sc_cls_kw["has_mangled_names"] is True

    sc_lam = _inspect_unit_scope(
        {"start": 1, "end": 1, "kind": "basic_block", "source_text": "f = lambda __k=1: 0\n"}
    )
    assert sc_lam["has_mangled_names"] is True


def test_async_genexp_implicit_classmethods_and_inline_suite_body_slicing() -> None:
    """Verifies deferred async GeneratorExp, implicit classmethods, and multiline header/docstring inline body slicing."""
    from pydoppelgangerhunt.fixer.binding import (
        _unit_ast_has_async_or_yield,
        find_enclosing_function,
    )
    from pydoppelgangerhunt.fixer.source import _extract_unit_body_lines

    src_ag = "def make_a(aiter):\n    g = (x + 1 async for x in aiter)\n    return g\n"
    assert _unit_ast_has_async_or_yield(ast.parse(src_ag), 2, 3, is_subroutine=True) == (
        False,
        False,
    )

    for m_name in ("__init_subclass__", "__class_getitem__", "__new__"):
        src_cls = f"class Base:\n    def {m_name}(cls, *args):\n        v = cls.__name__\n        return v\n"
        meta = find_enclosing_function(src_cls, {"start": 3, "end": 4, "is_subroutine": True})
        assert meta is not None and meta["is_class_method"] is True
        assert meta["receiver_param"] == "cls"

    src_ml = "def f(\n    x: int,\n) -> int: return x + 1\n"
    assert _extract_unit_body_lines(
        {"kind": "function", "start": 1, "end": 3}, src_ml.splitlines(keepends=True)
    ) == ["return x + 1"]

    src_doc = 'def f(x):\n    """doc\n    end"""; return x + 1\n'
    assert _extract_unit_body_lines(
        {"kind": "function", "start": 1, "end": 3}, src_doc.splitlines(keepends=True)
    ) == ["return x + 1"]

    src_colon = "def inner():\n    return 1\n"
    assert _extract_unit_body_lines(
        {"name": "outer:inner", "start": 1, "end": 2}, src_colon.splitlines(keepends=True)
    ) == ["def inner():\n", "    return 1\n"]


def test_subroutine_legacy_kinds_single_line_def_cols_and_scope_invariants() -> None:
    """Verifies legacy subroutine classification, PEP 227 class builtins, module cond live-ins, and closure headers."""
    from types import MappingProxyType
    from pydoppelgangerhunt.fixer.scope import (
        SCOPE_SCHEMA_VERSION,
        _combine_unit_scope_dicts,
        ensure_unit_scope_closure_mode,
        inspect_single_unit_scope,
    )
    from pydoppelgangerhunt.fixer.source import is_subroutine_unit

    # Legacy subroutine kind snippet-only fails closed on embedded_return / missing enclosing context
    sc_legacy = inspect_single_unit_scope(
        {"kind": "basic_block", "source_code": "if flag:\n    return 1\nx = 2\n"}
    )
    assert sc_legacy["is_control_flow_safe"] is False
    assert "embedded_return" in sc_legacy["control_flow_hazards"]

    # Sub-line unit inside single-line def is classified as subroutine, not whole function
    one_line_def = "def f(a): x = 1; cb = lambda: x; x = a + 1; res = cb(); return res\n"
    stmt_s = one_line_def.index("x = a + 1")
    stmt_e = one_line_def.index("; return")
    u_sub_one = {
        "start": 1,
        "end": 1,
        "start_col": stmt_s,
        "end_col": stmt_e,
        "source_text": one_line_def,
    }
    assert is_subroutine_unit(u_sub_one, source_text=one_line_def) is True
    sc_sub_one = inspect_single_unit_scope(u_sub_one, tree=ast.parse(one_line_def))
    assert sc_sub_one["is_control_flow_safe"] is False
    assert "severed_closure_cell" in sc_sub_one["control_flow_hazards"]

    # PEP 227: class attributes/methods named after builtins do NOT shadow builtins inside methods
    cls_pep227 = (
        "class Dataset:\n"
        "    id: int = 0\n"
        "    def filter(self, pred):\n"
        "        return pred\n"
        "    def clean_a(self, items):\n"
        "        return list(filter(None, items)), id(self)\n"
    )
    lines_227 = cls_pep227.splitlines()
    m_start = next(i for i, ln in enumerate(lines_227, 1) if "def clean_a" in ln)
    m_end = len(lines_227)
    sc_method = inspect_single_unit_scope(
        {
            "name": "Dataset.clean_a",
            "kind": "method",
            "start": m_start,
            "end": m_end,
            "source_text": cls_pep227,
        },
        tree=ast.parse(cls_pep227),
    )
    assert "filter" not in sc_method["free_vars"]
    assert "id" not in sc_method["free_vars"]
    assert sc_method["inputs"] == ["self", "items"]

    # Module-level conditional live-in (NameError) rejected when enclosing_chain is empty
    mod_cond_src = "if flag:\n    x = 10\nif flag:\n    y = x + 1\n"
    sc_mod_cond = inspect_single_unit_scope(
        {
            "name": "mod_cond",
            "kind": "compound_block",
            "start": 3,
            "end": 4,
            "source_text": mod_cond_src,
        },
        tree=ast.parse(mod_cond_src),
    )
    assert sc_mod_cond["is_control_flow_safe"] is False
    assert "conditional_live_in" in sc_mod_cond["closure_hazard_reasons"]

    # Top-level ClassDef header walrus rebind + suppressing with rejected
    top_cls_src = (
        "from contextlib import nullcontext, suppress\n"
        "cm = nullcontext\n"
        "class Box(object, _=(cm := suppress)):\n"
        "    with cm(ValueError):\n"
        "        v = compute()\n"
        "    cb = lambda: v\n"
    )
    cb_ln = next(i for i, ln in enumerate(top_cls_src.splitlines(), 1) if "cb = lambda: v" in ln)
    sc_top_cls = inspect_single_unit_scope(
        {
            "name": "top_cls_cb",
            "kind": "basic_block",
            "start": cb_ln,
            "end": cb_ln,
            "source_text": top_cls_src,
            "closure_strictness": "pedantic",
        },
        tree=ast.parse(top_cls_src),
    )
    assert sc_top_cls["is_control_flow_safe"] is False

    # Module-level imported builtin shadow behaves symmetrically with assignment shadow
    mod_imp_shadow = "from mylib import id\ndef f(x):\n    return id(x)\n"
    sc_imp_shadow = inspect_single_unit_scope(
        {"name": "f", "kind": "function", "start": 2, "end": 3, "source_text": mod_imp_shadow},
        tree=ast.parse(mod_imp_shadow),
    )
    assert "id" in sc_imp_shadow["free_vars"]

    # Nested def closure header defaults capture enclosing local as free_var/input
    clos_def_src = (
        "def outer(scale):\n"
        "    def inner(x=scale):\n"
        "        return x + 1\n"
        "    return inner\n"
    )
    sc_clos = inspect_single_unit_scope(
        {"name": "outer.inner", "kind": "closure", "start": 2, "end": 3, "source_text": clos_def_src},
        tree=ast.parse(clos_def_src),
    )
    assert "scale" in sc_clos["free_vars"]
    assert "scale" in sc_clos["inputs"]

    # Bare non-Name AnnAssign evaluates receiver/container without attribute/subscript store (PEP 526)
    ann_src = "def f(obj):\n    obj.attr: int\n    return 1\n"
    sc_ann = inspect_single_unit_scope(
        {"name": "f", "kind": "function", "start": 1, "end": 3, "source_text": ann_src},
        tree=ast.parse(ann_src),
    )
    assert sc_ann["attrs_read"] == []
    assert sc_ann["attrs_written"] == []
    ann_block = "obj.attr: int\n"
    sc_ann_blk = inspect_single_unit_scope(
        {"name": "blk", "kind": "compound_block", "start": 1, "end": 1, "source_text": ann_block},
        tree=ast.parse(ann_block),
    )
    assert sc_ann_blk["inputs"] == ["obj"]
    assert sc_ann_blk["attrs_written"] == []
    assert sc_ann_blk["outputs"] == []

    # Nested parameter named super does not set has_super on outer unit
    sup_shadow_src = "def outer():\n    def inner(super):\n        return super()\n    return inner\n"
    sc_sup = inspect_single_unit_scope(
        {"name": "outer", "kind": "function", "start": 1, "end": 4, "source_text": sup_shadow_src},
        tree=ast.parse(sup_shadow_src),
    )
    assert sc_sup["has_super"] is False

    # Tri-state is_async=None preserved in _combine_unit_scope_dicts
    base_info: dict[str, Any] = {
        "inputs": [], "outputs": [], "stores": [], "free_vars": [], "nonlocals": [],
        "globals": [], "nested_globals": [], "attrs_read": [], "attrs_written": [],
        "param_details": [], "return_type": None, "control_flow_hazards": [],
        "is_control_flow_safe": True, "has_yield": True, "has_return": False,
        "local_imports": [], "yield_expr_names": [], "is_async": None,
        "scope_schema_version": SCOPE_SCHEMA_VERSION, "closure_strictness": "strict",
        "non_suppressing_ctx_managers": [],
    }
    combined_tri = _combine_unit_scope_dicts(base_info, None, {}, None)
    assert combined_tri["is_async"] is None

    # Non-dict Mapping unit["scope"] is honored by ensure_unit_scope_closure_mode
    ro_scope = MappingProxyType(dict(base_info, is_async=False, has_yield=False))
    resolved_ro = ensure_unit_scope_closure_mode({"scope": ro_scope}, None, "strict")
    assert resolved_ro["scope_schema_version"] == SCOPE_SCHEMA_VERSION

    # Non-semicolon single-line suite and clause/decorated column validation
    suite_src = "def f(a, flag):\n    if flag: b = a + 1\n    return b\n"
    suite_ln = suite_src.splitlines()[1]
    b_col = suite_ln.index("b = a + 1")
    sc_suite = inspect_single_unit_scope(
        {
            "name": "suite_stmt",
            "kind": "basic_block",
            "start": 2,
            "end": 2,
            "start_col": b_col,
            "end_col": b_col + len("b = a + 1"),
            "source_text": suite_src,
        },
        tree=ast.parse(suite_src),
    )
    assert sc_suite["inputs"] == ["a"]
    assert sc_suite["outputs"] == ["b"]

    # Tree-only column validation rejects out-of-bounds start_col on clause header and decorated def
    clause_tree_src = "def f(flag):\n    if flag:\n        x = 1\n    else:\n        x = 2\n    return x\n"
    sc_bad_clause = inspect_single_unit_scope(
        {
            "name": "bad_else_col",
            "kind": "clause_branch",
            "start": 4,
            "end": 5,
            "start_col": 999,
            "source_code": "else:\n    x = 2\n",
        },
        tree=ast.parse(clause_tree_src),
    )
    assert "invalid_unit_columns" in sc_bad_clause["control_flow_hazards"]


def test_scope_legacy_type_deleted_live_in_multiline_lambda_cr_dedent_and_case_cols() -> None:
    """Verifies legacy type alias, deleted live-in rejection, multiline lambda, CR dedent, module pre-bound, and case cols."""
    from pydoppelgangerhunt.fixer.binding import (  # pylint: disable=import-outside-toplevel
        _populate_unit_receiver_metadata,
    )
    from pydoppelgangerhunt.fixer.source import (  # pylint: disable=import-outside-toplevel
        dedent_source_text,
        extract_unit_comments_and_pragmas,
    )

    # 1. Single-line lambda inside async method does not inherit receiver_kind or is_async
    async_src = "class Svc:\n    async def make(self, x): return lambda y: x + y\n"
    ln2 = async_src.splitlines()[1]
    u_lam: dict[str, Any] = {
        "file": "svc.py",
        "kind": "closure",
        "start": 2,
        "end": 2,
        "start_col": ln2.index("lambda"),
        "end_col": len(ln2),
        "source_text": async_src,
    }
    _populate_unit_receiver_metadata(u_lam, source_text=async_src)
    assert u_lam["receiver_kind"] is None and u_lam["is_async"] is False

    # 2. Legacy `type="closure"` key enforces closure-cell hazard checks
    cl_src = "def outer():\n    x = 1\n    def inner():\n        return x\n    x = 2\n    return inner\n"
    sc_legacy = inspect_single_unit_scope(
        {"file": "m.py", "type": "closure", "start": 3, "end": 4, "source_text": cl_src}
    )
    assert sc_legacy["is_control_flow_safe"] is False

    # 3. Unconditionally deleted enclosing local triggers conditional_live_in
    del_src = (
        "def outer(flag):\n    x = 1\n    del x\n    if flag:\n"
        "        y = x + 1\n    else:\n        y = 0\n    return y\n"
    )
    sc_del = inspect_single_unit_scope(
        {"file": "m.py", "kind": "subroutine", "start": 4, "end": 7, "source_text": del_src}
    )
    assert sc_del["is_control_flow_safe"] is False
    assert "conditional_live_in" in sc_del["closure_hazard_reasons"]

    # 4. Multiline parenthesized lambda closure extracts free_vars and flags late mutation
    ml_lam_src = (
        "def outer():\n    a = 1\n    fn = (\n        lambda x:\n        x + a\n    )\n"
        "    a = 2\n    return fn\n"
    )
    sc_ml = inspect_single_unit_scope(
        {"file": "m.py", "kind": "closure", "start": 4, "end": 5, "source_text": ml_lam_src}
    )
    assert "a" in sc_ml["free_vars"] and sc_ml["is_control_flow_safe"] is False

    # 5. Non-receiver `self` parameter does not mutate caller s1["inputs"] in analyze_unit_variable_scope
    fn_src = "def f(x, self):\n    return x - self\n"
    uf = {"file": "f.py", "kind": "function", "name": "f", "start": 1, "end": 2, "source_text": fn_src}
    s1 = inspect_single_unit_scope(uf)
    assert s1["inputs"] == ["x", "self"]
    comb = analyze_unit_variable_scope(uf, scope1=s1)
    assert comb["inputs"] == ["x", "self"] and s1["inputs"] == ["x", "self"]

    # 6. Lone-CR and CRLF dedent + module compound-block definite pre-bound + out-of-range comment line
    assert dedent_source_text("    x = 1\r\n\r\n    y = 2\r\n") == "x = 1\r\n\r\ny = 2\r\n"
    assert dedent_source_text("    a = 1\r    b = 2\r") == "a = 1\rb = 2\r"
    main_src = "if __name__ == '__main__':\n    x = 10\n    if flag:\n        y = x + 1\n"
    sc_main = inspect_single_unit_scope(
        {"file": "script.py", "kind": "subroutine", "start": 3, "end": 4, "source_text": main_src}
    )
    assert sc_main["is_control_flow_safe"] is True
    assert extract_unit_comments_and_pragmas("x = 1\n", start_line=10, end_line=12, include_leading=True) == []

    # 7. Class-body `del x` exposes subsequent outer read `y = x`
    cls_del_src = "def outer(x):\n    class C:\n        x = 1\n        del x\n        y = x\n    return C\n"
    sc_cls_del = inspect_single_unit_scope(
        {"file": "m.py", "kind": "subroutine", "start": 2, "end": 5, "source_text": cls_del_src}
    )
    assert "x" in sc_cls_del["free_vars"]

    if sys.version_info >= (3, 10):
        case_src = "def f(v):\n    match v:\n        case 1:\n            x = 2\n    return x\n"
        sc_case = inspect_single_unit_scope(
            {
                "file": "m.py",
                "kind": "clause_branch",
                "start": 3,
                "end": 4,
                "start_col": 999,
                "source_code": "case 1:\n    x = 2\n",
            },
            tree=ast.parse(case_src),
            allow_disk_read=False,
        )
        assert "invalid_unit_columns" in sc_case["control_flow_hazards"]

    if sys.version_info >= (3, 12):
        tp_src = "def outer(Base):\n    id = Base\n    def inner[T: id](x: T) -> T:\n        return x\n    return inner\n"
        sc_tp = inspect_single_unit_scope(
            {"file": "m.py", "kind": "closure", "start": 3, "end": 4, "source_text": tp_src}
        )
        assert "type_param_closure_capture" in sc_tp["control_flow_hazards"]


def test_class_del_except_pep3110_multiline_comment_and_symmetric_input_immutability() -> None:
    """Verifies class-body del isolation, PEP 3110 except cleanup, trailing-comment lambda parsing, and list copy safety."""
    # 1. Class-body del x removes class binding without erasing enclosing function conditional x
    cls_del_src = (
        "def outer(flag, flag2):\n"
        "    if flag2:\n"
        "        x = 1\n"
        "    class C:\n"
        "        x = 2\n"
        "        del x\n"
        "        if flag:\n"
        "            x = 3\n"
        "            y = 0\n"
        "        else:\n"
        "            y = x + 1\n"
        "    return C.y\n"
    )
    sc_del = inspect_single_unit_scope(
        {"file": "m.py", "kind": "subroutine", "start": 7, "end": 11, "source_text": cls_del_src}
    )
    assert sc_del["is_control_flow_safe"] is False
    assert "conditional_live_in" in sc_del["closure_hazard_reasons"]

    # Negative control: without an outer x binding, class-body del x leaves no conditional live-in
    cls_del_neg_src = (
        "def outer(flag):\n"
        "    class C:\n"
        "        x = 2\n"
        "        del x\n"
        "        if flag:\n"
        "            x = 3\n"
        "            y = 0\n"
        "        else:\n"
        "            y = x + 1\n"
        "    return C.y\n"
    )
    sc_del_neg = inspect_single_unit_scope(
        {"file": "m.py", "kind": "subroutine", "start": 5, "end": 9, "source_text": cls_del_neg_src}
    )
    assert sc_del_neg["is_control_flow_safe"] is True
    assert "conditional_live_in" not in sc_del_neg["closure_hazard_reasons"]

    # 2. Trailing comment on multiline lambda closure still parses cleanly with parenthesized newline
    lam_src = (
        "def outer():\n"
        "    a = 1\n"
        "    fn = (\n"
        "        lambda x:\n"
        "        x + a  # capture a\n"
        "    )\n"
        "    a = 2\n"
        "    return fn\n"
    )
    sc_lam = inspect_single_unit_scope(
        {
            "file": "m.py",
            "kind": "closure",
            "start": 4,
            "end": 5,
            "source_text": lam_src,
            "source_code": "lambda x:\n    x + a  # capture a",
        }
    )
    assert "a" in sc_lam["free_vars"]
    assert sc_lam["is_control_flow_safe"] is False

    # 3. analyze_unit_variable_scope does not mutate caller's scope1['inputs']
    u1 = {"file": "a.py", "kind": "function", "name": "f", "start": 1, "end": 2, "source_text": "def f(a, self):\n    return a - self\n"}
    u2 = {"file": "b.py", "kind": "function", "name": "g", "start": 1, "end": 2, "source_text": "def g(self, b):\n    return self - b\n"}
    s1 = inspect_single_unit_scope(u1)
    s2 = inspect_single_unit_scope(u2)
    before_inputs = list(s1["inputs"])
    analyze_unit_variable_scope(u1, u2, scope1=s1, scope2=s2)
    assert s1["inputs"] == before_inputs

    # 4. PEP 3110 except handler target is deleted from class frame on block exit
    pep3110_src = (
        "def outer(x):\n"
        "    class C:\n"
        "        try:\n"
        "            raise ValueError()\n"
        "        except ValueError as x:\n"
        "            pass\n"
        "        y = x\n"
        "    return C\n"
    )
    sc_exc = inspect_single_unit_scope(
        {"file": "m.py", "kind": "subroutine", "start": 2, "end": 7, "source_text": pep3110_src}
    )
    assert "x" in sc_exc["free_vars"] and "x" in sc_exc["inputs"]


def test_class_body_conditional_nested_header_walrus_marks_conditional_live_in() -> None:
    """Verifies walrus bindings in conditional class-body method defaults trigger conditional_live_in."""
    cls_walrus_src = (
        "def make_cls(flag):\n"
        "    class C:\n"
        "        if flag:\n"
        "            def f(self, x=(v := 1)):\n"
        "                return x\n"
        "        if flag:\n"
        "            v = 2\n"
        "        res = v\n"
        "    return C\n"
    )
    sc = inspect_single_unit_scope(
        {"file": "m.py", "kind": "compound_block", "start": 6, "end": 8, "source_text": cls_walrus_src}
    )
    assert sc["is_control_flow_safe"] is False
    assert "conditional_live_in" in sc["closure_hazard_reasons"]

    # Negative control: without header walrus binding v, no conditional_live_in hazard is raised
    no_walrus_src = (
        "def make_cls(flag):\n"
        "    class C:\n"
        "        if flag:\n"
        "            def f(self, x=1):\n"
        "                return x\n"
        "        if flag:\n"
        "            v = 2\n"
        "        res = v\n"
        "    return C\n"
    )
    sc_no_walrus = inspect_single_unit_scope(
        {"file": "m.py", "kind": "compound_block", "start": 6, "end": 8, "source_text": no_walrus_src}
    )
    assert "conditional_live_in" not in sc_no_walrus["closure_hazard_reasons"]


def test_future_annotations_and_class_comprehension_outer_iter_walrus(tmp_path: Path) -> None:
    """Verifies postponed annotations skip nested runtime loads and class-body comp outer-iter walrus flags conditional_live_in."""
    # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.fixer import generate_refactoring_patch

    # 1. Under `from __future__ import annotations`, TYPE_CHECKING-only nested annotations are not runtime inputs
    future_src = (
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n"
        "    from decimal import Decimal\n\n"
        "def compute_a(items):\n"
        "    def transform(x: Decimal) -> Decimal:\n"
        "        return x * 2\n"
        "    return [transform(i) for i in items]\n\n"
        "def compute_b(items):\n"
        "    def transform(x: Decimal) -> Decimal:\n"
        "        return x * 2\n"
        "    return [transform(i) for i in items]\n"
    )
    mod_file = tmp_path / "future_mod.py"
    mod_file.write_text(future_src, encoding="utf-8")
    u1 = {"file": str(mod_file), "name": "compute_a", "kind": "function", "start": 7, "end": 10}
    u2 = {"file": str(mod_file), "name": "compute_b", "kind": "function", "start": 12, "end": 15}
    s1 = inspect_single_unit_scope(u1)
    assert "Decimal" not in s1["inputs"]
    patch = generate_refactoring_patch([(1.0, u1, u2)], repo_root=str(tmp_path), replace_clones=True)
    assert "_shared_compute_a_compute_b(items, Decimal)" not in patch

    # Negative control: without `from __future__ import annotations`, nested annotations ARE evaluated at runtime
    eager_src = (
        "def compute_a(items):\n"
        "    def transform(x: Decimal) -> Decimal:\n"
        "        return x * 2\n"
        "    return [transform(i) for i in items]\n"
    )
    s_eager = inspect_single_unit_scope(
        {"file": "eager.py", "name": "compute_a", "kind": "function", "start": 1, "end": 4, "source_text": eager_src}
    )
    assert "Decimal" in s_eager["inputs"]

    # 2. Class-body conditional comprehension outermost iterable walrus marks conditional_live_in
    cls_comp_src = (
        "class C:\n"
        "    if cond:\n"
        "        xs = [i for i in (seq := [1, 2, 3])]\n"
        "    if flag:\n"
        "        seq = [4]\n"
        "    y = seq\n"
    )
    sc_comp = inspect_single_unit_scope(
        {"file": "c.py", "kind": "subroutine", "start": 4, "end": 6, "source_text": cls_comp_src}
    )
    assert sc_comp["is_control_flow_safe"] is False
    assert "conditional_live_in" in sc_comp["closure_hazard_reasons"]

    # Negative control: comprehension without outer-iter walrus does not pre-bind seq
    cls_comp_no_walrus = (
        "class C:\n"
        "    if cond:\n"
        "        xs = [i for i in [1, 2, 3]]\n"
        "    if flag:\n"
        "        seq = [4]\n"
        "    y = seq\n"
    )
    sc_no_walrus = inspect_single_unit_scope(
        {"file": "c2.py", "kind": "subroutine", "start": 4, "end": 6, "source_text": cls_comp_no_walrus}
    )
    assert "conditional_live_in" not in sc_no_walrus["closure_hazard_reasons"]


def test_custom_receiver_access_mangled_annotations_and_pep695_lexical_declarations() -> None:
    """Verifies custom non-attribute receivers, mangled annotations/type_params, and PEP 695 global vs nonlocal rules."""
    # pylint: disable=import-outside-toplevel,protected-access
    import sys
    from pydoppelgangerhunt.fixer._df_span_index import _walk_invalid_lexical_scope_declarations
    from pydoppelgangerhunt.fixer.binding import _populate_unit_receiver_metadata
    from pydoppelgangerhunt.fixer.synthesis import synthesize_shared_helper_code

    # 1. Custom receiver loaded without attribute access stays in has_receiver_access and helper signature
    src_rec = (
        "me = 'GLOBAL'\n"
        "class A:\n"
        "    def f(me, x):\n"
        "        return repr(me) + str(x)\n"
        "class B:\n"
        "    def g(obj, x):\n"
        "        return repr(obj) + str(x)\n"
    )
    u1 = {"file": "m.py", "name": "A.f", "kind": "method", "start": 3, "end": 4, "source_text": src_rec}
    u2 = {"file": "m.py", "name": "B.g", "kind": "method", "start": 6, "end": 7, "source_text": src_rec}
    u1_pop = dict(u1)
    _populate_unit_receiver_metadata(u1_pop, source_text=src_rec)
    sc1 = inspect_single_unit_scope(u1_pop)
    assert sc1["has_receiver_access"] is True
    helper = synthesize_shared_helper_code(u1, u2)
    assert "def _shared_f_g(me:" in helper

    # 2. Class-private mangled identifiers in runtime annotations and PEP 695 bounds set has_mangled_names
    src_mangled = (
        "class C:\n"
        "    pass\n"
        "class Foo:\n"
        "    def a(self, x: C.__T):\n"
        "        y = x\n"
        "        return y\n"
    )
    sc_m = inspect_single_unit_scope(
        {"file": "m.py", "name": "Foo.a", "kind": "method", "start": 4, "end": 6, "source_text": src_mangled}
    )
    assert sc_m["has_mangled_names"] is True

    # Negative control: non-mangled annotation does not trigger has_mangled_names
    src_clean = (
        "class Foo:\n"
        "    def a(self, x: int):\n"
        "        y = x\n"
        "        return y\n"
    )
    sc_clean = inspect_single_unit_scope(
        {"file": "m.py", "name": "Foo.a", "kind": "method", "start": 2, "end": 4, "source_text": src_clean}
    )
    assert sc_clean["has_mangled_names"] is False

    # 3. PEP 695: global T in def f[T] is valid; nonlocal T targeting type params is invalid across nested scopes
    if sys.version_info >= (3, 12):
        from pydoppelgangerhunt.fixer._df_span_index import (
            _has_invalid_lexical_scope_declarations,
        )

        src_tp_mangled = (
            "from __future__ import annotations\n"
            "class C:\n"
            "    pass\n"
            "class Foo:\n"
            "    def a[T: C.__B](self, x: T) -> T:\n"
            "        y = x\n"
            "        return y\n"
        )
        sc_tpm = inspect_single_unit_scope(
            {"file": "m.py", "name": "Foo.a", "kind": "method", "start": 5, "end": 7, "source_text": src_tp_mangled}
        )
        assert sc_tpm["has_mangled_names"] is True

        src_valid = (
            "T = 0\n"
            "def f[T](a):\n"
            "    global T\n"
            "    T = a\n"
            "    x = a + 1\n"
            "    y = x * 2\n"
            "    return y\n"
        )
        sc_valid = inspect_single_unit_scope(
            {"file": "a.py", "start": 5, "end": 6, "kind": "compound_block", "file_source": src_valid}
        )
        assert "invalid_lexical_declaration" not in sc_valid["closure_hazard_reasons"]

        src_invalid = "def outer():\n    T = 1\n    class C[T]:\n        nonlocal T\n        T = 2\n"
        assert _walk_invalid_lexical_scope_declarations(
            [(ast.parse(src_invalid), frozenset(), frozenset(), True)]
        ) is True

        src_nested_inv = (
            "def outer():\n"
            "    T = 1\n"
            "    def f[T](a):\n"
            "        def inner():\n"
            "            nonlocal T\n"
            "            T = 2\n"
        )
        mod_inv = ast.parse(src_nested_inv)
        outer_fn = mod_inv.body[0]
        assert isinstance(outer_fn, ast.FunctionDef)
        f_fn = outer_fn.body[1]
        assert isinstance(f_fn, ast.FunctionDef)
        inner_fn = f_fn.body[0]
        assert isinstance(inner_fn, ast.FunctionDef)
        assert _walk_invalid_lexical_scope_declarations(
            [(mod_inv, frozenset(), frozenset(), True)]
        ) is True
        assert _has_invalid_lexical_scope_declarations(
            inner_fn.body,
            enclosing_chain=[(1, 6, outer_fn), (3, 6, f_fn), (4, 6, inner_fn)],
            mod_tree=None,
        ) is True

        # Negative controls: real parameter or local binding shadows type param T and allows nonlocal T
        for src_shadow in (
            "def outer():\n    T = 1\n    def f[T](T):\n        def inner():\n            nonlocal T\n            T = 2\n",
            "def outer():\n    T = 1\n    def f[T](a):\n        T = 9\n        def inner():\n            nonlocal T\n            T = 2\n",
        ):
            assert _walk_invalid_lexical_scope_declarations(
                [(ast.parse(src_shadow), frozenset(), frozenset(), True)]
            ) is False
