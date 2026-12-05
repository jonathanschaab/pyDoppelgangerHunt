"""Tests for closure-cell carriers, scope modes, UTF-8 slicing, and span indexing."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Optional

import pytest

from pydoppelgangerhunt.fixer import (
    analyze_unit_variable_scope,
    clear_dataflow_cache,
    generate_refactoring_patch,
    inspect_single_unit_scope,
    resolve_clone_generator_subroutine_outputs,
    resolve_clone_pair_outputs,
    synthesize_shared_helper_code,
)


def test_builtin_call_loads_and_closure_extraction() -> None:
    """Covers built-in call load, inline closure read/mutation, and called_names_out extraction."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import _extract_expr_closure_and_load_info
    from pydoppelgangerhunt.fixer._df_scope_ctx import _FnScopeContext

    unshadowed_ctx = _FnScopeContext(
        fn_locals=frozenset(),
        parent_map={},
        shadowed_names=frozenset(),
        has_star_import=False,
    )
    len_expr = ast.parse("len(items)", mode="eval").body
    called_unshadowed: set[str] = set()
    r_len, m_len, l_len = _extract_expr_closure_and_load_info(
        [len_expr], unshadowed_ctx, called_names_out=called_unshadowed
    )
    assert r_len == set()
    assert m_len == set()
    assert l_len == {"items"}
    assert called_unshadowed == set()

    called_no_ctx: set[str] = set()
    _, _, l_no_ctx = _extract_expr_closure_and_load_info(
        [len_expr], None, called_names_out=called_no_ctx
    )
    assert l_no_ctx == {"items"}
    assert called_no_ctx == {"len"}

    nested_builtin_expr = ast.parse(
        "any((lambda: captured)() for _ in seq) or int(str(len(other)), base=init_cb())",
        mode="eval",
    ).body
    called_nested: set[str] = set()
    r_nb, m_nb, l_nb = _extract_expr_closure_and_load_info(
        [nested_builtin_expr], unshadowed_ctx, called_names_out=called_nested
    )
    assert "captured" in r_nb
    assert m_nb == set()
    assert {"seq", "other"} <= l_nb
    assert called_nested == {"init_cb"}

    shadowed_ctx = _FnScopeContext(
        fn_locals=frozenset({"len"}),
        parent_map={},
        shadowed_names=frozenset({"len"}),
        has_star_import=False,
    )
    called_shadowed: set[str] = set()
    _, _, l_shad = _extract_expr_closure_and_load_info(
        [len_expr], shadowed_ctx, called_names_out=called_shadowed
    )
    assert l_shad == {"items"}
    assert called_shadowed == {"len"}


def test_rebound_target_names_vs_mutated_attribute_and_subscript_targets() -> None:
    """Covers rebound target names vs mutated attribute/subscript target names and alias edges."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _extract_closure_carrier_mutation_targets_and_values,
        _extract_closure_carrier_targets_and_values,
    )
    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _extract_mutated_target_names,
        _extract_root_target_names,
    )
    from pydoppelgangerhunt.fixer._df_cell_traversal import (
        _analyze_enclosing_fn_cells,
    )

    stmt_rebind = ast.parse("cb = make_callback()\n").body[0]
    stmt_destruct = ast.parse("first, (second, *rest) = make_callbacks()\n").body[0]
    stmt_attr = ast.parse("obj.callback = make_callback()\n").body[0]
    stmt_sub = ast.parse("mapping[key] = make_callback()\n").body[0]
    stmt_mixed = ast.parse("bound_var, obj.callback = f1, f2\n").body[0]
    assert isinstance(stmt_rebind, ast.Assign)
    assert isinstance(stmt_destruct, ast.Assign)
    assert isinstance(stmt_attr, ast.Assign)
    assert isinstance(stmt_sub, ast.Assign)
    assert isinstance(stmt_mixed, ast.Assign)

    assert _extract_root_target_names(stmt_rebind.targets[0]) == {"cb"}
    assert _extract_mutated_target_names(stmt_rebind.targets[0]) == set()
    assert _extract_root_target_names(stmt_destruct.targets[0]) == {
        "first",
        "second",
        "rest",
    }
    assert _extract_mutated_target_names(stmt_destruct.targets[0]) == set()
    assert _extract_root_target_names(stmt_attr.targets[0]) == set()
    assert _extract_mutated_target_names(stmt_attr.targets[0]) == {"obj"}
    assert _extract_root_target_names(stmt_sub.targets[0]) == set()
    assert _extract_mutated_target_names(stmt_sub.targets[0]) == {"mapping"}
    assert _extract_root_target_names(stmt_mixed.targets[0]) == {"bound_var"}
    assert _extract_mutated_target_names(stmt_mixed.targets[0]) == {"obj"}

    assert _extract_closure_carrier_targets_and_values(stmt_attr) is None
    assert _extract_closure_carrier_targets_and_values(stmt_sub) is None
    attr_mut_carrier = _extract_closure_carrier_mutation_targets_and_values(stmt_attr)
    sub_mut_carrier = _extract_closure_carrier_mutation_targets_and_values(stmt_sub)
    assert attr_mut_carrier is not None and attr_mut_carrier[0] == {"obj"}
    assert sub_mut_carrier is not None and sub_mut_carrier[0] == {"mapping"}

    alias_src = (
        "def outer(obj, mapping, key, source_cb):\n"
        "    obj.callback = source_cb\n"
        "    mapping[key] = source_cb\n"
        "    direct_alias = source_cb\n"
        "    left_a, *right_b = source_cb, source_cb\n"
        "    return direct_alias, left_a, right_b\n"
    )
    alias_tree = ast.parse(alias_src)
    alias_info = _analyze_enclosing_fn_cells(
        alias_tree.body[0], (6, 6, None, None), mod_tree=alias_tree
    )
    alias_dict = dict(alias_info.alias_edges)
    assert "obj" not in alias_dict
    assert "mapping" not in alias_dict
    assert alias_dict.get("direct_alias") == frozenset({"source_cb"})
    assert alias_dict.get("left_a") == frozenset({"source_cb"})
    assert alias_dict.get("right_b") == frozenset({"source_cb"})


def test_rebind_captured_cell_vs_mutate_referenced_object_hazard() -> None:
    """Verifies rebinding a captured cell raises severed_closure_cell while mutating the referenced object is safe."""
    src_rebind_captured = (
        "def outer(items):\n"
        "    value = 1\n"
        "    cbs = []\n"
        "    for x in items:\n"
        "        cbs.append(lambda x=x: x + value)\n"
        "    value = 2\n"
        "    return cbs\n"
    )
    sc_rebind = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 5,
            "kind": "compound_block",
            "source_text": src_rebind_captured,
            "source_code": "for x in items:\n    cbs.append(lambda x=x: x + value)\n",
        }
    )
    assert "severed_closure_cell" in sc_rebind["control_flow_hazards"]

    src_mutate_captured_obj = (
        "def outer(items):\n"
        "    value = []\n"
        "    cbs = []\n"
        "    for x in items:\n"
        "        cbs.append(lambda x=x: len(value) + x)\n"
        "    value.append(2)\n"
        "    return cbs\n"
    )
    sc_mutate_obj = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 5,
            "kind": "compound_block",
            "source_text": src_mutate_captured_obj,
            "source_code": "for x in items:\n    cbs.append(lambda x=x: len(value) + x)\n",
        }
    )
    assert "severed_closure_cell" not in sc_mutate_obj["control_flow_hazards"]
    assert sc_mutate_obj["is_control_flow_safe"] is True


def test_session_cache_and_defensive_copy_immutability() -> None:
    """Verifies defensive copy immutability and session-scoped cache cleanup."""
    from pydoppelgangerhunt.fixer._df_cache import (
        _SessionBucket,
        analysis_session,
    )
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _extract_fn_outer_carrier_targets,
        _extract_fn_returned_closure_refs,
    )
    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _extract_cached_scope_free_reads,
        _extract_closure_nonlocal_mutations_and_deletions,
    )

    cache_tree = ast.parse(
        "def outer(x):\n"
        "    def inner():\n"
        "        nonlocal x\n"
        "        x += 1\n"
        "        return x\n"
        "    return inner\n"
    )
    outer_node = cache_tree.body[0]
    assert isinstance(outer_node, ast.FunctionDef)
    inner_node = outer_node.body[0]
    assert isinstance(inner_node, ast.FunctionDef)

    with analysis_session() as sess:
        mut_s, del_s = _extract_closure_nonlocal_mutations_and_deletions(inner_node)
        mut_s.add("corrupted")
        del_s.add("corrupted")
        mut_s2, del_s2 = _extract_closure_nonlocal_mutations_and_deletions(inner_node)
        assert "corrupted" not in mut_s2
        assert "corrupted" not in del_s2

        free_s = _extract_cached_scope_free_reads(inner_node)
        free_s.add("corrupted")
        assert "corrupted" not in _extract_cached_scope_free_reads(inner_node)

        ret_l, ret_c = _extract_fn_returned_closure_refs(outer_node)
        ret_l.add("corrupted")
        ret_c.add("corrupted")
        ret_l2, ret_c2 = _extract_fn_returned_closure_refs(outer_node)
        assert "corrupted" not in ret_l2
        assert "corrupted" not in ret_c2

        carriers_s = _extract_fn_outer_carrier_targets(outer_node)
        carriers_s.add("corrupted")
        assert "corrupted" not in _extract_fn_outer_carrier_targets(outer_node)

        assert sess.get_bucket(_SessionBucket.CELL_INFO)
        sess.clear()
        assert not sess.buckets


def test_unit_column_bounds_resolution_and_lexical_scope_barriers() -> None:
    """Covers column bounds resolution on multi-statement lines and PEP 3104 global/nonlocal barriers."""
    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _extract_closure_nonlocal_mutations_and_deletions,
    )
    from pydoppelgangerhunt.fixer._df_span_index import (
        _find_enclosing_function_chain,
        _resolve_unit_col_bounds,
    )

    two_stmt_src = (
        "def f(xs, ys):\n"
        "    a = [x + 1 for x in xs]; b = [y + 2 for y in ys]\n"
        "    return a, b\n"
    )
    two_stmt_tree = ast.parse(two_stmt_src)
    cand_b = ast.parse("[y + 2 for y in ys]\n").body
    s_col_b, e_col_b = _resolve_unit_col_bounds(cand_b, two_stmt_tree, 2, 2, None, None)
    assert s_col_b == 33
    assert e_col_b == 52

    ambig_src = "def f(xs):\n" "    return ([x for x in xs], [x for x in xs])\n"
    ambig_tree = ast.parse(ambig_src)
    cand_ambig = ast.parse("[x for x in xs]\n").body
    s_ambig, e_ambig = _resolve_unit_col_bounds(cand_ambig, ambig_tree, 2, 2, None, None)
    assert s_ambig is None
    assert e_ambig is None

    dec_src = "@dec1(\n" "    arg1\n" ")\n" "def f(xs):\n" "    return [x for x in xs]\n"
    dec_tree = ast.parse(dec_src)
    assert _find_enclosing_function_chain(dec_tree, 2, 2) == []
    assert len(_find_enclosing_function_chain(dec_tree, 5, 5)) == 1

    invalid_lexical_src = (
        "def outer():\n"
        "    x = 1\n"
        "    def mid():\n"
        "        global x\n"
        "        x = 2\n"
        "        def inner():\n"
        "            nonlocal x\n"
        "            x = 3\n"
        "    f = lambda: x\n"
        "    return f, mid\n"
    )
    with pytest.raises(SyntaxError):
        compile(invalid_lexical_src, "<invalid_lexical>", "exec")
    global_barrier_tree = ast.parse(invalid_lexical_src)
    outer_gb = global_barrier_tree.body[0]
    assert isinstance(outer_gb, ast.FunctionDef)
    mid_gb = outer_gb.body[1]
    assert isinstance(mid_gb, ast.FunctionDef)
    clear_dataflow_cache()
    mid_muts, _ = _extract_closure_nonlocal_mutations_and_deletions(mid_gb)
    assert "x" in mid_muts
    sc_invalid_lex = inspect_single_unit_scope(
        {
            "start": 9,
            "end": 9,
            "kind": "closure",
            "source_text": invalid_lexical_src,
            "source_code": "f = lambda: x\n",
        },
        tree=global_barrier_tree,
    )
    assert "severed_closure_cell" in sc_invalid_lex["control_flow_hazards"]
    assert sc_invalid_lex["is_control_flow_safe"] is False


def test_utf8_byte_offsets_and_closure_strictness_mode_transitions() -> None:
    """Covers UTF-8 byte offsets with CRLF and closure-strictness mode transitions."""
    from pydoppelgangerhunt.fixer.scope import (
        ensure_unit_scope_closure_mode,
        scope_matches_closure_mode,
    )
    from pydoppelgangerhunt.fixer.source import (
        _slice_unit_token_lines,
        _slice_utf8_line,
    )

    line_accent = '    result = "é" + value\r\n'
    line_cjk = '    result = "界" + value\r\n'
    tree_accent = ast.parse(line_accent.strip())
    rhs_accent = tree_accent.body[0].value  # type: ignore[attr-defined]
    tree_cjk = ast.parse(line_cjk.strip())
    rhs_cjk = tree_cjk.body[0].value  # type: ignore[attr-defined]
    assert (
        _slice_utf8_line(
            line_accent,
            4 + rhs_accent.col_offset,
            4 + rhs_accent.end_col_offset,
        )
        == '"é" + value'
    )
    assert (
        _slice_utf8_line(
            line_cjk,
            4 + rhs_cjk.col_offset,
            4 + rhs_cjk.end_col_offset,
        )
        == '"界" + value'
    )
    multiline_utf8 = [
        'prefix = "é界" + (\r\n',
        "    value_a + value_b\r\n",
        ') + "é界"\r\n',
    ]
    start_b = len('prefix = "é界" + '.encode("utf-8"))
    end_b = len(")".encode("utf-8"))
    sliced_multi = _slice_unit_token_lines(
        {"kind": "complex_expr", "start_col": start_b, "end_col": end_b},
        multiline_utf8,
    )
    assert sliced_multi == ["(\r\n", "    value_a + value_b\r\n", ")"]

    lenient_src = (
        "def outer(items):\n"
        "    cbs = [lambda: acc]\n"
        "    for x in items:\n"
        "        acc = x * 2\n"
        "    return items\n"
    )
    unit_base = {
        "start": 3,
        "end": 4,
        "kind": "compound_block",
        "source_text": lenient_src,
        "source_code": "for x in items:\n    acc = x * 2\n",
    }
    sc_strict = ensure_unit_scope_closure_mode(
        unit_base,
        None,
        "strict",
        source_text=lenient_src,
    )
    assert scope_matches_closure_mode(sc_strict, "strict") is True
    assert scope_matches_closure_mode(sc_strict, "lenient") is False
    assert "severed_closure_cell" in sc_strict["control_flow_hazards"]

    sc_lenient = ensure_unit_scope_closure_mode(
        unit_base,
        sc_strict,
        "lenient",
        source_text=lenient_src,
    )
    assert scope_matches_closure_mode(sc_lenient, "lenient") is True
    assert "severed_closure_cell" not in sc_lenient["control_flow_hazards"]

    sc_back_to_strict = ensure_unit_scope_closure_mode(
        unit_base,
        sc_lenient,
        "strict",
        source_text=lenient_src,
    )
    assert scope_matches_closure_mode(sc_back_to_strict, "strict") is True
    assert "severed_closure_cell" in sc_back_to_strict["control_flow_hazards"]


def test_returned_closure_hazard_and_captured_mutable_differential_execution(
    tmp_path: Path,
) -> None:
    """Verifies returned closure hazards are rejected even in lenient mode and safe mutable capture executes identically."""
    import subprocess

    ret_hazard_src = (
        "def outer1(items):\n"
        "    cbs = [lambda: acc]\n"
        "    for x in items:\n"
        "        acc = x * 2\n"
        "        acc += 1\n"
        "    return cbs\n\n"
        "def outer2(items):\n"
        "    cbs = [lambda: acc]\n"
        "    for x in items:\n"
        "        acc = x * 2\n"
        "        acc += 1\n"
        "    return cbs\n"
    )
    ret_file = tmp_path / "ret_hazard.py"
    ret_file.write_text(ret_hazard_src, encoding="utf-8")
    u1_ret = {
        "file": str(ret_file),
        "start": 3,
        "end": 5,
        "kind": "compound_block",
        "source_text": ret_hazard_src,
        "source_code": "for x in items:\n    acc = x * 2\n    acc += 1\n",
        "closure_strictness": "lenient",
    }
    u2_ret = {
        "file": str(ret_file),
        "start": 10,
        "end": 12,
        "kind": "compound_block",
        "source_text": ret_hazard_src,
        "source_code": "for x in items:\n    acc = x * 2\n    acc += 1\n",
        "closure_strictness": "lenient",
    }
    sc_u1_ret = inspect_single_unit_scope(u1_ret, repo_root=str(tmp_path))
    sc_u2_ret = inspect_single_unit_scope(u2_ret, repo_root=str(tmp_path))
    assert resolve_clone_pair_outputs(u1_ret, u2_ret, sc_u1_ret, sc_u2_ret) is None
    assert resolve_clone_generator_subroutine_outputs(u1_ret, u2_ret, sc_u1_ret, sc_u2_ret) is None
    patch_res = generate_refactoring_patch(
        [(1.0, u1_ret, u2_ret)], repo_root=str(tmp_path), replace_clones=True
    )
    assert patch_res == ""

    safe_mut_src = (
        "def run_first(items):\n"
        "    history = []\n"
        "    snap = lambda: list(history)\n"
        "    before = snap()\n"
        "    for x in items:\n"
        "        if x > 0:\n"
        "            history.append(x * 3)\n"
        "    after = snap()\n"
        "    return before, after, snap\n\n"
        "def run_second(items):\n"
        "    history = []\n"
        "    snap = lambda: list(history)\n"
        "    before = snap()\n"
        "    for x in items:\n"
        "        if x > 0:\n"
        "            history.append(x * 3)\n"
        "    after = snap()\n"
        "    return before, after, snap\n"
    )
    safe_file = tmp_path / "safe_mut.py"
    safe_file.write_text(safe_mut_src, encoding="utf-8")
    u1_safe = {
        "file": str(safe_file),
        "start": 5,
        "end": 7,
        "kind": "compound_block",
        "source_text": safe_mut_src,
        "source_code": "for x in items:\n    if x > 0:\n        history.append(x * 3)\n",
    }
    u2_safe = {
        "file": str(safe_file),
        "start": 15,
        "end": 17,
        "kind": "compound_block",
        "source_text": safe_mut_src,
        "source_code": "for x in items:\n    if x > 0:\n        history.append(x * 3)\n",
    }
    safe_patch = generate_refactoring_patch(
        [(1.0, u1_safe, u2_safe)], repo_root=str(tmp_path), replace_clones=True
    )
    assert safe_patch != ""
    import shutil  # pylint: disable=import-outside-toplevel

    if shutil.which("git") is None:
        pytest.skip("git executable is required for patch application")
    subprocess.run(
        ["git", "init", "-q"],
        cwd=str(tmp_path),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "apply", "--whitespace=nowarn"],
        input=safe_patch,
        text=True,
        cwd=str(tmp_path),
        check=True,
        capture_output=True,
    )
    patched_src = safe_file.read_text(encoding="utf-8")
    ns_orig: dict[str, Any] = {}
    ns_ref: dict[str, Any] = {}
    exec(  # pylint: disable=exec-used
        compile(safe_mut_src, "<orig>", "exec"), ns_orig
    )  # nosec B102
    exec(compile(patched_src, "<ref>", "exec"), ns_ref)  # pylint: disable=exec-used  # nosec B102
    b_o, a_o, snap_o = ns_orig["run_first"]([-1, 2, 4])
    b_r, a_r, snap_r = ns_ref["run_first"]([-1, 2, 4])
    assert (b_o, a_o, snap_o(), snap_o()) == (b_r, a_r, snap_r(), snap_r())
    assert a_r == [6, 12]


@pytest.mark.parametrize(
    "u_start_col,u_end_col,expected_in_bounds",
    [
        (None, None, [True, True, True]),
        (4, 9, [True, False, False]),
        (11, 20, [False, True, False]),
        (22, 31, [False, False, True]),
    ],
)
def test_is_ast_node_within_unit_bounds_and_visitors_column_filtering(
    u_start_col: Optional[int],
    u_end_col: Optional[int],
    expected_in_bounds: list[bool],
) -> None:
    """Verifies _is_ast_node_within_unit_bounds column bounds across parametrized ranges."""
    from pydoppelgangerhunt.fixer._df_visitors import (
        _is_ast_node_within_unit_bounds,
    )

    src = "def f(a, b, c):\n    x = a; y = x + b; z = y + c\n"
    fn_node = ast.parse(src).body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    stmts = fn_node.body
    assert len(stmts) == 3

    actual = [
        _is_ast_node_within_unit_bounds(s, 2, 2, u_end_col=u_end_col, u_start_col=u_start_col)
        for s in stmts
    ]
    assert actual == expected_in_bounds
    assert _is_ast_node_within_unit_bounds(stmts[0], 2, 2) is True


def test_unit_live_in_and_downstream_read_visitors_column_filtering() -> None:
    """Verifies _UnitLiveInVisitor and _DownstreamReadVisitor column filtering on multi-statement lines."""
    from pydoppelgangerhunt.fixer._df_visitors import (
        _DownstreamReadVisitor,
        _UnitLiveInVisitor,
    )

    src = "def f(a, b, c):\n    x = a; y = x + b; z = y + c\n"
    fn_node = ast.parse(src).body[0]
    assert isinstance(fn_node, ast.FunctionDef)
    stmts = fn_node.body
    s_mid = stmts[1]
    mid_start = s_mid.col_offset
    mid_end = s_mid.end_col_offset
    live_in_vis = _UnitLiveInVisitor(
        2, 2, u_end_col=mid_end, u_start_col=mid_start, scope_node=fn_node
    )
    live_in_vis.visit(fn_node)
    assert live_in_vis.live_ins == {"x", "b"}

    ds_vis = _DownstreamReadVisitor(2, 2, u_end_col=mid_end, u_start_col=mid_start)
    for s in stmts:
        ds_vis.visit(s)
    assert "y" in ds_vis.loaded
    assert "c" in ds_vis.loaded
    assert "a" not in ds_vis.loaded


def test_scope_preservation_carrier_shadowing_and_concurrency() -> None:
    """Covers hand-built scope preservation, returned closure shadowing, escaped defs, and cache concurrency."""
    import threading
    from types import MappingProxyType

    from pydoppelgangerhunt.fixer._df_cache import analysis_session
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _collect_escaped_intra_unit_defs,
        _extract_fn_outer_carrier_targets,
        _extract_fn_returned_closure_refs,
    )
    from pydoppelgangerhunt.fixer._df_scope_ctx import _get_fn_scope_context
    from pydoppelgangerhunt.fixer._df_cell_traversal import (
        _analyze_enclosing_fn_cells,
        _build_enclosing_chain_cell_infos,
    )
    from pydoppelgangerhunt.fixer.scope import (
        _unit_cols,
        ensure_unit_scope_closure_mode,
    )

    # 1. Hand-built scopes and pathological_ast fallback scopes are preserved by ensure_unit_scope_closure_mode
    hand_built: dict[str, Any] = {
        "inputs": ["custom_in"],
        "outputs": ["custom_out"],
        "stores": ["custom_out"],
        "free_vars": ["custom_in"],
        "nonlocals": [],
        "globals": [],
        "attrs_read": [],
        "attrs_written": [],
        "param_details": [],
        "return_type": None,
        "control_flow_hazards": [],
        "is_control_flow_safe": True,
        "has_yield": False,
        "has_return": False,
        "local_imports": [],
        "yield_expr_names": [],
    }
    marked_hand_built = {
        **hand_built,
        "closure_strictness": "lenient",
        "scope_schema_version": 2,
    }
    assert (
        ensure_unit_scope_closure_mode({"start": 1, "end": 1}, marked_hand_built, "lenient")
        is marked_hand_built
    )
    marked_strict_hand_built = {
        **hand_built,
        "closure_strictness": "strict",
        "scope_schema_version": 2,
    }
    assert (
        ensure_unit_scope_closure_mode({"start": 1, "end": 1}, marked_strict_hand_built, "strict")
        is marked_strict_hand_built
    )
    unmarked_fallback = ensure_unit_scope_closure_mode({"start": 1, "end": 1}, hand_built, "lenient")
    assert unmarked_fallback["is_control_flow_safe"] is False
    assert "severed_closure_cell" in unmarked_fallback["control_flow_hazards"]
    assert "unavailable_source_for_closure_mode" in unmarked_fallback["closure_hazard_reasons"]
    pathological_scope: dict[str, Any] = {
        **hand_built,
        "closure_strictness": "strict",
        "scope_schema_version": 2,
        "control_flow_hazards": ["pathological_ast"],
        "is_control_flow_safe": False,
    }
    assert (
        ensure_unit_scope_closure_mode({"start": 1, "end": 1}, pathological_scope, "lenient")
        is pathological_scope
    )
    combined_scope = analyze_unit_variable_scope(
        {"start": 1, "end": 1, "closure_strictness": "lenient"},
        {"start": 2, "end": 2, "closure_strictness": "strict"},
        scope1={**hand_built, "closure_strictness": "lenient"},
        scope2={**hand_built, "closure_strictness": "strict"},
    )
    assert combined_scope["closure_strictness"] == "strict"

    # 2. _FnScopeContext.parent_map is wrapped in immutable MappingProxyType
    ctx_tree = ast.parse("def f(x):\n    return x + 1\n")
    fn_ctx = _get_fn_scope_context(ctx_tree.body[0], mod_tree=ctx_tree)
    assert isinstance(fn_ctx.parent_map, MappingProxyType)
    with pytest.raises(TypeError):
        fn_ctx.parent_map[ctx_tree] = ctx_tree  # type: ignore[index]

    # 3. _extract_fn_returned_closure_refs respects local parameter shadowing built-in `len`
    shad_ret_tree = ast.parse(
        "def outer(cb):\n" "    def helper(len):\n" "        return len(cb)\n" "    return helper\n"
    )
    outer_fn = shad_ret_tree.body[0]
    assert isinstance(outer_fn, ast.FunctionDef)
    helper_fn = outer_fn.body[0]
    assert isinstance(helper_fn, ast.FunctionDef)
    outer_ctx = _get_fn_scope_context(outer_fn, mod_tree=shad_ret_tree)
    ret_loads, _ = _extract_fn_returned_closure_refs(helper_fn, outer_ctx)
    assert "cb" in ret_loads

    # 4. _collect_escaped_intra_unit_defs: sibling nonlocal rebind order-independence and global nested defs
    order_a = ast.parse(
        "def target():\n"
        "    return 1\n"
        "def caller():\n"
        "    return target()\n"
        "def rebinder():\n"
        "    nonlocal target\n"
        "    def target():\n"
        "        return 2\n"
        "    return target\n"
        "caller()\n"
        "rebinder()\n"
    ).body
    order_b = ast.parse(
        "def target():\n"
        "    return 1\n"
        "def rebinder():\n"
        "    nonlocal target\n"
        "    def target():\n"
        "        return 2\n"
        "    return target\n"
        "def caller():\n"
        "    return target()\n"
        "caller()\n"
        "rebinder()\n"
    ).body
    names_a, ids_a = _collect_escaped_intra_unit_defs(order_a, frozenset())
    names_b, ids_b = _collect_escaped_intra_unit_defs(order_b, frozenset())
    assert names_a == names_b
    assert "target" in names_a
    assert len(ids_a) == len(ids_b) == 2

    global_def_stmts = ast.parse(
        "def builder():\n"
        "    global exported_fn\n"
        "    def exported_fn():\n"
        "        return 42\n"
        "builder()\n"
    ).body
    g_names, g_ids = _collect_escaped_intra_unit_defs(global_def_stmts, frozenset())
    assert "exported_fn" in g_names
    assert len(g_ids) == 1

    # 5. _extract_fn_outer_carrier_targets: class body attribute vs nonlocal & lambda walrus local
    cls_carrier_tree = ast.parse(
        "def outer():\n"
        "    slot = None\n"
        "    lam_slot = None\n"
        "    def worker(y):\n"
        "        nonlocal slot, lam_slot\n"
        "        class LocalAttrOnly:\n"
        "            slot = lambda: y\n"
        "        f = lambda: (lam_slot := (lambda: y))\n"
        "        return LocalAttrOnly, f\n"
    )
    worker_fn = cls_carrier_tree.body[0].body[2]  # type: ignore[attr-defined]
    assert isinstance(worker_fn, ast.FunctionDef)
    assert _extract_fn_outer_carrier_targets(worker_fn) == set()

    cls_nl_tree = ast.parse(
        "def outer():\n"
        "    slot = None\n"
        "    def worker(y):\n"
        "        nonlocal slot\n"
        "        class WithMethodNonlocal:\n"
        "            def set_slot(self):\n"
        "                nonlocal slot\n"
        "                slot = lambda: y\n"
        "        return WithMethodNonlocal\n"
    )
    worker_nl_fn = cls_nl_tree.body[0].body[1]  # type: ignore[attr-defined]
    assert isinstance(worker_nl_fn, ast.FunctionDef)
    assert _extract_fn_outer_carrier_targets(worker_nl_fn) == {"slot"}

    # 6. _unit_cols requires exact match when one endpoint is already provided
    line_dup = ["    x = foo(1); y = foo(1)\n"]
    s_exact, e_exact = _unit_cols({"source_code": "foo(1)", "start_col": 8}, line_dup)
    assert (s_exact, e_exact) == (8, 14)

    # 7. Multi-threaded concurrency across _analyze_enclosing_fn_cells and _build_enclosing_chain_cell_infos
    clear_dataflow_cache()
    conc_src = (
        "def outer(items):\n"
        "    scale = 2\n"
        "    class Box:\n"
        "        def compute(self, val):\n"
        "            cb = lambda x: (x + scale + val)\n"
        "            return [cb(i) for i in items]\n"
        "    for k in items:\n"
        "        tmp = k * scale\n"
        "    return Box, tmp\n"
    )
    conc_tree = ast.parse(conc_src)
    outer_c = conc_tree.body[0]
    assert isinstance(outer_c, ast.FunctionDef)
    box_c = outer_c.body[1]
    assert isinstance(box_c, ast.ClassDef)
    comp_c = box_c.body[0]
    assert isinstance(comp_c, ast.FunctionDef)
    chain = [(1, 9, outer_c), (4, 6, comp_c)]

    errors: list[BaseException] = []

    def _worker(tid: int) -> bool:
        try:
            with analysis_session():
                for _ in range(25):
                    infos = _build_enclosing_chain_cell_infos(
                        chain,
                        6,
                        6,
                        19,
                        41,
                        frozenset(),
                        mod_tree=conc_tree,
                    )
                    info_loop = _analyze_enclosing_fn_cells(
                        outer_c, (8, 8, 8, 23), mod_tree=conc_tree
                    )
                    if "scale" not in infos[0].pre_bound or "scale" not in info_loop.pre_bound:
                        return False
            return True
        except BaseException as exc:  # pylint: disable=broad-exception-caught
            errors.append(exc)
            return False

    results: list[bool] = [False] * 6
    threads = [
        threading.Thread(target=lambda idx=i: results.__setitem__(idx, _worker(idx)))
        for i in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    assert all(results)


def test_unmarked_and_mismatched_scope_recomputation_across_modes(
    tmp_path: Any,
) -> None:
    """Verifies unmarked or mismatched precomputed scopes are recomputed when closure_strictness changes."""
    from pydoppelgangerhunt.fixer.scope import (
        ensure_unit_scope_closure_mode,
        scope_matches_closure_mode,
    )

    clear_dataflow_cache()

    gen_src = (
        "def gen_a(items):\n"
        "    pre_cb = lambda: step\n"
        "    for x in items:\n"
        "        step = x + 1\n"
        "        yield step\n"
        "    return len(items)\n\n"
        "def gen_b(items):\n"
        "    pre_cb = lambda: step\n"
        "    for x in items:\n"
        "        step = x + 1\n"
        "        yield step\n"
        "    return len(items)\n"
    )
    gen_file = tmp_path / "unmarked_modes.py"
    gen_file.write_text(gen_src, encoding="utf-8")
    u_g1 = {
        "file": str(gen_file),
        "start": 3,
        "end": 5,
        "name": "gen_a:For",
        "kind": "compound_block",
        "source_text": gen_src,
        "source_code": "for x in items:\n    step = x + 1\n    yield step\n",
    }
    u_g2 = {
        "file": str(gen_file),
        "start": 10,
        "end": 12,
        "name": "gen_b:For",
        "kind": "compound_block",
        "source_text": gen_src,
        "source_code": "for x in items:\n    step = x + 1\n    yield step\n",
    }

    strict_sc1 = inspect_single_unit_scope(u_g1, repo_root=str(tmp_path))
    strict_sc2 = inspect_single_unit_scope(u_g2, repo_root=str(tmp_path))
    assert scope_matches_closure_mode(strict_sc1, "strict") is True
    assert scope_matches_closure_mode(strict_sc1, "lenient") is False

    unmarked_strict1 = dict(strict_sc1)
    unmarked_strict2 = dict(strict_sc2)
    unmarked_strict1.pop("closure_strictness", None)
    unmarked_strict2.pop("closure_strictness", None)
    assert scope_matches_closure_mode(unmarked_strict1, "strict") is False
    assert scope_matches_closure_mode(unmarked_strict1, "lenient") is False
    assert scope_matches_closure_mode({**strict_sc1, "scope_schema_version": 1}, "strict") is False
    assert scope_matches_closure_mode(strict_sc1, "pedantic") is False
    assert (
        scope_matches_closure_mode({**unmarked_strict1, "closure_strictness": None}, "strict")
        is False
    )

    recomputed_lenient = ensure_unit_scope_closure_mode(
        u_g1, unmarked_strict1, "lenient", repo_root=str(tmp_path)
    )
    assert recomputed_lenient["closure_strictness"] == "lenient"
    assert "severed_closure_cell" not in recomputed_lenient["control_flow_hazards"]
    res_gen_lenient = resolve_clone_generator_subroutine_outputs(
        u_g1,
        u_g2,
        unmarked_strict1,
        unmarked_strict2,
        repo_root=str(tmp_path),
        closure_strictness="lenient",
        return_details=True,
    )
    assert res_gen_lenient.outputs == ([], [])
    assert res_gen_lenient.skip_reason is None
    unmarked_comb_strict = analyze_unit_variable_scope(u_g1, u_g2, repo_root=str(tmp_path))
    unmarked_comb_strict.pop("closure_strictness", None)
    synth_from_unmarked_strict = synthesize_shared_helper_code(
        u_g1,
        u_g2,
        repo_root=str(tmp_path),
        scope1=unmarked_strict1,
        scope2=unmarked_strict2,
        scope=unmarked_comb_strict,
        closure_strictness="lenient",
    )
    assert "def " in synth_from_unmarked_strict

    lenient_sc1 = inspect_single_unit_scope(
        {**u_g1, "closure_strictness": "lenient"}, repo_root=str(tmp_path)
    )
    lenient_sc2 = inspect_single_unit_scope(
        {**u_g2, "closure_strictness": "lenient"}, repo_root=str(tmp_path)
    )
    recomputed_strict = ensure_unit_scope_closure_mode(
        u_g1, lenient_sc1, "strict", repo_root=str(tmp_path)
    )
    assert recomputed_strict["closure_strictness"] == "strict"
    assert "severed_closure_cell" in recomputed_strict["control_flow_hazards"]
    res_gen_strict = resolve_clone_generator_subroutine_outputs(
        u_g1,
        u_g2,
        lenient_sc1,
        lenient_sc2,
        repo_root=str(tmp_path),
        closure_strictness="strict",
        return_details=True,
    )
    assert res_gen_strict.outputs is None
    assert res_gen_strict.skip_reason == "severed closure cell"
    comb_lenient = analyze_unit_variable_scope(
        {**u_g1, "closure_strictness": "lenient"},
        {**u_g2, "closure_strictness": "lenient"},
        repo_root=str(tmp_path),
    )
    assert (
        synthesize_shared_helper_code(
            u_g1,
            u_g2,
            repo_root=str(tmp_path),
            scope1=lenient_sc1,
            scope2=lenient_sc2,
            scope=comb_lenient,
            closure_strictness="strict",
        )
        == ""
    )


def test_slice_unit_token_lines_multiline_end_col_truncation() -> None:
    """Verifies _slice_unit_token_lines truncates end_col across valid multiline bounds, fails closed without explicit_col_sliced, and handles UTF-8."""
    from pydoppelgangerhunt.fixer.source import _slice_unit_token_lines

    assert _slice_unit_token_lines(
        {"kind": "comprehension", "start_col": 24, "end_col": 5},
        ["[\n", "        x * 2 for x in items\n", "    ] + [99]\n"],
    ) is None
    assert _slice_unit_token_lines(
        {"kind": "comprehension", "start_col": 12, "end_col": 5},
        ["    result = [\n", "        x * 2 for x in items\n", "    ] + [99]\n"],
    ) == [" [\n", "        x * 2 for x in items\n", "    ]"]
    assert _slice_unit_token_lines(
        {"kind": "comprehension", "start_col": 0, "end_col": 5},
        ["\n", "        x * 2 for x in items\n", "    ] + [99]\n"],
    ) == ["\n", "        x * 2 for x in items\n", "    ]"]
    utf8_last = '    ] + "é界🚀"\n'
    assert _slice_unit_token_lines(
        {"kind": "comprehension", "start_col": 4, "end_col": 5},
        ["    [\n", "    x for x in items\n", utf8_last],
    ) == ["[\n", "    x for x in items\n", "    ]"]
    utf8_empty_slice = "é = "
    utf8_len = len(utf8_empty_slice.encode("utf-8"))
    assert _slice_unit_token_lines(
        {"kind": "complex_expr", "start_col": utf8_len, "end_col": utf8_len},
        [utf8_empty_slice],
    ) is None


def test_class_hierarchy_closure_nonlocal_mutations_and_evaluation_timing() -> None:
    """Verifies nonlocal mutation propagation through class hierarchies and comprehension/generator-expression evaluation timing."""
    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _extract_closure_nonlocal_mutations_and_deletions,
        _get_fn_scope_context,
    )
    from pydoppelgangerhunt.fixer._df_closures import _is_eagerly_consumed_genexp

    cls_prop_tree = ast.parse(
        "def outer():\n"
        "    x = 1\n"
        "    y = 2\n"
        "    z = 3\n"
        "    w = 4\n"
        "    class OuterCls:\n"
        "        x = 99\n"
        "        nonlocal z\n"
        "        z = 30\n"
        "        global g_var\n"
        "        g_var = 100\n"
        "        if True:\n"
        "            def branch_m(self):\n"
        "                nonlocal y\n"
        "                y += 1\n"
        "        class InnerCls:\n"
        "            def deep_m(self):\n"
        "                class MethodCls:\n"
        "                    def leaf(self):\n"
        "                        nonlocal x, w\n"
        "                        x += 1\n"
        "                        del w\n"
        "                return MethodCls\n"
    )
    outer_cls_node = cls_prop_tree.body[0].body[4]  # type: ignore[attr-defined]
    muts_cls, dels_cls = _extract_closure_nonlocal_mutations_and_deletions(outer_cls_node)
    assert muts_cls == {"x", "y", "z", "w"}
    assert dels_cls == {"w"}
    assert "g_var" not in muts_cls

    cls_shadow_only = ast.parse(
        "def outer():\n"
        "    x = 1\n"
        "    class ShadowOnly:\n"
        "        x = 2\n"
        "        def read_attr(self):\n"
        "            return self.x\n"
    )
    assert _extract_closure_nonlocal_mutations_and_deletions(
        cls_shadow_only.body[0].body[1]  # type: ignore[attr-defined]
    ) == (set(), set())

    lazy_walrus_src = (
        "def f1(items):\n"
        "    x = 0\n"
        "    gen = ((x := x + item) for item in items)\n"
        "    x = 100\n"
        "    return list(gen)\n"
    )
    sc_lazy_walrus = inspect_single_unit_scope(
        {
            "start": 3,
            "end": 3,
            "kind": "compound_block",
            "source_text": lazy_walrus_src,
            "source_code": "gen = ((x := x + item) for item in items)\n",
        }
    )
    assert "severed_closure_cell" in sc_lazy_walrus["control_flow_hazards"]
    ns_lazy: dict[str, Any] = {}
    exec(lazy_walrus_src, ns_lazy)  # pylint: disable=exec-used
    assert ns_lazy["f1"]([1, 2, 3]) == [101, 103, 106]

    comp_target_shadow_src = (
        "def f1(items):\n"
        "    x = 0\n"
        "    for step in items:\n"
        "        x += step\n"
        "    funcs = [(lambda: x) for x in items]\n"
        "    return x, [fn() for fn in funcs]\n\n"
        "def f2(items):\n"
        "    x = 0\n"
        "    for step in items:\n"
        "        x += step\n"
        "    funcs = [(lambda: x) for x in items]\n"
        "    return x, [fn() for fn in funcs]\n"
    )
    u_cts1 = {
        "start": 2,
        "end": 4,
        "kind": "compound_block",
        "source_text": comp_target_shadow_src,
        "source_code": "x = 0\nfor step in items:\n    x += step\n",
    }
    sc_cts1 = inspect_single_unit_scope(u_cts1)
    assert "severed_closure_cell" not in sc_cts1["control_flow_hazards"]

    shadowed_sum_tree = ast.parse(
        "def outer(items, custom_sum):\n"
        "    sum = custom_sum\n"
        "    return sum(x for x in items)\n"
    )
    sum_fn_node = shadowed_sum_tree.body[0]
    sum_ctx = _get_fn_scope_context(sum_fn_node, mod_tree=shadowed_sum_tree)
    genexp_node = sum_fn_node.body[1].value.args[0]  # type: ignore[attr-defined]
    assert (
        _is_eagerly_consumed_genexp(
            genexp_node,
            sum_ctx.parent_map,
            set(sum_ctx.shadowed_names),
            sum_ctx.has_star_import,
        )
        is False
    )


def test_closure_factory_scope_precision_and_cyclic_alias_propagation() -> None:
    """Verifies _is_closure_factory_scope precision on classes/async functions and cyclic sibling-closure propagation."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _extract_fn_outer_carrier_targets,
        _is_closure_factory_scope,
        _propagate_sibling_closures,
    )
    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _SpanBounds,
        _get_fn_scope_context,
    )
    from pydoppelgangerhunt.fixer._df_cell_traversal import _analyze_enclosing_fn_cells

    factory_prec_tree = ast.parse(
        "def outer(x):\n"
        "    class PureRecord:\n"
        "        a = 1\n"
        "    class PureService:\n"
        "        def compute(self, v):\n"
        "            return v * 2\n"
        "    class CapturingCls:\n"
        "        def get(self):\n"
        "            return x\n"
        "    class MutatingCls:\n"
        "        def inc(self):\n"
        "            nonlocal x\n"
        "            x += 1\n"
        "    class FactoryCls:\n"
        "        def make(self, a):\n"
        "            return lambda: a\n"
        "    class CarrierCls:\n"
        "        def __init__(self):\n"
        "            reg.append(lambda: x)\n"
        "    async def pure_async(a, b):\n"
        "        return a + b\n"
        "    async def capturing_async():\n"
        "        return x\n"
        "    async def mutating_async():\n"
        "        nonlocal x\n"
        "        x += 1\n"
        "    async def async_gen():\n"
        "        yield 1\n"
    )
    f_prec_fn = factory_prec_tree.body[0]
    f_prec_ctx = _get_fn_scope_context(f_prec_fn, mod_tree=factory_prec_tree)
    body_nodes = {getattr(n, "name", ""): n for n in f_prec_fn.body}  # type: ignore[attr-defined]
    assert _is_closure_factory_scope(body_nodes["PureRecord"], f_prec_ctx) is False
    assert _is_closure_factory_scope(body_nodes["PureService"], f_prec_ctx) is False
    assert _is_closure_factory_scope(body_nodes["CapturingCls"], f_prec_ctx) is True
    assert _is_closure_factory_scope(body_nodes["MutatingCls"], f_prec_ctx) is True
    assert _is_closure_factory_scope(body_nodes["FactoryCls"], f_prec_ctx) is True
    assert _extract_fn_outer_carrier_targets(body_nodes["CarrierCls"], frozenset(), f_prec_ctx) == {
        "reg"
    }
    assert _is_closure_factory_scope(body_nodes["pure_async"], f_prec_ctx) is False
    assert _is_closure_factory_scope(body_nodes["capturing_async"], f_prec_ctx) is True
    assert _is_closure_factory_scope(body_nodes["mutating_async"], f_prec_ctx) is True
    assert _is_closure_factory_scope(body_nodes["async_gen"], f_prec_ctx) is True

    cyclic_closures: list[tuple[str | None, set[str], set[str]]] = [
        ("seed_cb", {"x"}, {"y"}),
    ]
    cyclic_edges: list[tuple[str, set[str]]] = [
        ("alias_a", {"seed_cb", "alias_b"}),
        ("alias_b", {"alias_a"}),
        ("alias_c", {"alias_b"}),
    ]
    post_reads_cyc: set[str] = {"alias_c"}
    prop_cyc = _propagate_sibling_closures(
        cyclic_closures, post_reads=post_reads_cyc, alias_edges=cyclic_edges
    )
    by_name = {name: (r, m) for name, r, m in prop_cyc if name is not None}
    assert by_name["alias_a"] == ({"x"}, {"y"})
    assert by_name["alias_b"] == ({"x"}, {"y"})
    assert by_name["alias_c"] == ({"x"}, {"y"})
    assert "x" in post_reads_cyc

    chain_factory_tree = ast.parse(
        "def outer(flag):\n"
        "    x = 1\n"
        "    def raw_cb():\n"
        "        return x\n"
        "    def f1():\n"
        "        return raw_cb\n"
        "    def f2():\n"
        "        return f1()\n"
        "    picked = f2() if flag else raw_cb\n"
        "    x = 2\n"
        "    return picked()\n"
    )
    cf_info_chain = _analyze_enclosing_fn_cells(
        chain_factory_tree.body[0],
        _SpanBounds(10, 10),
        unit_mutations=frozenset({"x"}),
        mod_tree=chain_factory_tree,
    )
    assert "x" in cf_info_chain.post_reads


def test_except_handler_deletion_and_concurrent_async_generator_suspension() -> None:
    """Verifies exception-handler implicit deletion and concurrent closure/suspension analysis for coroutines and generators."""
    import sys  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.fixer._df_closures import (
        _is_irrefutable_case,
        _is_irrefutable_pattern,
    )
    from pydoppelgangerhunt.fixer._df_scope_ctx import _SpanBounds
    from pydoppelgangerhunt.fixer._df_cell_traversal import _analyze_enclosing_fn_cells

    assert _is_irrefutable_pattern(None) is False
    if sys.version_info >= (3, 10):
        match_tree = ast.parse(
            "match subj:\n"
            "    case _ if cond:\n"
            "        a = 1\n"
            "    case [only]:\n"
            "        a = 2\n"
            "    case 1 | _:\n"
            "        a = 3\n"
        )
        m_cases = match_tree.body[0].cases  # type: ignore[attr-defined]
        assert _is_irrefutable_case(m_cases[0]) is False
        assert _is_irrefutable_case(m_cases[1]) is False
        assert _is_irrefutable_case(m_cases[2]) is True

    except_del_input_src = (
        "def f(err):\n"
        "    try:\n"
        "        x = err + 1\n"
        "    except Exception as err:\n"
        "        x = 0\n"
        "    return x\n"
    )
    sc_except_in = inspect_single_unit_scope(
        {
            "start": 2,
            "end": 5,
            "kind": "compound_block",
            "source_text": except_del_input_src,
            "source_code": "try:\n    x = err + 1\nexcept Exception as err:\n    x = 0\n",
        }
    )
    assert "err" in sc_except_in["inputs"]
    assert "deleted_output" in sc_except_in["control_flow_hazards"]
    assert sc_except_in["is_control_flow_safe"] is False

    try_finally_del_tree = ast.parse(
        "def outer():\n"
        "    surviving = 1\n"
        "    deleted_in_handler = 2\n"
        "    rebound_in_finally = 3\n"
        "    try:\n"
        "        risky()\n"
        "        only_in_try = 4\n"
        "        raise RuntimeError()\n"
        "    except Exception as rebound_in_finally:\n"
        "        del deleted_in_handler\n"
        "        raise\n"
        "    finally:\n"
        "        rebound_in_finally = 30\n"
        "    target = 0\n"
    )
    tf_info = _analyze_enclosing_fn_cells(
        try_finally_del_tree.body[0],
        _SpanBounds(14, 14),
        mod_tree=try_finally_del_tree,
    )
    assert "surviving" in tf_info.pre_bound
    assert "rebound_in_finally" in tf_info.pre_bound
    assert "deleted_in_handler" not in tf_info.pre_bound
    assert "only_in_try" not in tf_info.pre_bound

    async_coro_src = (
        "async def run_task(items):\n"
        "    x = 1\n"
        "    async def async_reader():\n"
        "        return x\n"
        "    coro = async_reader()\n"
        "    for item in items:\n"
        "        x = x + item\n"
        "        res = await coro\n"
        "    return res\n"
    )
    sc_async_coro = inspect_single_unit_scope(
        {
            "start": 6,
            "end": 8,
            "kind": "compound_block",
            "source_text": async_coro_src,
            "source_code": "for item in items:\n    x = x + item\n    res = await coro\n",
        }
    )
    assert "severed_closure_cell" in sc_async_coro["control_flow_hazards"]

    pure_async_src = (
        "async def run_pure(items):\n"
        "    x = 1\n"
        "    async def pure_helper(v):\n"
        "        return v + 1\n"
        "    coro = pure_helper(10)\n"
        "    for item in items:\n"
        "        x = x + item\n"
        "        res = await coro\n"
        "    return x + res\n"
    )
    sc_pure_async = inspect_single_unit_scope(
        {
            "start": 6,
            "end": 8,
            "kind": "compound_block",
            "source_text": pure_async_src,
            "source_code": "for item in items:\n    x = x + item\n    res = await coro\n",
        }
    )
    assert "severed_closure_cell" not in sc_pure_async["control_flow_hazards"]

    multi_gen_src = (
        "def dual_generators(items):\n"
        "    shared = 0\n"
        "    def gen_peer():\n"
        "        nonlocal shared\n"
        "        shared += 10\n"
        "        yield shared\n"
        "    peer = gen_peer()\n"
        "    for item in items:\n"
        "        shared += item\n"
        "        yield shared\n"
        "    return next(peer)\n"
    )
    sc_multi_gen = inspect_single_unit_scope(
        {
            "start": 8,
            "end": 10,
            "kind": "compound_block",
            "source_text": multi_gen_src,
            "source_code": "for item in items:\n    shared += item\n    yield shared\n",
        }
    )
    assert "severed_closure_cell" in sc_multi_gen["control_flow_hazards"]


@pytest.mark.parametrize(
    ("source", "start", "end", "source_code", "expect_hazard", "check_helper_fn"),
    [
        pytest.param(
            "x = 0\ndef process():\n    global x\n    x = 1\n    x = 2\n    return x\n",
            3, 4, "global x\nx = 1\n", True, True, id="escaped_global_assign",
        ),
        pytest.param(
            "x = 0\ndef process():\n    a = 1\n    global x\n    y = x + a\n    x = 2\n    return x, y\n",
            4, 5, "global x\ny = x + a\n", True, False, id="pre_local_global_post_rw",
        ),
        pytest.param(
            "x = 100\ndef outer():\n    x = 5\n    def middle():\n        global x\n"
            "        y = 1\n        return x + y\n    return middle\n",
            5, 6, "global x\ny = 1\n", True, False, id="enclosing_cell_shadowed_by_global_loss",
        ),
        pytest.param(
            "x = 0\ndef process(a):\n    global x\n    x = a + 1\n    res = a * 2\n    return res\n",
            3, 4, "global x\nx = a + 1\n", False, False, id="self_contained_global_safe",
        ),
        pytest.param(
            "x = 10\ndef process(a):\n    global x\n    global x\n    y = x + a\n    x = 20\n    return y\n",
            4, 5, "global x\ny = x + a\n", False, False, id="outer_redundant_global_read_safe",
        ),
    ],
)
def test_intra_unit_global_escape_classification(
    source: str,
    start: int,
    end: int,
    source_code: str,
    expect_hazard: bool,
    check_helper_fn: bool,
) -> None:
    """Covers intra-unit global declarations escaping vs self-contained or outer-shared globals."""
    from pydoppelgangerhunt.fixer._df_closures import (  # pylint: disable=import-outside-toplevel
        _has_escaped_intra_unit_global_declarations,
    )

    clear_dataflow_cache()
    tree = ast.parse(source)
    if check_helper_fn:
        assert _has_escaped_intra_unit_global_declarations(tree.body[1], start, end) is True
    sc = inspect_single_unit_scope(
        {"start": start, "end": end, "kind": "basic_block", "source_text": source, "source_code": source_code},
        tree=tree,
    )
    if expect_hazard:
        assert "severed_closure_cell" in sc["control_flow_hazards"]
        if check_helper_fn:
            assert sc["is_control_flow_safe"] is False
    else:
        assert "severed_closure_cell" not in sc["control_flow_hazards"]


def test_detached_unit_shadowed_builtins_and_class_scope_isolation() -> None:
    """Covers detached AST enclosing local shadowing and PEP 227 class-body vs method isolation."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (  # pylint: disable=import-outside-toplevel
        _collect_unit_nonlocal_mutators,
    )
    from pydoppelgangerhunt.fixer._df_closures import (  # pylint: disable=import-outside-toplevel
        _collect_scope_closures_uncached,
        _extract_scope_local_names,
    )

    clear_dataflow_cache()
    detached_shadow_src = (
        "def outer(items, custom_list):\n"
        "    list = custom_list\n"
        "    value = 1\n"
        "    seq = list(value + item for item in items)\n"
        "    value = 2\n"
        "    return seq\n"
    )
    ds_tree = ast.parse(detached_shadow_src)
    ds_outer = ds_tree.body[0]
    assert isinstance(ds_outer, ast.FunctionDef)
    detached_mod = ast.Module(body=[ds_outer.body[2]], type_ignores=[])
    assert "list" in _extract_scope_local_names(detached_mod, module_tree=ds_tree)
    detached_closures = _collect_scope_closures_uncached(
        detached_mod, module_tree=ds_tree, genexp_include_header=False, cache_parent_map=False
    )
    assert any("value" in reads for _, reads in detached_closures)
    sc_detached_shadow = inspect_single_unit_scope(
        {
            "start": 4, "end": 4, "kind": "basic_block",
            "source_text": detached_shadow_src, "source_code": "seq = list(value + item for item in items)\n",
        },
        tree=ds_tree,
    )
    assert "severed_closure_cell" in sc_detached_shadow["control_flow_hazards"]

    detached_walrus_shadow_src = (
        "def outer(items, custom_list):\n"
        "    list = custom_list\n"
        "    w = 0\n"
        "    seq = list((w := item) for item in items)\n"
        "    return seq, w\n"
    )
    dw_tree = ast.parse(detached_walrus_shadow_src)
    dw_outer = dw_tree.body[0]
    assert isinstance(dw_outer, ast.FunctionDef)
    assert any("w" in m.mutated_vars for m in _collect_unit_nonlocal_mutators([dw_outer.body[2]], mod_tree=dw_tree))
    sc_detached_walrus = inspect_single_unit_scope(
        {
            "start": 4, "end": 4, "kind": "basic_block",
            "source_text": detached_walrus_shadow_src, "source_code": "seq = list((w := item) for item in items)\n",
        },
        tree=dw_tree,
    )
    assert "severed_closure_cell" in sc_detached_walrus["control_flow_hazards"]

    cls_isolation_src = (
        "def outer(custom_list):\n"
        "    class Holder:\n"
        "        list = custom_list\n"
        "        def compute(self, items):\n"
        "            value = 1\n"
        "            seq = list(value + item for item in items)\n"
        "            value = 2\n"
        "            return seq, value\n"
        "    return Holder\n"
    )
    sc_cls_method_safe = inspect_single_unit_scope(
        {
            "start": 6, "end": 6, "kind": "basic_block",
            "source_text": cls_isolation_src, "source_code": "seq = list(value + item for item in items)\n",
        },
        tree=ast.parse(cls_isolation_src),
    )
    assert "severed_closure_cell" not in sc_cls_method_safe["control_flow_hazards"]

    cls_body_shadow_src = (
        "def outer(items, custom_list):\n"
        "    value = 1\n"
        "    class Holder:\n"
        "        list = custom_list\n"
        "        seq = list(value + item for item in items)\n"
        "    value = 2\n"
        "    return Holder\n"
    )
    sc_cls_body_shadow = inspect_single_unit_scope(
        {
            "start": 5, "end": 5, "kind": "basic_block",
            "source_text": cls_body_shadow_src, "source_code": "seq = list(value + item for item in items)\n",
        },
        tree=ast.parse(cls_body_shadow_src),
    )
    assert "severed_closure_cell" in sc_cls_body_shadow["control_flow_hazards"]


def test_suspended_unit_local_vs_escaping_nonlocal_mutators() -> None:
    """Verifies suspended units permit purely unit-local nonlocal mutators while blocking escaping/outer ones."""
    clear_dataflow_cache()
    suspended_local_closure_src = (
        "def worker_a(items):\n"
        "    for item in items:\n"
        "        value = item\n"
        "        def increment():\n"
        "            nonlocal value\n"
        "            value += 1\n"
        "        increment()\n"
        "        yield value\n"
    )
    u_slc1 = {
        "start": 2, "end": 8, "kind": "compound_block",
        "source_text": suspended_local_closure_src,
        "source_code": (
            "for item in items:\n"
            "    value = item\n"
            "    def increment():\n"
            "        nonlocal value\n"
            "        value += 1\n"
            "    increment()\n"
            "    yield value\n"
        ),
    }
    sc_slc1 = inspect_single_unit_scope(u_slc1, tree=ast.parse(suspended_local_closure_src))
    assert "severed_closure_cell" not in sc_slc1["control_flow_hazards"]
    assert sc_slc1["is_control_flow_safe"] is True

    suspended_escaping_var_src = suspended_local_closure_src + "    return value\n"
    sc_susp_escape = inspect_single_unit_scope(
        {"start": 2, "end": 8, "kind": "compound_block", "source_text": suspended_escaping_var_src, "source_code": u_slc1["source_code"]}
    )
    assert "severed_closure_cell" in sc_susp_escape["control_flow_hazards"]

    suspended_outer_var_src = (
        "def worker(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        def add_item():\n"
        "            nonlocal total\n"
        "            total += item\n"
        "        add_item()\n"
        "        yield item\n"
    )
    sc_susp_outer = inspect_single_unit_scope(
        {
            "start": 3, "end": 8, "kind": "compound_block",
            "source_text": suspended_outer_var_src,
            "source_code": (
                "for item in items:\n"
                "    def add_item():\n"
                "        nonlocal total\n"
                "        total += item\n"
                "    add_item()\n"
                "    yield item\n"
            ),
        }
    )
    assert "severed_closure_cell" in sc_susp_outer["control_flow_hazards"]


def test_ensure_unit_scope_closure_mode_schema_and_recompute() -> None:
    """Verifies minimal unmarked precomputed scopes recompute unless stamped with the current schema version."""
    from pydoppelgangerhunt.fixer.scope import (  # pylint: disable=import-outside-toplevel
        SCOPE_SCHEMA_VERSION,
        ensure_unit_scope_closure_mode,
    )

    clear_dataflow_cache()
    min_src = (
        "def outer(items):\n"
        "    cb = lambda: y\n"
        "    for x in items:\n"
        "        y = x + 1\n"
        "    return cb()\n"
    )
    min_tree = ast.parse(min_src)
    min_unit = {
        "start": 3, "end": 4, "kind": "compound_block",
        "source_text": min_src, "source_code": "for x in items:\n    y = x + 1\n",
    }
    minimal_unmarked_scope = {"inputs": ["items"], "outputs": ["y"]}
    marked_v2_min = {
        **minimal_unmarked_scope,
        "closure_strictness": "strict",
        "scope_schema_version": SCOPE_SCHEMA_VERSION,
    }
    assert ensure_unit_scope_closure_mode(min_unit, marked_v2_min, "strict", tree=min_tree) is marked_v2_min
    recomputed_unmarked_min = ensure_unit_scope_closure_mode(min_unit, minimal_unmarked_scope, "strict", tree=min_tree)
    assert recomputed_unmarked_min["scope_schema_version"] == SCOPE_SCHEMA_VERSION
    assert "severed_closure_cell" in recomputed_unmarked_min["control_flow_hazards"]
    recomputed_min = ensure_unit_scope_closure_mode(
        min_unit, {**minimal_unmarked_scope, "closure_strictness": "lenient"}, "strict", tree=min_tree
    )
    assert recomputed_min["closure_strictness"] == "strict"
    assert "severed_closure_cell" in recomputed_min["control_flow_hazards"]


def test_exception_handler_termination_and_prebound_clobber() -> None:
    """Verifies except-as termination, unexported conditional rebinding, and pre-bound clobber hazard."""
    from pydoppelgangerhunt.fixer.scope import (  # pylint: disable=import-outside-toplevel
        _analyze_block_assignment,
    )

    def_th: set[str] = set()
    cond_th: set[str] = set()
    _analyze_block_assignment(
        ast.parse("e = 1\ntry:\n    x = 2\nexcept Exception as e:\n    return 0\n").body,
        def_th,
        cond_th,
    )
    assert "e" in def_th and "e" not in cond_th

    def_nth: set[str] = set()
    cond_nth: set[str] = set()
    _analyze_block_assignment(
        ast.parse("e = 1\ntry:\n    x = 2\nexcept Exception as e:\n    x = 0\n").body,
        def_nth,
        cond_nth,
    )
    assert "e" not in def_nth and "e" in cond_nth

    rebind_handler_stmts = ast.parse(
        "v = 1\n"
        "e = 1\n"
        "rebound_e = 1\n"
        "try:\n"
        "    x = 2\n"
        "except Exception as e:\n"
        "    del v\n"
        "    v = 99\n"
        "    e = 99\n"
        "except RuntimeError as rebound_e:\n"
        "    x = 3\n"
        "finally:\n"
        "    rebound_e = 100\n"
    ).body
    def_rh: set[str] = set()
    cond_rh: set[str] = set()
    _analyze_block_assignment(rebind_handler_stmts, def_rh, cond_rh)
    assert "v" in def_rh and "v" not in cond_rh
    assert "rebound_e" in def_rh
    assert "e" not in def_rh and "e" in cond_rh

    except_clobber_prebound_src = (
        "def f(a):\n"
        "    e = a + 1\n"
        "    try:\n"
        "        res = a * 2\n"
        "    except Exception as e:\n"
        "        res = 0\n"
        "    return res + e\n"
    )
    sc_except_clobber = inspect_single_unit_scope(
        {
            "start": 3, "end": 6, "kind": "compound_block",
            "source_text": except_clobber_prebound_src,
            "source_code": "try:\n    res = a * 2\nexcept Exception as e:\n    res = 0\n",
        }
    )
    assert "severed_closure_cell" in sc_except_clobber["control_flow_hazards"]
    assert sc_except_clobber["is_control_flow_safe"] is False


def test_utf8_slicing_crlf_astral_and_cjk() -> None:
    """Verifies UTF-8 byte-offset line and token slicing with CRLF, astral emoji, and CJK characters."""
    from pydoppelgangerhunt.fixer.source import (  # pylint: disable=import-outside-toplevel
        _slice_unit_token_lines,
        _slice_utf8_line,
    )

    astral_line = '    msg = "🚀✨café日本語"; val = (a + b) * c\r\n'
    val_expr = "(a + b) * c"
    s_utf8 = len('    msg = "🚀✨café日本語"; val = '.encode("utf-8"))
    e_utf8 = s_utf8 + len(val_expr.encode("utf-8"))
    assert _slice_utf8_line(astral_line, s_utf8, e_utf8) == val_expr
    assert _slice_unit_token_lines(
        {"kind": "complex_expr", "start_col": s_utf8, "end_col": e_utf8}, [astral_line]
    ) == [val_expr]


def test_suppress_with_termination_and_definite_bindings() -> None:
    """Verifies control-flow termination vs exception suppression and non-raising definite bindings in with suppress(...)."""
    from pydoppelgangerhunt.fixer._df_block_flow import (
        _extract_block_definite_bindings_and_term,
    )
    from pydoppelgangerhunt.fixer.scope import (
        _analyze_block_assignment,
        _block_terminates,
    )

    # return inside with suppress(Exception) CANNOT be suppressed by __exit__
    ret_in_suppress_src = "with suppress(Exception):\n" "    return 42\n" "x = 1\n"
    ret_stmts = ast.parse(ret_in_suppress_src).body
    assert _block_terminates([ret_stmts[0]]) is True
    assert _block_terminates(ret_stmts) is True
    def_ret, cond_ret = _analyze_block_assignment(ret_stmts)
    bound_ret, term_ret = _extract_block_definite_bindings_and_term(ret_stmts, None)
    assert def_ret == set()
    assert "x" not in cond_ret
    assert bound_ret == set()
    assert term_ret is True

    # Conversely, raise inside with suppress(Exception) CAN be suppressed by __exit__
    raise_in_suppress_src = "with suppress(Exception):\n" "    raise ValueError('boom')\n" "x = 1\n"
    raise_stmts = ast.parse(raise_in_suppress_src).body
    assert _block_terminates([raise_stmts[0]]) is False
    assert _block_terminates(raise_stmts) is False
    def_raise, _ = _analyze_block_assignment(raise_stmts)
    bound_raise, term_raise = _extract_block_definite_bindings_and_term(raise_stmts, None)
    assert def_raise == {"x"}
    assert bound_raise == {"x"}
    assert term_raise is False

    # Return after a potentially-raising statement inside with suppress(...) does NOT guarantee termination
    risky_before_ret_src = (
        "with suppress(KeyError):\n" "    scale = d['x']\n" "    return 42\n" "x = 1\n"
    )
    risky_ret_stmts = ast.parse(risky_before_ret_src).body
    assert _block_terminates([risky_ret_stmts[0]]) is False
    def_rret, cond_rret = _analyze_block_assignment(risky_ret_stmts)
    bound_rret, term_rret = _extract_block_definite_bindings_and_term(risky_ret_stmts, None)
    assert def_rret == {"x"}
    assert "scale" in cond_rret
    assert bound_rret == {"x"}
    assert term_rret is False

    # If/else inside with suppress(...) where test is safe and both branches return constants terminates
    if_ret_suppress_src = (
        "with suppress(Exception):\n"
        "    flag = True\n"
        "    if flag:\n"
        "        return 1\n"
        "    else:\n"
        "        return 2\n"
        "x = 1\n"
    )
    if_ret_stmts = ast.parse(if_ret_suppress_src).body
    assert _block_terminates([if_ret_stmts[0]]) is True
    assert _extract_block_definite_bindings_and_term(if_ret_stmts, None) == (
        {"flag"},
        True,
    )

    # Non-raising prefix statements inside with suppress(...) bind definitely
    mixed_suppress_src = (
        "with suppress(KeyError):\n"
        "    value = 42\n"
        "    pair_a, pair_b = 1, 2\n"
        "    scale = d['x']\n"
        "    after_risky = 99\n"
    )
    mixed_stmts = ast.parse(mixed_suppress_src).body
    def_mix, cond_mix = _analyze_block_assignment(mixed_stmts)
    bound_mix, term_mix = _extract_block_definite_bindings_and_term(mixed_stmts, None)
    assert def_mix == {"value", "pair_a", "pair_b"}
    assert bound_mix == {"value", "pair_a", "pair_b"}
    assert {"scale", "after_risky"} <= cond_mix
    assert term_mix is False


def test_closure_escape_analysis_edge_cases() -> None:
    """Verifies name collisions, class vs lexical namespaces, and definition vs invocation execution."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _collect_escaped_and_executed_intra_unit_defs,
    )

    # Multiple definitions sharing a name in mutually exclusive branches
    branch_defs_src = (
        "if cond:\n"
        "    def f():\n"
        "        return a\n"
        "else:\n"
        "    def f():\n"
        "        return b\n"
        "res = f()\n"
    )
    branch_stmts = ast.parse(branch_defs_src).body
    if_node = branch_stmts[0]
    assert isinstance(if_node, ast.If)
    f_then = if_node.body[0]
    f_else = if_node.orelse[0]
    _, esc_ids_br, exec_ids_br = _collect_escaped_and_executed_intra_unit_defs(branch_stmts, set())
    assert id(f_then) in exec_ids_br and id(f_else) in exec_ids_br
    assert id(f_then) not in esc_ids_br and id(f_else) not in esc_ids_br

    # Definition followed by ordinary assignment (rebound after alias vs rebound without escape)
    rebound_alias_stmts = ast.parse("def f():\n    return a\nsaved = f\nf = 123\n").body
    _, esc_ids_ra, exec_ids_ra = _collect_escaped_and_executed_intra_unit_defs(
        rebound_alias_stmts, {"saved"}
    )
    assert id(rebound_alias_stmts[0]) in esc_ids_ra
    assert id(rebound_alias_stmts[0]) in exec_ids_ra

    # Definitions inside nested classes
    nested_cls_stmts = ast.parse(
        "class Outer:\n" "    class Inner:\n" "        def method(self):\n" "            return x\n"
    ).body
    outer_cls = nested_cls_stmts[0]
    assert isinstance(outer_cls, ast.ClassDef)
    inner_cls = outer_cls.body[0]
    assert isinstance(inner_cls, ast.ClassDef)
    inner_method = inner_cls.body[0]
    _, esc_unesc, exec_unesc = _collect_escaped_and_executed_intra_unit_defs(
        nested_cls_stmts, set()
    )
    assert not esc_unesc
    assert id(outer_cls) in exec_unesc
    assert id(inner_cls) in exec_unesc
    assert id(inner_method) not in exec_unesc
    _, esc_esc, exec_esc = _collect_escaped_and_executed_intra_unit_defs(
        nested_cls_stmts, {"Outer"}
    )
    assert {id(outer_cls), id(inner_cls), id(inner_method)} <= esc_esc
    assert {id(outer_cls), id(inner_cls), id(inner_method)} <= exec_esc

    # Functions declaring a nested definition global or nonlocal (executed vs unexecuted)
    nl_rebind_stmts = ast.parse(
        "def dead_binder():\n"
        "    nonlocal outer_cb\n"
        "    def outer_cb():\n"
        "        return x\n"
        "def live_binder():\n"
        "    nonlocal live_cb\n"
        "    def live_cb():\n"
        "        return y\n"
        "live_binder()\n"
    ).body
    dead_fn = nl_rebind_stmts[0]
    live_fn = nl_rebind_stmts[1]
    assert isinstance(dead_fn, ast.FunctionDef) and isinstance(live_fn, ast.FunctionDef)
    dead_cb = dead_fn.body[1]
    live_cb = live_fn.body[1]
    esc_names_nl, esc_ids_nl, exec_ids_nl = _collect_escaped_and_executed_intra_unit_defs(
        nl_rebind_stmts, set()
    )
    assert id(dead_cb) not in esc_ids_nl
    assert id(dead_cb) not in exec_ids_nl
    assert id(live_cb) in esc_ids_nl
    assert id(live_cb) in exec_ids_nl
    assert "live_cb" in esc_names_nl

    # Class body referencing an outer function before defining a same-named method
    cls_shadow_order_stmts = ast.parse(
        "def helper():\n"
        "    return x\n"
        "class C:\n"
        "    val = helper()\n"
        "    def helper(self):\n"
        "        return 1\n"
    ).body
    outer_helper = cls_shadow_order_stmts[0]
    _, _, exec_cls_order = _collect_escaped_and_executed_intra_unit_defs(
        cls_shadow_order_stmts, set()
    )
    assert id(outer_helper) in exec_cls_order

    # Nested class inside class and method referencing outer cell vs self.attr / ClassName.attr
    pep227_src = (
        "def outer(items):\n"
        "    shared = 10\n"
        "    class Container:\n"
        "        shared = 99\n"
        "        class Inner:\n"
        "            def read_outer(self):\n"
        "                return shared + self.shared + Container.shared\n"
        "    inst = Container.Inner()\n"
        "    shared = 20\n"
        "    return inst.read_outer()\n"
    )
    sc_pep227 = inspect_single_unit_scope(
        {
            "start": 3,
            "end": 8,
            "kind": "compound_block",
            "source_text": pep227_src,
            "source_code": (
                "class Container:\n"
                "    shared = 99\n"
                "    class Inner:\n"
                "        def read_outer(self):\n"
                "            return shared + self.shared + Container.shared\n"
                "inst = Container.Inner()\n"
            ),
        },
        tree=ast.parse(pep227_src),
    )
    assert "severed_closure_cell" in sc_pep227["control_flow_hazards"]

    # Decorator on uncalled function executes at definition time
    dec_exec_stmts = ast.parse(
        "def my_dec(fn):\n" "    return fn\n" "@my_dec\n" "def uncalled():\n" "    return 1\n"
    ).body
    dec_fn = dec_exec_stmts[0]
    uncalled_fn = dec_exec_stmts[1]
    _, esc_dec, exec_dec = _collect_escaped_and_executed_intra_unit_defs(dec_exec_stmts, set())
    assert id(dec_fn) in exec_dec
    assert id(uncalled_fn) in esc_dec


def test_generator_expression_eager_vs_lazy_table_and_nested_walrus() -> None:
    """Verifies all 10 eager vs lazy generator expression cases and nested walrus generators."""
    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _extract_comprehension_deferred_closure_info,
        _extract_lazy_genexp_walrus_names,
        _get_fn_scope_context,
        _is_lazy_genexp,
    )

    table_cases: list[tuple[str, bool]] = [
        ("return sum(x for x in values)", False),
        ("return list(x for x in values)", False),
        ("return tuple(x for x in values)", False),
        ("return sorted(x for x in values)", False),
        ("return any(x for x in values)", False),
        ("return all(x for x in values)", False),
        ("return custom(x for x in values)", True),
        ("list = custom_fn\n    return list(x for x in values)", True),
        ("return list((x for x in values))", False),
        ("return iter(x for x in values)", True),
    ]
    for body_line, expected_lazy in table_cases:
        fn_src = f"def f(values, custom, custom_fn):\n    {body_line}\n"
        mod = ast.parse(fn_src)
        fn_node = mod.body[0]
        assert isinstance(fn_node, ast.FunctionDef)
        ctx = _get_fn_scope_context(fn_node, mod_tree=mod)
        genexp_nodes = [n for n in ast.walk(fn_node) if isinstance(n, ast.GeneratorExp)]
        assert len(genexp_nodes) == 1
        assert _is_lazy_genexp(genexp_nodes[0], ctx) is expected_lazy, body_line

    # Walrus case 1: gen = ((count := count + x) for x in values)
    walrus_gen1_src = (
        "def f(values):\n"
        "    count = 0\n"
        "    gen = ((count := count + x) for x in values)\n"
        "    res = list(gen)\n"
        "    return res, count\n"
    )
    mod1 = ast.parse(walrus_gen1_src)
    fn1 = mod1.body[0]
    assert isinstance(fn1, ast.FunctionDef)
    ctx1 = _get_fn_scope_context(fn1, mod_tree=mod1)
    assign1 = fn1.body[1]
    assert isinstance(assign1, ast.Assign) and isinstance(assign1.value, ast.GeneratorExp)
    assert _extract_lazy_genexp_walrus_names(assign1, ctx1) == {"count"}
    _, def_muts1 = _extract_comprehension_deferred_closure_info(assign1.value, ctx1)
    assert "count" in def_muts1
    sc_w1 = inspect_single_unit_scope(
        {
            "start": 2,
            "end": 3,
            "kind": "basic_block",
            "source_text": walrus_gen1_src,
            "source_code": ("count = 0\n" "gen = ((count := count + x) for x in values)\n"),
        },
        tree=mod1,
    )
    assert "severed_closure_cell" in sc_w1["control_flow_hazards"]

    # Walrus case 2: gen = (sum((count := count + x) for x in values) for _ in range(1))
    walrus_gen2_src = (
        "def f(values):\n"
        "    count = 0\n"
        "    gen = (sum((count := count + x) for x in values) for _ in range(1))\n"
        "    res = list(gen)\n"
        "    return res, count\n"
    )
    mod2 = ast.parse(walrus_gen2_src)
    fn2 = mod2.body[0]
    assert isinstance(fn2, ast.FunctionDef)
    ctx2 = _get_fn_scope_context(fn2, mod_tree=mod2)
    assign2 = fn2.body[1]
    assert isinstance(assign2, ast.Assign)
    outer_gen = assign2.value
    assert isinstance(outer_gen, ast.GeneratorExp)
    assert isinstance(outer_gen.elt, ast.Call)
    inner_gen = outer_gen.elt.args[0]
    assert isinstance(inner_gen, ast.GeneratorExp)
    assert _is_lazy_genexp(outer_gen, ctx2) is True
    assert _is_lazy_genexp(inner_gen, ctx2) is False
    assert _extract_lazy_genexp_walrus_names(assign2, ctx2) == {"count"}
    _, def_muts2 = _extract_comprehension_deferred_closure_info(outer_gen, ctx2)
    assert "count" in def_muts2
    sc_w2 = inspect_single_unit_scope(
        {
            "start": 2,
            "end": 3,
            "kind": "basic_block",
            "source_text": walrus_gen2_src,
            "source_code": (
                "count = 0\n"
                "gen = (sum((count := count + x) for x in values) for _ in range(1))\n"
            ),
        },
        tree=mod2,
    )
    assert "severed_closure_cell" in sc_w2["control_flow_hazards"]


def test_span_line_index_performance_and_scale() -> None:
    """Verifies _SpanLineIndex scales cleanly across 10,000-statement modules, deep nesting, and multi-unit lines."""
    from pydoppelgangerhunt.fixer import _df_span_index
    from pydoppelgangerhunt.fixer._df_cache import (
        _SessionBucket,
        analysis_session,
    )
    from pydoppelgangerhunt.fixer._df_span_index import (
        _has_unresolved_span_bounds,
        _resolve_unit_col_bounds,
    )

    clear_dataflow_cache()

    # 1. Module with 10,000 statements inside an AnalysisSession builds index once
    large_mod_lines = [f"v_{i} = {i}\n" for i in range(10000)]
    large_mod_tree = ast.parse("".join(large_mod_lines))
    cand_5000 = ast.parse("v_5000 = 5000\n").body
    cand_9999 = ast.parse("v_9999 = 9999\n").body

    orig_build_index = _df_span_index._SpanLineIndex
    build_count = 0

    class _CountingSpanLineIndex(_df_span_index._SpanLineIndex):
        def __init__(self, root: ast.AST) -> None:
            nonlocal build_count
            build_count += 1
            super().__init__(root)

    setattr(_df_span_index, "_SpanLineIndex", _CountingSpanLineIndex)
    try:
        with analysis_session():
            assert _resolve_unit_col_bounds(
                cand_5000, large_mod_tree, 5001, 5001, None, None
            ) == (0, len("v_5000 = 5000"))
            assert _resolve_unit_col_bounds(
                cand_9999, large_mod_tree, 10000, 10000, None, None
            ) == (0, len("v_9999 = 9999"))
            assert (
                _has_unresolved_span_bounds(
                    large_mod_tree, 5001, 5001, 0, len("v_5000 = 5000"), cand_5000
                )
                is False
            )
            # Index for large_mod_tree must be built once and reused across queries in session
            assert build_count == 1
    finally:
        setattr(_df_span_index, "_SpanLineIndex", orig_build_index)

    # 2. Deeply nested functions (15 levels deep)
    deep_lines = ["def f_0(x):\n"]
    for depth in range(1, 15):
        indent = "    " * depth
        deep_lines.append(f"{indent}def f_{depth}(x):\n")
    leaf_indent = "    " * 15
    deep_lines.append(f"{leaf_indent}target = x + 1\n")
    deep_lines.append(f"{leaf_indent}return target\n")
    for depth in range(14, 0, -1):
        indent = "    " * depth
        deep_lines.append(f"{indent}return f_{depth}(x)\n")
    deep_tree = ast.parse("".join(deep_lines))
    cand_leaf = ast.parse("target = x + 1\n").body
    expected_s_col = len(leaf_indent)
    expected_e_col = len(leaf_indent) + len("target = x + 1")
    assert _resolve_unit_col_bounds(cand_leaf, deep_tree, 16, 16, None, None) == (
        expected_s_col,
        expected_e_col,
    )

    # 3. Many candidate units on the same source line (20 semicolon-separated statements)
    semi_parts = [f"s_{i} = {i}" for i in range(20)]
    semi_line = "    " + "; ".join(semi_parts) + "\n"
    semi_tree = ast.parse(f"def multi():\n{semi_line}")
    for i in (0, 7, 19):
        part_cand = ast.parse(f"s_{i} = {i}\n").body
        pos = semi_line.index(f"s_{i} = {i}")
        assert _resolve_unit_col_bounds(part_cand, semi_tree, 2, 2, None, None) == (
            pos,
            pos + len(f"s_{i} = {i}"),
        )
    assert _has_unresolved_span_bounds(semi_tree.body[0], 2, 2, None, None) is True

    # 4. Hundreds of candidate units within one large function inside an AnalysisSession
    big_fn_lines = ["def big_fn(x):\n"] + [f"    step_{i} = x + {i}\n" for i in range(300)]
    big_fn_tree = ast.parse("".join(big_fn_lines))
    with analysis_session() as sess:
        for i in range(0, 300, 3):
            c_stmt = [big_fn_tree.body[0].body[i]]  # type: ignore[attr-defined]
            ln = i + 2
            s_c, e_c = _resolve_unit_col_bounds(c_stmt, big_fn_tree, ln, ln, None, None)
            assert (s_c, e_c) == (4, 4 + len(f"step_{i} = x + {i}"))
            assert _has_unresolved_span_bounds(big_fn_tree.body[0], ln, ln, s_c, e_c, c_stmt) is False

        assert any(
            k.owner is big_fn_tree and k.kind == "span_line_index"
            for k in sess.get_bucket(_SessionBucket.CELL_INFO)
        )
        sess.clear()
        assert not sess.buckets


def test_ensure_unit_scope_closure_mode_all_six_cases() -> None:
    """Verifies all 6 scope-mode and missing-file / source_text fallback cases."""
    from pydoppelgangerhunt.fixer.scope import (
        SCOPE_SCHEMA_VERSION,
        ensure_unit_scope_closure_mode,
    )

    src_with_pre_closure = (
        "def proc(items):\n"
        "    cb = lambda: acc\n"
        "    for x in items:\n"
        "        acc = x + 1\n"
        "    return 1\n"
    )
    base_unit = {
        "file": "missing_virtual_file_12345.py",
        "start": 3,
        "end": 4,
        "kind": "compound_block",
        "source_text": src_with_pre_closure,
        "source_code": "for x in items:\n    acc = x + 1\n",
    }
    strict_scope = inspect_single_unit_scope({**base_unit, "closure_strictness": "strict"})
    lenient_scope = inspect_single_unit_scope({**base_unit, "closure_strictness": "lenient"})
    assert strict_scope["closure_strictness"] == "strict"
    assert "severed_closure_cell" in strict_scope["control_flow_hazards"]
    assert lenient_scope["closure_strictness"] == "lenient"
    assert "severed_closure_cell" not in lenient_scope["control_flow_hazards"]

    # 1. Strict scope reused in lenient mode -> recomputes to lenient
    res_1 = ensure_unit_scope_closure_mode(base_unit, strict_scope, "lenient")
    assert res_1["closure_strictness"] == "lenient"
    assert "severed_closure_cell" not in res_1["control_flow_hazards"]

    # 2. Lenient scope reused in strict mode -> recomputes to strict
    res_2 = ensure_unit_scope_closure_mode(base_unit, lenient_scope, "strict")
    assert res_2["closure_strictness"] == "strict"
    assert "severed_closure_cell" in res_2["control_flow_hazards"]

    # 3. Unmarked or legacy scope is recomputed in both strict and lenient mode when source exists
    unmarked = {
        k: v
        for k, v in strict_scope.items()
        if k
        not in (
            "closure_strictness",
            "scope_schema_version",
        )
    }
    res_3_strict = ensure_unit_scope_closure_mode(base_unit, unmarked, "strict")
    assert res_3_strict is not unmarked
    assert res_3_strict["scope_schema_version"] == SCOPE_SCHEMA_VERSION
    assert res_3_strict["closure_strictness"] == "strict"
    assert "severed_closure_cell" in res_3_strict["control_flow_hazards"]
    res_3 = ensure_unit_scope_closure_mode(base_unit, unmarked, "lenient")
    assert res_3["closure_strictness"] == "lenient"
    assert "severed_closure_cell" not in res_3["control_flow_hazards"]

    # 4. Pathological AST scope reused in either mode without recomputing
    pathological_scope = {
        **strict_scope,
        "control_flow_hazards": ["pathological_ast"],
        "is_control_flow_safe": False,
    }
    assert ensure_unit_scope_closure_mode(base_unit, pathological_scope, "lenient") is pathological_scope
    assert (
        ensure_unit_scope_closure_mode(base_unit, pathological_scope, "strict") is pathological_scope
    )

    # 5. Missing source file with unmarked or mismatched scope and no source_text fails closed
    no_src_unit = {
        "file": "nonexistent_on_disk_98765.py",
        "start": 3,
        "end": 4,
        "kind": "compound_block",
    }
    res_5 = ensure_unit_scope_closure_mode(no_src_unit, unmarked, "strict")
    assert res_5["is_control_flow_safe"] is False
    assert "severed_closure_cell" in res_5["control_flow_hazards"]
    assert "unavailable_source_for_closure_mode" in res_5["closure_hazard_reasons"]
    res_5_lenient_unmarked = ensure_unit_scope_closure_mode(no_src_unit, unmarked, "lenient")
    assert res_5_lenient_unmarked["is_control_flow_safe"] is False
    assert ensure_unit_scope_closure_mode(no_src_unit, strict_scope, "strict") is strict_scope
    assert ensure_unit_scope_closure_mode(no_src_unit, lenient_scope, "lenient") is lenient_scope
    res_5_strict_from_lenient = ensure_unit_scope_closure_mode(no_src_unit, lenient_scope, "strict")
    assert res_5_strict_from_lenient["is_control_flow_safe"] is False
    assert "severed_closure_cell" in res_5_strict_from_lenient["control_flow_hazards"]

    # 6. Valid source_text supplied alongside a missing file (and source_text: None + source_code fallback without AttributeError)
    unit_with_none_src = {
        "file": "nonexistent_on_disk_98765.py",
        "start": 3,
        "end": 4,
        "kind": "compound_block",
        "source_text": None,
        "source_lines": [],
    }
    res_6_no_src_arg = ensure_unit_scope_closure_mode(
        {
            **unit_with_none_src,
            "source_code": "for x in items:\n    acc = x + 1\n",
        },
        lenient_scope,
        "strict",
    )
    assert res_6_no_src_arg["is_control_flow_safe"] is False
    assert (
        "unavailable_source_for_closure_mode"
        in res_6_no_src_arg["closure_hazard_reasons"]
    )
    res_6_snippet_opt_in = ensure_unit_scope_closure_mode(
        {
            **unit_with_none_src,
            "source_code": "for x in items:\n    acc = x + 1\n",
            "allow_snippet_only": True,
        },
        lenient_scope,
        "strict",
    )
    assert res_6_snippet_opt_in["is_control_flow_safe"] is True
    assert res_6_snippet_opt_in["closure_strictness"] == "strict"
    res_6_empty_lines_fail_closed = ensure_unit_scope_closure_mode(
        unit_with_none_src,
        lenient_scope,
        "strict",
    )
    assert res_6_empty_lines_fail_closed["is_control_flow_safe"] is False
    assert (
        "unavailable_source_for_closure_mode"
        in res_6_empty_lines_fail_closed["closure_hazard_reasons"]
    )
    res_6 = ensure_unit_scope_closure_mode(
        unit_with_none_src,
        lenient_scope,
        "lenient",
        source_text=src_with_pre_closure,
    )
    assert res_6["closure_strictness"] == "lenient"
    assert "severed_closure_cell" not in res_6["control_flow_hazards"]
    helper_code = synthesize_shared_helper_code(
        unit_with_none_src,
        dict(unit_with_none_src),
        source_text1=src_with_pre_closure,
        source_text2=src_with_pre_closure,
        scope1=lenient_scope,
        scope2=dict(lenient_scope),
        closure_strictness="lenient",
    )
    assert "def " in helper_code and "acc = x + 1" in helper_code


def test_utf8_source_slicing_multibyte_and_idempotence() -> None:
    """Verifies UTF-8 byte-offset slicing across multibyte identifiers/literals and pre-sliced idempotence."""
    from pydoppelgangerhunt.fixer.source import (
        _slice_unit_token_lines,
        _slice_utf8_line,
    )

    # 1. café = "hello"; result = café + "world"
    line1 = 'café = "hello"; result = café + "world"\n'
    expr1 = 'café + "world"'
    s1 = len('café = "hello"; result = '.encode("utf-8"))
    e1 = s1 + len(expr1.encode("utf-8"))
    assert _slice_utf8_line(line1, s1, e1) == expr1
    unit1 = {"kind": "complex_expr", "start_col": s1, "end_col": e1}
    sliced1 = _slice_unit_token_lines(unit1, [line1])
    assert sliced1 == [expr1]
    assert _slice_unit_token_lines(unit1, sliced1) is None
    assert _slice_unit_token_lines(unit1, sliced1, explicit_col_sliced=False) is None
    assert _slice_unit_token_lines(unit1, sliced1, explicit_col_sliced=True) == [expr1]

    # 2. result = "é"; another = "世界"; final = 42
    line2 = 'result = "é"; another = "世界"; final = 42\n'
    for target in ('"é"', '"世界"', "42"):
        char_idx = line2.index(target)
        s_b = len(line2[:char_idx].encode("utf-8"))
        e_b = len(line2[: char_idx + len(target)].encode("utf-8"))
        assert _slice_utf8_line(line2, s_b, e_b) == target
        u_t = {"kind": "complex_expr", "start_col": s_b, "end_col": e_b}
        out_t = _slice_unit_token_lines(u_t, [line2])
        assert out_t == [target]
        assert _slice_unit_token_lines(u_t, out_t, explicit_col_sliced=True) == [target]

    # 3. Pre-sliced single-line expression requires explicit_col_sliced=True to bypass column clipping
    line3 = "x = [i + 1 for i in items]\n"
    expr3 = "[i + 1 for i in items]"
    u3 = {"kind": "comprehension", "start_col": 4, "end_col": 4 + len(expr3)}
    sliced3 = _slice_unit_token_lines(u3, [line3])
    assert sliced3 == [expr3]
    assert _slice_unit_token_lines(u3, sliced3) is None
    assert _slice_unit_token_lines(u3, sliced3, explicit_col_sliced=False) is None
    assert _slice_unit_token_lines(u3, sliced3, explicit_col_sliced=True) == [expr3]

    # 4. Multiline UTF-8 expression slicing and explicit_col_sliced idempotence
    ml_utf8 = [
        "    résultat = (\n",
        '        café + "世界"\n',
        "    )\n",
    ]
    s_ml = len("    résultat = ".encode("utf-8"))
    e_ml = len("    )".encode("utf-8"))
    u_ml = {"kind": "complex_expr", "start_col": s_ml, "end_col": e_ml}
    sliced_ml = _slice_unit_token_lines(u_ml, ml_utf8)
    assert sliced_ml == ["(\n", '        café + "世界"\n', "    )"]
    assert _slice_unit_token_lines(u_ml, sliced_ml) is None
    assert _slice_unit_token_lines(u_ml, sliced_ml, explicit_col_sliced=False) is None
    assert _slice_unit_token_lines(u_ml, sliced_ml, explicit_col_sliced=True) == sliced_ml


def test_sibling_closure_ordinary_store_followed_by_call_or_mutation() -> None:
    """Verifies ordinary stores in extracted subroutines are checked against sibling closures."""
    # 1. Ordinary store followed by sibling closure invocation reading the rebound local
    store_then_call_src = (
        "def outer():\n"
        "    x = 0\n"
        "    def callback():\n"
        "        return x\n"
        "    x = 1\n"
        "    result = callback()\n"
        "    return result\n"
    )
    tree1 = ast.parse(store_then_call_src)
    for mode in ("strict", "lenient"):
        sc1 = inspect_single_unit_scope(
            {
                "start": 5,
                "end": 7,
                "kind": "basic_block",
                "is_subroutine": True,
                "closure_strictness": mode,
                "source_text": store_then_call_src,
                "source_code": "x = 1\nresult = callback()\nreturn result\n",
            },
            tree=tree1,
        )
        assert "severed_closure_cell" in sc1["control_flow_hazards"]
        assert sc1["is_control_flow_safe"] is False

    # 2. Ordinary store followed by sibling closure mutation (both returning and output-unpacking)
    store_then_mutate_src = (
        "def outer():\n"
        "    x = 0\n"
        "    def mutate():\n"
        "        nonlocal x\n"
        "        x = 2\n"
        "    x = 1\n"
        "    mutate()\n"
        "    y = 3\n"
        "    return x, y\n"
    )
    tree2 = ast.parse(store_then_mutate_src)
    for mode in ("strict", "lenient"):
        sc2 = inspect_single_unit_scope(
            {
                "start": 6,
                "end": 8,
                "kind": "basic_block",
                "is_subroutine": True,
                "closure_strictness": mode,
                "source_text": store_then_mutate_src,
                "source_code": "x = 1\nmutate()\ny = 3\n",
            },
            tree=tree2,
        )
        assert "severed_closure_cell" in sc2["control_flow_hazards"]
        assert sc2["is_control_flow_safe"] is False

    # 3. Contrast: closure unit with its own local `x = 1` (not nonlocal) does not mutate outer `x`
    closure_own_local_src = (
        "def outer():\n"
        "    x = 0\n"
        "    def callback():\n"
        "        return x\n"
        "    def inner():\n"
        "        x = 1\n"
        "        return callback() + x\n"
        "    return inner()\n"
    )
    sc_clos = inspect_single_unit_scope(
        {
            "start": 5,
            "end": 7,
            "kind": "closure",
            "is_subroutine": False,
            "source_text": closure_own_local_src,
            "source_code": "def inner():\n    x = 1\n    return callback() + x\n",
        },
        tree=ast.parse(closure_own_local_src),
    )
    assert "severed_closure_cell" not in sc_clos["control_flow_hazards"]


def test_class_namespace_nested_deletions_and_ordered_redefinitions() -> None:
    """Verifies class-body definition analysis ignores nested deletions and respects statement order."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _collect_escaped_and_executed_intra_unit_defs,
        _extract_class_body_unconditional_def_names,
    )

    # 1. Nested method deleting another class method's name does not affect class-level availability
    nested_del_stmts = ast.parse(
        "def callback():\n"
        "    nonlocal state\n"
        "    state += 1\n"
        "class Example:\n"
        "    def callback():\n"
        "        return 42\n"
        "    def another():\n"
        "        del callback\n"
        "    result = callback()\n"
    ).body
    outer_cb_1 = nested_del_stmts[0]
    cls_1 = nested_del_stmts[1]
    assert isinstance(cls_1, ast.ClassDef)
    uncond_1 = _extract_class_body_unconditional_def_names(cls_1)
    assert "callback" in uncond_1
    _, esc_ids_1, exec_ids_1 = _collect_escaped_and_executed_intra_unit_defs(
        nested_del_stmts, frozenset()
    )
    assert id(outer_cb_1) not in esc_ids_1
    assert id(outer_cb_1) not in exec_ids_1

    # 2. Class-body deletion followed by a later definition restores class-level availability
    del_then_def_stmts = ast.parse(
        "def callback():\n"
        "    nonlocal state\n"
        "    state += 1\n"
        "class Example:\n"
        "    del callback\n"
        "    def callback():\n"
        "        return 42\n"
        "    result = callback()\n"
    ).body
    outer_cb_2 = del_then_def_stmts[0]
    cls_2 = del_then_def_stmts[1]
    assert isinstance(cls_2, ast.ClassDef)
    uncond_2 = _extract_class_body_unconditional_def_names(cls_2)
    assert "callback" in uncond_2
    _, esc_ids_2, exec_ids_2 = _collect_escaped_and_executed_intra_unit_defs(
        del_then_def_stmts, frozenset()
    )
    assert id(outer_cb_2) not in esc_ids_2
    assert id(outer_cb_2) not in exec_ids_2

    # 3. Class-body definition followed by deletion before use falls back to outer scope
    def_then_del_stmts = ast.parse(
        "def callback():\n"
        "    nonlocal state\n"
        "    state += 1\n"
        "class Example:\n"
        "    def callback():\n"
        "        return 42\n"
        "    del callback\n"
        "    result = callback()\n"
    ).body
    outer_cb_3 = def_then_del_stmts[0]
    cls_3 = def_then_del_stmts[1]
    assert isinstance(cls_3, ast.ClassDef)
    uncond_3 = _extract_class_body_unconditional_def_names(cls_3)
    assert "callback" not in uncond_3
    _, _, exec_ids_3 = _collect_escaped_and_executed_intra_unit_defs(
        def_then_del_stmts, frozenset()
    )
    assert id(outer_cb_3) in exec_ids_3


def test_span_line_index_missing_end_positions_and_duplicate_boundary_statements() -> None:
    """Covers missing end_lineno before unit, same-line boundary deduplication, and ambiguous identical boundary statements."""
    from pydoppelgangerhunt.fixer._df_span_index import (
        _get_span_line_index,
        _has_unresolved_span_bounds,
        _resolve_unit_col_bounds,
    )

    clear_dataflow_cache()

    # 1. Synthetic AST node with missing end_lineno well before extracted unit
    tree_missing = ast.parse(
        "def outer():\n"
        "    early = 1\n"
        "    mid = 2\n"
        "    unit_var = 3\n"
        "    return unit_var\n"
    )
    outer_fn = tree_missing.body[0]
    assert isinstance(outer_fn, ast.FunctionDef)
    early_stmt = outer_fn.body[0]
    early_stmt.end_lineno = None
    assert _has_unresolved_span_bounds(outer_fn, 4, 4, 4, 16, [outer_fn.body[2]]) is True

    # 2. iter_boundary_nodes deduplicates by node identity when u_start == u_end
    clear_dataflow_cache()
    same_line_tree = ast.parse("def f():\n    a = 1; b = a + 2\n")
    idx = _get_span_line_index(same_line_tree)
    entries = idx.iter_boundary_nodes(2, 2)
    node_ids = [id(node) for node in entries]
    assert len(node_ids) == len(set(node_ids))

    # 3. Multiple identical boundary statements on the same line reject ambiguous column inference
    ambig_src = "def f():\n    x = 1; x = 1\n    return x\n"
    ambig_tree = ast.parse(ambig_src)
    ambig_fn = ambig_tree.body[0]
    assert isinstance(ambig_fn, ast.FunctionDef)
    cand_stmt = [ast.parse("x = 1\n").body[0]]
    s_col, e_col = _resolve_unit_col_bounds(cand_stmt, ambig_tree, 2, 2, None, None)
    assert (s_col, e_col) == (None, None)
    assert _has_unresolved_span_bounds(ambig_fn, 2, 2, s_col, e_col, cand_stmt) is True


@pytest.mark.parametrize(
    ("scenario_id", "pre_setup", "post_escape"),
    [
        (
            "list_carrier_rebound_alias",
            (
                "    callbacks = [reader]\n"
                "    alias = callbacks\n"
            ),
            "    return alias\n",
        ),
        (
            "multiple_chained_container_aliases",
            (
                "    callbacks = [reader]\n"
                "    alias_one = callbacks\n"
                "    alias_two = alias_one\n"
            ),
            "    return alias_two\n",
        ),
        (
            "container_mutation_after_aliasing_via_origin",
            (
                "    callbacks = []\n"
                "    alias = callbacks\n"
                "    callbacks.append(reader)\n"
            ),
            "    return alias\n",
        ),
        (
            "container_mutation_after_aliasing_via_alias_append",
            (
                "    callbacks = []\n"
                "    alias = callbacks\n"
                "    alias.append(reader)\n"
            ),
            "    return callbacks\n",
        ),
        (
            "container_augassign_mutation_via_alias",
            (
                "    callbacks = []\n"
                "    alias = callbacks\n"
                "    alias += [reader]\n"
            ),
            "    return callbacks\n",
        ),
        (
            "attribute_reassignment_onto_holder",
            (
                "    def safe_fn():\n"
                "        return 1\n"
                "    holder = make_holder()\n"
                "    holder.cb = safe_fn\n"
                "    holder.cb = reader\n"
            ),
            "    return holder\n",
        ),
        (
            "multi_layer_factory_chain",
            (
                "    def layer_one():\n"
                "        return reader\n"
                "    def layer_two():\n"
                "        return layer_one\n"
                "    mid_factory = layer_two()\n"
                "    escaped_cb = mid_factory()\n"
            ),
            "    return escaped_cb\n",
        ),
        (
            "class_body_attribute_carrier_and_instance",
            (
                "    class Holder:\n"
                "        cb = reader\n"
                "    inst = Holder()\n"
            ),
            "    return inst\n",
        ),
        (
            "class_dynamic_attribute_assignment",
            (
                "    class Holder:\n"
                "        pass\n"
                "    Holder.cb = reader\n"
            ),
            "    return Holder\n",
        ),
        (
            "recursive_factory_call",
            (
                "    def select_cb(depth):\n"
                "        return reader if depth == 0 else select_cb(depth - 1)\n"
                "    chosen = select_cb(2)\n"
            ),
            "    return chosen\n",
        ),
        (
            "conditional_carrier_assignment",
            (
                "    if flag:\n"
                "        carrier = [reader]\n"
                "    else:\n"
                "        carrier = []\n"
            ),
            "    return carrier\n",
        ),
        (
            "replaced_carrier_after_aliasing_still_escapes",
            (
                "    callbacks = [reader]\n"
                "    saved = callbacks\n"
                "    callbacks = []\n"
            ),
            "    return saved\n",
        ),
        (
            "tuple_and_loop_unpacking_carriers",
            (
                "    first_cb, _other = (reader, 0)\n"
                "    chosen_cb = None\n"
                "    for loop_cb in [first_cb]:\n"
                "        chosen_cb = loop_cb\n"
            ),
            "    return chosen_cb\n",
        ),
    ],
)
def test_adversarial_closure_carrier_alias_propagation_rejects_escaped_cell_mutations(
    tmp_path: Path,
    scenario_id: str,
    pre_setup: str,
    post_escape: str,
) -> None:
    """Verifies closure-carrier alias, container-mutation, factory, class, and unpacking graphs block cell severance."""
    from pydoppelgangerhunt.fixer import collect_downstream_read_names

    clear_dataflow_cache()
    loop_unit_src = (
        "    for item in items:\n"
        "        value = item * 2\n"
        "        step = value + 1\n"
    )
    fn_a = (
        "def outer_alpha(items, flag, make_holder):\n"
        "    def reader():\n"
        "        return value\n"
        f"{pre_setup}"
        f"{loop_unit_src}"
        f"{post_escape}"
    )
    fn_b = fn_a.replace("outer_alpha", "outer_beta")
    full_src = f"{fn_a}\n{fn_b}"
    mod_file = tmp_path / f"carrier_{scenario_id}.py"
    mod_file.write_text(full_src, encoding="utf-8")

    fn_a_lines = fn_a.splitlines()
    u1_start = next(
        idx for idx, ln in enumerate(fn_a_lines, start=1) if ln.strip() == "for item in items:"
    )
    u1_end = u1_start + 2
    offset_b = len(fn_a_lines) + 1
    u2_start = u1_start + offset_b
    u2_end = u1_end + offset_b

    for mode in ("strict", "lenient"):
        u1 = {
            "file": str(mod_file),
            "start": u1_start,
            "end": u1_end,
            "kind": "compound_block",
            "source_text": full_src,
            "source_code": loop_unit_src,
            "closure_strictness": mode,
        }
        u2 = {
            "file": str(mod_file),
            "start": u2_start,
            "end": u2_end,
            "kind": "compound_block",
            "source_text": full_src,
            "source_code": loop_unit_src,
            "closure_strictness": mode,
        }
        sc1 = inspect_single_unit_scope(u1, repo_root=str(tmp_path))
        sc2 = inspect_single_unit_scope(u2, repo_root=str(tmp_path))
        assert "severed_closure_cell" in sc1["control_flow_hazards"], (scenario_id, mode)
        assert resolve_clone_pair_outputs(u1, u2, sc1, sc2, repo_root=str(tmp_path)) is None
        patch = generate_refactoring_patch(
            [(1.0, u1, u2)],
            repo_root=str(tmp_path),
            replace_clones=True,
            closure_strictness=mode,
        )
        assert patch == "", (scenario_id, mode)

    downstream_strict = collect_downstream_read_names(
        full_src,
        {"start": u1_start, "end": u1_end},
        candidates={"value", "step"},
        closure_strictness="strict",
    )
    assert downstream_strict is not None and "value" in downstream_strict, scenario_id

    downstream_lenient = collect_downstream_read_names(
        full_src,
        {"start": u1_start, "end": u1_end},
        candidates={"value", "step"},
        closure_strictness="lenient",
    )
    assert downstream_lenient is not None and "value" not in downstream_lenient, scenario_id

    # Also verify nested `nonlocal value` mutator body inside the same escaped carrier graph is blocked
    nonlocal_fn_src = (
        "def outer_nl_alpha(flag, make_holder):\n"
        "    value = 0\n"
        "    def reader():\n"
        "        return value\n"
        f"{pre_setup}"
        "    def process():\n"
        "        nonlocal value\n"
        "        value += 1\n"
        "        return value\n"
        "    process()\n"
        f"{post_escape}"
    )
    nl_lines = nonlocal_fn_src.splitlines()
    nl_start = next(
        idx for idx, ln in enumerate(nl_lines, start=1) if ln.strip() == "def process():"
    )
    nl_end = nl_start + 3
    nl_sc = inspect_single_unit_scope(
        {
            "start": nl_start,
            "end": nl_end,
            "kind": "closure",
            "source_text": nonlocal_fn_src,
            "source_code": (
                "    def process():\n"
                "        nonlocal value\n"
                "        value += 1\n"
                "        return value\n"
            ),
            "closure_strictness": "lenient",
        }
    )
    assert "severed_closure_cell" in nl_sc["control_flow_hazards"], scenario_id


def test_carrier_alias_rebinding_and_non_closure_class_negative_controls() -> None:
    """Verifies rebinding an alias variable does not retroactively taint the original container or plain data classes."""
    clear_dataflow_cache()
    # Rebinding `alias = reader` does NOT mutate `callbacks = []`, so in lenient mode `return callbacks` is safe
    rebind_only_src = (
        "def outer_rebind_only(items):\n"
        "    value = 0\n"
        "    def reader():\n"
        "        return value\n"
        "    callbacks = []\n"
        "    alias = callbacks\n"
        "    alias = reader\n"
        "    for item in items:\n"
        "        value = value + item\n"
        "    return callbacks\n"
    )
    sc_lenient = inspect_single_unit_scope(
        {
            "start": 8,
            "end": 9,
            "kind": "compound_block",
            "source_text": rebind_only_src,
            "source_code": "    for item in items:\n        value = value + item\n",
            "closure_strictness": "lenient",
        },
        tree=ast.parse(rebind_only_src),
    )
    assert "severed_closure_cell" not in sc_lenient["control_flow_hazards"]

    # Plain class without closures reading `value` eagerly at class creation does not make `inst` a closure carrier
    plain_cls_src = (
        "def outer_plain_class(items):\n"
        "    value = 10\n"
        "    class Snapshot:\n"
        "        initial = value\n"
        "    inst = Snapshot()\n"
        "    for item in items:\n"
        "        value = value + item\n"
        "    return inst\n"
    )
    sc_plain = inspect_single_unit_scope(
        {
            "start": 6,
            "end": 7,
            "kind": "compound_block",
            "source_text": plain_cls_src,
            "source_code": "    for item in items:\n        value = value + item\n",
            "closure_strictness": "lenient",
        },
        tree=ast.parse(plain_cls_src),
    )
    assert "severed_closure_cell" not in sc_plain["control_flow_hazards"]


_ATTR_FACTORY_CLASS_SRC = (
    "    class Factory:\n"
    "        def make(self):\n"
    "            return lambda: value\n"
    "        def read(self):\n"
    "            return value\n"
)
_ATTR_FACTORY_GETTER_SRC = "    def get_factory():\n        return Factory()\n"


def _attr_factory_unit_scopes(
    tmp_path: Path, scenario_id: str, pre_setup: str, in_unit_expr: str
) -> list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]]:
    """Builds a duplicated outer function whose loop unit rebinds `value` then evaluates in_unit_expr.

    Returns (mode, unit_a, unit_b, scope_a) for every closure strictness mode.
    """
    loop_unit_src = (
        "    for item in items:\n"
        "        value = item * 2\n"
        f"        step = {in_unit_expr}\n"
    )
    fn_a = (
        "def outer_alpha(self, items):\n"
        "    value = 0\n"
        f"{pre_setup}"
        f"{loop_unit_src}"
        "    return value, step\n"
    )
    fn_b = fn_a.replace("outer_alpha", "outer_beta")
    full_src = f"{fn_a}\n{fn_b}"
    mod_file = tmp_path / f"attr_factory_{scenario_id}.py"
    mod_file.write_text(full_src, encoding="utf-8")
    fn_a_lines = fn_a.splitlines()
    u1_start = next(
        idx for idx, ln in enumerate(fn_a_lines, start=1) if ln.strip() == "for item in items:"
    )
    offset_b = len(fn_a_lines) + 1
    results = []
    for mode in ("strict", "lenient", "pedantic"):
        base = {
            "file": str(mod_file),
            "kind": "compound_block",
            "source_text": full_src,
            "source_code": loop_unit_src,
            "closure_strictness": mode,
        }
        u1 = {**base, "start": u1_start, "end": u1_start + 2}
        u2 = {**base, "start": u1_start + offset_b, "end": u1_start + 2 + offset_b}
        results.append((mode, u1, u2, inspect_single_unit_scope(u1, repo_root=str(tmp_path))))
    return results


@pytest.mark.parametrize(
    ("scenario_id", "pre_setup", "in_unit_expr"),
    [
        pytest.param(
            "instance_method_factory_callback",
            _ATTR_FACTORY_CLASS_SRC + "    factory = Factory()\n    callback = factory.make()\n",
            "callback()",
            id="instance_method_factory_callback",
        ),
        pytest.param(
            "self_attribute_factory_callback",
            _ATTR_FACTORY_CLASS_SRC
            + "    self.factory = Factory()\n    callback = self.factory.make()\n",
            "callback()",
            id="self_attribute_factory_callback",
        ),
        pytest.param(
            "call_result_factory_callback",
            _ATTR_FACTORY_CLASS_SRC
            + _ATTR_FACTORY_GETTER_SRC
            + "    callback = get_factory().make()\n",
            "callback()",
            id="call_result_factory_callback",
        ),
        pytest.param(
            "unbound_class_method_factory_callback",
            _ATTR_FACTORY_CLASS_SRC
            + "    factory = Factory()\n    callback = Factory.make(factory)\n",
            "callback()",
            id="unbound_class_method_factory_callback",
        ),
        pytest.param(
            "instance_method_factory_list_container",
            _ATTR_FACTORY_CLASS_SRC + "    factory = Factory()\n    cbs = [factory.make()]\n",
            "cbs[0]()",
            id="instance_method_factory_list_container",
        ),
        pytest.param(
            "self_attribute_factory_tuple_container",
            _ATTR_FACTORY_CLASS_SRC
            + "    self.factory = Factory()\n    cbs = (self.factory.make(),)\n",
            "cbs[0]()",
            id="self_attribute_factory_tuple_container",
        ),
        pytest.param(
            "call_result_factory_dict_container",
            _ATTR_FACTORY_CLASS_SRC
            + _ATTR_FACTORY_GETTER_SRC
            + "    cbs = {'key': get_factory().make()}\n",
            "cbs['key']()",
            id="call_result_factory_dict_container",
        ),
        pytest.param(
            "unbound_class_method_factory_appended_container",
            _ATTR_FACTORY_CLASS_SRC
            + "    factory = Factory()\n    cbs = []\n    cbs.append(Factory.make(factory))\n",
            "cbs[0]()",
            id="unbound_class_method_factory_appended_container",
        ),
        pytest.param(
            "inline_attribute_factory_invocation",
            _ATTR_FACTORY_CLASS_SRC + "    factory = Factory()\n",
            "factory.make()()",
            id="inline_attribute_factory_invocation",
        ),
        pytest.param(
            "instance_method_reads_cell_directly",
            _ATTR_FACTORY_CLASS_SRC + "    factory = Factory()\n",
            "factory.read()",
            id="instance_method_reads_cell_directly",
        ),
        pytest.param(
            "nested_class_method_factory",
            "    class Outer:\n"
            "        class Inner:\n"
            "            def make(self):\n"
            "                return lambda: value\n"
            "    callback = Outer.Inner().make()\n",
            "callback()",
            id="nested_class_method_factory",
        ),
        pytest.param(
            "staticmethod_factory",
            "    class Factory:\n"
            "        @staticmethod\n"
            "        def make():\n"
            "            return lambda: value\n"
            "    callback = Factory.make()\n",
            "callback()",
            id="staticmethod_factory",
        ),
    ],
)
def test_attribute_call_closure_factories_block_in_unit_cell_invocation(
    tmp_path: Path,
    scenario_id: str,
    pre_setup: str,
    in_unit_expr: str,
) -> None:
    """Verifies closures produced through attribute calls and invoked inside the unit block cell severance."""
    clear_dataflow_cache()
    for mode, u1, u2, sc1 in _attr_factory_unit_scopes(
        tmp_path, scenario_id, pre_setup, in_unit_expr
    ):
        assert "severed_closure_cell" in sc1["control_flow_hazards"], (scenario_id, mode)
        assert "cell_severing" in sc1["closure_hazard_reasons"], (scenario_id, mode)
        sc2 = inspect_single_unit_scope(u2, repo_root=str(tmp_path))
        assert resolve_clone_pair_outputs(u1, u2, sc1, sc2, repo_root=str(tmp_path)) is None
        patch = generate_refactoring_patch(
            [(1.0, u1, u2)],
            repo_root=str(tmp_path),
            replace_clones=True,
            closure_strictness=mode,
        )
        assert patch == "", (scenario_id, mode)


@pytest.mark.parametrize(
    ("scenario_id", "pre_setup", "in_unit_expr"),
    [
        pytest.param(
            "factory_closure_never_captures_cell",
            "    class Factory:\n"
            "        def make(self):\n"
            "            return lambda: 1\n"
            "    factory = Factory()\n"
            "    callback = factory.make()\n",
            "callback()",
            id="factory_closure_never_captures_cell",
        ),
        pytest.param(
            "capturing_factory_not_invoked_in_unit",
            _ATTR_FACTORY_CLASS_SRC + "    factory = Factory()\n    callback = factory.make()\n",
            "item + 1",
            id="capturing_factory_not_invoked_in_unit",
        ),
        pytest.param(
            "unrelated_callable_invoked_in_unit",
            _ATTR_FACTORY_CLASS_SRC
            + "    factory = Factory()\n"
            "    callback = factory.make()\n"
            "    def unrelated():\n"
            "        return 1\n"
            "    other = unrelated\n",
            "other()",
            id="unrelated_callable_invoked_in_unit",
        ),
    ],
)
def test_attribute_call_closure_factory_negative_controls_do_not_flag_severance(
    tmp_path: Path,
    scenario_id: str,
    pre_setup: str,
    in_unit_expr: str,
) -> None:
    """Verifies attribute-call carrier tracking stays precise when no captured cell is reachable from the unit."""
    clear_dataflow_cache()
    for mode, _u1, _u2, sc1 in _attr_factory_unit_scopes(
        tmp_path, scenario_id, pre_setup, in_unit_expr
    ):
        assert "severed_closure_cell" not in sc1["control_flow_hazards"], (scenario_id, mode)


@pytest.mark.parametrize(
    ("case_id", "class_body_src", "expect_x_uncond_def"),
    [
        pytest.param(
            "compound_del_then_call_uses_outer_before_def",
            (
                "    if cond:\n"
                "        del x; x()\n"
                "    def x(self):\n"
                "        return 1\n"
            ),
            False,
            id="compound_del_then_call_uses_outer_before_def",
        ),
        pytest.param(
            "negative_rebound_before_subsequent_read",
            (
                "    if cond:\n"
                "        del x\n"
                "    x = 10\n"
                "    y = x\n"
            ),
            True,
            id="negative_rebound_before_subsequent_read",
        ),
    ],
)
def test_class_body_unconditional_def_compound_delete_before_use(
    case_id: str,
    class_body_src: str,
    expect_x_uncond_def: bool,
) -> None:
    """Verifies compound 'del x; x()' marks x as used when unbound rather than masked by later rebinding."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _extract_class_body_unconditional_def_names,
    )

    cls_node = ast.parse(f"class Worker:\n{class_body_src}").body[0]
    assert isinstance(cls_node, ast.ClassDef)
    uncond = _extract_class_body_unconditional_def_names(cls_node)
    assert ("x" in uncond) is expect_x_uncond_def, case_id


@pytest.mark.parametrize(
    ("case_id", "fn_src", "unit_bounds", "expect_severed", "expect_live_output"),
    [
        pytest.param(
            "container_alias_extend_lambda_read_in_unit",
            (
                "def outer(items):\n"
                "    result = 0\n"
                "    callbacks = []\n"
                "    other = callbacks\n"
                "    other.extend([lambda: result])\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = callbacks[0]()\n"
                "    return step\n"
            ),
            (6, 8),
            True,
            None,
            id="container_alias_extend_lambda_in_unit",
        ),
        pytest.param(
            "nested_fn_mutating_container_alias_called_in_unit",
            (
                "def outer(items):\n"
                "    result = 0\n"
                "    callbacks = []\n"
                "    other = callbacks\n"
                "    def register():\n"
                "        def cb():\n"
                "            return result\n"
                "        other.append(cb)\n"
                "    register()\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = callbacks[0]()\n"
                "    return step\n"
            ),
            (10, 12),
            True,
            None,
            id="nested_fn_mutating_container_alias_in_unit",
        ),
        pytest.param(
            "nested_fn_mutating_container_alias_post_unit_liveness",
            (
                "def outer(x, run_all):\n"
                "    callbacks = []\n"
                "    other = callbacks\n"
                "    def register():\n"
                "        def cb():\n"
                "            return result\n"
                "        other.append(cb)\n"
                "    register()\n"
                "    result = x + 1\n"
                "    step = result * 2\n"
                "    run_all(callbacks)\n"
                "    return step\n"
            ),
            (9, 10),
            False,
            "result",
            id="nested_fn_mutating_container_alias_post_unit_output",
        ),
        pytest.param(
            "nested_class_method_mutating_container_alias_called_in_unit",
            (
                "def outer(items):\n"
                "    result = 0\n"
                "    callbacks = []\n"
                "    other = callbacks\n"
                "    class Registrar:\n"
                "        def add(self):\n"
                "            other.append(lambda: result)\n"
                "    reg = Registrar()\n"
                "    reg.add()\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = callbacks[0]()\n"
                "    return step\n"
            ),
            (10, 12),
            True,
            None,
            id="nested_class_method_mutating_container_alias",
        ),
        pytest.param(
            "rebind_original_after_alias_escape_and_append",
            (
                "def outer(items):\n"
                "    result = 0\n"
                "    callbacks = []\n"
                "    other = callbacks\n"
                "    callbacks = []\n"
                "    other.append(lambda: result)\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = other[0]()\n"
                "    return step\n"
            ),
            (7, 9),
            True,
            None,
            id="rebind_original_after_alias_escape",
        ),
        pytest.param(
            "local_class_attribute_carrier_called_in_unit",
            (
                "def outer(items):\n"
                "    result = 0\n"
                "    class Registry:\n"
                "        callbacks = []\n"
                "    Registry.callbacks.append(lambda: result)\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = Registry.callbacks[0]()\n"
                "    return step\n"
            ),
            (6, 8),
            True,
            None,
            id="local_class_attribute_carrier",
        ),
        pytest.param(
            "recursive_closure_factory_capturing_unit_store",
            (
                "def outer(items):\n"
                "    result = 0\n"
                "    def make_callback(depth):\n"
                "        if depth <= 0:\n"
                "            return lambda: result\n"
                "        return make_callback(depth - 1)\n"
                "    cb = make_callback(2)\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = cb()\n"
                "    return step\n"
            ),
            (8, 10),
            True,
            None,
            id="recursive_closure_factory",
        ),
        pytest.param(
            "recursive_factory_with_container_alias_escaping",
            (
                "def outer(items):\n"
                "    result = 0\n"
                "    callbacks = []\n"
                "    other = callbacks\n"
                "    def build(n, target):\n"
                "        if n <= 0:\n"
                "            target.append(lambda: result)\n"
                "            return target\n"
                "        return build(n - 1, target)\n"
                "    out = build(1, other)\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = callbacks[0]() + out[0]()\n"
                "    return step\n"
            ),
            (11, 13),
            True,
            None,
            id="recursive_factory_with_container_alias",
        ),
        pytest.param(
            "closure_carrier_mutation_inside_suppressing_with",
            (
                "import contextlib\n"
                "def outer(items):\n"
                "    result = 0\n"
                "    callbacks = []\n"
                "    other = callbacks\n"
                "    with contextlib.suppress(RuntimeError):\n"
                "        other.append(lambda: result)\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = callbacks[0]()\n"
                "    return step\n"
            ),
            (8, 10),
            True,
            None,
            id="closure_carrier_mutation_inside_suppressing_with",
        ),
        pytest.param(
            "negative_control_unused_container_alias_unrelated_var",
            (
                "def outer(items, fn):\n"
                "    other_var = 0\n"
                "    callbacks = []\n"
                "    other = callbacks\n"
                "    other.append(lambda: other_var)\n"
                "    for item in items:\n"
                "        result = item * 2\n"
                "        step = fn(result)\n"
                "    return step\n"
            ),
            (6, 8),
            False,
            None,
            id="negative_control_unrelated_closure_var",
        ),
    ],
)
def test_closure_carrier_aliases_recursive_factories_and_with_interactions(
    case_id: str,
    fn_src: str,
    unit_bounds: tuple[int, int],
    expect_severed: bool,
    expect_live_output: Optional[str],
) -> None:
    """Verifies closure carriers via aliases, nested mutators, class attrs, recursive factories, and suppressing with blocks."""
    for mode in ("strict", "pedantic"):
        clear_dataflow_cache()
        sc = inspect_single_unit_scope(
            {
                "name": f"sub_{case_id}",
                "kind": "compound_block",
                "start": unit_bounds[0],
                "end": unit_bounds[1],
                "source_text": fn_src,
                "closure_strictness": mode,
            }
        )
        assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, (
            case_id,
            mode,
            sc,
        )
        if expect_live_output is not None:
            assert expect_live_output in sc["outputs"], (case_id, mode, sc)


@pytest.mark.parametrize(
    ("case_id", "fn_src", "unit_bounds", "expect_severed"),
    [
        pytest.param(
            "bare_attr_decorator_callbacks_append",
            (
                "def outer(items, callbacks):\n"
                "    total = 0\n"
                "    @callbacks.append\n"
                "    def on_event():\n"
                "        return total\n"
                "    for item in items:\n"
                "        total = item + 1\n"
                "        res = callbacks[0]()\n"
                "    return res\n"
            ),
            (6, 8),
            True,
            id="bare_attr_decorator_callbacks_append",
        ),
        pytest.param(
            "subscript_attr_decorator_registry_register",
            (
                "def outer(items, registry):\n"
                "    total = 0\n"
                "    @registry[0].register\n"
                "    def on_event():\n"
                "        return total\n"
                "    for item in items:\n"
                "        total = item + 1\n"
                "        res = registry[0]()\n"
                "    return res\n"
            ),
            (6, 8),
            True,
            id="subscript_attr_decorator_registry_register",
        ),
        pytest.param(
            "call_decorator_with_container_positional_arg",
            (
                "def outer(items, register, callbacks):\n"
                "    total = 0\n"
                "    @register(callbacks)\n"
                "    def on_event():\n"
                "        return total\n"
                "    for item in items:\n"
                "        total = item + 1\n"
                "        res = callbacks[0]()\n"
                "    return res\n"
            ),
            (6, 8),
            True,
            id="call_decorator_with_container_positional_arg",
        ),
        pytest.param(
            "call_decorator_with_keyword_box_attr",
            (
                "def outer(items, register, box):\n"
                "    total = 0\n"
                "    @register(sink=box.items)\n"
                "    def on_event():\n"
                "        return total\n"
                "    for item in items:\n"
                "        total = item + 1\n"
                "        res = box.items[0]()\n"
                "    return res\n"
            ),
            (6, 8),
            True,
            id="call_decorator_with_keyword_box_attr",
        ),
        pytest.param(
            "nested_factory_bare_attr_decorator_carrier",
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    callbacks = []\n"
                "    def install():\n"
                "        @callbacks.append\n"
                "        def on_event():\n"
                "            return total\n"
                "    install()\n"
                "    for item in items:\n"
                "        total = item + 1\n"
                "        res = callbacks[0]()\n"
                "    return res\n"
            ),
            (9, 11),
            True,
            id="nested_factory_bare_attr_decorator_carrier",
        ),
        pytest.param(
            "enclosing_local_class_method_bare_attr_decorator",
            (
                "def outer(items, callbacks):\n"
                "    total = 0\n"
                "    class Worker:\n"
                "        @callbacks.append\n"
                "        def on_event(self):\n"
                "            return total\n"
                "        def run(self):\n"
                "            nonlocal total\n"
                "            for item in items:\n"
                "                total = item + 1\n"
                "                res = callbacks[0]()\n"
                "            return res\n"
                "    return Worker()\n"
            ),
            (9, 11),
            True,
            id="enclosing_local_class_method_bare_attr_decorator",
        ),
        pytest.param(
            "negative_control_decorated_pure_fn_with_unrelated_mutation",
            (
                "def outer(items, callbacks):\n"
                "    other_var = 0\n"
                "    def pure_deco(fn):\n"
                "        return fn\n"
                "    def install():\n"
                "        @callbacks.append\n"
                "        def pure_fn(x):\n"
                "            return len(x)\n"
                "        return pure_deco(lambda: other_var)\n"
                "    install()\n"
                "    for item in items:\n"
                "        total = item + 1\n"
                "        res = callbacks[0]([total])\n"
                "    return res\n"
            ),
            (11, 13),
            False,
            id="negative_control_decorated_pure_fn_with_unrelated_mutation",
        ),
    ],
)
def test_decorator_carrier_links_and_factory_propagation(
    case_id: str,
    fn_src: str,
    unit_bounds: tuple[int, int],
    expect_severed: bool,
) -> None:
    """Verifies bare/attribute/subscript/call decorators create carrier closure links cleanly."""
    for mode in ("strict", "pedantic"):
        clear_dataflow_cache()
        sc = inspect_single_unit_scope(
            {
                "name": f"sub_{case_id}",
                "kind": "compound_block",
                "start": unit_bounds[0],
                "end": unit_bounds[1],
                "source_text": fn_src,
                "closure_strictness": mode,
            }
        )
        assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, (
            case_id,
            mode,
            sc,
        )


@pytest.mark.parametrize(
    ("captured_in_cb", "unreturned_muts", "expect_severed"),
    [
        pytest.param("x", True, True, id="outer_cb_capturing_x_blocks_when_comp_target_shadows_cb"),
        pytest.param(
            "x",
            False,
            False,
            id="negative_control_shadowed_cb_not_falsely_treated_as_referenced_when_returned",
        ),
        pytest.param(
            "y",
            True,
            False,
            id="negative_control_shadowed_cb_capturing_unrelated_y_not_falsely_flagged",
        ),
    ],
)
def test_shadowed_outer_sibling_closure_preserved_for_unreturned_mutations(
    captured_in_cb: str,
    unreturned_muts: bool,
    expect_severed: bool,
) -> None:
    """Verifies inner shadowing of sibling closure name demotes s_name to None without dropping captured vars."""
    from pydoppelgangerhunt.fixer._df_scope_ctx import _EnclosingFnCellInfo
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _check_sibling_closure_sharing,
        _collect_unshadowed_chain_closure_info,
    )

    src = (
        "def outer(items):\n"
        "    x = 0\n"
        "    y = 0\n"
        "    def cb():\n"
        f"        return {captured_in_cb}\n"
        "    res = [\n"
        "        [(x := i + cb) for i in items]\n"
        "        for cb in (1, 2)\n"
        "    ]\n"
        "    return res, cb, y\n"
    )
    comp_marker = "[(x := i + cb) for i in items]"
    comp_lineno, comp_line = next(
        (idx, ln)
        for idx, ln in enumerate(src.splitlines(), start=1)
        if comp_marker in ln
    )
    s_col = len(comp_line[: comp_line.index(comp_marker)].encode("utf-8"))
    e_col = s_col + len(comp_marker.encode("utf-8"))

    clear_dataflow_cache()
    if unreturned_muts:
        sc = inspect_single_unit_scope(
            {
                "name": "inner_comp",
                "kind": "comprehension",
                "start": comp_lineno,
                "end": comp_lineno,
                "start_col": s_col,
                "end_col": e_col,
                "source_text": src,
                "closure_strictness": "strict",
            }
        )
        assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc


    # Direct invariant check on _collect_unshadowed_chain_closure_info & Check 4
    outer_info = _EnclosingFnCellInfo(
        fn_locals=frozenset({"x", "y", "cb"}),
        pre_bound=frozenset(),
        pre_mutated=frozenset(),
        post_mutated=frozenset(),
        post_reads=frozenset(),
        loop_mutated=frozenset(),
        sibling_closures=(("cb", frozenset({captured_in_cb}), frozenset()),),
        all_sibling_nonlocal_mutations=frozenset(),
    )
    mid_info = _EnclosingFnCellInfo(
        fn_locals=frozenset({"cb"}),
        pre_bound=frozenset(),
        pre_mutated=frozenset(),
        post_mutated=frozenset(),
        post_reads=frozenset(),
        loop_mutated=frozenset(),
        sibling_closures=(),
        all_sibling_nonlocal_mutations=frozenset(),
    )
    unshadowed = _collect_unshadowed_chain_closure_info([outer_info, mid_info])
    assert unshadowed.sib_closures == [(None, {captured_in_cb}, set())]
    assert (
        _check_sibling_closure_sharing(
            eff_input_set={"cb", "items"},
            sub_mutated={"x"},
            chain_infos=[outer_info, mid_info],
            unreturned_mutations=unreturned_muts,
            is_lenient=False,
        )
        is expect_severed
    )


@pytest.mark.parametrize(
    ("stmt_src", "expected_escape"),
    [
        ("return self.__dict__['cb']()", True),
        ("return self.__class__.cb(self)", True),
        ("self.__dict__['cb'] = fn", True),
        ("self.__class__ = Other", True),
        ("setattr(self, '__class__', Other)", True),
        ("setattr(self, '__dict__', {})", True),
        ("return self.safe_val()", False),
    ],
)
def test_extract_receiver_usage_marks_class_and_dict_as_bare_escape(
    stmt_src: str,
    expected_escape: bool,
) -> None:
    """Verifies receiver __class__ and __dict__ attribute accesses mark bare_escape True."""
    from pydoppelgangerhunt.fixer._df_cell_receivers import (
        _extract_receiver_usage_in_method,
    )

    fn_node = ast.parse(f"def run(self, fn):\n    {stmt_src}\n").body[0]
    _loads, _stores, bare_escape = _extract_receiver_usage_in_method(fn_node, "self")
    assert bare_escape is expected_escape


@pytest.mark.parametrize(
    ("sibling_body", "helper_body", "run_access", "expect_severed"),
    [
        pytest.param(
            "total",
            "pass",
            "self.__dict__['cb'](self)",
            True,
            id="self_dict_subscript_call_exposes_sibling_closure",
        ),
        pytest.param(
            "total",
            "pass",
            "self.__class__.cb(self)",
            True,
            id="self_class_attribute_call_exposes_sibling_closure",
        ),
        pytest.param(
            "total",
            "pass",
            "setattr(self, '__dict__', {'cb': self.cb})",
            True,
            id="setattr_self_dict_exposes_sibling_closure",
        ),
        pytest.param(
            "total",
            "return self.__dict__['cb']()",
            "self.helper()",
            True,
            id="adversarial_transitive_helper_self_dict_escape",
        ),
        pytest.param(
            "total",
            "return 1",
            "self.helper()",
            False,
            id="control_normal_method_call_ignores_uncalled_sibling_closure",
        ),
        pytest.param(
            "1",
            "pass",
            "self.__class__.__name__",
            False,
            id="control_receiver_escape_with_pure_siblings_is_safe",
        ),
    ],
)
def test_local_class_receiver_class_and_dict_escape_triggers_closure_hazard(
    sibling_body: str,
    helper_body: str,
    run_access: str,
    expect_severed: bool,
) -> None:
    """Verifies local base-less class methods propagate sibling closure reads through self.__dict__ and self.__class__."""
    src = (
        "def outer(items):\n"
        "    total = 0\n"
        "    class Worker:\n"
        "        def cb(self):\n"
        f"            return {sibling_body}\n"
        "        def helper(self):\n"
        f"            {helper_body}\n"
        "        def run(self):\n"
        "            nonlocal total\n"
        "            for item in items:\n"
        "                total = item + 1\n"
        f"                res = {run_access}\n"
        "            return res\n"
        "    return Worker().run()\n"
    )
    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "for item in items:" in ln
    )
    loop_end = next(
        idx for idx, ln in enumerate(lines, start=1) if f"res = {run_access}" in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "worker_loop",
            "kind": "compound_block",
            "start": loop_start,
            "end": loop_end,
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc



@pytest.mark.parametrize(
    ("helper_def", "run_sig", "run_access", "expect_severed"),
    [
        pytest.param(
            "def helper(*args):\n            return args[0].cb()",
            "self",
            "self.helper()",
            True,
            id="vararg_sibling_method_receiver_access",
        ),
        pytest.param(
            "cb_attr = lambda *args: args[0].cb()",
            "self",
            "self.cb_attr()",
            True,
            id="vararg_class_attr_lambda_receiver_access",
        ),
        pytest.param(
            "def helper(self):\n            return 1",
            "*args",
            "args[0].cb()",
            True,
            id="vararg_enclosing_method_receiver_access",
        ),
        pytest.param(
            "@staticmethod\n        def helper(*args):\n            return args[0].cb()",
            "self",
            "self.helper()",
            False,
            id="control_staticmethod_vararg_ignored",
        ),
        pytest.param(
            "def helper(*args):\n            return 1",
            "self",
            "self.helper()",
            False,
            id="control_unused_vararg_does_not_escape",
        ),
        pytest.param(
            "cb_pure = lambda *args: 1",
            "self",
            "self.cb_pure()",
            False,
            id="control_unused_vararg_lambda_safe",
        ),
    ],
)
def test_vararg_only_method_and_lambda_receivers_propagate_sibling_closures(
    helper_def: str,
    run_sig: str,
    run_access: str,
    expect_severed: bool,
) -> None:
    """Verifies non-staticmethod *args methods and lambdas propagate sibling closure hazards."""
    src = (
        "def outer(items):\n"
        "    total = 0\n"
        "    class Worker:\n"
        "        def cb(self):\n"
        "            return total\n"
        f"        {helper_def}\n"
        f"        def run({run_sig}):\n"
        "            nonlocal total\n"
        "            res = None\n"
        "            for item in items:\n"
        "                total = item + 1\n"
        f"                res = {run_access}\n"
        "            return res\n"
        "    return Worker().run()\n"
    )
    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "for item in items:" in ln
    )
    loop_end = next(
        idx for idx, ln in enumerate(lines, start=1) if f"res = {run_access}" in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "worker_vararg_loop",
            "kind": "compound_block",
            "start": loop_start,
            "end": loop_end,
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc



@pytest.mark.parametrize(
    ("call_src", "expect_targets", "expected_val_repr"),
    [
        pytest.param(
            "setattr(holder, 'cb', reader)",
            {"holder"},
            "reader",
            id="builtin_setattr_call",
        ),
        pytest.param(
            "builtins.setattr(holder, 'cb', reader)",
            {"holder"},
            "reader",
            id="qualified_builtins_setattr_call",
        ),
        pytest.param(
            "setattr(holder.nested, 'cb', reader)",
            {"holder"},
            "reader",
            id="dotted_receiver_setattr_call",
        ),
        pytest.param(
            "setattr(holder, *attr_val)",
            {"holder"},
            "attr_val",
            id="starred_args_setattr_call",
        ),
        pytest.param(
            "getattr(holder, 'cb', reader)",
            None,
            None,
            id="negative_getattr_default_not_a_mutation",
        ),
        pytest.param(
            "setattr(holder, 'cb')",
            None,
            None,
            id="negative_two_arg_setattr_ignored",
        ),
    ],
)
def test_setattr_carrier_mutation_extraction_targets_receiver(
    call_src: str,
    expect_targets: Any,
    expected_val_repr: Any,
) -> None:
    """Verifies setattr/builtins.setattr extracts receiver roots while getattr and incomplete calls do not."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _extract_closure_carrier_mutation_targets_and_values,
    )

    call_node = ast.parse(call_src, mode="eval").body
    res = _extract_closure_carrier_mutation_targets_and_values(call_node)
    if expect_targets is None:
        assert res is None
    else:
        assert res is not None
        assert res[0] == expect_targets
        assert any(ast.unparse(v).lstrip("*") == expected_val_repr for v in res[1])


@pytest.mark.parametrize(
    ("attach_stmt", "expect_severed"),
    [
        pytest.param(
            "setattr(holder, 'cb', reader)",
            True,
            id="setattr_attaches_closure_reader_to_carrier",
        ),
        pytest.param(
            "builtins.setattr(holder, 'cb', reader)",
            True,
            id="builtins_setattr_attaches_closure_reader_to_carrier",
        ),
        pytest.param(
            "setattr(holder, 'cb', 42)",
            False,
            id="control_setattr_scalar_does_not_taint_carrier",
        ),
        pytest.param(
            "getattr(other_holder, 'cb', 42)",
            False,
            id="control_getattr_scalar_does_not_taint_carrier",
        ),
    ],
)
def test_setattr_closure_carrier_propagation_end_to_end(
    attach_stmt: str,
    expect_severed: bool,
) -> None:
    """Verifies setattr carrier mutations propagate enclosing closure hazards into loop extractions."""
    src = (
        "import builtins\n"
        "def outer(items, other_holder):\n"
        "    total = 0\n"
        "    holder = Box()\n"
        "    reader = lambda: total\n"
        f"    {attach_stmt}\n"
        "    for item in items:\n"
        "        total = item + 1\n"
        "        res = holder.cb()\n"
        "    return res\n"
    )
    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "for item in items:" in ln
    )
    loop_end = next(
        idx for idx, ln in enumerate(lines, start=1) if "res = holder.cb()" in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "setattr_carrier_loop",
            "kind": "compound_block",
            "start": loop_start,
            "end": loop_end,
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc



@pytest.mark.parametrize(
    ("src", "expect_severed"),
    [
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    class Base:\n"
                "        def peek(self):\n"
                "            return total\n"
                "    class Worker(Base):\n"
                "        def run(self):\n"
                "            nonlocal total\n"
                "            out = []\n"
                "            for x in items:\n"
                "                total += x\n"
                "                out.append(self.peek())\n"
                "            return out\n"
                "    return Worker().run(), total\n"
            ),
            True,
            id="same_fn_subclass_inherits_base_closure",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    class GrandBase:\n"
                "        def peek(self):\n"
                "            return total\n"
                "    class Base(GrandBase):\n"
                "        pass\n"
                "    class Worker(Base):\n"
                "        def run(self):\n"
                "            nonlocal total\n"
                "            out = []\n"
                "            for x in items:\n"
                "                total += x\n"
                "                out.append(self.peek())\n"
                "            return out\n"
                "    return Worker().run(), total\n"
            ),
            True,
            id="multi_hop_subclass_inherits_grandbase_closure",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    class Base:\n"
                "        def peek(self):\n"
                "            return total\n"
                "    def make_worker():\n"
                "        class Worker(Base):\n"
                "            def run(self):\n"
                "                nonlocal total\n"
                "                out = []\n"
                "                for x in items:\n"
                "                    total += x\n"
                "                    out.append(self.peek())\n"
                "                return out\n"
                "        return Worker().run()\n"
                "    return make_worker(), total\n"
            ),
            True,
            id="cross_function_subclass_inherits_outer_base_closure",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    class Meta(type):\n"
                "        def __call__(cls, *a, **kw):\n"
                "            return total\n"
                "    class Worker(metaclass=Meta):\n"
                "        def run(self):\n"
                "            nonlocal total\n"
                "            out = []\n"
                "            for x in items:\n"
                "                total += x\n"
                "                out.append(self.tag)\n"
                "            return out\n"
                "    return Worker().run(), total\n"
            ),
            True,
            id="subclass_metaclass_kwarg_closure_propagates",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    class Base:\n"
                "        def peek(self):\n"
                "            return 1\n"
                "    class Worker(Base):\n"
                "        def run(self):\n"
                "            nonlocal total\n"
                "            out = []\n"
                "            for x in items:\n"
                "                total += x\n"
                "                out.append(self.peek())\n"
                "            return out\n"
                "    return Worker().run(), total\n"
            ),
            False,
            id="control_pure_base_class_safe",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    class Base:\n"
                "        def peek(self):\n"
                "            return total\n"
                "    class Worker:\n"
                "        def helper(self):\n"
                "            return 1\n"
                "        def run(self):\n"
                "            nonlocal total\n"
                "            out = []\n"
                "            for x in items:\n"
                "                total += x\n"
                "                out.append(self.helper())\n"
                "            return out\n"
                "    return Worker().run(), total\n"
            ),
            False,
            id="control_uninherited_closure_class_does_not_taint_worker",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    class Base:\n"
                "        def peek(self):\n"
                "            return total\n"
                "    def make_worker():\n"
                "        class Base:\n"
                "            def peek(self):\n"
                "                return 1\n"
                "        class Worker(Base):\n"
                "            def run(self):\n"
                "                nonlocal total\n"
                "                out = []\n"
                "                for x in items:\n"
                "                    total += x\n"
                "                    out.append(self.peek())\n"
                "                return out\n"
                "        return Worker().run()\n"
                "    return make_worker(), total\n"
            ),
            False,
            id="control_shadowed_inner_pure_base_blocks_outer_base_closure",
        ),
    ],
)
def test_local_subclass_inherits_base_class_sibling_closures(
    src: str,
    expect_severed: bool,
) -> None:
    """Verifies local subclasses inherit enclosing base-class sibling closures across single, multi-hop, and nested chains."""
    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "for x in items:" in ln
    )
    loop_end = next(
        idx for idx, ln in enumerate(lines, start=1) if "out.append(" in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "subclass_loop",
            "kind": "compound_block",
            "start": loop_start,
            "end": loop_end,
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc



@pytest.mark.parametrize(
    ("src", "expect_box_carrier", "expect_severed"),
    [
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    box = []\n"
                "    def inner(len):\n"
                "        box.append(len(lambda: total))\n"
                "    inner(lambda fn: fn)\n"
                "    out = []\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out.append(box[0]())\n"
                "    return total, out\n"
            ),
            True,
            True,
            id="nested_fn_param_shadows_len_allows_closure_carrier_escape",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    box = []\n"
                "    def inner():\n"
                "        dict = lambda fn: fn\n"
                "        box.append(dict(lambda: total))\n"
                "    inner()\n"
                "    out = []\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out.append(box[0]())\n"
                "    return total, out\n"
            ),
            True,
            True,
            id="nested_fn_local_shadows_dict_allows_closure_carrier_escape",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    box = []\n"
                "    def inner(len):\n"
                "        @box.append\n"
                "        def helper():\n"
                "            return len\n"
                "    inner(1)\n"
                "    out = []\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out.append(len(box))\n"
                "    return total, out\n"
            ),
            True,
            False,
            id="nested_fn_decorator_shadowed_len_read_marks_box_carrier",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    box = []\n"
                "    class BoxHolder:\n"
                "        len = staticmethod(lambda fn: fn)\n"
                "        box.append(len(lambda: total))\n"
                "    out = []\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out.append(box[0]())\n"
                "    return total, out, BoxHolder\n"
            ),
            True,
            True,
            id="class_body_local_shadows_len_for_direct_carrier_escape",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    box = []\n"
                "    class BoxHolder:\n"
                "        len = 42\n"
                "        def helper(self):\n"
                "            box.append(len([1, 2]))\n"
                "    BoxHolder().helper()\n"
                "    out = []\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out.append(box[0])\n"
                "    return total, out\n"
            ),
            False,
            False,
            id="pep227_class_body_len_does_not_shadow_builtin_in_method",
        ),
    ],
)
def test_nested_local_and_class_shadowing_of_non_closure_builtins(
    src: str,
    expect_box_carrier: bool,
    expect_severed: bool,
) -> None:
    """Verifies nested local/class shadowing bypasses non-closure builtin exemption while respecting PEP 227."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import _extract_fn_outer_carrier_targets
    from pydoppelgangerhunt.fixer._df_scope_ctx import _get_fn_scope_context

    clear_dataflow_cache()
    mod_tree = ast.parse(src)
    outer_fn = next(n for n in mod_tree.body if isinstance(n, ast.FunctionDef))
    scope_ctx = _get_fn_scope_context(outer_fn, mod_tree=mod_tree)
    inner_scope = next(
        n
        for n in outer_fn.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
    )
    carriers = _extract_fn_outer_carrier_targets(
        inner_scope, scope_ctx=scope_ctx
    )
    assert ("box" in carriers) is expect_box_carrier

    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "for x in items:" in ln
    )
    loop_end = next(
        idx for idx, ln in enumerate(lines, start=1) if "out.append(" in ln
    )
    sc = inspect_single_unit_scope(
        {
            "name": "nested_shadow_loop",
            "kind": "compound_block",
            "start": loop_start,
            "end": loop_end,
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=mod_tree,
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc


@pytest.mark.parametrize(
    ("method_src", "expected_stored", "expected_escape"),
    [
        pytest.param(
            (
                "def run(self, custom):\n"
                "    def helper():\n"
                "        setattr = custom\n"
                "        return setattr\n"
                "    setattr(self, 'unrelated', 1)\n"
            ),
            frozenset({"unrelated"}),
            False,
            id="nested_local_setattr_shadow_before_sibling_does_not_leak",
        ),
        pytest.param(
            (
                "def run(self, custom):\n"
                "    setattr(self, 'unrelated', 1)\n"
                "    def helper():\n"
                "        setattr = custom\n"
                "        return setattr\n"
            ),
            frozenset({"unrelated"}),
            False,
            id="nested_local_setattr_shadow_after_sibling_does_not_leak",
        ),
        pytest.param(
            (
                "def run(self, custom):\n"
                "    fn = lambda setattr: setattr\n"
                "    setattr(self, 'unrelated', 1)\n"
                "    return fn\n"
            ),
            frozenset({"unrelated"}),
            False,
            id="nested_lambda_param_setattr_shadow_does_not_leak",
        ),
        pytest.param(
            (
                "def run(self, xs):\n"
                "    out = [setattr for setattr in xs]\n"
                "    setattr(self, 'unrelated', 1)\n"
                "    return out\n"
            ),
            frozenset({"unrelated"}),
            False,
            id="nested_comprehension_target_setattr_shadow_does_not_leak",
        ),
        pytest.param(
            (
                "def run(self, custom):\n"
                "    def helper(x=setattr(self, 'unrelated', 1)):\n"
                "        setattr = custom\n"
                "        return x\n"
                "    return helper\n"
            ),
            frozenset({"unrelated"}),
            False,
            id="nested_default_expr_uses_outer_unshadowed_setattr",
        ),
        pytest.param(
            (
                "def run(self, custom):\n"
                "    def helper():\n"
                "        setattr = custom\n"
                "        setattr(self, 'unrelated', 1)\n"
                "    return helper\n"
            ),
            frozenset(),
            True,
            id="control_shadowed_setattr_inside_nested_helper_marks_bare_escape",
        ),
        pytest.param(
            (
                "def run(self, custom):\n"
                "    setattr = custom\n"
                "    setattr(self, 'unrelated', 1)\n"
            ),
            frozenset(),
            True,
            id="control_outer_method_setattr_shadow_marks_bare_escape",
        ),
    ],
)
def test_extract_receiver_usage_nested_builtin_shadow_isolated_from_siblings(
    method_src: str,
    expected_stored: frozenset[str],
    expected_escape: bool,
) -> None:
    """Verifies nested scope shadowing of setattr/delattr/getattr/vars does not leak into sibling statements of the outer method."""
    from pydoppelgangerhunt.fixer._df_cell_receivers import (
        _extract_receiver_usage_in_method,
    )

    fn_node = ast.parse(method_src).body[0]
    _loads, stores, bare_escape = _extract_receiver_usage_in_method(fn_node, "self")
    assert bare_escape is expected_escape
    assert stores == expected_stored


@pytest.mark.parametrize(
    ("src", "expect_severed"),
    [
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    cb = lambda: total\n"
                "    box = []\n"
                "    def register():\n"
                "        box.append(cb)\n"
                "    register()\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out = box[0]()\n"
                "    return out\n"
            ),
            True,
            id="helper_without_local_closure_appends_outer_closure_to_box",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    cb = lambda: total\n"
                "    box = []\n"
                "    def register():\n"
                "        tmp = cb\n"
                "        box.append(tmp)\n"
                "    register()\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out = box[0]()\n"
                "    return out\n"
            ),
            True,
            id="helper_without_local_closure_relays_outer_closure_via_local_var",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    cb = lambda: total\n"
                "    box = []\n"
                "    def register():\n"
                "        nonlocal box\n"
                "        box = [cb]\n"
                "    register()\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out = box[0]()\n"
                "    return out\n"
            ),
            True,
            id="helper_without_local_closure_rebinds_nonlocal_box_with_outer_closure",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    cb = lambda: total\n"
                "    box = []\n"
                "    alias = box\n"
                "    def register():\n"
                "        alias.append(cb)\n"
                "    register()\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out = box[0]()\n"
                "    return out\n"
            ),
            True,
            id="helper_without_local_closure_mutates_aliased_outer_container",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    cb = lambda: total\n"
                "    box = []\n"
                "    class Reg:\n"
                "        def add(self):\n"
                "            box.append(cb)\n"
                "    Reg().add()\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out = box[0]()\n"
                "    return out\n"
            ),
            True,
            id="class_method_without_local_closure_appends_outer_closure",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    def make_cb():\n"
                "        return lambda: total\n"
                "    box = []\n"
                "    def register():\n"
                "        box.append(make_cb())\n"
                "    register()\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out = box[0]()\n"
                "    return out\n"
            ),
            True,
            id="helper_without_local_closure_stores_outer_factory_call_result",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    total = 0\n"
                "    box = []\n"
                "    def helper():\n"
                "        box.append(total)\n"
                "    helper()\n"
                "    for x in items:\n"
                "        total += x\n"
                "        out = box[0]\n"
                "    return out\n"
            ),
            False,
            id="control_helper_appending_non_closure_outer_scalar_is_safe",
        ),
    ],
)
def test_helper_without_local_closure_mutating_outer_carrier_with_outer_closure(
    src: str,
    expect_severed: bool,
) -> None:
    """Verifies helper functions without local closures propagate outer closure references stored into outer containers."""
    mod_tree = ast.parse(src)
    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "for x in items:" in ln
    )
    loop_end = next(
        idx for idx, ln in enumerate(lines, start=1) if "out = box[0]" in ln
    )
    for mode in ("strict", "pedantic"):
        clear_dataflow_cache()
        sc = inspect_single_unit_scope(
            {
                "name": "outer:loop",
                "kind": "compound_block",
                "start": loop_start,
                "end": loop_end,
                "source_text": src,
                "closure_strictness": mode,
            },
            tree=mod_tree,
        )
        assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, (
            mode,
            sc,
        )



def test_nested_shadowed_scope_context_forwards_precomputed_aux_nodes() -> None:
    """Verifies _get_nested_shadowed_scope_context forwards precomputed_aux_nodes from base_ctx."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (  # pylint: disable=import-outside-toplevel
        _get_nested_shadowed_scope_context,
    )
    from pydoppelgangerhunt.fixer._df_scope_ctx import (  # pylint: disable=import-outside-toplevel
        _FnScopeContext,
    )

    mod_tree = ast.parse("def outer():\n    x = 1\n    return x\n")
    fn_node = mod_tree.body[0]
    sentinel_aux: tuple[ast.AST, ...] = (fn_node, mod_tree)
    base_ctx = _FnScopeContext(
        fn_locals=frozenset({"x"}),
        parent_map={fn_node: mod_tree},
        shadowed_names=frozenset({"x"}),
        has_star_import=False,
        scope_owner=fn_node,
        mod_tree=mod_tree,
        enclosing_scopes=(mod_tree,),
        precomputed_aux_nodes=sentinel_aux,
    )
    cache: dict[frozenset[str], _FnScopeContext] = {}
    extra = frozenset({"nested_shadow"})
    derived = _get_nested_shadowed_scope_context(base_ctx, extra, cache)
    assert derived is not None
    assert derived is not base_ctx
    assert derived.precomputed_aux_nodes is sentinel_aux
    assert "nested_shadow" in derived.shadowed_names
    assert "nested_shadow" in derived.fn_locals
    # Repeat lookup returns cached derived instance; empty extra_shadows returns base_ctx unchanged
    assert _get_nested_shadowed_scope_context(base_ctx, extra, cache) is derived
    assert _get_nested_shadowed_scope_context(base_ctx, frozenset(), cache) is base_ctx


@pytest.mark.parametrize(
    ("register_stmt", "expect_severed"),
    [
        pytest.param(
            "            register_hook(self.callbacks, lambda: total)\n",
            True,
            id="positional_receiver_attr_passed_to_external_call",
        ),
        pytest.param(
            "            register_hook(*self.callbacks, lambda: total)\n",
            True,
            id="starred_receiver_attr_passed_to_external_call",
        ),
        pytest.param(
            "            register_hook(target=self.callbacks, fn=lambda: total)\n",
            True,
            id="keyword_receiver_attr_passed_to_external_call",
        ),
        pytest.param(
            "            register_hook((alias := self.callbacks), lambda: total)\n",
            True,
            id="walrus_receiver_attr_passed_to_external_call",
        ),
        pytest.param(
            "            len = register_hook\n"
            "            len(self.callbacks, lambda: total)\n",
            True,
            id="shadowed_readonly_builtin_len_on_receiver_attr_detected",
        ),
        pytest.param(
            "            _ = len(self.callbacks)\n"
            "            self.other = [lambda: total]\n",
            False,
            id="control_readonly_builtin_len_on_receiver_attr_not_mutated",
        ),
    ],
)
def test_unaliased_receiver_attr_passed_to_external_call_detected_as_carrier_mutation(
    register_stmt: str,
    expect_severed: bool,
) -> None:
    """Verifies passing self.<attr> directly to an external mutator records stored_attrs without requiring local aliasing."""
    src = (
        "def outer(items, register_hook):\n"
        "    total = 0\n"
        "    class Worker:\n"
        "        def __init__(self):\n"
        "            self.callbacks = []\n"
        "            self.other = []\n"
        "        def setup(self):\n"
        + register_stmt
        + "        def run(self):\n"
        + "            nonlocal total\n"
        + "            out = []\n"
        + "            for x in items:\n"
        + "                total += x\n"
        + "                out.append(self.callbacks[0]())\n"
        + "            return out\n"
        + "    return Worker(), total\n"
    )
    mod_tree = ast.parse(src)
    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "out = []" in ln
    )
    loop_end = (
        next(idx for idx, ln in enumerate(lines, start=1) if "return out" in ln) - 1
    )
    for mode in ("strict", "pedantic"):
        clear_dataflow_cache()
        sc = inspect_single_unit_scope(
            {
                "name": "Worker.run:loop",
                "kind": "compound_block",
                "start": loop_start,
                "end": loop_end,
                "source_text": src,
                "closure_strictness": mode,
            },
            tree=mod_tree,
        )
        assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, (
            mode,
            sc,
        )


@pytest.mark.parametrize(
    ("mod_header", "fn_setup", "attach_stmt", "expect_severed"),
    [
        pytest.param(
            "",
            "",
            "setattr(holder, 'cb', reader)",
            True,
            id="direct_setattr_taints_carrier",
        ),
        pytest.param(
            "import builtins\n",
            "",
            "builtins.setattr(holder, 'cb', reader)",
            True,
            id="direct_builtins_setattr_taints_carrier",
        ),
        pytest.param(
            "",
            "",
            "__builtins__.setattr(holder, 'cb', reader)",
            True,
            id="direct_dunder_builtins_setattr_taints_carrier",
        ),
        pytest.param(
            "",
            "",
            "setattr(holder, 'cb', 42)",
            False,
            id="control_direct_setattr_scalar_value_not_tainted",
        ),
        pytest.param(
            "import builtins\n",
            "",
            "builtins.setattr(holder, 'cb', 42)",
            False,
            id="control_builtins_setattr_scalar_value_not_tainted",
        ),
    ],
)
def test_direct_setattr_closure_carrier_propagation(
    mod_header: str,
    fn_setup: str,
    attach_stmt: str,
    expect_severed: bool,
) -> None:
    """Verifies direct setattr and builtins.setattr calls propagate closure carrier hazards within the finite guard."""
    src = (
        mod_header
        + "def outer(items):\n"
        + "    total = 0\n"
        + "    holder = Box()\n"
        + "    reader = lambda: total\n"
        + fn_setup
        + f"    {attach_stmt}\n"
        + "    for item in items:\n"
        + "        total = item + 1\n"
        + "        res = holder.cb()\n"
        + "    return res\n"
    )
    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "for item in items:" in ln
    )
    loop_end = next(
        idx for idx, ln in enumerate(lines, start=1) if "res = holder.cb()" in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "aliased_setattr_carrier_loop",
            "kind": "compound_block",
            "start": loop_start,
            "end": loop_end,
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc


@pytest.mark.parametrize(
    ("mod_header", "outer_setup", "register_body", "expect_severed"),
    [
        pytest.param(
            "def len(seq, cb):\n    seq.append(cb)\n",
            "",
            "            len(self.callbacks, lambda: total)\n",
            True,
            id="module_def_shadowing_len_taints_direct_receiver_attr_call",
        ),
        pytest.param(
            "",
            "    len = attach_cb\n",
            "            alias = self.callbacks\n            len(alias, lambda: total)\n",
            True,
            id="enclosing_fn_rebind_shadowing_len_taints_aliased_receiver_attr_call",
        ),
        pytest.param(
            "from ext_helpers import *\n",
            "",
            "            len(self.callbacks, lambda: total)\n",
            True,
            id="module_star_import_shadowing_len_taints_receiver_attr_call",
        ),
        pytest.param(
            "",
            "",
            "            len(self.callbacks)\n            _ = lambda: total\n",
            False,
            id="control_unshadowed_builtin_len_direct_attr_call_stays_clean",
        ),
        pytest.param(
            "",
            "",
            "            alias = self.callbacks\n            len(alias)\n            _ = lambda: total\n",
            False,
            id="control_unshadowed_builtin_len_aliased_attr_call_stays_clean",
        ),
    ],
)
def test_enclosing_shadowed_readonly_builtin_taints_receiver_attribute_mutation(
    mod_header: str,
    outer_setup: str,
    register_body: str,
    expect_severed: bool,
) -> None:
    """Verifies shadowing read-only builtins in enclosing/module scopes or via star imports taints receiver-attr calls."""
    src = (
        mod_header
        + "def outer(items, attach_cb):\n"
        + "    total = 0\n"
        + outer_setup
        + "    class Worker:\n"
        + "        def __init__(self):\n"
        + "            self.callbacks = []\n"
        + "        def register(self):\n"
        + register_body
        + "        def run(self):\n"
        + "            nonlocal total\n"
        + "            for item in items:\n"
        + "                total = item + 1\n"
        + "                res = self.callbacks[0]()\n"
        + "            return res\n"
        + "    return Worker\n"
    )
    lines = src.splitlines()
    loop_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "for item in items:" in ln
    )
    loop_end = next(
        idx
        for idx, ln in enumerate(lines, start=1)
        if "res = self.callbacks[0]()" in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "shadowed_readonly_builtin_receiver_loop",
            "kind": "compound_block",
            "start": loop_start,
            "end": loop_end,
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc


@pytest.mark.parametrize(
    ("src", "start_marker", "end_marker", "expect_severed"),
    [
        pytest.param(
            (
                "def outer(items):\n"
                "    scale = 1\n"
                "    box = []\n"
                "    class C:\n"
                "        cb = lambda: scale\n"
                "        box.append(cb)\n"
                "    for x in items:\n"
                "        scale = x\n"
                "        res = box[0]()\n"
                "    return res\n"
            ),
            "for x in items:",
            "res = box[0]()",
            True,
            id="class_body_closure_stored_in_outer_container_taints_loop",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    scale = 1\n"
                "    other = 2\n"
                "    box = []\n"
                "    class C:\n"
                "        cb = lambda: other\n"
                "        box.append(cb)\n"
                "    for x in items:\n"
                "        scale = x\n"
                "        res = scale + 1\n"
                "    return res\n"
            ),
            "for x in items:",
            "res = scale + 1",
            False,
            id="control_class_body_closure_capturing_unrelated_var_stays_clean",
        ),
        pytest.param(
            (
                "def outer(hook):\n"
                "    count = 0\n"
                "    def unit_host():\n"
                "        nonlocal count\n"
                "        class Helper:\n"
                "            d = hook\n"
                "            def m(self):\n"
                "                nonlocal count\n"
                "                count += 1\n"
                "        count = count + 1\n"
                "    return unit_host\n"
            ),
            "class Helper:",
            "count = count + 1",
            True,
            id="intra_unit_classdef_descriptor_set_name_escape_rejected",
        ),
        pytest.param(
            (
                "exported_fn = None\n"
                "def outer():\n"
                "    count = 0\n"
                "    def unit_host():\n"
                "        nonlocal count\n"
                "        class Helper:\n"
                "            global exported_fn\n"
                "            def exported_fn():\n"
                "                nonlocal count\n"
                "                count += 1\n"
                "        count = count + 1\n"
                "    return unit_host\n"
            ),
            "class Helper:",
            "count = count + 1",
            True,
            id="intra_unit_classdef_global_def_escape_rejected",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    def mid():\n"
                "        class Box:\n"
                "            def work(self):\n"
                "                for x in items:\n"
                "                    self.cb()\n"
                "                    y = acc + x\n"
                "                return y\n"
                "        inst = Box()\n"
                "        inst.cb = bump\n"
                "        return inst\n"
                "    return mid()\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="cross_level_same_scope_ctor_instance_attr_closure_propagates_to_method",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    def mid():\n"
                "        class Box:\n"
                "            def work(self):\n"
                "                for x in items:\n"
                "                    self.cb()\n"
                "                    y = acc + x\n"
                "                return y\n"
                "        return Box\n"
                "    BoxCls = mid()\n"
                "    inst = BoxCls()\n"
                "    inst.cb = bump\n"
                "    return inst\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="cross_level_factory_returned_ctor_instance_attr_closure_propagates",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    class Box:\n"
                "        def work(self):\n"
                "            for x in items:\n"
                "                self.cb()\n"
                "                y = acc + x\n"
                "            return y\n"
                "    Box.cb = bump\n"
                "    return Box\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="class_attr_assigned_closure_propagates_to_instance_method",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    class Outer:\n"
                "        class Inner:\n"
                "            def work(self):\n"
                "                for x in items:\n"
                "                    self.bump()\n"
                "                    y = acc + x\n"
                "                return y\n"
                "    inst = Outer.Inner()\n"
                "    inst.bump = bump\n"
                "    return inst\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="nested_class_qualified_ctor_attr_closure_propagates",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    def mid1(cb1):\n"
                "        def mid2(cb2):\n"
                "            def work(cb3):\n"
                "                for x in items:\n"
                "                    cb3()\n"
                "                    y = acc + x\n"
                "                return y\n"
                "            return work(cb2)\n"
                "        return mid2(cb1)\n"
                "    return mid1(bump)\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="four_level_forwarded_closure_argument_propagates_in_ascending_order",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    class Box:\n"
                "        def work(self, cb):\n"
                "            for x in items:\n"
                "                cb()\n"
                "                y = acc + x\n"
                "            return y\n"
                "    inst = Box()\n"
                "    Box.work(inst, bump)\n"
                "    return inst\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="unbound_method_call_forwards_closure_argument",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    def work(cb):\n"
                "        for x in items:\n"
                "            cb()\n"
                "            y = acc + x\n"
                "        return y\n"
                "    fns = [work]\n"
                "    return fns[0](bump)\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="container_indexed_callee_forwards_closure_argument",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    class Box:\n"
                "        def work(self, cb):\n"
                "            for x in items:\n"
                "                cb()\n"
                "                y = acc + x\n"
                "            return y\n"
                "    inst = Box()\n"
                "    fn = inst.work\n"
                "    return fn(bump)\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="bound_method_alias_forwards_closure_argument",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    def work(cb, depth):\n"
                "        if depth == 0:\n"
                "            return work(bump, 1)\n"
                "        for x in items:\n"
                "            cb()\n"
                "            y = acc + x\n"
                "        return y\n"
                "    return work(lambda: None, 0)\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="recursive_self_call_forwards_closure_argument",
        ),
        pytest.param(
            (
                "def outer(items, add_hook):\n"
                "    acc = 0\n"
                "    @add_hook\n"
                "    class Box:\n"
                "        def _secret_hook(self):\n"
                "            nonlocal acc\n"
                "            acc += 1\n"
                "        def work(self):\n"
                "            for x in items:\n"
                "                self.trigger()\n"
                "                y = acc + x\n"
                "            return y\n"
                "    return Box\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="decorated_class_bails_out_conservatively_for_sibling_methods",
        ),
        pytest.param(
            (
                "def outer(items, register):\n"
                "    acc = 0\n"
                "    class Box:\n"
                "        def __init__(self):\n"
                "            self.cbs = []\n"
                "        def setup(self):\n"
                "            (a, _), _ = (self.cbs, 0), 0\n"
                "            register([a], lambda: acc)\n"
                "        def work(self):\n"
                "            nonlocal acc\n"
                "            for x in items:\n"
                "                acc = x + 1\n"
                "                y = self.cbs[0]()\n"
                "            return y\n"
                "    return Box\n"
            ),
            "for x in items:",
            "y = self.cbs[0]()",
            True,
            id="nested_unpacking_alias_and_compound_call_arg_taint_receiver_attr",
        ),
        pytest.param(
            (
                "def outer(items, register):\n"
                "    acc = 0\n"
                "    class Box:\n"
                "        def __init__(self):\n"
                "            self.cbs = []\n"
                "        def setup(self):\n"
                "            register([self.cbs], lambda: acc)\n"
                "        def work(self):\n"
                "            nonlocal acc\n"
                "            for x in items:\n"
                "                acc = x + 1\n"
                "                y = self.cbs[0]()\n"
                "            return y\n"
                "    return Box\n"
            ),
            "for x in items:",
            "y = self.cbs[0]()",
            True,
            id="direct_receiver_attr_in_compound_call_arg_taints_receiver_attr",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    class Box:\n"
                "        _ = (trigger := lambda self: acc)\n"
                "        def work(self):\n"
                "            nonlocal acc\n"
                "            for x in items:\n"
                "                acc = x + 1\n"
                "                y = self.trigger()\n"
                "            return y\n"
                "    return Box\n"
            ),
            "for x in items:",
            "y = self.trigger()",
            True,
            id="class_body_walrus_assigned_closure_propagates_to_method_receiver",
        ),
        pytest.param(
            (
                "def outer(items):\n"
                "    acc = 0\n"
                "    def bump():\n"
                "        nonlocal acc\n"
                "        acc += 1\n"
                "    class Box:\n"
                "        def work(self):\n"
                "            class Inner:\n"
                "                self = 123\n"
                "                cb = lambda: self.bump()\n"
                "            for x in items:\n"
                "                Inner.cb()\n"
                "                y = acc + x\n"
                "            return y\n"
                "    inst = Box()\n"
                "    inst.bump = bump\n"
                "    return inst\n"
            ),
            "for x in items:",
            "y = acc + x",
            True,
            id="nested_class_binding_receiver_name_retains_method_receiver_in_lambda",
        ),
    ],
)
def test_receiver_carrier_and_cross_level_closure_propagation_invariants(
    src: str,
    start_marker: str,
    end_marker: str,
    expect_severed: bool,
) -> None:
    """Verifies class carriers, cross-level receivers, call forwarding, aliases, and nested ClassDef rules."""
    compile(src, "<closure_carrier_case>", "exec")
    lines = src.splitlines()
    u_start = next(i for i, ln in enumerate(lines, start=1) if start_marker in ln)
    u_end = next(
        i for i, ln in enumerate(lines[u_start - 1 :], start=u_start) if end_marker in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "closure_carrier_case",
            "kind": "compound_block",
            "start": u_start,
            "end": u_end,
            "source_text": src,
            "closure_strictness": "pedantic",
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_severed, sc


def test_staticmethod_decorator_respects_stacked_decorators_and_shadowing() -> None:
    """Verifies _has_staticmethod_decorator rejects stacked decorators and shadowed staticmethod."""
    from pydoppelgangerhunt.fixer._df_cell_receivers import _has_staticmethod_decorator

    mod_plain = ast.parse("class C:\n    @staticmethod\n    def f(x):\n        return x\n")
    mod_stacked = ast.parse(
        "class C:\n    @wrap\n    @staticmethod\n    def f(x):\n        return x\n"
    )
    fn_plain = mod_plain.body[0].body[0]  # type: ignore[attr-defined]
    fn_stacked = mod_stacked.body[0].body[0]  # type: ignore[attr-defined]
    assert _has_staticmethod_decorator(fn_plain) is True
    assert _has_staticmethod_decorator(fn_plain, shadowed_builtins=frozenset({"staticmethod"})) is False
    assert _has_staticmethod_decorator(fn_stacked) is False
