"""Tests for _df_cell_hazards, lexical scope rules, sibling carriers, and global-escape protocols."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
from types import MappingProxyType
from typing import Any

import pytest

from pydoppelgangerhunt.fixer import (
    analyze_unit_variable_scope,
    clear_dataflow_cache,
    generate_refactoring_patch,
    inspect_single_unit_scope,
    resolve_clone_generator_subroutine_outputs,
    resolve_clone_pair_outputs,
)


def test_pep3104_and_pep227_lexical_scope_rules() -> None:
    """Covers PEP 3104 and PEP 227 lexical-scope rules across invalid and valid multi-level variants."""
    import symtable

    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _extract_closure_nonlocal_mutations_and_deletions,
    )
    from pydoppelgangerhunt.fixer._df_span_index import (
        _has_invalid_lexical_scope_declarations,
    )

    invalid_variants = [
        "def outer():\n    x = 0\n    def mid():\n        global x\n        def inner():\n            nonlocal x\n            x += 1\n",
        "def outer():\n    x = 0\n    def inner():\n        nonlocal x\n        global x\n        x = 1\n",
        "def outer():\n    x = 0\n    def inner(x):\n        nonlocal x\n        x = 1\n",
        "def outer(x):\n    global x\n    x = 1\n",
        "def outer():\n    def inner():\n        nonlocal missing_var\n        missing_var = 1\n",
    ]
    for inv_src in invalid_variants:
        with pytest.raises(SyntaxError):
            symtable.symtable(inv_src, "<sym>", "exec")
        inv_tree = ast.parse(inv_src)
        assert (
            _has_invalid_lexical_scope_declarations(inv_tree.body, mod_tree=inv_tree)
            is True
        )
        sc_inv = inspect_single_unit_scope(
            {
                "start": 1,
                "end": len(inv_src.splitlines()),
                "kind": "function",
                "source_text": inv_src,
                "source_code": inv_src,
            },
            tree=inv_tree,
        )
        assert "severed_closure_cell" in sc_inv["control_flow_hazards"]
        assert sc_inv["is_control_flow_safe"] is False

    valid_mid_local_src = (
        "def outer():\n"
        "    x = 1\n"
        "    def mid():\n"
        "        x = 2\n"
        "        def inner():\n"
        "            nonlocal x\n"
        "            x = 3\n"
        "        inner()\n"
        "        return x\n"
        "    y = x + 10\n"
        "    return y, mid()\n"
    )
    symtable.symtable(valid_mid_local_src, "<valid1>", "exec")
    v1_tree = ast.parse(valid_mid_local_src)
    v1_outer = v1_tree.body[0]
    assert isinstance(v1_outer, ast.FunctionDef)
    v1_mid = v1_outer.body[1]
    assert isinstance(v1_mid, ast.FunctionDef)
    v1_inner = v1_mid.body[1]
    assert isinstance(v1_inner, ast.FunctionDef)
    assert (
        _has_invalid_lexical_scope_declarations(v1_tree.body, mod_tree=v1_tree) is False
    )
    assert _extract_closure_nonlocal_mutations_and_deletions(v1_inner) == (
        {"x"},
        set(),
    )
    assert _extract_closure_nonlocal_mutations_and_deletions(v1_mid) == (
        set(),
        set(),
    )
    sc_v1 = inspect_single_unit_scope(
        {
            "start": 10,
            "end": 10,
            "kind": "subroutine",
            "source_text": valid_mid_local_src,
            "source_code": "y = x + 10\n",
        },
        tree=v1_tree,
    )
    assert "severed_closure_cell" not in sc_v1["control_flow_hazards"]

    valid_between_src = (
        "def outer():\n"
        "    x = 1\n"
        "    def mid():\n"
        "        global x\n"
        "        def between():\n"
        "            x = 2\n"
        "            def inner():\n"
        "                nonlocal x\n"
        "                x = 3\n"
        "            inner()\n"
        "            return x\n"
        "        return between()\n"
        "    return x, mid()\n"
    )
    symtable.symtable(valid_between_src, "<valid2>", "exec")
    v2_tree = ast.parse(valid_between_src)
    assert (
        _has_invalid_lexical_scope_declarations(v2_tree.body, mod_tree=v2_tree) is False
    )

    valid_chained_nl_src = (
        "def outer():\n"
        "    x = 1\n"
        "    def mid():\n"
        "        nonlocal x\n"
        "        def inner():\n"
        "            nonlocal x\n"
        "            x += 5\n"
        "        return inner\n"
        "    cb = lambda: x\n"
        "    return cb, mid\n"
    )
    symtable.symtable(valid_chained_nl_src, "<valid3>", "exec")
    v3_tree = ast.parse(valid_chained_nl_src)
    v3_mid = v3_tree.body[0].body[1]  # type: ignore[attr-defined]
    assert _extract_closure_nonlocal_mutations_and_deletions(v3_mid) == (
        {"x"},
        set(),
    )
    sc_v3 = inspect_single_unit_scope(
        {
            "start": 9,
            "end": 9,
            "kind": "closure",
            "source_text": valid_chained_nl_src,
            "source_code": "cb = lambda: x\n",
        },
        tree=v3_tree,
    )
    assert "severed_closure_cell" in sc_v3["control_flow_hazards"]

    valid_cls_global_src = (
        "x = 0\n"
        "def outer():\n"
        "    x = 1\n"
        "    class Mid:\n"
        "        global x\n"
        "        x = 99\n"
        "        def bump(self):\n"
        "            nonlocal x\n"
        "            x += 10\n"
        "    cb = lambda: x\n"
        "    return cb, Mid\n"
    )
    symtable.symtable(valid_cls_global_src, "<valid4>", "exec")
    v4_tree = ast.parse(valid_cls_global_src)
    assert (
        _has_invalid_lexical_scope_declarations(v4_tree.body, mod_tree=v4_tree) is False
    )
    v4_cls = v4_tree.body[1].body[1]  # type: ignore[attr-defined]
    assert _extract_closure_nonlocal_mutations_and_deletions(v4_cls) == (
        {"x"},
        set(),
    )
    sc_v4 = inspect_single_unit_scope(
        {
            "start": 10,
            "end": 10,
            "kind": "closure",
            "source_text": valid_cls_global_src,
            "source_code": "cb = lambda: x\n",
        },
        tree=v4_tree,
    )
    assert "severed_closure_cell" in sc_v4["control_flow_hazards"]


def test_lazy_genexp_scalar_builtins_and_carrier_mutation_summaries(
    tmp_path: Path,
) -> None:
    """Covers lazy/eager genexps without scope_ctx, scalar built-ins vs custom dunders, carrier mutations vs rebinding, and _EnclosingFnCellInfo summaries."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import _is_non_closure_scalar_expr
    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _FnScopeContext,
        _extract_comprehension_deferred_closure_info,
        _extract_lazy_genexp_walrus_names,
        _is_lazy_genexp,
    )
    from pydoppelgangerhunt.fixer._df_cell_traversal import (
        _analyze_enclosing_fn_cells,
    )

    # _is_lazy_genexp & comprehension helpers with and without scope_ctx
    detached_gen = ast.parse("(x + a for x in items)", mode="eval").body
    assert isinstance(detached_gen, ast.GeneratorExp)
    assert _is_lazy_genexp(detached_gen, None) is True

    nested_eager_comp = ast.parse(
        "[sum((w := x) + a for x in row) for row in rows]", mode="eval"
    ).body
    assert isinstance(nested_eager_comp, ast.ListComp)
    assert _extract_lazy_genexp_walrus_names(nested_eager_comp, None) == set()
    c_reads_eager, c_muts_eager = _extract_comprehension_deferred_closure_info(
        nested_eager_comp, None
    )
    assert c_reads_eager == set()
    assert c_muts_eager == set()

    top_eager_sum = ast.parse("sum((w := x) + a for x in items)", mode="eval").body
    assert _extract_lazy_genexp_walrus_names(top_eager_sum, None) == set()

    nested_lazy_comp = ast.parse(
        "[((w := x) + a for x in row) for row in rows]", mode="eval"
    ).body
    assert isinstance(nested_lazy_comp, ast.ListComp)
    assert _extract_lazy_genexp_walrus_names(nested_lazy_comp, None) == {"w"}
    c_reads_lazy, c_muts_lazy = _extract_comprehension_deferred_closure_info(
        nested_lazy_comp, None
    )
    assert "a" in c_reads_lazy
    assert "w" in c_muts_lazy

    # C-enforced scalar built-ins vs unconstrained custom dunders
    unshadowed_scope_ctx = _FnScopeContext(
        fn_locals=frozenset(),
        parent_map={},
        shadowed_names=frozenset(),
        has_star_import=False,
    )
    assert (
        _is_non_closure_scalar_expr(ast.parse("len(items)", mode="eval").body, None)
        is False
    )
    for scalar_code in (
        "len(items)",
        "int(x)",
        "bool(x)",
        "str(x)",
        "ord(c)",
        "isinstance(x, int)",
        "1 + 2",
        "'a' == 'b'",
        "not custom_obj",
        "-len(items)",
        "len(items) + 1",
        "len(items) == 0",
    ):
        expr_node = ast.parse(scalar_code, mode="eval").body
        assert (
            _is_non_closure_scalar_expr(expr_node, unshadowed_scope_ctx) is True
        ), scalar_code

    for non_scalar_code in (
        "abs(custom_obj)",
        "round(custom_obj)",
        "divmod(custom_obj, 2)",
        "pow(custom_obj, 2)",
        "sum(items)",
        "-custom_obj",
        "custom_obj + 1",
        "len(items) + custom_obj",
        "custom_obj == other_obj",
    ):
        expr_node = ast.parse(non_scalar_code, mode="eval").body
        assert (
            _is_non_closure_scalar_expr(expr_node, unshadowed_scope_ctx) is False
        ), non_scalar_code

    dunder_factory_src = (
        "def outer(items):\n"
        "    scale = 1\n"
        "    class AbsFactory:\n"
        "        def __abs__(self):\n"
        "            return lambda v: v + scale\n"
        "    fac = AbsFactory()\n"
        "    cb = abs(fac)\n"
        "    for x in items:\n"
        "        scale = x * 2\n"
        "        res = cb(x)\n"
        "    return res\n"
    )
    sc_dunder = inspect_single_unit_scope(
        {
            "start": 8,
            "end": 10,
            "kind": "compound_block",
            "source_text": dunder_factory_src,
            "source_code": "for x in items:\n    scale = x * 2\n    res = cb(x)\n",
        }
    )
    assert "severed_closure_cell" in sc_dunder["control_flow_hazards"]

    # Carrier mutation vs rebinding, comprehension iterables, and _EnclosingFnCellInfo
    for mut_stmt in (
        "box.attr = 2",
        "box[0] = 2",
        "box.attr += 2",
        "box[0] += 2",
        "box.custom_method(2)",
    ):
        obj_mut_src = (
            "def outer(items, box):\n"
            "    cbs = []\n"
            "    for x in items:\n"
            "        cbs.append(lambda x=x: box[0] + x)\n"
            f"    {mut_stmt}\n"
            "    return cbs\n"
        )
        sc_obj_mut = inspect_single_unit_scope(
            {
                "start": 3,
                "end": 4,
                "kind": "compound_block",
                "source_text": obj_mut_src,
                "source_code": "for x in items:\n    cbs.append(lambda x=x: box[0] + x)\n",
            }
        )
        assert (
            "severed_closure_cell" not in sc_obj_mut["control_flow_hazards"]
        ), mut_stmt

    for carrier_stmt in (
        "holder.cb = lambda: scale",
        "holder.register(lambda: scale)",
    ):
        carrier_mut_src = (
            "def outer(items, holder):\n"
            f"    {carrier_stmt}\n"
            "    for x in items:\n"
            "        scale = x + 1\n"
            "    return holder\n"
        )
        sc_carrier_mut = inspect_single_unit_scope(
            {
                "start": 3,
                "end": 4,
                "kind": "compound_block",
                "source_text": carrier_mut_src,
                "source_code": "for x in items:\n    scale = x + 1\n",
            }
        )
        assert (
            "severed_closure_cell" in sc_carrier_mut["control_flow_hazards"]
        ), carrier_stmt

    eager_iter_src = (
        "def outer(items):\n"
        "    cbs = [lambda x=x: x + 1 for x in items]\n"
        "    items = []\n"
        "    return cbs\n"
    )
    sc_eager_iter = inspect_single_unit_scope(
        {
            "start": 2,
            "end": 2,
            "start_col": 10,
            "end_col": 44,
            "kind": "comprehension",
            "source_text": eager_iter_src,
            "source_code": "[lambda x=x: x + 1 for x in items]",
        }
    )
    assert "severed_closure_cell" not in sc_eager_iter["control_flow_hazards"]

    cf_summary_src = (
        "def outer(flag, items):\n"
        "    uncond = 1\n"
        "    if flag:\n"
        "        both = 10\n"
        "        only_then = 20\n"
        "    else:\n"
        "        both = 11\n"
        "    try:\n"
        "        may_del = 30\n"
        "    except RuntimeError as err_var:\n"
        "        del may_del\n"
        "    for item in items:\n"
        "        unit_marker = both + uncond\n"
        "        loop_var = item\n"
        "    after_var = unit_marker\n"
        "    return after_var, loop_var\n"
    )
    cf_tree = ast.parse(cf_summary_src)
    cf_info = _analyze_enclosing_fn_cells(
        cf_tree.body[0], (13, 13, 8, 35), mod_tree=cf_tree
    )
    assert {"flag", "items", "uncond", "both", "item"} <= cf_info.pre_bound
    assert "only_then" not in cf_info.pre_bound
    assert "only_then" in cf_info.pre_mutated
    assert "may_del" not in cf_info.pre_bound
    assert "err_var" in cf_info.pre_unbound
    assert "loop_var" in cf_info.loop_mutated
    assert "after_var" in cf_info.post_mutated
    assert "unit_marker" in cf_info.post_reads

    e2e_hazard_src = (
        "def f1(items):\n"
        "    cb = lambda v: v + scale\n"
        "    for x in items:\n"
        "        scale = x + 1\n"
        "    return cb, scale\n\n"
        "def f2(items):\n"
        "    cb = lambda v: v + scale\n"
        "    for x in items:\n"
        "        scale = x + 1\n"
        "    return cb, scale\n"
    )
    e2e_file = tmp_path / "e2e_hazard.py"
    e2e_file.write_text(e2e_hazard_src, encoding="utf-8")
    u1_e2e = {
        "file": str(e2e_file),
        "start": 3,
        "end": 4,
        "kind": "compound_block",
        "source_text": e2e_hazard_src,
        "source_code": "for x in items:\n    scale = x + 1\n",
    }
    u2_e2e = {
        "file": str(e2e_file),
        "start": 9,
        "end": 10,
        "kind": "compound_block",
        "source_text": e2e_hazard_src,
        "source_code": "for x in items:\n    scale = x + 1\n",
    }
    sc1_e2e = inspect_single_unit_scope(u1_e2e, repo_root=str(tmp_path))
    sc2_e2e = inspect_single_unit_scope(u2_e2e, repo_root=str(tmp_path))
    comb_e2e = analyze_unit_variable_scope(
        u1_e2e, u2_e2e, repo_root=str(tmp_path), scope1=sc1_e2e, scope2=sc2_e2e
    )
    assert "severed_closure_cell" in comb_e2e["control_flow_hazards"]
    assert comb_e2e["is_control_flow_safe"] is False
    res_pair = resolve_clone_pair_outputs(
        u1_e2e, u2_e2e, sc1_e2e, sc2_e2e, return_details=True
    )
    assert res_pair.outputs is None
    assert res_pair.skip_reason == "severed closure cell"
    res_gen = resolve_clone_generator_subroutine_outputs(
        u1_e2e, u2_e2e, sc1_e2e, sc2_e2e, return_details=True
    )
    assert res_gen.outputs is None
    assert res_gen.skip_reason == "severed closure cell"
    assert (
        generate_refactoring_patch(
            [(1.0, u1_e2e, u2_e2e)],
            repo_root=str(tmp_path),
            replace_clones=True,
        )
        == ""
    )


def test_multilevel_concurrent_sibling_closure_sharing() -> None:
    """Covers multi-level concurrent sibling closure cell sharing detection."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _check_sibling_closure_sharing,
    )
    from pydoppelgangerhunt.fixer._df_cell_traversal import (
        _build_enclosing_chain_cell_infos,
    )
    from pydoppelgangerhunt.fixer._df_span_index import (
        _find_enclosing_function_chain,
    )

    p1_src = (
        "def outer():\n"
        "    value = 0\n"
        "    def sibling():\n"
        "        return value\n"
        "    def middle():\n"
        "        def inner():\n"
        "            def generator():\n"
        "                nonlocal value\n"
        "                value += 1\n"
        "                yield value\n"
        "            return generator()\n"
        "        return inner()\n"
        "    return middle(), sibling()\n"
    )
    p1_tree = ast.parse(p1_src)
    p1_unit = {
        "start": 9,
        "end": 10,
        "kind": "linear_block",
        "source_text": p1_src,
        "source_code": "value += 1\nyield value\n",
    }
    p1_scope = inspect_single_unit_scope(p1_unit, tree=p1_tree)
    assert "severed_closure_cell" in p1_scope["control_flow_hazards"]
    assert p1_scope["is_control_flow_safe"] is False
    p1_chain = _find_enclosing_function_chain(p1_tree, 9, 10)
    assert len(p1_chain) == 4
    p1_chain_infos = _build_enclosing_chain_cell_infos(
        p1_chain, 9, 10, None, None, frozenset({"value"}), mod_tree=p1_tree
    )
    assert (
        _check_sibling_closure_sharing(
            frozenset(),
            frozenset({"value"}),
            p1_chain_infos,
            is_suspended=True,
        )
        is True
    )

    p1_shadowed_src = (
        "def outer():\n"
        "    value = 0\n"
        "    def sibling():\n"
        "        return value\n"
        "    def middle():\n"
        "        value = 10\n"
        "        for step in (1, 2):\n"
        "            value += step\n"
        "            yield value\n"
        "    return list(middle()), sibling()\n"
    )
    p1_shadowed_tree = ast.parse(p1_shadowed_src)
    p1_shadowed_unit = {
        "start": 7,
        "end": 9,
        "kind": "compound_block",
        "source_text": p1_shadowed_src,
        "source_code": (
            "for step in (1, 2):\n" "    value += step\n" "    yield value\n"
        ),
    }
    p1_shadowed_scope = inspect_single_unit_scope(
        p1_shadowed_unit, tree=p1_shadowed_tree
    )
    assert "severed_closure_cell" not in p1_shadowed_scope["control_flow_hazards"]
    p1_sh_chain = _find_enclosing_function_chain(p1_shadowed_tree, 7, 9)
    p1_sh_infos = _build_enclosing_chain_cell_infos(
        p1_sh_chain,
        7,
        9,
        None,
        None,
        frozenset({"value"}),
        mod_tree=p1_shadowed_tree,
    )
    assert (
        _check_sibling_closure_sharing(
            frozenset(),
            frozenset({"value"}),
            p1_sh_infos,
            is_suspended=True,
        )
        is False
    )


def test_class_definitions_escape_and_shared_ast_context_cache() -> None:
    """Covers class definition escape classification and cached closure metadata context validation on shared AST nodes."""
    from pydoppelgangerhunt.fixer._df_cache import _get_scope_parent_map
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _collect_escaped_and_executed_intra_unit_defs,
        _collect_unit_nonlocal_mutators,
        _extract_fn_outer_carrier_targets,
        _extract_fn_returned_closure_refs,
        _is_closure_factory_scope,
    )
    from pydoppelgangerhunt.fixer._df_scope_ctx import _FnScopeContext

    # 3. Class definitions escape classification
    cls_unreferenced_src = (
        "def outer(items):\n"
        "    def reader():\n"
        "        return count\n"
        "    count = 0\n"
        "    class LocalHelper:\n"
        "        def mutate(self):\n"
        "            nonlocal count\n"
        "            count += 1\n"
        "    res = count + len(items)\n"
        "    return count, res, reader()\n"
    )
    cls_unref_tree = ast.parse(cls_unreferenced_src)
    cls_unref_unit = {
        "start": 4,
        "end": 9,
        "kind": "linear_block",
        "source_text": cls_unreferenced_src,
        "source_code": (
            "count = 0\n"
            "class LocalHelper:\n"
            "    def mutate(self):\n"
            "        nonlocal count\n"
            "        count += 1\n"
            "res = count + len(items)\n"
        ),
    }
    muts_unref = _collect_unit_nonlocal_mutators(
        ast.parse(str(cls_unref_unit["source_code"])).body
    )
    assert any(
        m.name == "LocalHelper" and m.is_escaped_def is False for m in muts_unref
    )
    sc_cls_unref = inspect_single_unit_scope(cls_unref_unit, tree=cls_unref_tree)
    assert "severed_closure_cell" not in sc_cls_unref["control_flow_hazards"]

    escaping_cls_tails = [
        ("escaped = LocalHelper\n", "    return count, escaped\n"),
        ("register(LocalHelper)\n", "    return count\n"),
        ("inst = LocalHelper()\n", "    return count\n"),
        ("cb = lambda: LocalHelper\n", "    return count, cb\n"),
    ]
    for extra_stmt, ret_line in escaping_cls_tails:
        esc_src = (
            "def outer(items, register):\n"
            "    count = 0\n"
            "    class LocalHelper:\n"
            "        def mutate(self):\n"
            "            nonlocal count\n"
            "            count += 1\n"
            f"    {extra_stmt}"
            f"{ret_line}"
        )
        esc_unit_code = (
            "count = 0\n"
            "class LocalHelper:\n"
            "    def mutate(self):\n"
            "        nonlocal count\n"
            "        count += 1\n"
            f"{extra_stmt}"
        )
        sc_esc = inspect_single_unit_scope(
            {
                "start": 2,
                "end": 7,
                "kind": "linear_block",
                "source_text": esc_src,
                "source_code": esc_unit_code,
            },
            tree=ast.parse(esc_src),
        )
        assert (
            "severed_closure_cell" in sc_esc["control_flow_hazards"]
        ), f"Expected hazard for: {extra_stmt}"

    for cls_header_or_body in [
        "@dec\nclass LocalHelper:\n    def mutate(self):\n        nonlocal count\n        count += 1\n",
        "class LocalHelper(Base):\n    def mutate(self):\n        nonlocal count\n        count += 1\n",
        "class LocalHelper(metaclass=Meta):\n    def mutate(self):\n        nonlocal count\n        count += 1\n",
        "class LocalHelper:\n    nonlocal count\n    count += 1\n",
    ]:
        c5_stmts = ast.parse("count = 0\n" + cls_header_or_body).body
        c5_muts = _collect_unit_nonlocal_mutators(c5_stmts)
        assert any(
            m.name == "LocalHelper" and m.is_escaped_def is True for m in c5_muts
        )
        _, c5_esc_ids, _ = _collect_escaped_and_executed_intra_unit_defs(
            c5_stmts, frozenset()
        )
        assert any(
            isinstance(s, ast.ClassDef) and id(s) in c5_esc_ids for s in c5_stmts
        )

    # 4. Cached closure metadata context validation on shared AST nodes
    clear_dataflow_cache()
    shared_fn_tree = ast.parse(
        "def factory(items):\n"
        "    res = any(x + outer_val for x in items)\n"
        "    box.append(any(x + outer_val for x in items))\n"
        "    return any(cb_ref for x in items)\n"
    )
    shared_fn = shared_fn_tree.body[0]
    assert isinstance(shared_fn, ast.FunctionDef)
    parent_map_shared = MappingProxyType(_get_scope_parent_map(shared_fn_tree))
    owner_a = ast.Module(body=[], type_ignores=[])
    owner_b = ast.Module(body=[], type_ignores=[])
    ctx_a = _FnScopeContext(
        fn_locals=frozenset({"items"}),
        parent_map=parent_map_shared,
        shadowed_names=frozenset({"items"}),
        has_star_import=False,
        scope_owner=owner_a,
    )
    ctx_b = _FnScopeContext(
        fn_locals=frozenset({"items", "any"}),
        parent_map=parent_map_shared,
        shadowed_names=frozenset({"items", "any"}),
        has_star_import=False,
        scope_owner=owner_b,
    )
    ctx_c = _FnScopeContext(
        fn_locals=frozenset({"items"}),
        parent_map=parent_map_shared,
        shadowed_names=frozenset({"items"}),
        has_star_import=True,
        scope_owner=owner_a,
    )
    assert _is_closure_factory_scope(shared_fn, ctx_a) is False
    assert _is_closure_factory_scope(shared_fn, ctx_b) is True
    assert _is_closure_factory_scope(shared_fn, ctx_c) is True
    ctx_detached = _FnScopeContext(
        fn_locals=frozenset({"items"}),
        parent_map=MappingProxyType({}),
        shadowed_names=frozenset({"items"}),
        has_star_import=False,
        scope_owner=owner_a,
    )
    assert _is_closure_factory_scope(shared_fn, ctx_detached) is False
    assert _extract_fn_outer_carrier_targets(shared_fn, frozenset(), ctx_a) == set()
    assert _extract_fn_outer_carrier_targets(shared_fn, frozenset(), ctx_b) == {"box"}
    assert _extract_fn_returned_closure_refs(shared_fn, ctx_a) == (
        set(),
        set(),
    )
    assert _extract_fn_returned_closure_refs(shared_fn, ctx_b) == (
        set(),
        {"any"},
    )


def test_pep227_class_level_global_isolation_and_sibling_carriers() -> None:
    """Verifies PEP 227 class-level global isolation and sibling class method carriers."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _extract_fn_outer_carrier_targets_uncached,
    )
    from pydoppelgangerhunt.fixer._df_scope_ctx import _get_fn_scope_context
    from pydoppelgangerhunt.fixer._df_visitors import (
        _ClassScopeVisitor,
        _extract_nested_scope_free_reads_with_nodes,
    )

    pep227_src = (
        "def outer(xs):\n"
        "    items = []\n"
        "    cell_v = 10\n"
        "    class C:\n"
        "        global items, cell_v\n"
        "        direct_read = cell_v\n"
        "        comp_read = [cell_v + x for x in xs]\n"
        "        lam_read = lambda self: cell_v\n"
        "        def register(self, cb):\n"
        "            items.append(cb)\n"
        "        def capture_and_store(self):\n"
        "            items.append(lambda: cell_v)\n"
        "        class Inner:\n"
        "            def use(self):\n"
        "                return cell_v\n"
        "    c = C()\n"
        "    c.register(lambda: cell_v)\n"
        "    cell_v = 20\n"
        "    return c, items\n"
    )
    compile(pep227_src, "<pep227_src>", "exec")
    pep227_tree = ast.parse(pep227_src)
    outer_fn = pep227_tree.body[0]
    assert isinstance(outer_fn, ast.FunctionDef)
    cls_c = outer_fn.body[2]
    assert isinstance(cls_c, ast.ClassDef)
    outer_ctx = _get_fn_scope_context(outer_fn, mod_tree=pep227_tree)
    c_targets = _extract_fn_outer_carrier_targets_uncached(
        cls_c, frozenset(), outer_ctx
    )
    assert "items" in c_targets
    cls_vis = _ClassScopeVisitor()
    for s_node in cls_c.body:
        cls_vis.visit(s_node)
    assert "cell_v" in cls_vis.globals
    assert "cell_v" in cls_vis.nested_free_reads
    nested_reads, _ = _extract_nested_scope_free_reads_with_nodes(cls_c)
    assert "cell_v" in nested_reads

    cls_sib_carrier_src = (
        "def outer(xs):\n"
        "    box = []\n"
        "    val = 1\n"
        "    class Handler:\n"
        "        global box\n"
        "        def save_cb(self):\n"
        "            box.append(lambda: val)\n"
        "        def work(self):\n"
        "            nonlocal val\n"
        "            for x in xs:\n"
        "                val += x + box[0]()\n"
        "            return val\n"
        "    return Handler, box\n"
    )
    compile(cls_sib_carrier_src, "<cls_sib_carrier>", "exec")
    sc_cls_sib = inspect_single_unit_scope(
        {
            "start": 10,
            "end": 11,
            "kind": "compound_block",
            "source_text": cls_sib_carrier_src,
            "source_code": "for x in xs:\n    val += x + box[0]()\n",
        },
        tree=ast.parse(cls_sib_carrier_src),
    )
    assert "severed_closure_cell" in sc_cls_sib["control_flow_hazards"]


def test_same_name_definitions_and_conditional_closures_and_star_imports() -> None:
    """Verifies same-name definitions across branches, conditional closures, and star-import shadowing."""
    same_name_defs_src = (
        "def outer(flag, items):\n"
        "    x = 0\n"
        "    if flag:\n"
        "        def callback():\n"
        "            return x\n"
        "    else:\n"
        "        def callback():\n"
        "            return 1\n"
        "    for item in items:\n"
        "        x += item + callback()\n"
        "    return callback, x\n"
    )
    compile(same_name_defs_src, "<same_name_defs>", "exec")
    sc_same_name = inspect_single_unit_scope(
        {
            "start": 9,
            "end": 10,
            "kind": "compound_block",
            "source_text": same_name_defs_src,
            "source_code": "for item in items:\n    x += item + callback()\n",
        },
        tree=ast.parse(same_name_defs_src),
    )
    assert "severed_closure_cell" in sc_same_name["control_flow_hazards"]

    cond_closure_unreturned_src = (
        "def outer(flag, items):\n"
        "    if flag:\n"
        "        callback = lambda: x\n"
        "    for item in items:\n"
        "        x = item * 2\n"
        "    return items\n"
    )
    compile(cond_closure_unreturned_src, "<cond_closure>", "exec")
    sc_cond_strict = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 5,
            "kind": "compound_block",
            "source_text": cond_closure_unreturned_src,
            "source_code": "for item in items:\n    x = item * 2\n",
            "closure_strictness": "strict",
        },
        tree=ast.parse(cond_closure_unreturned_src),
    )
    sc_cond_lenient = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 5,
            "kind": "compound_block",
            "source_text": cond_closure_unreturned_src,
            "source_code": "for item in items:\n    x = item * 2\n",
            "closure_strictness": "lenient",
        },
        tree=ast.parse(cond_closure_unreturned_src),
    )
    assert "severed_closure_cell" in sc_cond_strict["control_flow_hazards"]
    assert "severed_closure_cell" not in sc_cond_lenient["control_flow_hazards"]

    star_len_src = (
        "from pkg import *\n"
        "def outer(items):\n"
        "    secret = 1\n"
        "    n = len(lambda: secret)\n"
        "    for x in items:\n"
        "        secret += x + n()\n"
        "    return n, secret\n"
    )
    compile(star_len_src, "<star_len>", "exec")
    sc_star_len = inspect_single_unit_scope(
        {
            "start": 5,
            "end": 6,
            "kind": "compound_block",
            "source_text": star_len_src,
            "source_code": "for x in items:\n    secret += x + n()\n",
        },
        tree=ast.parse(star_len_src),
    )
    assert "severed_closure_cell" in sc_star_len["control_flow_hazards"]


def test_comprehension_filter_walrus_async_for_and_three_level_class_closures() -> None:
    """Verifies comprehension filter walrus mutations, async-for targets, and 3-level class closures."""
    comp_filter_mut_src = (
        "def outer(empty_seq):\n"
        "    acc = 0\n"
        "    cb = lambda: acc\n"
        "    res = [x for x in empty_seq if (acc := acc + x) > 0]\n"
        "    return res, cb\n"
    )
    compile(comp_filter_mut_src, "<comp_filter_mut>", "exec")
    sc_comp_filter = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 4,
            "start_col": 10,
            "end_col": 56,
            "kind": "comprehension",
            "source_text": comp_filter_mut_src,
            "source_code": "[x for x in empty_seq if (acc := acc + x) > 0]",
        },
        tree=ast.parse(comp_filter_mut_src),
    )
    assert "severed_closure_cell" in sc_comp_filter["control_flow_hazards"]

    async_for_src = (
        "async def outer(aiter, items):\n"
        "    async for scale in aiter:\n"
        "        pass\n"
        "    cbs = [lambda x, i=i: x * scale + i for i in items]\n"
        "    return cbs\n"
    )
    compile(async_for_src, "<async_for>", "exec")
    sc_async_for = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 4,
            "start_col": 10,
            "end_col": 55,
            "kind": "comprehension",
            "source_text": async_for_src,
            "source_code": "[lambda x, i=i: x * scale + i for i in items]",
        },
        tree=ast.parse(async_for_src),
    )
    assert "severed_closure_cell" in sc_async_for["control_flow_hazards"]

    three_level_cls_src = (
        "def outer(cond, items):\n"
        "    if cond:\n"
        "        factor = 3\n"
        "    class Middle:\n"
        "        def build(self):\n"
        "            cbs = [lambda x, i=i: x * factor + i for i in items]\n"
        "            return cbs\n"
        "    return Middle\n"
    )
    compile(three_level_cls_src, "<three_level_cls>", "exec")
    sc_three_cls = inspect_single_unit_scope(
        {
            "start": 6,
            "end": 6,
            "start_col": 18,
            "end_col": 64,
            "kind": "comprehension",
            "source_text": three_level_cls_src,
            "source_code": "[lambda x, i=i: x * factor + i for i in items]",
        },
        tree=ast.parse(three_level_cls_src),
    )
    assert "severed_closure_cell" in sc_three_cls["control_flow_hazards"]


def test_try_del_return_fallthrough_and_iter_class_body_methods() -> None:
    """Verifies try-del-return handler fallthrough and _iter_class_body_methods."""
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _iter_class_body_methods,
    )
    from pydoppelgangerhunt.fixer.scope import _analyze_block_assignment

    try_del_ret_src = (
        "def outer(might_raise, items):\n"
        "    x = 1\n"
        "    try:\n"
        "        del x\n"
        "        might_raise()\n"
        "        return []\n"
        "    except ValueError:\n"
        "        pass\n"
        "    cbs = [lambda v, i=i: v + x + i for i in items]\n"
        "    return cbs\n"
    )
    compile(try_del_ret_src, "<try_del_ret>", "exec")
    try_del_tree = ast.parse(try_del_ret_src)
    try_del_fn = try_del_tree.body[0]
    assert isinstance(try_del_fn, ast.FunctionDef)
    may_d: set[str] = set()
    def_s, cond_s = _analyze_block_assignment(try_del_fn.body[:2], may_deleted=may_d)
    assert "x" not in def_s
    assert "x" in cond_s
    assert "x" in may_d
    sc_try_del_ret = inspect_single_unit_scope(
        {
            "start": 9,
            "end": 9,
            "start_col": 10,
            "end_col": 51,
            "kind": "comprehension",
            "source_text": try_del_ret_src,
            "source_code": "[lambda v, i=i: v + x + i for i in items]",
        },
        tree=try_del_tree,
    )
    assert "severed_closure_cell" in sc_try_del_ret["control_flow_hazards"]

    cls_methods_src = (
        "class Complex:\n"
        "    if True:\n"
        "        def m_if(self): pass\n"
        "    else:\n"
        "        async def m_else(self): pass\n"
        "    try:\n"
        "        def m_try(self): pass\n"
        "    except Exception:\n"
        "        def m_except(self): pass\n"
        "    finally:\n"
        "        def m_finally(self): pass\n"
        "    with ctx():\n"
        "        def m_with(self): pass\n"
        "    for _ in range(1):\n"
        "        def m_for(self): pass\n"
        "    class Nested:\n"
        "        def m_nested_only(self): pass\n"
    )
    if sys.version_info >= (3, 10):
        cls_methods_src += (
            "    match 1:\n" "        case 1:\n" "            def m_match(self): pass\n"
        )
    cls_methods_node = ast.parse(cls_methods_src).body[0]
    assert isinstance(cls_methods_node, ast.ClassDef)
    found_method_names = [m.name for m in _iter_class_body_methods(cls_methods_node)]
    expected_methods = [
        "m_if",
        "m_else",
        "m_try",
        "m_except",
        "m_finally",
        "m_with",
        "m_for",
    ]
    if sys.version_info >= (3, 10):
        expected_methods.append("m_match")
    assert found_method_names == expected_methods
    assert "m_nested_only" not in found_method_names


def test_structural_invariants_across_deterministic_corpus() -> None:
    """Verifies structural invariants across a deterministic AST corpus including nested definitions."""
    import symtable
    from pydoppelgangerhunt.fixer._df_cache import (
        _SessionBucket,
        analysis_session,
    )
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _has_invalid_lexical_scope_declarations,
    )

    corpus_programs = [
        (
            "def f1(xs):\n"
            "    a = 1\n"
            "    res = [x + a for x in xs]\n"
            "    return res\n",
            3,
            3,
            "comprehension",
            "res = [x + a for x in xs]\n",
        ),
        (
            "def f2(xs):\n"
            "    a = 1\n"
            "    cb = lambda: a\n"
            "    for x in xs:\n"
            "        a = x + 2\n"
            "    return cb(), a\n",
            4,
            5,
            "compound_block",
            "for x in xs:\n    a = x + 2\n",
        ),
        (
            "def f3(d):\n"
            "    with suppress(KeyError):\n"
            "        v = 10\n"
            "    out = v + 1\n"
            "    return out\n",
            4,
            4,
            "basic_block",
            "out = v + 1\n",
        ),
        (
            "def f4(xs):\n"
            "    acc = 0\n"
            "    for x in xs:\n"
            "        def step_fn(v):\n"
            "            return v + 1\n"
            "        class StepHolder:\n"
            "            def val(self):\n"
            "                return x\n"
            "        acc += step_fn(x) + StepHolder().val()\n"
            "    return acc\n",
            3,
            9,
            "compound_block",
            (
                "for x in xs:\n"
                "    def step_fn(v):\n"
                "        return v + 1\n"
                "    class StepHolder:\n"
                "        def val(self):\n"
                "            return x\n"
                "    acc += step_fn(x) + StepHolder().val()\n"
            ),
        ),
    ]

    for src, u_s, u_e, kind, snippet in corpus_programs:
        tree = ast.parse(src)
        tree_nodes = set(ast.walk(tree))
        line_text = src.splitlines()[u_s - 1]
        s_col = len(line_text) - len(line_text.lstrip())
        end_line_text = src.splitlines()[u_e - 1]
        e_col = len(end_line_text.encode("utf-8"))

        unit_inferred = {
            "start": u_s,
            "end": u_e,
            "kind": kind,
            "source_text": src,
            "source_code": snippet,
        }
        unit_explicit = {
            **unit_inferred,
            "start_col": s_col,
            "end_col": e_col,
        }

        # 1. Cache equivalence (uncached fresh vs session-cached warm) & defensive copies
        clear_dataflow_cache()
        with analysis_session() as sess:
            res_cold = inspect_single_unit_scope(dict(unit_explicit), tree=tree)
            res_warm = inspect_single_unit_scope(dict(unit_explicit), tree=tree)
            assert res_cold == res_warm

            res_warm["inputs"].append("__mutated_input__")
            res_warm["control_flow_hazards"].append("__mutated_hazard__")
            res_after_mut = inspect_single_unit_scope(dict(unit_explicit), tree=tree)
            assert "__mutated_input__" not in res_after_mut["inputs"]
            assert "__mutated_hazard__" not in res_after_mut["control_flow_hazards"]

            # AST isolation inside session (only nodes belonging to `tree` are retained)
            for p_node in sess.parent_maps:
                assert p_node in tree_nodes
            for c_key in sess.get_bucket(_SessionBucket.CELL_INFO):
                for ast_n in (c_key.owner, *c_key.aux_ast_nodes):
                    assert ast_n in tree_nodes

            # Strictness monotonicity (safe in strict -> safe in lenient)
            sc_strict = inspect_single_unit_scope(
                {**unit_explicit, "closure_strictness": "strict"}, tree=tree
            )
            sc_lenient = inspect_single_unit_scope(
                {**unit_explicit, "closure_strictness": "lenient"}, tree=tree
            )
            if sc_strict["is_control_flow_safe"]:
                assert sc_lenient["is_control_flow_safe"] is True
            assert set(sc_lenient["control_flow_hazards"]).issubset(
                set(sc_strict["control_flow_hazards"])
            )

            # Span equivalence (explicit column bounds vs inferred column bounds)
            sc_inferred = inspect_single_unit_scope(
                {**unit_inferred, "closure_strictness": "strict"}, tree=tree
            )
            assert sc_inferred == sc_strict

            # Session clear releases all entries referencing tree_nodes
            sess.clear()
            assert not sess.parent_maps
            assert not sess.buckets

    # 7. Lexical equivalence against Python's symtable/compile
    lexical_samples = [
        (
            "def f():\n    x = 1\n    def g():\n        nonlocal x\n        x = 2\n",
            False,
        ),
        (
            "def f():\n    global x\n    def g():\n        nonlocal x\n        x = 2\n",
            True,
        ),
        ("def f(x):\n    nonlocal x\n", True),
        (
            "def f():\n    class C:\n        global x\n        def m(self):\n            return x\n",
            False,
        ),
    ]
    for lex_src, expected_invalid in lexical_samples:
        lex_tree = ast.parse(lex_src)
        got_invalid = _has_invalid_lexical_scope_declarations(
            lex_tree.body, mod_tree=lex_tree
        )
        symtable_rejected = False
        try:
            symtable.symtable(lex_src, "<lex_test>", "exec")
            compile(lex_src, "<lex_test>", "exec")
        except SyntaxError:
            symtable_rejected = True
        assert got_invalid is expected_invalid is symtable_rejected


def test_async_subroutine_without_await_suspension_precision_and_monotonicity() -> None:
    """Distinguishes sync/async generators and awaiting coroutines from async functions without suspension points."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _UnitClosureHazardContext,
        _has_severed_closure_cell_hazard,
    )

    base_enclosing_src = (
        "async def outer():\n"
        "    shared = 0\n"
        "    def concurrent_reader():\n"
        "        return shared\n"
        "    r = concurrent_reader\n"
        "    shared = 1\n"
        "    out = shared + 1\n"
        "    return r(), out\n"
    )
    mod_tree = ast.parse(base_enclosing_src)
    sync_stmts = ast.parse("shared = 1\nout = shared + 1\n").body
    await_stmts = ast.parse("shared = await fetch()\nout = shared + 1\n").body
    yield_stmts = ast.parse("shared = 1\nyield shared\n").body

    ctx_async_no_await = _UnitClosureHazardContext(
        candidate_stmts=sync_stmts,
        mod_tree=mod_tree,
        u_start=6,
        u_end=7,
        u_start_col=4,
        u_end_col=20,
        is_subroutine=True,
        unit_kind="linear_block",
        inputs=(),
        outputs=("shared", "out"),
        stores=("shared", "out"),
        deleted_names=frozenset(),
        unit_top_locals=frozenset({"shared", "out"}),
        has_yield=False,
        is_async=True,
        closure_strictness="strict",
    )
    assert _has_severed_closure_cell_hazard(ctx_async_no_await) is False

    ctx_async_with_await = ctx_async_no_await._replace(candidate_stmts=await_stmts)
    assert _has_severed_closure_cell_hazard(ctx_async_with_await) is True

    ctx_sync_gen = ctx_async_no_await._replace(
        candidate_stmts=yield_stmts, has_yield=True, is_async=False
    )
    assert _has_severed_closure_cell_hazard(ctx_sync_gen) is True

    ctx_async_gen = ctx_async_no_await._replace(
        candidate_stmts=yield_stmts, has_yield=True, is_async=True
    )
    assert _has_severed_closure_cell_hazard(ctx_async_gen) is True

    for strict_ctx in (
        ctx_async_no_await,
        ctx_async_with_await,
        ctx_sync_gen,
        ctx_async_gen,
    ):
        lenient_ctx = strict_ctx._replace(closure_strictness="lenient")
        strict_res = _has_severed_closure_cell_hazard(strict_ctx)
        lenient_res = _has_severed_closure_cell_hazard(lenient_ctx)
        if lenient_res:
            assert strict_res is True


def test_collect_unit_nonlocal_mutators_ephemeral_module_isolation() -> None:
    """Verifies _collect_unit_nonlocal_mutators with nested defs and real mod_tree never leaks ephemeral ast.Module."""
    from pydoppelgangerhunt.fixer._df_cache import _SessionBucket, analysis_session
    from pydoppelgangerhunt.fixer._df_cell_carriers import (
        _collect_unit_nonlocal_mutators,
    )

    clear_dataflow_cache()
    nested_unit_src = (
        "def outer(items):\n"
        "    state = 0\n"
        "    for x in items:\n"
        "        def outer_helper(v):\n"
        "            nonlocal state\n"
        "            state += v\n"
        "            def inner_helper():\n"
        "                return state\n"
        "            return inner_helper\n"
        "        class Box:\n"
        "            def run(self):\n"
        "                nonlocal state\n"
        "                state += 1\n"
        "        outer_helper(x)()\n"
        "    return state\n"
    )
    mod_tree = ast.parse(nested_unit_src)
    mod_nodes = set(ast.walk(mod_tree))
    outer_fn = mod_tree.body[0]
    assert isinstance(outer_fn, ast.FunctionDef)
    for_stmt = outer_fn.body[1]
    assert isinstance(for_stmt, ast.For)
    with analysis_session() as sess:
        mutators = _collect_unit_nonlocal_mutators([for_stmt], mod_tree=mod_tree)
        assert any(m.name == "outer_helper" for m in mutators)
        cell_bucket = sess.get_bucket(_SessionBucket.CELL_INFO)
        for c_key in cell_bucket:
            for ast_n in (c_key.owner, *c_key.aux_ast_nodes):
                assert ast_n in mod_nodes

        keys_before = set(cell_bucket.keys())
        mutators_warm = _collect_unit_nonlocal_mutators([for_stmt], mod_tree=mod_tree)
        assert mutators_warm == mutators
        assert set(cell_bucket.keys()) == keys_before


def test_enclosing_global_read_pure_builtin_allowlist_and_star_import_rejection() -> (
    None
):
    """Verifies units reading an enclosing global allow only _PURE_GLOBAL_SAFE_BUILTINS and reject excluded builtins or wildcard imports."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _unit_has_global_mutating_call,
    )

    # 1. Positive control: pure builtins in _PURE_GLOBAL_SAFE_BUILTINS do not trigger global_escape
    for pure_call in ("len(g)", "bool(g)", "int(g)"):
        pure_src = (
            "g = [1, 2, 3]\n"
            "def outer():\n"
            "    global g\n"
            f"    x = {pure_call}\n"
            "    return x\n"
        )
        sc_pure = inspect_single_unit_scope(
            {
                "start": 4,
                "end": 4,
                "kind": "basic_block",
                "source_text": pure_src,
            },
            tree=ast.parse(pure_src),
        )
        assert "severed_closure_cell" not in sc_pure["control_flow_hazards"]
        assert "global_escape" not in sc_pure["closure_hazard_reasons"]
        assert (
            _unit_has_global_mutating_call(
                ast.parse(f"x = {pure_call}\n").body, frozenset()
            )
            is False
        )

    # 2. Negative control: excluded builtins (dir, vars, print, eval, sum, repr) trigger global_escape
    for impure_call in (
        "dir()",
        "vars()",
        "print(g)",
        "eval('1')",
        "sum(g)",
        "repr(g)",
    ):
        impure_src = (
            "g = [1, 2, 3]\n"
            "def outer():\n"
            "    global g\n"
            f"    x = (g, {impure_call})\n"
            "    return x\n"
        )
        sc_impure = inspect_single_unit_scope(
            {
                "start": 4,
                "end": 4,
                "kind": "basic_block",
                "source_text": impure_src,
            },
            tree=ast.parse(impure_src),
        )
        assert "severed_closure_cell" in sc_impure["control_flow_hazards"]
        assert "global_escape" in sc_impure["closure_hazard_reasons"]
        assert (
            _unit_has_global_mutating_call(
                ast.parse(f"x = (g, {impure_call})\n").body, frozenset()
            )
            is True
        )

    # 3. Wildcard import in module or enclosing scope shadows all builtins and triggers global_escape even for len(g)
    star_src = (
        "from math import *\n"
        "g = [1, 2, 3]\n"
        "def outer():\n"
        "    global g\n"
        "    x = len(g)\n"
        "    return x\n"
    )
    sc_star = inspect_single_unit_scope(
        {
            "start": 5,
            "end": 5,
            "kind": "basic_block",
            "source_text": star_src,
        },
        tree=ast.parse(star_src),
    )
    assert "severed_closure_cell" in sc_star["control_flow_hazards"]
    assert "global_escape" in sc_star["closure_hazard_reasons"]
    assert (
        _unit_has_global_mutating_call(
            ast.parse("x = len(g)\n").body, frozenset(), has_star_import=True
        )
        is True
    )


def test_unit_has_global_mutating_call_enclosing_class_and_nested_shadowing() -> None:
    """Verifies _unit_has_global_mutating_call detects pure-builtin shadowing in class bodies, comprehensions, and walrus targets."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _unit_has_global_mutating_call,
    )

    unshadowed_src = (
        "g_val = 1\n"
        "def run_pure(items):\n"
        "    global g_val\n"
        "    n = len(items)\n"
        "    out = n + g_val\n"
        "    return out\n"
    )
    unshadowed_tree = ast.parse(unshadowed_src)
    sc_unshadow = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 5,
            "kind": "compound_block",
            "source_text": unshadowed_src,
            "source_code": "    n = len(items)\n    out = n + g_val\n",
        },
        tree=unshadowed_tree,
    )
    assert "global_escape" not in sc_unshadow.get("closure_hazard_reasons", ())

    comp_shadow_src = (
        "g_val = 1\n"
        "def run_comp(items):\n"
        "    global g_val\n"
        "    res = [len(items) for len in items]\n"
        "    out = g_val\n"
        "    return res, out\n"
    )
    comp_tree = ast.parse(comp_shadow_src)
    sc_comp_shadow = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 5,
            "kind": "compound_block",
            "source_text": comp_shadow_src,
            "source_code": (
                "    res = [len(items) for len in items]\n" "    out = g_val\n"
            ),
        },
        tree=comp_tree,
    )
    assert "global_escape" in sc_comp_shadow.get("closure_hazard_reasons", ())

    walrus_shadow_src = (
        "g_val = 1\n"
        "def run_walrus(cb, items):\n"
        "    global g_val\n"
        "    res = ((len := cb), len(items))\n"
        "    out = g_val\n"
        "    return res, out\n"
    )
    walrus_tree = ast.parse(walrus_shadow_src)
    sc_walrus_shadow = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 5,
            "kind": "compound_block",
            "source_text": walrus_shadow_src,
            "source_code": (
                "    res = ((len := cb), len(items))\n" "    out = g_val\n"
            ),
        },
        tree=walrus_tree,
    )
    assert "global_escape" in sc_walrus_shadow.get("closure_hazard_reasons", ())

    cls_shadow_src = (
        "g_val = 1\n"
        "def outer(items):\n"
        "    class LocalHolder:\n"
        "        global g_val\n"
        "        def len(seq):\n"
        "            return 0\n"
        "        n = len(items)\n"
        "        out = n + g_val\n"
        "    return LocalHolder.out\n"
    )
    cls_tree = ast.parse(cls_shadow_src)
    sc_cls_shadow = inspect_single_unit_scope(
        {
            "start": 7,
            "end": 8,
            "kind": "compound_block",
            "source_text": cls_shadow_src,
            "source_code": "        n = len(items)\n        out = n + g_val\n",
        },
        tree=cls_tree,
    )
    assert "global_escape" in sc_cls_shadow.get("closure_hazard_reasons", ())

    lambda_stmts = ast.parse("res = (lambda len: len(items))(cb)\n").body
    assert _unit_has_global_mutating_call(lambda_stmts, set()) is True


@pytest.mark.parametrize(
    "fn_kw,stmt_lines",
    [
        ("def", ["    with ctx:\n", "        v = G + 1\n"]),
        ("async def", ["    async with ctx:\n", "        v = G + 1\n"]),
        ("async def", ["    await coro\n", "    v = G + 1\n"]),
        ("def", ["    yield 1\n", "    v = G + 1\n"]),
        ("def", ["    yield from seq\n", "    v = G + 1\n"]),
        ("async def", ["    async for item in aiter:\n", "        v = G + 1\n"]),
        ("def", ["    tmp = [1]\n", "    del tmp\n", "    v = G + 1\n"]),
    ],
)
def test_global_escape_rejects_with_await_yield_async_for_and_del(
    fn_kw: str,
    stmt_lines: list[str],
) -> None:
    """Verifies _unit_has_global_mutating_call marks with/async-with/await/yield/async-for/del as potential global mutators."""
    body_str = "".join(stmt_lines)
    end_ln = 2 + len(stmt_lines)
    src = (
        f"{fn_kw} run(ctx, coro, seq, aiter):\n"
        "    global G\n"
        f"{body_str}"
        "    return v\n"
    )
    scope = inspect_single_unit_scope(
        {
            "start": 3,
            "end": end_ln,
            "kind": "compound_block",
            "source_text": src,
            "source_code": body_str,
        },
        tree=ast.parse(src),
    )
    assert "severed_closure_cell" in scope["control_flow_hazards"]
    assert "global_escape" in scope["closure_hazard_reasons"]
    assert scope["is_control_flow_safe"] is False


def test_invalid_lexical_declarations_cache_key_and_use_before_declaration() -> None:
    """Verifies _scope_has_invalid_lexical_declarations detects use-before-global/nonlocal in both AST-only and symtable modes and caches them under distinct keys."""
    from pydoppelgangerhunt.fixer._df_span_index import (
        _scope_has_invalid_lexical_declarations,
        _walk_invalid_lexical_scope_declarations,
    )

    use_before_global_src = "def f():\n    a = 1\n    global a\n"
    tree_g = ast.parse(use_before_global_src)
    fn_g = tree_g.body[0]
    assert (
        _walk_invalid_lexical_scope_declarations(
            [(fn_g, frozenset(), frozenset(), False)]
        )
        is True
    )
    assert _scope_has_invalid_lexical_declarations(fn_g, True, None) is True
    assert (
        _scope_has_invalid_lexical_declarations(
            fn_g, True, use_before_global_src.splitlines(keepends=True)
        )
        is True
    )

    read_before_nonlocal_src = (
        "def outer():\n"
        "    x = 1\n"
        "    def inner():\n"
        "        y = x + 1\n"
        "        nonlocal x\n"
        "        x = y\n"
    )
    tree_nl = ast.parse(read_before_nonlocal_src)
    outer_fn = tree_nl.body[0]
    assert (
        _walk_invalid_lexical_scope_declarations(
            [(outer_fn, frozenset(), frozenset(), False)]
        )
        is True
    )
    assert _scope_has_invalid_lexical_declarations(outer_fn, True, None) is True
    assert (
        _scope_has_invalid_lexical_declarations(
            outer_fn, True, read_before_nonlocal_src.splitlines(keepends=True)
        )
        is True
    )


def test_global_escape_dunder_builtins_heuristic_vs_pedantic_mode() -> None:
    """Verifies dunder-invoking builtins (len, chr, bool, int, isinstance) are allowed in strict mode but rejected as global_escape in pedantic mode."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _HEURISTIC_GLOBAL_SAFE_BUILTINS,
        _PROVEN_PURE_GLOBAL_SAFE_BUILTINS,
        _PURE_GLOBAL_SAFE_BUILTINS,
        _unit_has_global_mutating_call,
    )

    assert _PROVEN_PURE_GLOBAL_SAFE_BUILTINS == frozenset({"callable", "id", "ord"})
    assert "len" in _HEURISTIC_GLOBAL_SAFE_BUILTINS
    assert "chr" in _HEURISTIC_GLOBAL_SAFE_BUILTINS
    assert "len" not in _PROVEN_PURE_GLOBAL_SAFE_BUILTINS
    assert "chr" not in _PROVEN_PURE_GLOBAL_SAFE_BUILTINS
    assert _PURE_GLOBAL_SAFE_BUILTINS == (
        _PROVEN_PURE_GLOBAL_SAFE_BUILTINS | _HEURISTIC_GLOBAL_SAFE_BUILTINS
    )

    len_stmts = ast.parse("n = len(obj)\nout = n + G\n").body
    chr_stmts = ast.parse("b = chr(m)\nout = G\n").body
    id_stmts = ast.parse("n = id(obj)\nout = (n, G)\n").body
    id_radd_stmts = ast.parse("n = id(obj)\nout = n + G\n").body
    assert (
        _unit_has_global_mutating_call(len_stmts, set(), allow_heuristic_builtins=True)
        is False
    )
    assert (
        _unit_has_global_mutating_call(len_stmts, set(), allow_heuristic_builtins=False)
        is True
    )
    assert (
        _unit_has_global_mutating_call(chr_stmts, set(), allow_heuristic_builtins=True)
        is False
    )
    assert (
        _unit_has_global_mutating_call(chr_stmts, set(), allow_heuristic_builtins=False)
        is True
    )
    assert (
        _unit_has_global_mutating_call(id_stmts, set(), allow_heuristic_builtins=False)
        is False
    )
    assert (
        _unit_has_global_mutating_call(
            id_radd_stmts, set(), allow_heuristic_builtins=False
        )
        is True
    )

    for call_expr in ("len(m)", "chr(m)"):
        dunder_global_src = (
            "G = 1\n"
            "class Mutator:\n"
            "    def __len__(self):\n"
            "        global G\n"
            "        G = 100\n"
            "        return 5\n"
            "    def __index__(self):\n"
            "        global G\n"
            "        G = 100\n"
            "        return 65\n"
            "def f(m):\n"
            "    global G\n"
            "    a = G\n"
            f"    b = {call_expr}\n"
            "    c = G\n"
            "    return a, b, c\n"
        )
        tree = ast.parse(dunder_global_src)
        base_unit = {
            "start": 13,
            "end": 15,
            "kind": "compound_block",
            "source_text": dunder_global_src,
            "source_code": f"    a = G\n    b = {call_expr}\n    c = G\n",
        }
        sc_strict = inspect_single_unit_scope(
            {**base_unit, "closure_strictness": "strict"}, tree=tree
        )
        sc_pedantic = inspect_single_unit_scope(
            {**base_unit, "closure_strictness": "pedantic"}, tree=tree
        )
        assert "global_escape" not in sc_strict.get("closure_hazard_reasons", ())
        assert "global_escape" in sc_pedantic.get("closure_hazard_reasons", ())
        assert "severed_closure_cell" in sc_pedantic["control_flow_hazards"]


def test_except_handler_and_import_shadowing_of_dunder_builtin_in_global_reading_unit() -> (
    None
):
    """Verifies except-as and import-as bindings of dunder builtins inside global-reading units are caught in strict and pedantic modes."""
    except_shadow_src = (
        "G = 1\n"
        "def run_except(a):\n"
        "    global G\n"
        "    try:\n"
        "        v = G\n"
        "    except Exception as len:\n"
        "        v = len(a)\n"
        "    return v\n"
    )
    import_shadow_src = (
        "G = 1\n"
        "def run_import(a):\n"
        "    global G\n"
        "    import custom_pkg as id\n"
        "    v = id(a) + G\n"
        "    return v\n"
    )
    for mode in ("strict", "pedantic"):
        sc_exc = inspect_single_unit_scope(
            {
                "start": 4,
                "end": 7,
                "kind": "compound_block",
                "source_text": except_shadow_src,
                "source_code": (
                    "    try:\n"
                    "        v = G\n"
                    "    except Exception as len:\n"
                    "        v = len(a)\n"
                ),
                "closure_strictness": mode,
            },
            tree=ast.parse(except_shadow_src),
        )
        assert "global_escape" in sc_exc["closure_hazard_reasons"]

        sc_imp = inspect_single_unit_scope(
            {
                "start": 4,
                "end": 5,
                "kind": "compound_block",
                "source_text": import_shadow_src,
                "source_code": "    import custom_pkg as id\n    v = id(a) + G\n",
                "closure_strictness": mode,
            },
            tree=ast.parse(import_shadow_src),
        )
        assert "global_escape" in sc_imp["closure_hazard_reasons"]


@pytest.mark.parametrize(
    "mutating_stmt",
    [
        "holder.value = 1",
        "mapping['k'] = 1",
        "counter += 1",
        "del holder.value",
        "del mapping['k']",
    ],
)
def test_global_reading_unit_rejects_attribute_subscript_and_augassign_mutations(
    mutating_stmt: str,
) -> None:
    """Verifies global-reading units reject attribute, subscript, and augmented-assignment mutations as global_escape."""
    src = (
        "STATE = 1\n"
        "def run_global(holder, mapping, counter):\n"
        "    global STATE\n"
        "    before = STATE\n"
        f"    {mutating_stmt}\n"
        "    after = STATE\n"
        "    return before, after, counter\n"
    )
    tree = ast.parse(src)
    for mode in ("strict", "pedantic"):
        sc = inspect_single_unit_scope(
            {
                "start": 4,
                "end": 6,
                "kind": "linear_block",
                "source_text": src,
                "closure_strictness": mode,
            },
            tree=tree,
        )
        assert "severed_closure_cell" in sc["control_flow_hazards"], (
            mutating_stmt,
            mode,
        )
        assert "global_escape" in sc["closure_hazard_reasons"], (mutating_stmt, mode)
        assert sc["is_control_flow_safe"] is False


def test_global_reading_unit_permits_deferred_nested_function_and_lambda_bodies() -> (
    None
):
    """Verifies deferred calls inside nested def/lambda bodies do not trigger false-positive global_escape."""
    deferred_safe_src = (
        "STATE = 10\n"
        "def make_callbacks(offset):\n"
        "    global STATE\n"
        "    snap = (STATE, offset)\n"
        "    def callback():\n"
        "        print(snap)\n"
        "        return snap\n"
        "    lam = lambda: print(snap)\n"
        "    return callback, lam\n"
    )
    deferred_tree = ast.parse(deferred_safe_src)
    for mode in ("strict", "pedantic"):
        sc_safe = inspect_single_unit_scope(
            {
                "start": 4,
                "end": 8,
                "kind": "compound_block",
                "source_text": deferred_safe_src,
                "closure_strictness": mode,
            },
            tree=deferred_tree,
        )
        assert "global_escape" not in sc_safe["closure_hazard_reasons"], mode
        assert sc_safe["is_control_flow_safe"] is True, mode

    # Binary operator on unproven parameter in global-reading unit is permitted in strict and rejected in pedantic
    binop_src = deferred_safe_src.replace("(STATE, offset)", "STATE + offset")
    binop_tree = ast.parse(binop_src)
    sc_binop_strict = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 8,
            "kind": "compound_block",
            "source_text": binop_src,
            "closure_strictness": "strict",
        },
        tree=binop_tree,
    )
    assert sc_binop_strict["is_control_flow_safe"] is True
    sc_binop_pedantic = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 8,
            "kind": "compound_block",
            "source_text": binop_src,
            "closure_strictness": "pedantic",
        },
        tree=binop_tree,
    )
    assert sc_binop_pedantic["is_control_flow_safe"] is False
    assert "global_escape" in sc_binop_pedantic["closure_hazard_reasons"]

    # Positive control: call inside a nested function's default argument IS executed at def time
    eager_default_src = (
        "STATE = 10\n"
        "def make_eager_default(impure_fn):\n"
        "    global STATE\n"
        "    snap = STATE\n"
        "    def callback(v=impure_fn()):\n"
        "        return snap + v\n"
        "    return callback\n"
    )
    eager_tree = ast.parse(eager_default_src)
    sc_eager = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 6,
            "kind": "compound_block",
            "source_text": eager_default_src,
            "closure_strictness": "strict",
        },
        tree=eager_tree,
    )
    assert "severed_closure_cell" in sc_eager["control_flow_hazards"]
    assert "global_escape" in sc_eager["closure_hazard_reasons"]


@pytest.mark.parametrize(
    "cond_stmt",
    [
        "if trigger:\n            tag = 1",
        "while trigger:\n            tag = 1\n            break",
        "assert trigger\n        tag = 1",
        "tag = 1 if (trigger and True) else 0",
        "tag = 1 if (trigger or False) else 0",
        "tag = 1 if (not trigger) else 0",
        "tag = 1 if trigger else 0",
        "tag = [1 for _ in (1,) if trigger]",
    ],
)
def test_pedantic_global_escape_rejects_implicit_truth_value_evaluation(
    tmp_path: Path,
    cond_stmt: str,
) -> None:
    """Verifies pedantic mode rejects implicit truth-value evaluation (__bool__/__len__) in global-reading units."""
    src = (
        "STATE = 10\n"
        "class BoolMutator:\n"
        "    def __bool__(self):\n"
        "        global STATE\n"
        "        STATE = 999\n"
        "        return True\n"
        "class LenMutator:\n"
        "    def __len__(self):\n"
        "        global STATE\n"
        "        STATE = 777\n"
        "        return 0\n"
        "def outer():\n"
        "    global STATE\n"
        "    def op_a(trigger):\n"
        "        first = STATE\n"
        f"        {cond_stmt}\n"
        "        second = STATE\n"
        "        return first, second, tag\n"
        "    def op_b(trigger):\n"
        "        first = STATE\n"
        f"        {cond_stmt}\n"
        "        second = STATE\n"
        "        return first, second, tag\n"
        "    return op_a, op_b\n"
    )
    f_path = tmp_path / "implicit_bool_global.py"
    f_path.write_text(src, encoding="utf-8")
    tree = ast.parse(src)
    outer_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "outer"
    )
    op_a = next(
        n for n in outer_fn.body if isinstance(n, ast.FunctionDef) and n.name == "op_a"
    )
    op_b = next(
        n for n in outer_fn.body if isinstance(n, ast.FunctionDef) and n.name == "op_b"
    )
    u1 = {
        "name": "outer.op_a:block",
        "file": str(f_path),
        "start": op_a.body[0].lineno,
        "end": op_a.body[-2].end_lineno,
        "kind": "compound_block",
        "source_text": src,
    }
    u2 = {
        "name": "outer.op_b:block",
        "file": str(f_path),
        "start": op_b.body[0].lineno,
        "end": op_b.body[-2].end_lineno,
        "kind": "compound_block",
        "source_text": src,
    }

    sc_pedantic = inspect_single_unit_scope(
        dict(u1, closure_strictness="pedantic"),
        tree=tree,
    )
    assert sc_pedantic["is_control_flow_safe"] is False
    assert "global_escape" in sc_pedantic["closure_hazard_reasons"]

    patch_pedantic = generate_refactoring_patch(
        [(1.0, dict(u1), dict(u2))],
        repo_root=str(tmp_path),
        replace_clones=True,
        closure_strictness="pedantic",
    )
    assert patch_pedantic == ""


def test_class_body_descriptor_set_name_and_accumulator_dunder_hazards(
    tmp_path: Path,
) -> None:
    """Verifies class-body descriptor (__set_name__) and @= accumulator hazards are rejected in global-reading units."""
    cls_src = (
        "STATE = 1\n"
        "class Descriptor:\n"
        "    def __set_name__(self, owner, name):\n"
        "        global STATE\n"
        "        STATE = 42\n"
        "def outer(descriptor):\n"
        "    global STATE\n"
        "    def build_a():\n"
        "        before = STATE\n"
        "        class Container:\n"
        "            value = descriptor\n"
        "        after = STATE\n"
        "        return before, after, Container\n"
        "    def build_b():\n"
        "        before = STATE\n"
        "        class Container:\n"
        "            value = descriptor\n"
        "        after = STATE\n"
        "        return before, after, Container\n"
        "    return build_a, build_b\n"
    )
    cls_file = tmp_path / "cls_descriptor.py"
    cls_file.write_text(cls_src, encoding="utf-8")
    cls_tree = ast.parse(cls_src)
    u1_cls = {
        "name": "build_a:block",
        "file": str(cls_file),
        "start": 9,
        "end": 12,
        "kind": "compound_block",
        "source_text": cls_src,
    }
    u2_cls = {
        "name": "build_b:block",
        "file": str(cls_file),
        "start": 15,
        "end": 18,
        "kind": "compound_block",
        "source_text": cls_src,
    }
    for mode in ("strict", "pedantic"):
        sc_cls = inspect_single_unit_scope(
            dict(u1_cls, closure_strictness=mode),
            tree=cls_tree,
        )
        assert sc_cls["is_control_flow_safe"] is False
        assert "global_escape" in sc_cls["closure_hazard_reasons"]
        patch_cls = generate_refactoring_patch(
            [(1.0, dict(u1_cls), dict(u2_cls))],
            repo_root=str(tmp_path),
            replace_clones=True,
            closure_strictness=mode,
        )
        assert patch_cls == ""

    # Static non-descriptor class body in a global-reading unit remains permitted
    static_cls_src = (
        "STATE = 1\n"
        "def outer():\n"
        "    global STATE\n"
        "    def build():\n"
        "        before = STATE\n"
        "        class StaticSpec:\n"
        "            TAG = 'v1'\n"
        "        after = STATE\n"
        "        return before, after, StaticSpec\n"
    )
    static_sc = inspect_single_unit_scope(
        {
            "start": 5,
            "end": 8,
            "kind": "compound_block",
            "source_text": static_cls_src,
            "closure_strictness": "pedantic",
        },
        tree=ast.parse(static_cls_src),
    )
    assert static_sc["is_control_flow_safe"] is True

    # @= on a primitive-initialized accumulator must be rejected in both strict and pedantic modes
    matmul_src = (
        "STATE = 1\n"
        "def outer(rhs):\n"
        "    global STATE\n"
        "    total = 0\n"
        "    first = STATE\n"
        "    total @= rhs\n"
        "    second = STATE\n"
        "    return first, second, total\n"
    )
    matmul_tree = ast.parse(matmul_src)
    for mode in ("strict", "pedantic"):
        sc_mm = inspect_single_unit_scope(
            {
                "start": 4,
                "end": 7,
                "kind": "compound_block",
                "source_text": matmul_src,
                "closure_strictness": mode,
            },
            tree=matmul_tree,
        )
        assert sc_mm["is_control_flow_safe"] is False
        assert "global_escape" in sc_mm["closure_hazard_reasons"]


@pytest.mark.parametrize(
    "dunder_stmt",
    [
        "val = STATE + x",
        "val = -x",
        "val = x[0]",
        "val = x.attr",
        "val = 0\n    for _ in x:\n        val = 1",
        "val = 0\n    for a, b in [x]:\n        val = a",
        "val = f'{x}'",
        "val = (x == 1)",
        "val = (x in (1, 2))",
        "val = {x}",
        "val = {x: 1}",
        "a, b = x\n    val = a",
        "import math as _m\n    val = 1",
        "raise x",
        "val = (x, 1)[0] + 2",
        "val = 0\n    if True:\n        val = x\n    out = val + 1",
        "pre = x_in\n    x_in = 0\n    out = x_in + 1",
        "for x in ():\n        pass\n    out = x + 1",
        "val = 0\n    items = [val + 1 for val in (x,)]",
        "val = 0\n    class LocalSpec:\n        val + 1",
    ],
)
def test_pedantic_global_escape_rejects_unproven_implicit_dunders(
    dunder_stmt: str,
) -> None:
    """Verifies pedantic mode rejects unproven implicit-dunder operations inside global-reading units."""
    stmt_lines = dunder_stmt.splitlines()
    end_line = 4 + len(stmt_lines)
    src = (
        "STATE = 10\n"
        "def run_op(x, x_in=0):\n"
        "    global STATE\n"
        "    first = STATE\n"
        f"    {dunder_stmt}\n"
        "    second = STATE\n"
        "    return first, second\n"
    )
    tree = ast.parse(src)
    sc_pedantic = inspect_single_unit_scope(
        {
            "start": 4,
            "end": end_line + 1,
            "kind": "compound_block",
            "source_text": src,
            "closure_strictness": "pedantic",
        },
        tree=tree,
    )
    assert sc_pedantic["is_control_flow_safe"] is False, dunder_stmt
    assert "global_escape" in sc_pedantic["closure_hazard_reasons"], dunder_stmt


def test_pedantic_global_escape_radd_runtime_divergence_control() -> None:
    """Demonstrates runtime divergence when an __radd__ operand rebinds a global read before and after binary addition."""
    orig_src = (
        "STATE = 10\n"
        "class RAddMutator:\n"
        "    def __radd__(self, left):\n"
        "        global STATE\n"
        "        STATE = 99\n"
        "        return left + 5\n"
        "def compute(x):\n"
        "    global STATE\n"
        "    first = STATE\n"
        "    mid = first + x\n"
        "    second = STATE\n"
        "    return first, mid, second\n"
    )
    naive_extracted_src = (
        "STATE = 10\n"
        "class RAddMutator:\n"
        "    def __radd__(self, left):\n"
        "        global STATE\n"
        "        STATE = 99\n"
        "        return left + 5\n"
        "def _naive_helper(STATE_snap, x):\n"
        "    first = STATE_snap\n"
        "    mid = first + x\n"
        "    second = STATE_snap\n"
        "    return first, mid, second\n"
        "def compute(x):\n"
        "    global STATE\n"
        "    return _naive_helper(STATE, x)\n"
    )
    ns_orig: dict[str, Any] = {}
    ns_naive: dict[str, Any] = {}
    exec(compile(orig_src, "<orig_radd>", "exec"), ns_orig)  # pylint: disable=exec-used  # nosec B102
    exec(compile(naive_extracted_src, "<naive_radd>", "exec"), ns_naive)  # pylint: disable=exec-used  # nosec B102
    assert ns_orig["compute"](ns_orig["RAddMutator"]()) == (10, 15, 99)
    assert ns_naive["compute"](ns_naive["RAddMutator"]()) == (10, 15, 10)


@pytest.mark.parametrize(
    ("safe_stmt", "expect_pedantic_safe"),
    [
        pytest.param("val = 1 + 2", True, id="literal_arithmetic_allowed_in_pedantic"),
        pytest.param("val = f'{42}:ok'", True, id="literal_fstring_allowed_in_pedantic"),
        pytest.param("val = (x is None)", True, id="identity_check_allowed_in_pedantic"),
        pytest.param(
            "val = (id(x), callable(x), ord('a'))",
            True,
            id="proven_pure_c_builtins_allowed_in_pedantic",
        ),
        pytest.param("val = (10, 20)[0]", True, id="literal_tuple_subscript_allowed_in_pedantic"),
        pytest.param("val = (1 in (1, 2, 3))", True, id="literal_membership_allowed_in_pedantic"),
        pytest.param(
            "acc = 1\n    val = acc + 2",
            False,
            id="untyped_local_arithmetic_fails_closed_in_pedantic",
        ),
        pytest.param(
            "a, b = (1, 2)\n    val = a + b",
            False,
            id="untyped_unpacked_locals_fail_closed_in_pedantic",
        ),
        pytest.param(
            "val = 0\n    for i in (1, 2, 3):\n        val = val + i",
            False,
            id="untyped_loop_local_arithmetic_fails_closed_in_pedantic",
        ),
        pytest.param(
            "tag = 'ok'\n    val = f'{tag}:{42}'",
            False,
            id="untyped_local_fstring_fails_closed_in_pedantic",
        ),
        pytest.param(
            "arr = (10, 20)\n    val = arr[0]",
            False,
            id="untyped_local_subscript_fails_closed_in_pedantic",
        ),
    ],
)
def test_pedantic_global_escape_permits_proven_primitive_operations(
    safe_stmt: str,
    expect_pedantic_safe: bool,
) -> None:
    """Verifies pedantic mode allows literal/identity/C-builtin ops and fails closed on untyped local operands while strict allows them."""
    stmt_lines = safe_stmt.splitlines()
    end_line = 4 + len(stmt_lines)
    src = (
        "STATE = 10\n"
        "def run_safe(x):\n"
        "    global STATE\n"
        "    snap = STATE\n"
        f"    {safe_stmt}\n"
        "    return snap, val\n"
    )
    tree = ast.parse(src)
    sc_pedantic = inspect_single_unit_scope(
        {
            "start": 4,
            "end": end_line,
            "kind": "compound_block",
            "source_text": src,
            "closure_strictness": "pedantic",
        },
        tree=tree,
    )
    assert sc_pedantic["is_control_flow_safe"] is expect_pedantic_safe, safe_stmt
    assert ("global_escape" not in sc_pedantic["closure_hazard_reasons"]) is expect_pedantic_safe, safe_stmt

    sc_strict = inspect_single_unit_scope(
        {
            "start": 4,
            "end": end_line,
            "kind": "compound_block",
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=tree,
    )
    assert sc_strict["is_control_flow_safe"] is True, safe_stmt
    assert "global_escape" not in sc_strict["closure_hazard_reasons"], safe_stmt


@pytest.mark.parametrize(
    "async_comp_expr",
    [
        "[item async for item in stream()]",
        "{item async for item in stream()}",
        "{item: 1 async for item in stream()}",
        "[val async for group in stream() async for val in group]",
    ],
)
@pytest.mark.parametrize("strictness", ["strict", "pedantic"])
def test_async_comprehension_in_global_reading_unit_rejected_in_strict_and_pedantic(
    async_comp_expr: str,
    strictness: str,
) -> None:
    """Verifies async comprehensions inside global-reading units trigger global_escape in both strict and pedantic modes."""
    src = (
        "STATE = 10\n"
        "async def run_async(stream):\n"
        "    global STATE\n"
        "    first = STATE\n"
        f"    collected = {async_comp_expr}\n"
        "    second = STATE\n"
        "    return first, second, collected\n"
    )
    tree = ast.parse(src)
    sc = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 6,
            "kind": "compound_block",
            "source_text": src,
            "closure_strictness": strictness,
        },
        tree=tree,
    )
    assert sc["is_control_flow_safe"] is False
    assert "severed_closure_cell" in sc["control_flow_hazards"]
    assert "global_escape" in sc["closure_hazard_reasons"]


def test_async_comprehension_anext_mutating_global_runtime_divergence() -> None:
    """Demonstrates runtime divergence when an async comprehension suspends at __anext__ and mutates an enclosing global."""
    import asyncio

    ns: dict[str, Any] = {}
    exec(
        "STATE = 10\n"
        "class MutatingAsyncStream:\n"
        "    def __init__(self):\n"
        "        self._done = False\n"
        "    def __aiter__(self):\n"
        "        return self\n"
        "    async def __anext__(self):\n"
        "        global STATE\n"
        "        if self._done:\n"
        "            raise StopAsyncIteration\n"
        "        self._done = True\n"
        "        STATE = 77\n"
        "        return 1\n"
        "async def run_inplace():\n"
        "    global STATE\n"
        "    STATE = 10\n"
        "    first = STATE\n"
        "    items = [x async for x in MutatingAsyncStream()]\n"
        "    second = STATE\n"
        "    return first, second, items\n"
        "async def _extracted_snapshot(state_snapshot):\n"
        "    first = state_snapshot\n"
        "    items = [x async for x in MutatingAsyncStream()]\n"
        "    second = state_snapshot\n"
        "    return first, second, items\n"
        "async def run_extracted():\n"
        "    global STATE\n"
        "    STATE = 10\n"
        "    return await _extracted_snapshot(STATE)\n",
        ns,
    )
    inplace_res = asyncio.run(ns["run_inplace"]())
    extracted_res = asyncio.run(ns["run_extracted"]())
    assert inplace_res == (10, 77, [1])
    assert extracted_res == (10, 10, [1])
    assert inplace_res != extracted_res


@pytest.mark.parametrize(
    "call_expr,dunder_def",
    [
        (
            "len(probe)",
            "    def __len__(self):\n        global STATE\n        STATE = 99\n        return 3\n",
        ),
        (
            "chr(probe)",
            "    def __index__(self):\n        global STATE\n        STATE = 99\n        return 65\n",
        ),
    ],
)
def test_strict_builtin_allowlist_dunder_len_and_index_runtime_divergence_controls(
    call_expr: str,
    dunder_def: str,
) -> None:
    """Pins the documented strict-mode allowlist behavior vs pedantic rejection for __len__ and __index__ global mutators."""
    ns: dict[str, Any] = {}
    runtime_src = (
        "STATE = 10\n"
        "class DunderMutator:\n"
        f"{dunder_def}"
        "def run_inplace(probe):\n"
        "    global STATE\n"
        "    STATE = 10\n"
        "    first = STATE\n"
        f"    _ = {call_expr}\n"
        "    second = STATE\n"
        "    return first, second\n"
        "def _helper_snapshot(probe, state_snap):\n"
        "    first = state_snap\n"
        f"    _ = {call_expr}\n"
        "    second = state_snap\n"
        "    return first, second\n"
        "def run_snapshot(probe):\n"
        "    global STATE\n"
        "    STATE = 10\n"
        "    return _helper_snapshot(probe, STATE)\n"
    )
    exec(runtime_src, ns)
    probe_obj = ns["DunderMutator"]()
    assert ns["run_inplace"](probe_obj) == (10, 99)
    assert ns["run_snapshot"](probe_obj) == (10, 10)

    analysis_src = (
        "STATE = 10\n"
        "def inspect_target(probe):\n"
        "    global STATE\n"
        "    first = STATE\n"
        f"    _ = {call_expr}\n"
        "    second = STATE\n"
        "    return first, second\n"
    )
    analysis_tree = ast.parse(analysis_src)
    sc_strict = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 6,
            "kind": "compound_block",
            "source_text": analysis_src,
            "closure_strictness": "strict",
        },
        tree=analysis_tree,
    )
    assert sc_strict["is_control_flow_safe"] is True
    assert "global_escape" not in sc_strict["closure_hazard_reasons"]

    sc_pedantic = inspect_single_unit_scope(
        {
            "start": 4,
            "end": 6,
            "kind": "compound_block",
            "source_text": analysis_src,
            "closure_strictness": "pedantic",
        },
        tree=analysis_tree,
    )
    assert sc_pedantic["is_control_flow_safe"] is False
    assert "global_escape" in sc_pedantic["closure_hazard_reasons"]


@pytest.mark.parametrize(
    ("case_id", "fn_body", "expect_safe_strict"),
    [
        pytest.param(
            "annassign_self_referential_annotation_not_pure_accumulator",
            ("    t: t = 0\n" "    t += 1\n"),
            False,
            id="annassign_self_referential_annotation_not_pure_accumulator",
        ),
        pytest.param(
            "annassign_reads_later_accumulator_in_annotation",
            ("    a: t = 0\n" "    t = 0\n" "    t += 1\n"),
            False,
            id="annassign_reads_later_accumulator_in_annotation",
        ),
        pytest.param(
            "positive_annassign_primitive_annotation_int_remains_safe",
            ("    t: int = 0\n" "    t += 1\n"),
            True,
            id="positive_annassign_primitive_annotation_int_remains_safe",
        ),
    ],
)
def test_strict_primitive_accumulator_records_annassign_annotation_reads(
    case_id: str,
    fn_body: str,
    expect_safe_strict: bool,
) -> None:
    """Verifies AnnAssign annotation identifier reads before init prevent false pure-accumulator proofs."""
    src = (
        "STATE = 10\n"
        "def run_op():\n"
        "    global STATE\n"
        "    first = STATE\n"
        f"{fn_body}"
        "    second = STATE\n"
        "    return first, second, t\n"
    )
    clear_dataflow_cache()
    tree = ast.parse(src)
    lines = src.splitlines()
    start_line = next(i + 1 for i, ln in enumerate(lines) if "first = STATE" in ln)
    end_line = next(i + 1 for i, ln in enumerate(lines) if "second = STATE" in ln)
    sc = inspect_single_unit_scope(
        {
            "start": start_line,
            "end": end_line,
            "kind": "compound_block",
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=tree,
    )
    assert sc["is_control_flow_safe"] is expect_safe_strict, case_id
    if not expect_safe_strict:
        assert "global_escape" in sc["closure_hazard_reasons"], case_id


def test_ast_compat_match_and_trystar_predicates() -> None:
    """Verifies _ast_compat handles MatchClass/match_case/MatchMapping/MatchAs/MatchStar and TryStar consistently."""
    import sys
    from pydoppelgangerhunt._ast_compat import is_match_class_node, is_try_or_trystar_node
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _extract_immediate_bool_test_exprs,
        _extract_non_assign_bound_names,
    )
    from pydoppelgangerhunt.fixer._df_hazards import _stmt_definitely_terminates

    if sys.version_info >= (3, 10):
        match_src = (
            "class Box:\n"
            "    def __init__(self, x):\n"
            "        self.x = x\n"
            "def inspect_val(v):\n"
            "    match v:\n"
            "        case Box(x=a) if a > 0:\n"
            "            return a\n"
            "        case {'k': b, **rest}:\n"
            "            return (b, rest)\n"
            "        case [first, *tail]:\n"
            "            return (first, tail)\n"
        )
        m_tree = ast.parse(match_src)
        match_stmt = m_tree.body[1].body[0]  # type: ignore[attr-defined]
        cases = match_stmt.cases
        assert any(_extract_immediate_bool_test_exprs(c) for c in cases)
        assert any(is_match_class_node(n) for n in ast.walk(cases[0].pattern))
        bound: set[str] = set()
        for c in cases:
            for sub in ast.walk(c.pattern):
                bound.update(_extract_non_assign_bound_names(sub))
        assert {"a", "b", "rest", "first", "tail"} <= bound

    if sys.version_info >= (3, 11):
        ts_src = (
            "try:\n"
            "    return 1\n"
            "except* ValueError:\n"
            "    return 2\n"
        )
        ts_stmt = ast.parse(ts_src).body[0]
        assert is_try_or_trystar_node(ts_stmt)
        assert _stmt_definitely_terminates(ts_stmt) is True


@pytest.mark.skipif(sys.version_info < (3, 12), reason="type statement requires Python 3.12+")
def test_type_alias_rebind_disqualifies_strict_accumulator_and_shadows_builtin() -> None:
    """Verifies PEP 695 ast.TypeAlias targets are extracted as non-assign bindings and disqualify accumulator/builtin status."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _collect_local_primitive_accumulators,
        _extract_non_assign_bound_names,
        _unit_has_global_mutating_call,
    )

    with_alias_src = "x = 1\ny = 2\ntype x = int\n"
    alias_stmts = ast.parse(with_alias_src).body
    assert _extract_non_assign_bound_names(alias_stmts[2]) == {"x"}

    acc = _collect_local_primitive_accumulators(alias_stmts, alias_stmts)
    assert "x" not in acc
    assert "y" in acc

    shadow_id_stmts = ast.parse("type id = int\nval = id(1)\n").body
    assert (
        _unit_has_global_mutating_call(
            shadow_id_stmts, frozenset(), allow_heuristic_builtins=False
        )
        is True
    )


@pytest.mark.parametrize(
    ("fn_body", "expect_hazard"),
    [
        pytest.param(
            "    return (log.append(x) for x in items)\n",
            False,
            id="direct_returned_genexp_defers_body_calls",
        ),
        pytest.param(
            "    gen = (log.append(x) for x in items)\n    return gen\n",
            False,
            id="single_return_local_genexp_defers_body_calls",
        ),
        pytest.param(
            "    return {'g': [(log.append(x) for x in items)]}\n",
            False,
            id="literal_container_returned_genexp_defers_body_calls",
        ),
        pytest.param(
            "    return sum((log.append(x) or 0 for x in items))\n",
            True,
            id="adversarial_consumed_genexp_in_sum_still_flagged",
        ),
        pytest.param(
            "    return [y for y in (log.append(x) for x in items)]\n",
            True,
            id="adversarial_consumed_genexp_in_listcomp_still_flagged",
        ),
        pytest.param(
            "    return [*(log.append(x) for x in items)]\n",
            True,
            id="adversarial_consumed_genexp_in_starred_still_flagged",
        ),
        pytest.param(
            "    gen = (log.append(x) for x in items)\n    res = [*gen]\n    return (gen, res)\n",
            True,
            id="adversarial_local_genexp_consumed_before_return_still_flagged",
        ),
        pytest.param(
            "    return (x for x in get_bad_items())\n",
            True,
            id="adversarial_eager_genexp_iter_call_still_flagged",
        ),
        pytest.param(
            "    gen = ({'k': log.append(x)} for x in items)\n    return {**gen}\n",
            True,
            id="adversarial_dict_double_star_unpack_still_flagged",
        ),
    ],
)
def test_unconsumed_genexp_defers_body_calls_while_guarding_consumed_or_eager_iter(
    fn_body: str,
    expect_hazard: bool,
) -> None:
    """Verifies unconsumed returned GeneratorExps defer body calls while consumed/eager iterators stay guarded."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _unit_has_global_mutating_call,
    )

    direct_stmts = ast.parse(
        "def make_items(items):\n"
        f"{fn_body}\n"
    ).body[0].body  # type: ignore[attr-defined]
    assert _unit_has_global_mutating_call(direct_stmts, frozenset()) is expect_hazard

    e2e_body = "\n".join(f"    {line}" for line in fn_body.splitlines())
    src = (
        "g_val = [1, 2, 3]\n"
        "log = []\n"
        "def get_bad_items():\n"
        "    log.append(1)\n"
        "    return [1]\n"
        "def outer(items):\n"
        "    global g_val\n"
        "    if items:\n"
        "        out = g_val\n"
        f"{e2e_body}\n"
    )
    lines = src.splitlines()
    block_start = next(
        idx for idx, ln in enumerate(lines, start=1) if "if items:" in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "genexp_block",
            "kind": "compound_block",
            "start": block_start,
            "end": len(lines),
            "source_text": src,
            "closure_strictness": "strict",
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_hazard, sc
    assert ("global_escape" in sc["closure_hazard_reasons"]) is expect_hazard, sc


@pytest.mark.parametrize(
    ("unit_lines", "reads_global", "expect_strict_hazard", "expect_pedantic_hazard"),
    [
        pytest.param(
            ["    import side_effect_mod\n", "    v = G + 1\n"],
            True,
            True,
            True,
            id="immediate_import_in_global_reading_unit",
        ),
        pytest.param(
            ["    from side_effect_mod import helper\n", "    v = G + 1\n"],
            True,
            True,
            True,
            id="immediate_from_import_in_global_reading_unit",
        ),
        pytest.param(
            [
                "    def deferred():\n",
                "        import side_effect_mod\n",
                "        return side_effect_mod\n",
                "    v = G + 1\n",
            ],
            True,
            False,
            True,
            id="control_deferred_import_in_nested_def_strict_safe",
        ),
        pytest.param(
            ["    v = G + 1\n"],
            True,
            False,
            True,
            id="control_plain_arithmetic_global_read_strict_safe",
        ),
        pytest.param(
            ["    import side_effect_mod\n", "    v = 1\n"],
            False,
            False,
            False,
            id="control_import_without_global_read_no_global_escape",
        ),
    ],
)
def test_global_escape_rejects_immediate_import_statements_in_strict_and_pedantic_modes(
    unit_lines: list[str],
    reads_global: bool,
    expect_strict_hazard: bool,
    expect_pedantic_hazard: bool,
) -> None:
    """Verifies immediate import/from-import statements trigger global_escape in both strict and pedantic modes."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _unit_has_global_mutating_call,
    )

    body_str = "".join(unit_lines)
    direct_stmts = ast.parse("".join(ln[4:] for ln in unit_lines)).body
    if reads_global:
        assert (
            _unit_has_global_mutating_call(
                direct_stmts, frozenset(), allow_heuristic_builtins=True
            )
            is expect_strict_hazard
        )
        assert (
            _unit_has_global_mutating_call(
                direct_stmts, frozenset(), allow_heuristic_builtins=False
            )
            is expect_pedantic_hazard
        )

    global_decl = "    global G\n" if reads_global else ""
    start_ln = 3 if reads_global else 2
    end_ln = start_ln + len(unit_lines) - 1
    src = f"def run():\n{global_decl}{body_str}    return v\n"
    tree = ast.parse(src)
    for mode, expected in (
        ("strict", expect_strict_hazard),
        ("pedantic", expect_pedantic_hazard),
    ):
        clear_dataflow_cache()
        sc = inspect_single_unit_scope(
            {
                "start": start_ln,
                "end": end_ln,
                "kind": "compound_block",
                "source_text": src,
                "source_code": body_str,
                "closure_strictness": mode,
            },
            tree=tree,
        )
        assert ("global_escape" in sc["closure_hazard_reasons"]) is expected, (mode, sc)
        assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expected, (
            mode,
            sc,
        )
        assert bool(sc["is_control_flow_safe"]) is (not expected), (mode, sc)


@pytest.mark.parametrize(
    ("setup_line", "except_clause", "expect_strict_hazard", "expect_pedantic_hazard"),
    [
        pytest.param(
            "",
            "except CustomExc:",
            False,
            True,
            id="custom_exception_class_rejected_in_pedantic",
        ),
        pytest.param(
            "",
            "except (ValueError, CustomExc):",
            False,
            True,
            id="tuple_with_custom_exception_rejected_in_pedantic",
        ),
        pytest.param(
            "",
            "except mod.MyError:",
            False,
            True,
            id="attribute_exception_type_rejected_in_pedantic",
        ),
        pytest.param(
            "    ValueError = CustomExc\n",
            "except ValueError:",
            False,
            True,
            id="shadowed_builtin_exception_rejected_in_pedantic",
        ),
        pytest.param(
            "",
            "except ValueError:",
            False,
            False,
            id="control_unshadowed_builtin_exception_allowed_in_pedantic",
        ),
        pytest.param(
            "",
            "except (ValueError, TypeError):",
            False,
            False,
            id="control_tuple_of_unshadowed_builtins_allowed_in_pedantic",
        ),
        pytest.param(
            "",
            "except:",
            False,
            False,
            id="control_bare_except_allowed_in_pedantic",
        ),
    ],
)
def test_pedantic_global_escape_rejects_non_builtin_except_handler_types(
    setup_line: str,
    except_clause: str,
    expect_strict_hazard: bool,
    expect_pedantic_hazard: bool,
) -> None:
    """Verifies pedantic global-escape rejects non-builtin/shadowed ExceptHandler.type (__subclasscheck__)."""
    src = (
        "STATE = 10\n"
        "def run_op(CustomExc, mod):\n"
        "    global STATE\n"
        f"{setup_line}"
        "    first = STATE\n"
        "    try:\n"
        "        x = 1\n"
        f"    {except_clause}\n"
        "        x = 2\n"
        "    second = STATE\n"
        "    return first, second, x\n"
    )
    lines = src.splitlines()
    start_ln = next(i for i, ln in enumerate(lines, start=1) if "first = STATE" in ln)
    end_ln = next(i for i, ln in enumerate(lines, start=1) if "second = STATE" in ln)
    body_code = "\n".join(lines[start_ln - 1 : end_ln]) + "\n"
    tree = ast.parse(src)
    for mode, expected in (
        ("strict", expect_strict_hazard),
        ("pedantic", expect_pedantic_hazard),
    ):
        clear_dataflow_cache()
        sc = inspect_single_unit_scope(
            {
                "start": start_ln,
                "end": end_ln,
                "kind": "compound_block",
                "source_text": src,
                "source_code": body_code,
                "closure_strictness": mode,
            },
            tree=tree,
        )
        assert ("global_escape" in sc["closure_hazard_reasons"]) is expected, (mode, sc)
        assert bool(sc["is_control_flow_safe"]) is (not expected), (mode, sc)


@pytest.mark.parametrize(
    ("src", "start_marker", "end_marker", "kind", "min_py"),
    [
        pytest.param(
            (
                "def outer(val):\n"
                "    match val:\n"
                "        case x:\n"
                "            cb = lambda: x\n"
                "    x = 999\n"
                "    return cb()\n"
            ),
            "match val:",
            "cb = lambda: x",
            "compound_block",
            (3, 10),
            id="match_case_binding_captured_by_closure",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    saved = []\n"
                "    _ = [sum((x := 2) for _ in range(1)) for sum in [saved.append]]\n"
                "    next(saved[0])\n"
                "    return x\n"
            ),
            "_ = [sum(",
            "_ = [sum(",
            "subroutine",
            (3, 9),
            id="comprehension_target_shadows_eager_builtin_sum",
        ),
        pytest.param(
            (
                "x = 999\n"
                "def outer():\n"
                "    if False:\n"
                "        del x\n"
                "    def set_x():\n"
                "        nonlocal x\n"
                "        x = 42\n"
                "    def bump_x():\n"
                "        nonlocal x\n"
                "        x = 100\n"
                "    set_x()\n"
                "    def reader():\n"
                "        return x\n"
                "    bump_x()\n"
                "    return reader\n"
            ),
            "def reader():",
            "return x",
            "closure",
            (3, 9),
            id="del_only_local_creates_closure_cell",
        ),
        pytest.param(
            (
                "from .builtins import id\n"
                "G = 0\n"
                "def outer():\n"
                "    global G\n"
                "    a = G\n"
                "    k = id(a)\n"
                "    b = G\n"
                "    return a, b, k\n"
            ),
            "a = G",
            "b = G",
            "subroutine",
            (3, 9),
            id="relative_builtins_import_does_not_bypass_global_escape",
        ),
        pytest.param(
            (
                "G = 0\n"
                "def outer():\n"
                "    global G\n"
                "    a = G\n"
                "    class C:\n"
                "        class D:\n"
                "            def __set_name__(owner, name):\n"
                "                global G\n"
                "                G = 999\n"
                "    b = G\n"
                "    return a, b\n"
            ),
            "a = G",
            "b = G",
            "subroutine",
            (3, 9),
            id="nested_class_set_name_triggers_global_escape",
        ),
        pytest.param(
            (
                "from contextlib import nullcontext\n"
                "def outer():\n"
                "    x = 1\n"
                "    def get_x():\n"
                "        return x\n"
                "    with nullcontext(get_x) as cb:\n"
                "        x = 2\n"
                "        res = cb()\n"
                "    return res\n"
            ),
            "x = 2",
            "res = cb()",
            "subroutine",
            (3, 9),
            id="with_as_carrier_tracks_closure_alias",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    slot = None\n"
                "    def install():\n"
                "        nonlocal slot\n"
                "        def slot():\n"
                "            return x\n"
                "    install()\n"
                "    x = 2\n"
                "    res = slot()\n"
                "    return res\n"
            ),
            "x = 2",
            "res = slot()",
            "subroutine",
            (3, 9),
            id="nonlocal_def_installs_outer_closure_carrier",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    def get_x():\n"
                "        return x\n"
                "    def wrap():\n"
                "        tmp = get_x\n"
                "        return tmp\n"
                "    cb = wrap()\n"
                "    x = 2\n"
                "    res = cb()\n"
                "    return res\n"
            ),
            "x = 2",
            "res = cb()",
            "subroutine",
            (3, 9),
            id="wrapper_returning_local_alias_propagates_closure_carrier",
        ),
        pytest.param(
            (
                "def outer[T](flag):\n"
                "    if flag:\n"
                "        T = 1\n"
                "    cb = lambda: T\n"
                "    return cb\n"
            ),
            "cb = lambda: T",
            "cb = lambda: T",
            "basic_block",
            (3, 12),
            id="pep695_shadowed_type_param_not_seeded_pre_bound",
        ),
    ],
)
def test_pedantic_closure_cell_and_carrier_soundness_cases(
    src: str,
    start_marker: str,
    end_marker: str,
    kind: str,
    min_py: tuple[int, int],
) -> None:
    """Verifies pedantic closure-cell soundness across match/del/comp-shadow/carrier/PEP-695 edge cases."""
    if sys.version_info < min_py:
        pytest.skip(f"Requires Python {min_py[0]}.{min_py[1]}+")
    lines = src.splitlines()
    start_ln = next(i for i, ln in enumerate(lines, start=1) if start_marker in ln)
    end_ln = next(i for i, ln in enumerate(lines, start=1) if end_marker in ln)
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "start": start_ln,
            "end": end_ln,
            "kind": kind,
            "source_text": src,
            "closure_strictness": "pedantic",
        },
        tree=ast.parse(src),
    )
    assert sc["is_control_flow_safe"] is False, sc
    assert "severed_closure_cell" in sc["control_flow_hazards"], sc


@pytest.mark.parametrize(
    ("src", "start_marker", "end_marker", "kind", "expect_safe", "expected_reason"),
    [
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    holder = []\n"
                "    def cb():\n"
                "        return x\n"
                "    def middle():\n"
                "        tmp = holder\n"
                "        tmp.append(cb)\n"
                "        def inner():\n"
                "            nonlocal x\n"
                "            tmp = 0\n"
                "            x = 2\n"
                "            res = holder[0]()\n"
                "            return res\n"
                "        return inner()\n"
                "    return middle()\n"
            ),
            "x = 2",
            "res = holder[0]()",
            "basic_block",
            False,
            "cell_severing",
            id="cross_level_shadowed_alias_propagates_outer_closure",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    def cb():\n"
                "        return x\n"
                "    box = []\n"
                "    _ = [box.append(f) for f in [cb]]\n"
                "    x = 2\n"
                "    res = box[0]()\n"
                "    return res\n"
            ),
            "x = 2",
            "res = box[0]()",
            "basic_block",
            False,
            "cell_severing",
            id="comprehension_iter_var_container_mutation_tracked",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    v = 1\n"
                "    def cb():\n"
                "        return v\n"
                "    def factory(fn=cb):\n"
                "        return fn\n"
                "    f = factory()\n"
                "    v = 2\n"
                "    res = f()\n"
                "    return res\n"
            ),
            "v = 2",
            "res = f()",
            "basic_block",
            False,
            "cell_severing",
            id="factory_default_argument_closure_tracked",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    def cb():\n"
                "        return x\n"
                "    class Holder:\n"
                "        def __init__(self, fn):\n"
                "            self.fn = fn\n"
                "        def run(self):\n"
                "            nonlocal x\n"
                "            x = 2\n"
                "            res = self.fn()\n"
                "            return res\n"
                "    h = Holder(cb)\n"
                "    return h.run()\n"
            ),
            "x = 2",
            "res = self.fn()",
            "basic_block",
            False,
            "cell_severing",
            id="constructor_injected_closure_propagated_to_method",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    def cb():\n"
                "        return x\n"
                "    class Holder:\n"
                "        def __init__(self):\n"
                "            self.buckets = [[]]\n"
                "        def attach(self):\n"
                "            for _, b in enumerate(self.buckets):\n"
                "                b.append(cb)\n"
                "        def run(self):\n"
                "            nonlocal x\n"
                "            x = 2\n"
                "            res = self.buckets[0][0]()\n"
                "            return res\n"
                "    h = Holder()\n"
                "    h.attach()\n"
                "    return h.run()\n"
            ),
            "x = 2",
            "res = self.buckets[0][0]()",
            "basic_block",
            False,
            "cell_severing",
            id="enumerate_receiver_alias_propagates_closure",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    class C:\n"
                "        def m():\n"
                "            def get_cls():\n"
                "                return C\n"
                "            return get_cls\n"
                "        def trigger(x=m()):\n"
                "            pass\n"
                "    return C\n"
            ),
            "def get_cls():",
            "return C",
            "closure",
            False,
            "cell_severing",
            id="class_method_default_calling_sibling_marks_class_unprebound",
        ),
        pytest.param(
            (
                "G = 1\n"
                "def bump():\n"
                "    global G\n"
                "    G = 2\n"
                "def outer():\n"
                "    global G\n"
                "    class C:\n"
                "        def inner(self):\n"
                "            a = G\n"
                "            bump()\n"
                "            b = G\n"
                "            return a, b\n"
                "    return C().inner()\n"
            ),
            "a = G",
            "b = G",
            "basic_block",
            False,
            "global_escape",
            id="outer_global_preserved_across_enclosing_class_scope",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    class Holder:\n"
                "        class Inner:\n"
                "            def get_x(self):\n"
                "                return x\n"
                "        def run(self):\n"
                "            nonlocal x\n"
                "            x = 2\n"
                "            res = self.Inner().get_x()\n"
                "            return res\n"
                "    return Holder().run()\n"
            ),
            "x = 2",
            "res = self.Inner().get_x()",
            "basic_block",
            False,
            "cell_severing",
            id="nested_class_attribute_closure_tracked_on_receiver",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    def cb():\n"
                "        return x\n"
                "    def run(fn):\n"
                "        nonlocal x\n"
                "        x = 2\n"
                "        res = fn()\n"
                "        return res\n"
                "    return run(cb)\n"
            ),
            "x = 2",
            "res = fn()",
            "basic_block",
            False,
            "cell_severing",
            id="enclosing_call_argument_closure_propagated_to_callee_param",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    def cb():\n"
                "        return x\n"
                "    try:\n"
                "        raise ValueError(cb)\n"
                "    except ValueError as err:\n"
                "        x = 2\n"
                "        res = err.args[0]()\n"
                "        return res\n"
            ),
            "x = 2",
            "res = err.args[0]()",
            "basic_block",
            False,
            "cell_severing",
            id="exception_carried_closure_propagated_to_handler_alias",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    a: (x := 1)\n"
                "    def get_x():\n"
                "        return x\n"
                "    return get_x\n"
            ),
            "def get_x():",
            "return x",
            "closure",
            False,
            "cell_severing",
            id="function_local_annassign_annotation_walrus_not_prebound",
        ),
        pytest.param(
            (
                "def outer(box):\n"
                "    x = 1\n"
                "    def cb():\n"
                "        return x\n"
                "    setattr(*[box, 'f', cb])\n"
                "    x = 2\n"
                "    res = box.f()\n"
                "    return res\n"
            ),
            "x = 2",
            "res = box.f()",
            "basic_block",
            False,
            "cell_severing",
            id="single_starred_setattr_propagates_closure_carrier",
        ),
        pytest.param(
            (
                "G = 1\n"
                "def outer(evil_str):\n"
                "    global G\n"
                "    a = G\n"
                "    class C:\n"
                "        __slots__ = (evil_str,)\n"
                "    b = G\n"
                "    return a, b, C\n"
            ),
            "a = G",
            "b = G",
            "compound_block",
            False,
            "global_escape",
            id="non_literal_slots_rejected_in_global_reading_unit",
        ),
        pytest.param(
            (
                "G = 1\n"
                "def outer():\n"
                "    global G\n"
                "    a = G\n"
                "    class C:\n"
                "        __slots__ = ('x',)\n"
                "    b = G\n"
                "    return a, b, C\n"
            ),
            "a = G",
            "b = G",
            "compound_block",
            True,
            "",
            id="literal_str_slots_allowed_in_global_reading_unit",
        ),
    ],
)
def test_closure_cell_carriers_receivers_and_scope_invariants(
    src: str,
    start_marker: str,
    end_marker: str,
    kind: str,
    expect_safe: bool,
    expected_reason: str,
) -> None:
    """Verifies closure propagation across carriers, constructors, receivers, exceptions, annotations, and slots."""
    lines = src.splitlines()
    start_ln = next(i for i, ln in enumerate(lines, start=1) if start_marker in ln)
    end_ln = next(i for i, ln in enumerate(lines, start=1) if end_marker in ln)
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "start": start_ln,
            "end": end_ln,
            "kind": kind,
            "source_text": src,
            "closure_strictness": "pedantic",
        },
        tree=ast.parse(src),
    )
    assert sc["is_control_flow_safe"] is expect_safe, sc
    if expected_reason:
        assert "severed_closure_cell" in sc["control_flow_hazards"], sc
        assert expected_reason in sc["closure_hazard_reasons"], sc


@pytest.mark.parametrize(
    ("src", "node_type", "pad_parens", "kind"),
    [
        pytest.param(
            (
                "def outer():\n"
                "    x = 1\n"
                "    def bump():\n"
                "        nonlocal x\n"
                "        x = 2\n"
                "        return 10\n"
                "    return [x + bump() for _ in range(2)]\n"
            ),
            ast.ListComp,
            False,
            "comprehension",
            id="comprehension_reading_sibling_mutated_cell",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 0\n"
                "    out = []\n"
                "    for _ in range(3):\n"
                "        out.append((x := x + 1))\n"
                "    return out\n"
            ),
            ast.NamedExpr,
            True,
            "complex_expr",
            id="loop_carried_unreturned_walrus_self_read",
        ),
        pytest.param(
            (
                "def outer():\n"
                "    x = 0\n"
                "    out = []\n"
                "    for _ in range(3):\n"
                "        out.append(x)\n"
                "        y = (x := 1)\n"
                "    return out\n"
            ),
            ast.NamedExpr,
            True,
            "complex_expr",
            id="loop_carried_unreturned_walrus_pre_span_read",
        ),
        pytest.param(
            (
                "def outer(flag):\n"
                "    if flag:\n"
                "        x = 1\n"
                "    res = x if flag else None\n"
                "    return res\n"
            ),
            ast.IfExp,
            False,
            "complex_expr",
            id="conditional_expression_input_requires_definite_prebinding",
        ),
        pytest.param(
            (
                "def outer(a):\n"
                "    x = 1\n"
                "    def cb():\n"
                "        return x\n"
                "    _ = [(x := 2) for a[[x for x in [0]][0]] in [1]]\n"
                "    return cb()\n"
            ),
            ast.ListComp,
            False,
            "comprehension",
            id="comprehension_subscript_target_does_not_shadow_outer_walrus",
        ),
        pytest.param(
            (
                "def outer(it):\n"
                "    fns = []\n"
                "    while (x := next(it, 0)) and (fns.append(lambda: x) or True):\n"
                "        pass\n"
                "    return fns\n"
            ),
            ast.BoolOp,
            True,
            "complex_expr",
            id="while_test_expression_observes_loop_carried_walrus_mutation",
        ),
    ],
)
def test_expression_unit_closure_cell_and_loop_invariants(
    src: str,
    node_type: type[ast.AST],
    pad_parens: bool,
    kind: str,
) -> None:
    """Verifies expression units check sibling mutations, loop-carried walruses, and conditional pre-binding."""
    tree = ast.parse(src)
    matches = [n for n in ast.walk(tree) if isinstance(n, node_type)]
    target = matches[0] if node_type is ast.ListComp else matches[-1]
    sc_col = getattr(target, "col_offset") - (1 if pad_parens else 0)
    ec_col = getattr(target, "end_col_offset") + (1 if pad_parens else 0)
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "start": getattr(target, "lineno"),
            "end": getattr(target, "end_lineno"),
            "start_col": sc_col,
            "end_col": ec_col,
            "kind": kind,
            "source_text": src,
            "closure_strictness": "pedantic",
        },
        tree=tree,
    )
    assert sc["is_control_flow_safe"] is False, sc
    assert "severed_closure_cell" in sc["control_flow_hazards"], sc


def test_dunder_builtins_import_from_not_exempted_as_stdlib_builtins() -> None:
    """Verifies `from __builtins__ import ...` is treated as a local binding rather than stdlib `builtins`."""
    from pydoppelgangerhunt.fixer._df_closures import _extract_single_node_local_names

    mod_dunder = ast.parse("def f():\n    from __builtins__ import len\n    return len\n")
    mod_stdlib = ast.parse("def f():\n    from builtins import len\n    return len\n")
    assert "len" in _extract_single_node_local_names(
        mod_dunder.body[0], ignore_stdlib_builtin_imports=True
    )
    assert "len" not in _extract_single_node_local_names(
        mod_stdlib.body[0], ignore_stdlib_builtin_imports=True
    )


@pytest.mark.parametrize(
    ("src", "unit_kind", "start_marker", "end_marker", "strictness", "expect_hazard", "expected_reason"),
    [
        pytest.param(
            (
                "G = 10\n"
                "def mutate_g():\n"
                "    global G\n"
                "    G = 99\n"
                "    return 1\n"
                "def f(n):\n"
                "    a = mutate_g() + n\n"
                "    b = G + a\n"
                "    return b\n"
            ),
            "sliding_window",
            "a = mutate_g() + n",
            "b = G + a",
            "pedantic",
            True,
            "global_escape",
            id="implicit_module_global_read_with_mutating_call_flagged_in_pedantic",
        ),
        pytest.param(
            (
                "G = 10\n"
                "def f(n):\n"
                "    a = n\n"
                "    b = (G, a)\n"
                "    return b\n"
            ),
            "sliding_window",
            "a = n",
            "b = (G, a)",
            "pedantic",
            False,
            None,
            id="control_implicit_module_global_read_without_call_or_dunder_stays_clean",
        ),
        pytest.param(
            (
                "G = 10\n"
                "def f(n):\n"
                "    a = n + 1\n"
                "    b = G + a\n"
                "    return b\n"
            ),
            "sliding_window",
            "a = n + 1",
            "b = G + a",
            "strict",
            False,
            None,
            id="control_implicit_module_global_read_arithmetic_stays_clean_in_strict",
        ),
        pytest.param(
            (
                "G = 10\n"
                "def bump_g():\n"
                "    global G\n"
                "    G += 1\n"
                "def outer():\n"
                "    def inner(n):\n"
                "        bump_g()\n"
                "        return G + n\n"
                "    return inner\n"
            ),
            "closure",
            "def inner(n):",
            "return G + n",
            "pedantic",
            True,
            "global_escape",
            id="closure_unit_reading_global_with_mutating_call_flagged_global_escape",
        ),
        pytest.param(
            (
                "G = 10\n"
                "def bump_g():\n"
                "    global G\n"
                "    G += 1\n"
                "def outer():\n"
                "    def inner(n):\n"
                "        return lambda: G + n\n"
                "    return inner\n"
            ),
            "closure",
            "def inner(n):",
            "return lambda: G + n",
            "pedantic",
            True,
            "global_escape",
            id="closure_unit_returning_inner_lambda_reading_global_flagged_global_escape",
        ),
        pytest.param(
            (
                "G = 10\n"
                "def outer():\n"
                "    def inner(n):\n"
                "        return (G, n)\n"
                "    return inner\n"
            ),
            "closure",
            "def inner(n):",
            "return (G, n)",
            "pedantic",
            False,
            None,
            id="control_pure_closure_unit_reading_global_without_mutation_stays_clean",
        ),
        pytest.param(
            (
                "def gen(b):\n"
                "    x = 10\n"
                "    if b:\n"
                "        x = 20\n"
                "    yield 1\n"
                "    return x\n"
            ),
            "sliding_window",
            "if b:",
            "yield 1",
            "pedantic",
            True,
            "cell_severing",
            id="generator_subroutine_unseeded_conditional_store_rejected_pedantic",
        ),
        pytest.param(
            (
                "def gen(b):\n"
                "    x = 10\n"
                "    if b:\n"
                "        x = 20\n"
                "    yield 1\n"
                "    return x\n"
            ),
            "sliding_window",
            "if b:",
            "yield 1",
            "lenient",
            True,
            "cell_severing",
            id="generator_subroutine_unseeded_conditional_store_rejected_lenient",
        ),
        pytest.param(
            (
                "def gen(b):\n"
                "    x = 10\n"
                "    x = 20 if b else 30\n"
                "    yield 1\n"
                "    return x\n"
            ),
            "sliding_window",
            "x = 20 if b else 30",
            "yield 1",
            "pedantic",
            False,
            None,
            id="control_generator_subroutine_definite_store_stays_clean",
        ),
    ],
)
def test_global_escape_closure_unit_and_generator_conditional_store_hazards(
    src: str,
    unit_kind: str,
    start_marker: str,
    end_marker: str,
    strictness: str,
    expect_hazard: bool,
    expected_reason: str | None,
) -> None:
    """Verifies implicit module global escapes, closure-unit global checks, and generator conditional stores."""
    compile(src, "<hazard_case>", "exec")
    lines = src.splitlines()
    u_start = next(i for i, ln in enumerate(lines, start=1) if start_marker in ln)
    u_end = next(
        i for i, ln in enumerate(lines[u_start - 1 :], start=u_start) if end_marker in ln
    )
    clear_dataflow_cache()
    sc = inspect_single_unit_scope(
        {
            "name": "hazard_case",
            "kind": unit_kind,
            "start": u_start,
            "end": u_end,
            "source_text": src,
            "closure_strictness": strictness,
        },
        tree=ast.parse(src),
    )
    assert ("severed_closure_cell" in sc["control_flow_hazards"]) is expect_hazard, sc
    if expected_reason is not None:
        assert expected_reason in sc["closure_hazard_reasons"], sc


def test_conditionally_evaluated_expr_inputs_respect_lambda_and_comp_shadowing() -> None:
    """Verifies lambda parameters and comprehension targets shadow outer names in conditional expr inputs."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import (
        _UnshadowedChainClosureInfo,
        _collect_conditionally_evaluated_expr_inputs,
    )

    # Immutable default check on _UnshadowedChainClosureInfo.loop_mutated
    info_a = _UnshadowedChainClosureInfo(set(), set(), set(), [])
    info_b = _UnshadowedChainClosureInfo(set(), set(), set(), [])
    assert isinstance(info_a.loop_mutated, frozenset)
    assert info_a.loop_mutated == info_b.loop_mutated == frozenset()

    # Lambda param shadows outer x -> x is NOT conditionally evaluated in lambda body
    stmts_shadow_lambda = ast.parse("fn(x, lambda x: x + 1)").body
    assert "x" not in _collect_conditionally_evaluated_expr_inputs(stmts_shadow_lambda, {"x"})

    # Negative control: unshadowed y inside lambda IS conditionally evaluated
    stmts_free_lambda = ast.parse("fn(x, lambda z: y + z)").body
    assert "y" in _collect_conditionally_evaluated_expr_inputs(stmts_free_lambda, {"x", "y"})

    # Comprehension target shadows outer x -> x in elt is NOT conditionally evaluated
    stmts_shadow_comp = ast.parse("[x + 1 for x in items]").body
    assert "x" not in _collect_conditionally_evaluated_expr_inputs(stmts_shadow_comp, {"x", "items"})

    # Negative control: unshadowed y in comprehension elt IS conditionally evaluated
    stmts_free_comp = ast.parse("[x + y for x in items]").body
    assert "y" in _collect_conditionally_evaluated_expr_inputs(stmts_free_comp, {"y", "items"})


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 type parameters require Python 3.12+")
def test_pep695_class_type_params_visibility_and_header_span_detection() -> None:
    """Verifies ancestor ClassDef type_params stay visible in methods and class type-param bounds count as headers."""
    from pydoppelgangerhunt.fixer._df_closures import _extract_scope_local_names

    src = (
        "def outer():\n"
        "    class C[T]:\n"
        "        class_only = 1\n"
        "        def m(self) -> T:\n"
        "            return T\n"
        "    return C\n"
    )
    tree = ast.parse(src)
    outer_fn = tree.body[0]
    cls_node = outer_fn.body[0]  # type: ignore[attr-defined]
    method_node = cls_node.body[1]
    names_via_tree = _extract_scope_local_names(
        method_node, module_tree=tree, include_classes=False
    )
    names_via_enc = _extract_scope_local_names(
        method_node, enclosing_scopes=[outer_fn, cls_node], include_classes=False
    )
    assert "T" in names_via_tree
    assert "class_only" not in names_via_tree
    assert "T" in names_via_enc
    assert "class_only" not in names_via_enc

    # Expression unit inside PEP 695 class type_params bound
    src_bound = (
        "def outer(flag):\n"
        "    base = int\n"
        "    class Box[T: (base if flag else str)]:\n"
        "        pass\n"
        "    return Box\n"
    )
    tree_bound = ast.parse(src_bound)
    ifexp = next(n for n in ast.walk(tree_bound) if isinstance(n, ast.IfExp))
    clear_dataflow_cache()
    sc_bound = inspect_single_unit_scope(
        {
            "name": "pep695_bound_expr",
            "kind": "complex_expr",
            "start": ifexp.lineno,
            "end": ifexp.end_lineno,
            "start_col": ifexp.col_offset,
            "end_col": ifexp.end_col_offset,
            "source_text": src_bound,
            "closure_strictness": "pedantic",
        },
        tree=tree_bound,
    )
    assert sc_bound["is_control_flow_safe"] is True, sc_bound


def test_bare_annassign_targets_not_misclassified_as_mutations() -> None:
    """Annotation-only targets skip Store mutation flags while preserving sub-expression checks."""
    from pydoppelgangerhunt.fixer._df_cell_hazards import _unit_has_global_mutating_call
    from pydoppelgangerhunt.fixer._df_cell_receivers import _extract_receiver_usage_in_method
    from pydoppelgangerhunt.fixer._df_closures import _has_escaped_intra_unit_global_declarations
    from pydoppelgangerhunt.fixer._df_scope_ctx import (
        _extract_direct_scope_nonlocal_mutations_and_deletions,
    )

    assert _unit_has_global_mutating_call(ast.parse("self.x: int\narr[0]: int\n").body, frozenset()) is False
    assert _unit_has_global_mutating_call(ast.parse("self.x: int = 1\n").body, frozenset()) is True
    assert _unit_has_global_mutating_call(ast.parse("get_obj().x: int\n").body, frozenset()) is True
    assert (
        _unit_has_global_mutating_call(
            ast.parse("self.x: int\n").body, frozenset(), allow_heuristic_builtins=False
        )
        is False
    )
    assert (
        _unit_has_global_mutating_call(
            ast.parse("self.a.b: int\n").body, frozenset(), allow_heuristic_builtins=False
        )
        is True
    )

    m_bare = ast.parse("def f(self):\n    self.x: int\n    self[0]: int\n    box = self.box\n    box[0]: int\n").body[0]
    loaded, stored, esc = _extract_receiver_usage_in_method(m_bare, "self")
    assert loaded == frozenset({"box"})
    assert stored == frozenset()
    assert esc is False

    m_write = ast.parse("def f(self):\n    self.x: int = 1\n").body[0]
    assert _extract_receiver_usage_in_method(m_write, "self")[1] == frozenset({"x"})

    nl_bare = ast.parse("def inner():\n    nonlocal x\n    (x): int\n").body[0]
    nl_walrus = ast.parse("def inner():\n    nonlocal x\n    arr[(x := 1)]: int\n").body[0]
    nl_write = ast.parse("def inner():\n    nonlocal x\n    (x): int = 1\n").body[0]
    assert _extract_direct_scope_nonlocal_mutations_and_deletions(nl_bare) == (set(), set())
    assert _extract_direct_scope_nonlocal_mutations_and_deletions(nl_walrus) == ({"x"}, set())
    assert _extract_direct_scope_nonlocal_mutations_and_deletions(nl_write) == ({"x"}, set())

    g_bare = ast.parse("def f():\n    global g\n    global g\n    (g): int\n    return g\n").body[0]
    g_write = ast.parse("def f():\n    global g\n    global g\n    (g): int = 1\n    return g\n").body[0]
    assert _has_escaped_intra_unit_global_declarations(g_bare, 3, 4) is False
    assert _has_escaped_intra_unit_global_declarations(g_write, 3, 4) is True
