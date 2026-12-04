"""Binding-state and definite-binding AST traversal for enclosing function cells."""

from __future__ import annotations

import ast
from typing import (
    AbstractSet,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from pydoppelgangerhunt._ast_compat import is_type_alias_node
from pydoppelgangerhunt.config import (
    collect_heuristic_ctx_managers,
    collect_wildcard_ctx_managers,
    record_heuristic_non_suppressing_ctx_manager,
    record_wildcard_ctx_manager_match,
)
from pydoppelgangerhunt.fixer._df_cache import (
    _SessionBucket,
    _get_or_compute_scope_cached,
    _get_or_compute_scope_cached_with_hit,
    _make_trusted_scope_cache_key,
    analysis_session,
)
from pydoppelgangerhunt.fixer._df_cell_carriers import (
    _CarrierEdge,
    _FnOuterCarrierInfo,
    _extract_carrier_value_closure_and_load_info,
    _extract_fn_outer_carrier_info,
    _extract_fn_returned_closure_refs,
    _is_closure_factory_scope,
    _iter_carrier_target_entries,
    _iter_class_body_methods,
    _iter_class_body_nested_classes,
    _iter_class_body_non_method_stmts,
    _iter_fn_param_defaults,
    _propagate_sibling_closures,
)
from pydoppelgangerhunt.fixer._df_scope_ctx import (
    _EnclosingFnCellInfo,
    _FnScopeContext,
    _SpanBounds,
    _can_bind_in_fn_scope,
    _extract_cached_scope_free_reads,
    _extract_closure_nonlocal_mutations_and_deletions,
    _extract_comprehension_body_walrus_names,
    _extract_comprehension_deferred_closure_info,
    _extract_decorator_carrier_targets,
    _extract_expr_scope_free_reads,
    _extract_receiver_root_names,
    _get_fn_scope_context,
    _is_node_inside_span,
    _iter_comprehension_body_exprs_and_targets,
    _node_contains_or_encloses_span,
    _strictly_encloses_span,
)
from pydoppelgangerhunt.fixer._df_cell_frames import (
    _CellBindingState,
    _StackFrame,
    _advance_suppress_aliases_for_stmt,
    _compute_advanced_suppress_aliases,
    _is_compound_scope_traversal_stmt,
    _is_frame_after_span,
    _is_frame_before_span,
    _maybe_push_pre_span_exhaustive_frame,
    _merge_branched_suppress_update,
    _push_compound_children,
    _push_seq,
    _record_binding_at_pos,
    _record_deletion_at_pos,
)
from pydoppelgangerhunt.fixer._df_cell_receivers import (
    _attach_receiver_closures_to_info,
    _collect_method_receiver_sibling_closures,
    _collect_propagated_prefix_closures,
    _extract_method_receiver_param,
    _extract_resolved_carrier_closures,
    _find_enclosing_method_class_chain,
    _has_staticmethod_decorator,
    _has_unshadowed_single_builtin_decorator,
    _resolve_enclosing_receiver_shadowed_builtins,
)
from pydoppelgangerhunt.fixer._df_prov_exprs import (
    _advance_prov_through_opt_expr,
    _apply_match_subject_taint,
)
from pydoppelgangerhunt.fixer._df_closures import (
    _COMPREHENSION_TYPES,
    _extract_node_type_param_names,
    _extract_single_node_local_names,
    _extract_strict_fn_local_names,
    _node_earliest_start_pos,
)
from pydoppelgangerhunt.fixer._df_span_index import _extract_direct_nonlocals
from pydoppelgangerhunt.fixer._df_visitors import (
    _collect_func_params as _extract_arg_names,
    _extract_nested_scope_free_reads,
    _extract_type_alias_free_reads,
    _record_import_names,
)
from pydoppelgangerhunt.fixer._df_cfg import (
    _extract_target_bound_names,
    _extract_type_alias_name,
    _extract_type_alias_or_pattern_name,
)
from pydoppelgangerhunt.fixer._df_module_seed import _seed_scope_suppress_aliases
from pydoppelgangerhunt.fixer._df_suppress_prov import (
    _SuppressProvenance,
    _coerce_suppress_provenance,
)
from pydoppelgangerhunt.fixer._df_with_rules import _extract_shallow_deleted_names
from pydoppelgangerhunt.parser import iter_nested_scope_header_nodes

__all__ = [
    "_CellBindingState",
    "_CellTraversalBuffers",
    "_StackFrame",
    "_StmtCellDelta",
    "_analyze_enclosing_fn_cells",
    "_analyze_enclosing_fn_cells_uncached",
    "_apply_stmt_cell_delta",
    "_build_enclosing_chain_cell_infos",
    "_find_enclosing_chain_definite_pre_bound",
    "_handle_nested_scope_node",
    "_is_frame_after_span",
    "_is_frame_before_span",
    "_make_empty_traversal_buffers",
    "_maybe_push_pre_span_exhaustive_frame",
    "_push_compound_children",
    "_push_seq",
    "_record_binding_at_pos",
    "_record_carrier_closures_and_aliases",
    "_record_deletion_at_pos",
    "_record_simple_node_bindings_and_reads",
    "_traverse_fn_cell_frames",
    "_try_apply_cached_stmt_delta",
]


def _record_carrier_target_closures(
    carrier_names: Iterable[str],
    reads: AbstractSet[str],
    muts: AbstractSet[str],
    bufs: _CellTraversalBuffers,
) -> None:
    """Records sibling closure entries and mutation alias edges for carrier targets."""
    for oc_name in carrier_names:
        bufs.sibling_closures.append((oc_name, set(reads), set(muts)))
        if bufs.alias_edges is not None and (reads or muts):
            bufs.alias_edges.append(
                _CarrierEdge(oc_name, frozenset((oc_name,)), is_mutation=True)
            )


def _record_class_expr_closures(
    cls_name: str,
    exprs: Sequence[ast.AST],
    bufs: _CellTraversalBuffers,
    *,
    is_enclosing_cls: bool,
) -> bool:
    """Extracts closure reads, mutations, aliases, and calls from class expressions."""
    if not exprs:
        return False
    calls: Set[str] = set()
    reads, muts, loads = _extract_carrier_value_closure_and_load_info(
        exprs, bufs.scope_ctx, called_names_out=calls
    )
    recorded = False
    if reads or muts:
        recorded = True
        bufs.sibling_closures.append((cls_name, set(reads), set(muts)))
        if is_enclosing_cls:
            bufs.class_body_sib_indices.add(len(bufs.sibling_closures) - 1)
    if loads and bufs.alias_edges is not None:
        recorded = True
        bufs.alias_edges.append(_CarrierEdge(cls_name, frozenset(loads), is_mutation=False))
        if is_enclosing_cls:
            bufs.class_body_alias_edge_indices.add(len(bufs.alias_edges) - 1)
    if calls and bufs.call_edges is not None:
        bufs.call_edges.append(_CarrierEdge(cls_name, frozenset(calls), is_mutation=False))
    return recorded


def _record_enclosing_class_closures(
    cls_node: ast.ClassDef,
    span: _SpanBounds,
    bufs: _CellTraversalBuffers,
) -> None:
    """Records sibling closures and class-body carrier edges on an enclosing ClassDef."""
    sibling_nl_deletions = bufs.sibling_nl_deletions
    cls_dec_carriers = {
        d_name
        for d_name in _extract_decorator_carrier_targets(cls_node)
        if d_name not in bufs.state.fn_globals
    }
    cls_hdr_exprs: List[ast.AST] = [
        *cls_node.bases,
        *(kw.value for kw in cls_node.keywords if kw.value is not None),
        *cls_node.decorator_list,
    ]
    has_cls_closures = _record_class_expr_closures(
        cls_node.name, cls_hdr_exprs, bufs, is_enclosing_cls=True
    )
    for stmt in (
        *_iter_class_body_methods(cls_node),
        *_iter_class_body_nested_classes(cls_node),
    ):
        if _is_node_inside_span(stmt, span) or _strictly_encloses_span(stmt, span):
            continue
        s_reads = _extract_cached_scope_free_reads(stmt)
        s_muts, s_dels = _extract_closure_nonlocal_mutations_and_deletions(stmt)
        if sibling_nl_deletions is not None and s_dels:
            sibling_nl_deletions.update(s_dels)
        s_carrier_info = _extract_fn_outer_carrier_info(
            stmt, bufs.state.fn_globals, bufs.scope_ctx
        )
        s_carriers = set(s_carrier_info.direct_targets) | {
            d_name
            for d_name in _extract_decorator_carrier_targets(stmt)
            if d_name not in bufs.state.fn_globals
        }
        if bufs.alias_edges is not None and s_carrier_info.alias_edges:
            bufs.alias_edges.extend(s_carrier_info.alias_edges)
        if s_reads or s_muts:
            has_cls_closures = True
            bufs.sibling_closures.append((cls_node.name, set(s_reads), set(s_muts)))
            bufs.class_body_sib_indices.add(len(bufs.sibling_closures) - 1)
            _record_carrier_target_closures(s_carriers, s_reads, s_muts, bufs)
    for attr_stmt in _iter_class_body_non_method_stmts(cls_node):
        if _is_node_inside_span(attr_stmt, span) or _strictly_encloses_span(
            attr_stmt, span
        ):
            continue
        for _is_reb, _c_targets, c_values in _iter_carrier_target_entries(
            attr_stmt, scope_ctx=bufs.scope_ctx
        ):
            if _record_class_expr_closures(
                cls_node.name, c_values, bufs, is_enclosing_cls=True
            ):
                has_cls_closures = True
    if cls_dec_carriers and has_cls_closures and bufs.alias_edges is not None:
        for d_name in cls_dec_carriers:
            bufs.alias_edges.append(
                _CarrierEdge(d_name, frozenset((cls_node.name,)), is_mutation=True)
            )


def _record_non_enclosing_def_or_class_closures(
    curr: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef],
    *,
    span_in_hdr: bool,
    estart: Optional[int],
    ecol: Optional[int],
    span: _SpanBounds,
    frame: _StackFrame,
    bufs: _CellTraversalBuffers,
) -> None:
    """Records closure reads, factories, return refs, and outer carriers for non-enclosing scopes."""
    state = bufs.state
    free_r = (
        _extract_nested_scope_free_reads(curr, include_header=False)
        if span_in_hdr
        else _extract_cached_scope_free_reads(curr)
    )
    nl_mut, nl_del = _extract_closure_nonlocal_mutations_and_deletions(curr)
    if bufs.sibling_nl_deletions is not None and nl_del:
        bufs.sibling_nl_deletions.update(nl_del)
    sib_name = (
        curr.name
        if _can_bind_in_fn_scope(curr.name, frame.active_nonlocals, state.fn_globals)
        else None
    )
    carrier_info = _extract_fn_outer_carrier_info(
        curr, state.fn_globals, bufs.scope_ctx
    )
    outer_carriers = carrier_info.direct_targets
    if bufs.alias_edges is not None and carrier_info.alias_edges:
        bufs.alias_edges.extend(carrier_info.alias_edges)
    if sib_name is not None:
        if carrier_info.param_target_edges and bufs.helper_param_carriers is not None:
            bufs.helper_param_carriers.setdefault(sib_name, []).append(carrier_info)
        if bufs.factory_names is not None and (
            outer_carriers or _is_closure_factory_scope(curr, bufs.scope_ctx)
        ):
            bufs.factory_names.add(sib_name)
        if bufs.fn_return_refs is not None and isinstance(
            curr, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            ret_loads, ret_calls = _extract_fn_returned_closure_refs(
                curr, bufs.scope_ctx
            )
            if ret_loads or ret_calls:
                entry = bufs.fn_return_refs.setdefault(sib_name, (set(), set()))
                entry[0].update(ret_loads)
                entry[1].update(ret_calls)
        elif (
            bufs.fn_return_refs is not None
            and isinstance(curr, ast.ClassDef)
            and free_r
        ):
            entry = bufs.fn_return_refs.setdefault(sib_name, (set(), set()))
            entry[0].update(free_r)
        if isinstance(curr, ast.ClassDef):
            cls_hdr_exprs: List[ast.AST] = [
                *curr.bases,
                *(kw.value for kw in curr.keywords if kw.value is not None),
                *curr.decorator_list,
            ]
            _record_class_expr_closures(
                sib_name, cls_hdr_exprs, bufs, is_enclosing_cls=False
            )
    carrier_targets = set(outer_carriers) | {
        d_name
        for d_name in _extract_decorator_carrier_targets(curr)
        if d_name not in state.fn_globals
    }
    bufs.sibling_closures.append((sib_name, free_r, nl_mut))
    _record_carrier_target_closures(carrier_targets, free_r, nl_mut, bufs)
    if span_in_hdr or frame.in_loop or _is_frame_after_span(estart, ecol, span, frame):
        state.post_reads.update(free_r)
    else:
        state.pre_reads.update(free_r)


def _handle_def_or_class_scope_node(
    curr: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef],
    span: _SpanBounds,
    frame: _StackFrame,
    bufs: _CellTraversalBuffers,
    stack: List[_StackFrame],
    *,
    is_direct_span: bool,
) -> None:
    """Processes nested def/async-def/class statements and schedules class bodies/headers."""
    state = bufs.state
    estart, ecol = _node_earliest_start_pos(curr)
    hdr_nodes = [
        *iter_nested_scope_header_nodes(curr),
        *getattr(curr, "type_params", ()),
    ]
    span_in_hdr = any(
        _is_node_inside_span(hdr, span) or _strictly_encloses_span(hdr, span)
        for hdr in hdr_nodes
    )
    enclosing_cls = (
        isinstance(curr, ast.ClassDef)
        and not span_in_hdr
        and _strictly_encloses_span(curr, span)
    )
    enclosing_cls_exec_during_creation = False
    if enclosing_cls and isinstance(curr, ast.ClassDef) and not is_direct_span:
        enclosing_cls_exec_during_creation = bool(
            curr.decorator_list or curr.bases or curr.keywords
        ) or any(
            not (
                isinstance(s, ast.Pass)
                or (
                    isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and not list(iter_nested_scope_header_nodes(s))
                    and not getattr(s, "type_params", ())
                )
                or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
            )
            for s in curr.body
        )
    if span_in_hdr or (enclosing_cls and (is_direct_span or enclosing_cls_exec_during_creation)):
        if _can_bind_in_fn_scope(curr.name, frame.active_nonlocals, state.fn_globals):
            state.post_mutated.add(curr.name)
            if frame.in_loop:
                state.loop_mutated.add(curr.name)
    else:
        _record_binding_at_pos((curr.name,), estart, ecol, span, frame, state)
    if enclosing_cls and isinstance(curr, ast.ClassDef):
        _record_enclosing_class_closures(curr, span, bufs)
    elif not enclosing_cls:
        _record_non_enclosing_def_or_class_closures(
            curr,
            span_in_hdr=span_in_hdr,
            estart=estart,
            ecol=ecol,
            span=span,
            frame=frame,
            bufs=bufs,
        )
    if isinstance(curr, ast.ClassDef):
        cls_nonlocals = _extract_direct_nonlocals(curr)
        if (
            enclosing_cls
            or cls_nonlocals
            or not _is_frame_after_span(estart, ecol, span, frame)
        ):
            _push_seq(
                stack,
                curr.body,
                frame.is_branched,
                frame.in_loop,
                cls_nonlocals,
                force_after_span=frame.force_after_span,
            )
        if enclosing_cls and state.suppress_aliases is not None:
            for hdr in reversed(hdr_nodes):
                stack.append(
                    _StackFrame(
                        curr,
                        frame.is_branched,
                        frame.in_loop,
                        frame.active_nonlocals,
                        force_after_span=frame.force_after_span,
                        advance_suppress_header=(hdr, frozenset(), frozenset(), True),
                    )
                )
    _push_seq(
        stack,
        hdr_nodes,
        frame.is_branched,
        frame.in_loop,
        frame.active_nonlocals,
        force_after_span=frame.force_after_span,
    )


def _collect_comprehension_carrier_edges(
    curr: Union[ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp],
    frame: _StackFrame,
    bufs: _CellTraversalBuffers,
) -> None:
    """Extracts comprehension target/iter, NamedExpr, and Call carrier closure edges."""
    comp_target_closures: Dict[str, Tuple[Set[str], Set[str]]] = {}
    comp_target_loads: Dict[str, Set[str]] = {}
    comp_target_calls: Dict[str, Set[str]] = {}

    def _register_comp_generators(
        comp_node: Union[ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp],
        outer_excluded: frozenset[str],
    ) -> frozenset[str]:
        active_excl = set(outer_excluded)
        for gen in comp_node.generators:
            g_ctx = (
                bufs.scope_ctx.with_extra_shadowed(frozenset(active_excl))
                if bufs.scope_ctx is not None and active_excl
                else bufs.scope_ctx
            )
            # Record mutated comprehension targets (e.g. [box[0] for box[0] in [cb]])
            _record_carrier_closures_and_aliases(
                gen,
                frame,
                bufs.sibling_closures,
                bufs.alias_edges,
                g_ctx,
                bufs.call_edges,
                excluded_names=frozenset(active_excl),
                fn_globals=bufs.state.fn_globals,
                helper_param_carriers=bufs.helper_param_carriers,
            )
            g_calls: Set[str] = set()
            g_reads, g_muts, g_loads = _extract_carrier_value_closure_and_load_info(
                (gen.iter,), g_ctx, called_names_out=g_calls
            )
            eff_reads = set(g_reads) - active_excl
            eff_muts = set(g_muts)
            eff_loads = set(g_loads) - active_excl
            eff_calls = set(g_calls) - active_excl
            for ref in (g_loads | g_calls | g_reads) & active_excl:
                if ref in comp_target_closures:
                    eff_reads.update(comp_target_closures[ref][0])
                    eff_muts.update(comp_target_closures[ref][1])
                eff_loads.update(comp_target_loads.get(ref, ()))
                eff_calls.update(comp_target_calls.get(ref, ()))
            gen_bound = _extract_target_bound_names(gen.target)
            for t_name in gen_bound:
                if eff_reads or eff_muts:
                    r_set, m_set = comp_target_closures.setdefault(t_name, (set(), set()))
                    r_set.update(eff_reads)
                    m_set.update(eff_muts)
                if eff_loads:
                    comp_target_loads.setdefault(t_name, set()).update(eff_loads)
                if eff_calls:
                    comp_target_calls.setdefault(t_name, set()).update(eff_calls)
            active_excl.update(gen_bound)
        return frozenset(active_excl)

    init_exprs, _ = _iter_comprehension_body_exprs_and_targets(curr)
    base_targets = _register_comp_generators(curr, frozenset())
    comp_sub_stack: List[Tuple[ast.AST, frozenset[str]]] = [
        (expr, base_targets) for expr in init_exprs
    ]
    comp_carriers: List[Tuple[ast.AST, frozenset[str]]] = []
    comp_lambdas: List[Tuple[ast.Lambda, frozenset[str]]] = []
    while comp_sub_stack:
        sub, active_targets = comp_sub_stack.pop()
        if isinstance(sub, (ast.NamedExpr, ast.Call)):
            comp_carriers.append((sub, active_targets))
        elif isinstance(sub, ast.Lambda):
            comp_lambdas.append((sub, active_targets))
        if isinstance(sub, _COMPREHENSION_TYPES):
            sub_exprs, _ = _iter_comprehension_body_exprs_and_targets(sub)
            if sub.generators:
                comp_sub_stack.append((sub.generators[0].iter, active_targets))
            next_targets = _register_comp_generators(sub, active_targets)
            comp_sub_stack.extend((expr, next_targets) for expr in sub_exprs)
            continue
        comp_sub_stack.extend(
            (hdr, active_targets)
            for hdr in (
                iter_nested_scope_header_nodes(sub)
                if isinstance(
                    sub,
                    (
                        ast.FunctionDef,
                        ast.AsyncFunctionDef,
                        ast.ClassDef,
                        ast.Lambda,
                    ),
                )
                else ast.iter_child_nodes(sub)
            )
        )

    def _emit_resolved_comp_targets(
        eff_targets: Iterable[str],
        matched_refs: AbstractSet[str],
        *,
        is_mut: bool,
    ) -> None:
        if not matched_refs:
            return
        resolved_reads: Set[str] = set()
        resolved_muts: Set[str] = set()
        resolved_loads: Set[str] = set()
        resolved_calls: Set[str] = set()
        for ref in matched_refs:
            if ref in comp_target_closures:
                resolved_reads.update(comp_target_closures[ref][0])
                resolved_muts.update(comp_target_closures[ref][1])
            resolved_loads.update(comp_target_loads.get(ref, ()))
            resolved_calls.update(comp_target_calls.get(ref, ()))
        for t_name in eff_targets:
            if resolved_reads or resolved_muts:
                bufs.sibling_closures.append(
                    (t_name, set(resolved_reads), set(resolved_muts))
                )
            edge_srcs = set(resolved_loads)
            if is_mut and (resolved_reads or resolved_muts):
                edge_srcs.add(t_name)
            if edge_srcs:
                bufs.alias_edges.append(
                    _CarrierEdge(t_name, frozenset(edge_srcs), is_mutation=is_mut)
                )
            if resolved_calls:
                bufs.call_edges.append(
                    _CarrierEdge(t_name, frozenset(resolved_calls), is_mutation=is_mut)
                )

    for c_node, c_excluded in comp_carriers:
        c_ctx = (
            bufs.scope_ctx.with_extra_shadowed(c_excluded)
            if bufs.scope_ctx is not None
            else None
        )
        _record_carrier_closures_and_aliases(
            c_node,
            frame,
            bufs.sibling_closures,
            bufs.alias_edges,
            c_ctx,
            bufs.call_edges,
            excluded_names=c_excluded,
            fn_globals=bufs.state.fn_globals,
            helper_param_carriers=bufs.helper_param_carriers,
        )
        if isinstance(c_node, ast.Call):
            _record_helper_call_summary(
                c_node,
                bufs,
                scope_ctx=c_ctx,
                excluded_names=c_excluded,
                comp_target_closures=comp_target_closures,
                comp_target_loads=comp_target_loads,
                comp_target_calls=comp_target_calls,
            )
        if not c_excluded:
            continue
        for is_reb, c_targets, c_values in _iter_carrier_target_entries(
            c_node, scope_ctx=c_ctx
        ):
            eff_targets = {
                t
                for t in c_targets
                if t not in c_excluded and t not in bufs.state.fn_globals
            }
            if not eff_targets:
                continue
            c_calls: Set[str] = set()
            c_reads, _, c_loads = _extract_carrier_value_closure_and_load_info(
                c_values, c_ctx, called_names_out=c_calls
            )
            _emit_resolved_comp_targets(
                eff_targets, (c_loads | c_calls | c_reads) & c_excluded, is_mut=not is_reb
            )
    for lam_node, l_excluded in comp_lambdas:
        l_ctx = (
            bufs.scope_ctx.with_extra_shadowed(l_excluded)
            if bufs.scope_ctx is not None
            else None
        )
        lam_info = _extract_fn_outer_carrier_info(
            lam_node, bufs.state.fn_globals, l_ctx
        )
        if not lam_info.direct_targets and not lam_info.alias_edges:
            continue
        lam_free = (
            _extract_expr_scope_free_reads(lam_node, include_header=False)
            if lam_info.direct_targets
            else set()
        )
        _record_lambda_direct_carrier_targets(
            lam_node,
            lam_info,
            bufs.sibling_closures,
            bufs.alias_edges,
            excluded_names=l_excluded,
            fn_globals=bufs.state.fn_globals,
            precomputed_free=lam_free,
        )
        if not l_excluded:
            continue
        if lam_info.direct_targets:
            eff_direct = {
                dt
                for dt in lam_info.direct_targets
                if dt not in l_excluded and dt not in bufs.state.fn_globals
            }
            if eff_direct:
                _emit_resolved_comp_targets(
                    eff_direct, lam_free & l_excluded, is_mut=True
                )
        for edge in lam_info.alias_edges:
            if edge.target in l_excluded or edge.target in bufs.state.fn_globals:
                continue
            _emit_resolved_comp_targets(
                (edge.target,), edge.sources & l_excluded, is_mut=edge.is_mutation
            )


def _record_lambda_direct_carrier_targets(
    lam_node: ast.Lambda,
    lam_info: _FnOuterCarrierInfo,
    sibling_closures: List[Tuple[Optional[str], Set[str], Set[str]]],
    alias_edges: List[_CarrierEdge],
    *,
    excluded_names: AbstractSet[str] = frozenset(),
    fn_globals: AbstractSet[str] = frozenset(),
    precomputed_free: Optional[Set[str]] = None,
) -> None:
    """Propagates outer-carrier direct_targets and alias_edges discovered inside a lambda body."""
    if lam_info.alias_edges:
        for edge in lam_info.alias_edges:
            if edge.target in excluded_names or edge.target in fn_globals:
                continue
            eff_srcs = edge.sources - excluded_names
            if eff_srcs:
                alias_edges.append(
                    _CarrierEdge(
                        edge.target, frozenset(eff_srcs), is_mutation=edge.is_mutation
                    )
                )
    if not lam_info.direct_targets:
        return
    lam_free = (
        precomputed_free
        if precomputed_free is not None
        else _extract_expr_scope_free_reads(lam_node, include_header=False)
    )
    eff_free = lam_free - excluded_names
    if not eff_free:
        return
    for dt in lam_info.direct_targets:
        if dt in excluded_names or dt in fn_globals:
            continue
        sibling_closures.append((dt, set(eff_free), set()))
        alias_edges.append(_CarrierEdge(dt, frozenset((dt,)), is_mutation=True))


def _handle_nested_scope_node(
    curr: ast.AST,
    c_line: Optional[int],
    c_col: Optional[int],
    span: _SpanBounds,
    frame: _StackFrame,
    bufs: _CellTraversalBuffers,
    stack: List[_StackFrame],
    *,
    is_direct_span: bool = True,
) -> bool:
    """Processes nested function, class, lambda, or comprehension scopes during cell analysis."""
    if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        _handle_def_or_class_scope_node(
            curr, span, frame, bufs, stack, is_direct_span=is_direct_span
        )
        return True

    if isinstance(curr, ast.Lambda):
        hdr_nodes = list(iter_nested_scope_header_nodes(curr))
        span_in_hdr = any(
            _node_contains_or_encloses_span(h, span) for h in hdr_nodes
        )
        free_r = _extract_expr_scope_free_reads(curr, include_header=False)
        bufs.sibling_closures.append((None, free_r, set()))
        if bufs.alias_edges is not None:
            lam_info = _extract_fn_outer_carrier_info(
                curr, bufs.state.fn_globals, bufs.scope_ctx
            )
            _record_lambda_direct_carrier_targets(
                curr,
                lam_info,
                bufs.sibling_closures,
                bufs.alias_edges,
                fn_globals=bufs.state.fn_globals,
                precomputed_free=free_r,
            )
        if span_in_hdr or frame.in_loop or _is_frame_after_span(c_line, c_col, span, frame):
            bufs.state.post_reads.update(free_r)
        else:
            bufs.state.pre_reads.update(free_r)
        _push_seq(
            stack,
            hdr_nodes,
            frame.is_branched,
            frame.in_loop,
            frame.active_nonlocals,
            force_after_span=frame.force_after_span,
        )
        return True

    if isinstance(curr, _COMPREHENSION_TYPES):
        first_iter = curr.generators[0].iter if curr.generators else None
        span_in_hdr = (
            first_iter is not None
            and _node_contains_or_encloses_span(first_iter, span)
        )
        body_frame = (
            frame._replace(is_branched=True, force_after_span=True)
            if span_in_hdr
            else frame._replace(is_branched=True)
        )
        body_w = _extract_comprehension_body_walrus_names(curr)
        if body_w:
            _record_binding_at_pos(
                body_w,
                c_line,
                c_col,
                span,
                body_frame,
                bufs.state,
            )
        c_reads, c_muts = _extract_comprehension_deferred_closure_info(
            curr, bufs.scope_ctx
        )
        if c_reads or c_muts:
            bufs.sibling_closures.append((None, c_reads, c_muts))
        if bufs.alias_edges is not None:
            _collect_comprehension_carrier_edges(curr, frame, bufs)
        comp_free_r = _extract_expr_scope_free_reads(curr, include_header=False)
        if span_in_hdr or frame.in_loop or _is_frame_after_span(c_line, c_col, span, frame):
            bufs.state.post_reads.update(comp_free_r)
        else:
            bufs.state.pre_reads.update(comp_free_r)
        _push_seq(
            stack,
            [first_iter] if first_iter is not None else (),
            frame.is_branched,
            frame.in_loop,
            frame.active_nonlocals,
            force_after_span=frame.force_after_span,
        )
        return True

    if is_type_alias_node(curr):
        ta_name = _extract_type_alias_name(curr)
        if ta_name is not None:
            _record_binding_at_pos((ta_name,), c_line, c_col, span, frame, bufs.state)
        ta_reads = _extract_type_alias_free_reads(curr, include_own_name=True)
        sib_ta = (
            ta_name
            if ta_name is not None
            and _can_bind_in_fn_scope(ta_name, frame.active_nonlocals, bufs.state.fn_globals)
            else None
        )
        if ta_reads:
            bufs.sibling_closures.append((sib_ta, set(ta_reads), set()))
            if frame.in_loop or _is_frame_after_span(c_line, c_col, span, frame):
                bufs.state.post_reads.update(ta_reads)
            else:
                bufs.state.pre_reads.update(ta_reads)
        return True

    return False


def _record_carrier_closures_and_aliases(
    curr: ast.AST,
    frame: _StackFrame,
    sibling_closures: List[Tuple[Optional[str], Set[str], Set[str]]],
    alias_edges: List[_CarrierEdge],
    scope_ctx: Optional[_FnScopeContext] = None,
    call_edges: Optional[List[_CarrierEdge]] = None,
    *,
    excluded_names: AbstractSet[str] = frozenset(),
    fn_globals: AbstractSet[str] = frozenset(),
    helper_param_carriers: Optional[Dict[str, List[_FnOuterCarrierInfo]]] = None,
) -> None:
    """Extracts inline closures and variable-rebinding alias edges from curr."""
    for is_rebound, c_targets, c_values in _iter_carrier_target_entries(
        curr, scope_ctx=scope_ctx
    ):
        valid_targets = [
            t
            for t in c_targets
            if t not in excluded_names
            and (
                _can_bind_in_fn_scope(t, frame.active_nonlocals, fn_globals)
                if is_rebound
                else t not in fn_globals
            )
        ]
        if not valid_targets:
            continue
        if helper_param_carriers is not None:
            lam_nodes: List[ast.Lambda] = []
            for val in c_values:
                if isinstance(val, ast.Lambda):
                    lam_nodes.append(val)
                elif isinstance(val, (ast.Tuple, ast.List, ast.Set)):
                    lam_nodes.extend(e for e in val.elts if isinstance(e, ast.Lambda))
                elif isinstance(val, ast.Dict):
                    lam_nodes.extend(v for v in val.values if isinstance(v, ast.Lambda))
            for lam_node in lam_nodes:
                lam_info = _extract_fn_outer_carrier_info(
                    lam_node, fn_globals, scope_ctx
                )
                _record_lambda_direct_carrier_targets(
                    lam_node,
                    lam_info,
                    sibling_closures,
                    alias_edges,
                    excluded_names=excluded_names,
                    fn_globals=fn_globals,
                )
                if lam_info.param_target_edges:
                    for t_name in valid_targets:
                        helper_param_carriers.setdefault(t_name, []).append(lam_info)
        c_calls: Set[str] = set()
        c_reads, c_muts, c_loads = _extract_carrier_value_closure_and_load_info(
            c_values, scope_ctx, called_names_out=c_calls
        )
        if excluded_names:
            c_reads -= set(excluded_names)
            c_loads -= set(excluded_names)
            c_calls -= set(excluded_names)
        is_mut = not is_rebound
        for t_name in valid_targets:
            if c_reads or c_muts:
                sibling_closures.append((t_name, set(c_reads), set(c_muts)))
            edge_srcs = set(c_loads)
            if is_mut and (c_reads or c_muts):
                edge_srcs.add(t_name)
            if edge_srcs:
                alias_edges.append(
                    _CarrierEdge(t_name, frozenset(edge_srcs), is_mutation=is_mut)
                )
            if c_calls and call_edges is not None:
                call_edges.append(
                    _CarrierEdge(t_name, frozenset(c_calls), is_mutation=is_mut)
                )


def _record_simple_node_bindings_and_reads(
    curr: ast.AST,
    c_line: Optional[int],
    c_col: Optional[int],
    span: _SpanBounds,
    frame: _StackFrame,
    state: _CellBindingState,
    *,
    unconditional_post_del: bool = False,
) -> None:
    """Records bindings, deletions, and post-span reads for leaf/simple AST nodes."""
    if isinstance(curr, ast.AugAssign) and isinstance(curr.target, ast.Name):
        if (
            frame.in_loop
            or _is_frame_after_span(c_line, c_col, span, frame)
            or (
                curr.value is not None
                and _node_contains_or_encloses_span(curr.value, span)
            )
        ):
            state.post_reads.add(curr.target.id)
        else:
            state.pre_reads.add(curr.target.id)

    if isinstance(curr, ast.Name):
        if isinstance(curr.ctx, ast.Store):
            _record_binding_at_pos((curr.id,), c_line, c_col, span, frame, state)
        elif isinstance(curr.ctx, ast.Del):
            _record_deletion_at_pos(
                curr.id,
                c_line,
                c_col,
                span,
                frame,
                state,
                unconditional_post_del=unconditional_post_del,
            )
        elif isinstance(curr.ctx, ast.Load):
            if frame.in_loop or _is_frame_after_span(c_line, c_col, span, frame):
                state.post_reads.add(curr.id)
            else:
                state.pre_reads.add(curr.id)
    elif isinstance(curr, (ast.Import, ast.ImportFrom)):
        imp_names: Set[str] = set()
        _record_import_names(curr, imp_names)
        _record_binding_at_pos(imp_names, c_line, c_col, span, frame, state)
    else:
        bound_name = _extract_type_alias_or_pattern_name(curr)
        if bound_name is not None:
            _record_binding_at_pos((bound_name,), c_line, c_col, span, frame, state)


class _HelperCallArgSummary(NamedTuple):
    """Cached summary of one call site's arguments for local helper param-to-carrier propagation."""

    callee_names: Tuple[str, ...]
    pos_args: Tuple[Tuple[frozenset[str], frozenset[str], frozenset[str], bool], ...]
    kw_args: Tuple[Tuple[Optional[str], frozenset[str], frozenset[str], frozenset[str]], ...]


class _StmtCellDelta(NamedTuple):
    """Cached cell-binding and closure delta for a statement disjoint from the unit span."""

    pre_bound: frozenset[str]
    pre_mutated: frozenset[str]
    post_mutated: frozenset[str]
    post_reads: frozenset[str]
    loop_mutated: frozenset[str]
    sibling_closures: Tuple[Tuple[Optional[str], frozenset[str], frozenset[str]], ...]
    concurrent_sib_offsets: Tuple[int, ...]
    alias_edges: Tuple[_CarrierEdge, ...]
    call_edges: Tuple[_CarrierEdge, ...]
    factory_names: frozenset[str]
    fn_return_refs: Tuple[Tuple[str, frozenset[str], frozenset[str]], ...]
    sibling_nl_deletions: frozenset[str]
    heuristic_ctx_managers: Tuple[str, ...] = ()
    wildcard_ctx_managers: Tuple[Tuple[str, str], ...] = ()
    pre_reads: frozenset[str] = frozenset()
    helper_param_carriers: Tuple[Tuple[str, _FnOuterCarrierInfo], ...] = ()
    helper_call_summaries: Tuple[_HelperCallArgSummary, ...] = ()


class _CellTraversalBuffers(NamedTuple):
    """Mutable accumulators populated while traversing function AST frames."""

    state: _CellBindingState
    sibling_closures: List[Tuple[Optional[str], Set[str], Set[str]]]
    concurrent_sib_indices: Set[int]
    alias_edges: List[_CarrierEdge]
    call_edges: List[_CarrierEdge]
    factory_names: Set[str]
    fn_return_refs: Dict[str, Tuple[Set[str], Set[str]]]
    sibling_nl_deletions: Set[str]
    scope_ctx: _FnScopeContext
    class_body_sib_indices: Set[int]
    class_body_alias_edge_indices: Set[int]
    unit_mutations: AbstractSet[str] = frozenset()
    helper_param_carriers: Optional[Dict[str, List[_FnOuterCarrierInfo]]] = None
    helper_call_summaries: Optional[List[_HelperCallArgSummary]] = None


def _make_empty_traversal_buffers(
    fn_globals: AbstractSet[str],
    scope_ctx: _FnScopeContext,
    pre_bound: Optional[Set[str]] = None,
    unit_mutations: AbstractSet[str] = frozenset(),
    initial_suppress_aliases: Optional[Union[_SuppressProvenance, AbstractSet[str]]] = None,
    *,
    strict_with_suppression: bool = False,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
    seed_pre_mutated: bool = True,
) -> _CellTraversalBuffers:
    """Creates fresh mutable traversal buffers for enclosing function cell analysis."""
    bound_set: Set[str] = set(pre_bound) if pre_bound is not None else set()
    return _CellTraversalBuffers(
        state=_CellBindingState(
            pre_bound=bound_set,
            pre_mutated=set(bound_set) if seed_pre_mutated else set(),
            post_mutated=set(),
            post_reads=set(),
            loop_mutated=set(),
            pre_unbound=set(),
            fn_globals=fn_globals,
            suppress_aliases=_coerce_suppress_provenance(initial_suppress_aliases),
            strict_with_suppression=strict_with_suppression,
            extra_non_suppressing_ctx_managers=frozenset(extra_non_suppressing_ctx_managers),
        ),
        sibling_closures=[],
        concurrent_sib_indices=set(),
        alias_edges=[],
        call_edges=[],
        factory_names=set(),
        fn_return_refs={},
        sibling_nl_deletions=set(),
        scope_ctx=scope_ctx,
        class_body_sib_indices=set(),
        class_body_alias_edge_indices=set(),
        unit_mutations=unit_mutations,
        helper_param_carriers={},
        helper_call_summaries=[],
    )


def _apply_stmt_cell_delta(
    bufs: _CellTraversalBuffers,
    delta: _StmtCellDelta,
    *,
    is_branched: bool = False,
    in_loop: bool = False,
) -> None:
    """Applies a cached disjoint statement cell delta to traversal buffers."""
    if not is_branched:
        bufs.state.pre_bound.update(delta.pre_bound)
        bufs.state.pre_unbound.difference_update(delta.pre_bound)
    bufs.state.pre_mutated.update(delta.pre_mutated)
    bufs.state.post_mutated.update(delta.post_mutated)
    bufs.state.post_reads.update(delta.post_reads)
    bufs.state.loop_mutated.update(delta.loop_mutated)
    if in_loop:
        bufs.state.loop_mutated.update(delta.pre_mutated)
        bufs.state.loop_mutated.update(delta.post_mutated)
        bufs.state.post_reads.update(delta.pre_reads)
    else:
        bufs.state.pre_reads.update(delta.pre_reads)
    base_sib_len = len(bufs.sibling_closures)
    for name, reads, muts in delta.sibling_closures:
        bufs.sibling_closures.append((name, set(reads), set(muts)))
    if in_loop:
        bufs.concurrent_sib_indices.update(range(base_sib_len, len(bufs.sibling_closures)))
    else:
        for rel_idx in delta.concurrent_sib_offsets:
            bufs.concurrent_sib_indices.add(base_sib_len + rel_idx)
    bufs.alias_edges.extend(delta.alias_edges)
    bufs.call_edges.extend(delta.call_edges)
    bufs.factory_names.update(delta.factory_names)
    for fn_name, ret_loads, ret_calls in delta.fn_return_refs:
        entry = bufs.fn_return_refs.setdefault(fn_name, (set(), set()))
        entry[0].update(ret_loads)
        entry[1].update(ret_calls)
    bufs.sibling_nl_deletions.update(delta.sibling_nl_deletions)
    if bufs.helper_param_carriers is not None:
        for h_name, h_info in delta.helper_param_carriers:
            bufs.helper_param_carriers.setdefault(h_name, []).append(h_info)
    if delta.helper_call_summaries and bufs.helper_call_summaries is not None:
        bufs.helper_call_summaries.extend(delta.helper_call_summaries)


def _get_stmt_with_summary(
    stmt: ast.stmt,
) -> Tuple[bool, frozenset[str]]:
    """Returns session-cached (has_with, stmt_name_ids) for a statement node."""
    def _compute() -> Tuple[bool, frozenset[str]]:
        has_w = False
        name_ids: Set[str] = set()
        for node in ast.walk(stmt):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                has_w = True
            elif isinstance(node, ast.Name):
                name_ids.add(node.id)
        return (
            has_w,
            frozenset(name_ids) if has_w else frozenset(),
        )

    return _get_or_compute_scope_cached(
        _SessionBucket.STMT_WITH_SUMMARY,
        stmt,
        _compute,
    )


def _try_apply_cached_stmt_delta(
    stmt: ast.stmt,
    span: _SpanBounds,
    bufs: _CellTraversalBuffers,
    stmt_delta_owner: Optional[ast.AST] = None,
    *,
    stmt_delta_aux_nodes: Tuple[ast.AST, ...] = (),
    is_branched: bool = False,
    in_loop: bool = False,
) -> bool:
    """Computes or applies a session-cached _StmtCellDelta for a disjoint statement."""
    estart, ecol = _node_earliest_start_pos(stmt)
    c_end = getattr(stmt, "end_lineno", None)
    c_end_col = getattr(stmt, "end_col_offset", None)
    if not (isinstance(estart, int) and estart > 0 and isinstance(c_end, int)):
        return False
    is_before = c_end < span.start or (
        c_end == span.start
        and span.start_col is not None
        and isinstance(c_end_col, int)
        and c_end_col <= span.start_col
    )
    is_after = estart > span.end or (
        estart == span.end
        and span.end_col is not None
        and isinstance(ecol, int)
        and ecol >= span.end_col
    )
    if not (is_before or is_after):
        return False
    pre_prov = _coerce_suppress_provenance(bufs.state.suppress_aliases)
    sup_key = pre_prov.as_cache_key_tuple() if pre_prov else ()
    strict_w = bool(bufs.state.strict_with_suppression)
    extra_non_sup = frozenset(bufs.state.extra_non_suppressing_ctx_managers)
    has_with = False
    stmt_name_ids: frozenset[str] = frozenset()
    if is_before:
        has_with, stmt_name_ids = _get_stmt_with_summary(stmt)
    init_pre_bound: frozenset[str] = (
        frozenset(bufs.state.pre_bound & stmt_name_ids)
        if has_with and bufs.state.pre_bound
        else frozenset()
    )
    cache_owner = stmt_delta_owner if isinstance(stmt_delta_owner, ast.AST) else stmt
    delta_params: Tuple[Any, ...] = (
        (stmt, is_before, sup_key, strict_w, init_pre_bound, extra_non_sup)
        if has_with
        else (stmt, is_before)
    )
    cache_key = _make_trusted_scope_cache_key(
        owner=cache_owner,
        kind="stmt_delta",
        params=delta_params,
        aux_ast_nodes=stmt_delta_aux_nodes,
    )

    def _compute_delta() -> Optional[_StmtCellDelta]:
        if _extract_shallow_deleted_names(stmt):
            return None
        dummy_span = _SpanBounds(c_end + 1, c_end + 1) if is_before else _SpanBounds(0, 0)
        sub_bufs = _make_empty_traversal_buffers(
            bufs.state.fn_globals,
            bufs.scope_ctx,
            pre_bound=set(init_pre_bound) if init_pre_bound else None,
            initial_suppress_aliases=pre_prov,
            strict_with_suppression=strict_w,
            extra_non_suppressing_ctx_managers=extra_non_sup,
            seed_pre_mutated=False,
        )
        with collect_heuristic_ctx_managers(isolate=is_branched) as stmt_heuristics, collect_wildcard_ctx_managers(isolate=not is_before) as stmt_wildcards:
            _traverse_fn_cell_frames(
                [_StackFrame(stmt, False, False, None)],
                dummy_span,
                sub_bufs,
            )
        delta_pre_mutated = frozenset(sub_bufs.state.pre_mutated)
        delta_pre_bound = frozenset(
            (sub_bufs.state.pre_bound - init_pre_bound)
            | (sub_bufs.state.pre_bound & delta_pre_mutated)
        )
        return _StmtCellDelta(
            pre_bound=delta_pre_bound,
            pre_mutated=delta_pre_mutated,
            post_mutated=frozenset(sub_bufs.state.post_mutated),
            post_reads=frozenset(sub_bufs.state.post_reads),
            loop_mutated=frozenset(sub_bufs.state.loop_mutated),
            sibling_closures=tuple(
                (name, frozenset(reads), frozenset(muts))
                for name, reads, muts in sub_bufs.sibling_closures
            ),
            concurrent_sib_offsets=tuple(sorted(sub_bufs.concurrent_sib_indices)),
            alias_edges=tuple(sub_bufs.alias_edges),
            call_edges=tuple(sub_bufs.call_edges),
            factory_names=frozenset(sub_bufs.factory_names),
            fn_return_refs=tuple(
                (fn_name, frozenset(r_loads), frozenset(r_calls))
                for fn_name, (
                    r_loads,
                    r_calls,
                ) in sub_bufs.fn_return_refs.items()
            ),
            sibling_nl_deletions=frozenset(sub_bufs.sibling_nl_deletions),
            heuristic_ctx_managers=tuple(sorted(stmt_heuristics)),
            wildcard_ctx_managers=tuple(sorted(stmt_wildcards)),
            pre_reads=frozenset(sub_bufs.state.pre_reads),
            helper_param_carriers=tuple(
                (h_name, h_info)
                for h_name, h_infos in (sub_bufs.helper_param_carriers or {}).items()
                for h_info in h_infos
            ),
            helper_call_summaries=tuple(sub_bufs.helper_call_summaries or ()),
        )

    delta, was_hit = _get_or_compute_scope_cached_with_hit(
        _SessionBucket.STMT_DELTAS,
        cache_key,
        _compute_delta,
    )
    if delta is None:
        return False
    if was_hit:
        if not is_branched and not strict_w and delta.heuristic_ctx_managers:
            for mgr_name in delta.heuristic_ctx_managers:
                record_heuristic_non_suppressing_ctx_manager(mgr_name)
        if is_before and delta.wildcard_ctx_managers:
            for wc_pat, mgr_name in delta.wildcard_ctx_managers:
                record_wildcard_ctx_manager_match(wc_pat, mgr_name)
    if is_before and bufs.state.suppress_aliases is not None:
        _advance_suppress_aliases_for_stmt(
            bufs,
            stmt,
            is_branched=is_branched,
        )
    _apply_stmt_cell_delta(bufs, delta, is_branched=is_branched, in_loop=in_loop)
    return True


def _handle_enclosed_fn_frame(
    curr: ast.AST,
    c_line: Optional[int],
    c_col: Optional[int],
    span: _SpanBounds,
    frame: _StackFrame,
    state: _CellBindingState,
    stack: List[_StackFrame],
) -> Optional[bool]:
    """Handles a stack frame when curr is the target enclosed_fn; returns multi-invoked flag."""
    if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef)):
        estart, ecol = _node_earliest_start_pos(curr)
        _record_binding_at_pos((curr.name,), estart, ecol, span, frame, state)
        multi = (
            frame.in_loop
            or frame.active_nonlocals is not None
            or bool(curr.decorator_list)
            or curr.name in _extract_cached_scope_free_reads(curr)
        )
        _push_seq(
            stack,
            list(iter_nested_scope_header_nodes(curr)),
            frame.is_branched,
            frame.in_loop,
            frame.active_nonlocals,
        )
        return multi
    if isinstance(curr, ast.Lambda):
        _push_seq(
            stack,
            list(iter_nested_scope_header_nodes(curr)),
            frame.is_branched,
            frame.in_loop,
            frame.active_nonlocals,
        )
        return True
    if isinstance(curr, _COMPREHENSION_TYPES):
        body_w = _extract_comprehension_body_walrus_names(curr)
        if body_w:
            _record_binding_at_pos(
                body_w,
                c_line,
                c_col,
                span,
                frame._replace(is_branched=True, in_loop=True),
                state,
            )
        _push_seq(
            stack,
            [curr.generators[0].iter] if curr.generators else (),
            frame.is_branched,
            frame.in_loop,
            frame.active_nonlocals,
            force_after_span=frame.force_after_span,
        )
        return True
    return None


def _push_inside_span_def_headers(
    curr: ast.AST, span: _SpanBounds, frame: _StackFrame, stack: List[_StackFrame]
) -> None:
    """Pushes non-span header expressions of def/class/lambda nodes inside the unit span."""
    if isinstance(
        curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    ):
        pre_hdrs = [
            hdr
            for hdr in iter_nested_scope_header_nodes(curr)
            if not _is_node_inside_span(hdr, span)
        ]
        _push_seq(
            stack, pre_hdrs, frame.is_branched, frame.in_loop, frame.active_nonlocals
        )


def _node_triggers_enclosed_fn_multi_invoke(
    curr: ast.AST,
    enclosed_fn_name: str,
    span: _SpanBounds,
    frame: _StackFrame,
    direct_enclosed_call_funcs: Set[int],
    call_count_box: List[int],
    *,
    is_nested_scope: bool,
) -> bool:
    """Checks whether curr invokes/captures enclosed_fn_name in a multi-invocation context."""
    if is_nested_scope:
        if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return not (
                isinstance(curr, ast.ClassDef) and _strictly_encloses_span(curr, span)
            ) and enclosed_fn_name in _extract_cached_scope_free_reads(curr)
        if isinstance(curr, (ast.Lambda, *_COMPREHENSION_TYPES)):
            return enclosed_fn_name in _extract_expr_scope_free_reads(
                curr, include_header=False
            )
        return False
    if isinstance(curr, ast.Call):
        if isinstance(curr.func, ast.Name) and curr.func.id == enclosed_fn_name:
            direct_enclosed_call_funcs.add(id(curr.func))
            call_count_box[0] += 1
            return frame.in_loop or call_count_box[0] >= 2
        return False
    return (
        isinstance(curr, ast.Name)
        and isinstance(curr.ctx, ast.Load)
        and curr.id == enclosed_fn_name
        and id(curr) not in direct_enclosed_call_funcs
    )


def _push_assign_or_child_frames(
    curr: ast.AST, span: _SpanBounds, frame: _StackFrame, stack: List[_StackFrame]
) -> None:
    """Schedules assignment RHS/LHS or generic AST child frames onto the traversal stack."""
    if isinstance(curr, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        rhs_val = curr.value
        if rhs_val is not None and _node_contains_or_encloses_span(rhs_val, span):
            lhs_targets: Sequence[ast.AST] = (
                curr.targets if isinstance(curr, ast.Assign) else (curr.target,)
            )
            target_after = not (
                isinstance(curr, ast.AugAssign) and not isinstance(curr.target, ast.Name)
            )
            _push_seq(
                stack,
                lhs_targets,
                frame.is_branched,
                frame.in_loop,
                frame.active_nonlocals,
                force_after_span=frame.force_after_span or target_after,
            )
            if isinstance(curr, ast.AnnAssign):
                _push_seq(
                    stack,
                    (curr.annotation,),
                    True,
                    frame.in_loop,
                    frame.active_nonlocals,
                    force_after_span=frame.force_after_span,
                )
            _push_seq(
                stack,
                (rhs_val,),
                frame.is_branched,
                frame.in_loop,
                frame.active_nonlocals,
                force_after_span=frame.force_after_span,
            )
            return
    if isinstance(curr, ast.AnnAssign) and curr.value is None:
        ann_children: Sequence[ast.AST] = (
            (curr.annotation,)
            if isinstance(curr.target, ast.Name)
            else (curr.target, curr.annotation)
        )
        _push_seq(
            stack,
            ann_children,
            True,
            frame.in_loop,
            frame.active_nonlocals,
            force_after_span=frame.force_after_span,
        )
        return
    child_nodes: Sequence[ast.AST] = tuple(ast.iter_child_nodes(curr))
    _push_seq(
        stack,
        child_nodes,
        frame.is_branched,
        frame.in_loop,
        frame.active_nonlocals,
        force_after_span=frame.force_after_span,
    )


def _traverse_fn_cell_frames(
    stack: List[_StackFrame],
    span: _SpanBounds,
    bufs: _CellTraversalBuffers,
    enclosed_fn: Optional[ast.AST] = None,
    stmt_delta_owner: Optional[ast.AST] = None,
    stmt_delta_aux_nodes: Tuple[ast.AST, ...] = (),
) -> bool:
    """Traverses AST frames to populate cell bindings, closures, and multi-invocation state."""
    enclosed_fn_name: Optional[str] = (
        enclosed_fn.name
        if isinstance(enclosed_fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        else None
    )
    call_count_box = [0]
    enclosed_fn_multi_invoked = False
    direct_enclosed_call_funcs: Set[int] = set()

    while stack:
        frame = stack.pop()
        if frame.post_pre_bound is not None:
            bufs.state.pre_bound.update(frame.post_pre_bound)
            bufs.state.pre_unbound.difference_update(frame.post_pre_bound)
            continue
        if frame.save_suppress_box is not None or frame.save_bound_box is not None:
            if frame.save_suppress_box is not None:
                frame.save_suppress_box[0] = bufs.state.suppress_aliases
            if frame.save_bound_box is not None:
                frame.save_bound_box[0] = (
                    set(bufs.state.pre_bound),
                    set(bufs.state.pre_unbound),
                )
            continue
        if frame.restore_suppress_box is not None or frame.restore_bound_box is not None:
            if frame.restore_suppress_box is not None:
                bufs.state.suppress_aliases = frame.restore_suppress_box[0]
            if frame.restore_bound_box is not None:
                saved_bounds = frame.restore_bound_box[0]
                if saved_bounds is not None:
                    bufs.state.pre_bound = set(saved_bounds[0])
                    bufs.state.pre_unbound = set(saved_bounds[1])
            continue
        if frame.advance_suppress_header is not None:
            if bufs.state.suppress_aliases is not None:
                hdr_expr, pre_clear, post_clear, hdr_allow_pos = (
                    frame.advance_suppress_header
                )
                pre_h = _coerce_suppress_provenance(bufs.state.suppress_aliases)
                upd_h = pre_h
                rem_pre_clear: Iterable[str] = pre_clear
                if frame.match_pattern is not None and pre_clear:
                    upd_h, rem_pre_clear = _apply_match_subject_taint(
                        upd_h,
                        getattr(frame.node, "subject", None),
                        frame.match_pattern,
                        pre_clear,
                    )
                for c_name in rem_pre_clear:
                    upd_h = upd_h.clear_name(c_name)
                if hdr_expr is not None:
                    upd_h = _advance_prov_through_opt_expr(
                        hdr_expr,
                        upd_h,
                        allow_positive=hdr_allow_pos and not frame.is_branched,
                        extra_non_suppressing_ctx_managers=bufs.state.extra_non_suppressing_ctx_managers,
                    )
                for c_name in post_clear:
                    upd_h = upd_h.clear_name(c_name)
                bufs.state.suppress_aliases = _merge_branched_suppress_update(
                    pre_h,
                    upd_h,
                    is_branched=frame.is_branched or not hdr_allow_pos,
                )
            continue
        curr = frame.node
        if (
            stmt_delta_owner is not None
            and enclosed_fn is None
            and not frame.force_after_span
            and frame.active_nonlocals is None
            and isinstance(curr, ast.stmt)
            and _try_apply_cached_stmt_delta(
                curr,
                span,
                bufs,
                stmt_delta_owner,
                stmt_delta_aux_nodes=stmt_delta_aux_nodes,
                is_branched=frame.is_branched,
                in_loop=frame.in_loop,
            )
        ):
            continue

        c_line = getattr(curr, "lineno", None)
        c_col = getattr(curr, "col_offset", None)
        pre_stmt_suppress = bufs.state.suppress_aliases
        if (
            isinstance(curr, ast.stmt)
            and not _strictly_encloses_span(curr, span)
            and bufs.state.suppress_aliases is not None
            and _is_frame_before_span(c_line, c_col, span, frame)
        ):
            if _is_compound_scope_traversal_stmt(curr):
                post_stmt_sup = _compute_advanced_suppress_aliases(
                    bufs,
                    curr,
                    _coerce_suppress_provenance(pre_stmt_suppress),
                    is_branched=frame.is_branched,
                )
                stack.append(
                    _StackFrame(
                        curr,
                        frame.is_branched,
                        frame.in_loop,
                        frame.active_nonlocals,
                        force_after_span=frame.force_after_span,
                        restore_suppress_box=[post_stmt_sup],
                    )
                )
            else:
                _advance_suppress_aliases_for_stmt(
                    bufs,
                    curr,
                    is_branched=frame.is_branched,
                )

        if curr is enclosed_fn:
            enc_res = _handle_enclosed_fn_frame(
                curr, c_line, c_col, span, frame, bufs.state, stack
            )
            if enc_res is not None:
                if enc_res:
                    enclosed_fn_multi_invoked = True
                continue

        if _is_node_inside_span(curr, span):
            _push_inside_span_def_headers(curr, span, frame, stack)
            continue

        prev_sib_len = len(bufs.sibling_closures)
        eff_line, eff_col = (
            _node_earliest_start_pos(curr)
            if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            else (c_line, c_col)
        )
        is_conc_pos = (
            enclosed_fn is not None
            or frame.in_loop
            or not _is_frame_after_span(eff_line, eff_col, span, frame)
        )
        if _handle_nested_scope_node(
            curr, c_line, c_col, span, frame, bufs, stack,
            is_direct_span=enclosed_fn is None,
        ):
            if is_conc_pos:
                bufs.concurrent_sib_indices.update(
                    range(prev_sib_len, len(bufs.sibling_closures))
                )
            if (
                enclosed_fn_name is not None
                and not enclosed_fn_multi_invoked
                and _node_triggers_enclosed_fn_multi_invoke(
                    curr, enclosed_fn_name, span, frame,
                    direct_enclosed_call_funcs, call_count_box, is_nested_scope=True,
                )
            ):
                enclosed_fn_multi_invoked = True
            continue

        if (
            enclosed_fn_name is not None
            and _node_triggers_enclosed_fn_multi_invoke(
                curr, enclosed_fn_name, span, frame,
                direct_enclosed_call_funcs, call_count_box, is_nested_scope=False,
            )
        ):
            enclosed_fn_multi_invoked = True

        _record_carrier_closures_and_aliases(
            curr, frame, bufs.sibling_closures, bufs.alias_edges,
            bufs.scope_ctx, bufs.call_edges, fn_globals=bufs.state.fn_globals,
            helper_param_carriers=bufs.helper_param_carriers,
        )
        if isinstance(curr, ast.Call):
            _record_helper_call_summary(curr, bufs)
        if is_conc_pos:
            bufs.concurrent_sib_indices.update(
                range(prev_sib_len, len(bufs.sibling_closures))
            )

        if _push_compound_children(
            curr, span, frame, bufs.unit_mutations, bufs.state, stack,
            unconditional_post_del=enclosed_fn is not None,
            pre_stmt_suppress=pre_stmt_suppress,
        ):
            continue

        _record_simple_node_bindings_and_reads(
            curr, c_line, c_col, span, frame, bufs.state,
            unconditional_post_del=enclosed_fn is not None,
        )
        _push_assign_or_child_frames(curr, span, frame, stack)
    return enclosed_fn_multi_invoked


def _record_helper_call_summary(
    call_node: ast.Call,
    bufs: _CellTraversalBuffers,
    *,
    scope_ctx: Optional[_FnScopeContext] = None,
    excluded_names: AbstractSet[str] = frozenset(),
    comp_target_closures: Optional[Mapping[str, Tuple[Set[str], Set[str]]]] = None,
    comp_target_loads: Optional[Mapping[str, Set[str]]] = None,
    comp_target_calls: Optional[Mapping[str, Set[str]]] = None,
) -> None:
    """Records argument closure/load summaries for a call targeting potential helper carriers."""
    if bufs.helper_call_summaries is None or not (call_node.args or call_node.keywords):
        return
    eff_ctx = scope_ctx if scope_ctx is not None else bufs.scope_ctx
    raw_callees = _extract_receiver_root_names(call_node.func)
    eff_callees: Set[str] = set()
    for c_ref in raw_callees:
        if c_ref not in excluded_names:
            eff_callees.add(c_ref)
        else:
            if comp_target_loads:
                eff_callees.update(comp_target_loads.get(c_ref, ()))
            if comp_target_calls:
                eff_callees.update(comp_target_calls.get(c_ref, ()))
    func_expr: ast.AST = call_node.func
    while isinstance(func_expr, ast.NamedExpr):
        func_expr = func_expr.value
    if (
        isinstance(func_expr, ast.Lambda)
        and bufs.helper_param_carriers is not None
    ):
        lam_info = _extract_fn_outer_carrier_info(
            func_expr, bufs.state.fn_globals, eff_ctx
        )
        eff_edges = (
            tuple(
                edge
                for edge in lam_info.param_target_edges
                if edge[1] not in excluded_names and edge[1] not in bufs.state.fn_globals
            )
            if excluded_names
            else lam_info.param_target_edges
        )
        if eff_edges:
            synth_key = f"\x00lambda:{id(func_expr)}"
            reg_info = (
                lam_info._replace(param_target_edges=eff_edges)
                if len(eff_edges) != len(lam_info.param_target_edges)
                else lam_info
            )
            bufs.helper_param_carriers.setdefault(synth_key, []).append(reg_info)
            eff_callees.add(synth_key)
    callee_names = tuple(sorted(eff_callees))
    if not callee_names:
        return

    def _summarize_expr(
        expr: ast.AST,
    ) -> Tuple[frozenset[str], frozenset[str], frozenset[str]]:
        e_calls: Set[str] = set()
        e_r, e_m, e_l = _extract_carrier_value_closure_and_load_info(
            (expr,), eff_ctx, called_names_out=e_calls
        )
        eff_r = set(e_r) - set(excluded_names)
        eff_m = set(e_m)
        all_refs = e_l | e_calls
        eff_l = set(all_refs) - set(excluded_names)
        if excluded_names:
            for ref in (all_refs | e_r) & set(excluded_names):
                if comp_target_closures and ref in comp_target_closures:
                    eff_r.update(comp_target_closures[ref][0])
                    eff_m.update(comp_target_closures[ref][1])
                if comp_target_loads:
                    eff_l.update(comp_target_loads.get(ref, ()))
                if comp_target_calls:
                    eff_l.update(comp_target_calls.get(ref, ()))
        return frozenset(eff_r), frozenset(eff_m), frozenset(eff_l)

    pos_summaries: List[
        Tuple[frozenset[str], frozenset[str], frozenset[str], bool]
    ] = []
    for arg in call_node.args:
        is_star = isinstance(arg, ast.Starred)
        a_expr: ast.expr = arg.value if isinstance(arg, ast.Starred) else arg
        a_r, a_m, a_l = _summarize_expr(a_expr)
        pos_summaries.append((a_r, a_m, a_l, is_star))
    kw_summaries: List[
        Tuple[Optional[str], frozenset[str], frozenset[str], frozenset[str]]
    ] = []
    for kw in call_node.keywords:
        if kw.value is None:
            continue
        k_r, k_m, k_l = _summarize_expr(kw.value)
        kw_summaries.append((kw.arg, k_r, k_m, k_l))
    bufs.helper_call_summaries.append(
        _HelperCallArgSummary(
            callee_names=callee_names,
            pos_args=tuple(pos_summaries),
            kw_args=tuple(kw_summaries),
        )
    )


def _resolve_helper_param_carrier_calls(bufs: _CellTraversalBuffers) -> None:
    """Propagates closure arguments from local helper calls into outer carrier targets mutated by those helpers."""
    if not bufs.helper_param_carriers or not bufs.helper_call_summaries:
        return
    resolved: Dict[str, List[_FnOuterCarrierInfo]] = {
        name: list(infos) for name, infos in bufs.helper_param_carriers.items()
    }
    changed = True
    while changed:
        changed = False
        for edge in bufs.alias_edges:
            if not edge.target:
                continue
            for src in edge.sources:
                src_infos = resolved.get(src)
                if not src_infos:
                    continue
                dest = resolved.setdefault(edge.target, [])
                for info in src_infos:
                    if info not in dest:
                        dest.append(info)
                        changed = True
    for call_sum in bufs.helper_call_summaries:
        matched_infos: List[_FnOuterCarrierInfo] = []
        for c_name in call_sum.callee_names:
            for info in resolved.get(c_name, ()):
                if info not in matched_infos:
                    matched_infos.append(info)
        if not matched_infos:
            continue
        has_star = any(is_s for _, _, _, is_s in call_sum.pos_args) or any(
            kw_name is None for kw_name, _, _, _ in call_sum.kw_args
        )
        for info in matched_infos:
            pos_params, vararg_name, kwarg_name = info.param_signature
            param_to_targets: Dict[str, List[Tuple[str, bool]]] = {}
            for p_name, outer_tgt, is_mut in info.param_target_edges:
                param_to_targets.setdefault(p_name, []).append((outer_tgt, is_mut))
            all_targets = [
                (outer_tgt, is_mut)
                for _p, outer_tgt, is_mut in info.param_target_edges
            ]

            def _emit_arg_to_targets(
                tgt_list: Sequence[Tuple[str, bool]],
                a_reads: frozenset[str],
                a_muts: frozenset[str],
                a_loads: frozenset[str],
            ) -> None:
                for outer_tgt, is_mut in tgt_list:
                    if outer_tgt in bufs.state.fn_globals:
                        continue
                    if a_reads or a_muts:
                        bufs.sibling_closures.append(
                            (outer_tgt, set(a_reads), set(a_muts))
                        )
                        bufs.alias_edges.append(
                            _CarrierEdge(
                                outer_tgt, frozenset((outer_tgt,)), is_mutation=is_mut
                            )
                        )
                    if a_loads:
                        bufs.alias_edges.append(
                            _CarrierEdge(outer_tgt, a_loads, is_mutation=is_mut)
                        )

            if has_star:
                for a_r, a_m, a_l, _ in call_sum.pos_args:
                    _emit_arg_to_targets(all_targets, a_r, a_m, a_l)
                for _, k_r, k_m, k_l in call_sum.kw_args:
                    _emit_arg_to_targets(all_targets, k_r, k_m, k_l)
                continue
            for a_idx, (a_r, a_m, a_l, _) in enumerate(call_sum.pos_args):
                tgt_p = pos_params[a_idx] if a_idx < len(pos_params) else vararg_name
                if tgt_p is not None and tgt_p in param_to_targets:
                    _emit_arg_to_targets(param_to_targets[tgt_p], a_r, a_m, a_l)
            for kw_name, k_r, k_m, k_l in call_sum.kw_args:
                tgt_p = kw_name if (kw_name in info.kw_bindable_params) else kwarg_name
                if tgt_p is not None and tgt_p in param_to_targets:
                    _emit_arg_to_targets(param_to_targets[tgt_p], k_r, k_m, k_l)


def _analyze_enclosing_fn_cells_uncached(
    fn_node: ast.AST,
    span: _SpanBounds,
    *,
    unit_mutations: AbstractSet[str] = frozenset(),
    enclosed_fn: Optional[ast.AST] = None,
    mod_tree: Optional[ast.AST] = None,
    enclosing_scopes: Sequence[ast.AST] = (),
    use_stmt_deltas: bool = True,
    strict_with_suppression: bool = False,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> _EnclosingFnCellInfo:
    """Computes variable bindings, post-span mutations, loop mutations, and sibling closures."""
    scope_ctx = _get_fn_scope_context(fn_node, mod_tree=mod_tree, enclosing_scopes=enclosing_scopes)
    fn_globals = _extract_direct_nonlocals(fn_node, is_global=True)
    tp_names = set(_extract_node_type_param_names(fn_node)) - fn_globals
    fn_locals = set(scope_ctx.fn_locals) | tp_names
    body_local_names = (
        _extract_single_node_local_names(
            fn_node,
            include_globals=False,
            include_nonlocals=False,
            include_self_name=False,
            include_bare_annotations=True,
            ignore_stdlib_builtin_imports=False,
            include_type_params=False,
        )
        if tp_names
        else set()
    )
    pre_bound: Set[str] = set(tp_names - body_local_names)
    fn_args = getattr(fn_node, "args", None)
    if isinstance(fn_args, ast.arguments):
        pre_bound.update(_extract_arg_names(fn_args) - fn_globals)

    comp_targets: Set[str] = set()
    comp_walrus: Set[str] = set()
    if isinstance(fn_node, _COMPREHENSION_TYPES):
        span_in_gen_clause = False
        for gen in fn_node.generators:
            t_names = set(_extract_target_bound_names(gen.target)) - fn_globals
            comp_targets.update(t_names)
            if span_in_gen_clause:
                continue
            if _node_contains_or_encloses_span(gen.iter, span) or _node_contains_or_encloses_span(
                gen.target, span
            ):
                span_in_gen_clause = True
                continue
            pre_bound.update(t_names)
            if any(_node_contains_or_encloses_span(if_e, span) for if_e in gen.ifs):
                span_in_gen_clause = True
        comp_walrus = _extract_comprehension_body_walrus_names(fn_node) - fn_globals
        fn_locals |= comp_targets

    initial_sup = _seed_scope_suppress_aliases(
        fn_node,
        mod_tree,
        scope_ctx,
        u_start=1 if isinstance(fn_node, ast.Module) else 0,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        strict_with_suppression=strict_with_suppression,
    )
    bufs = _make_empty_traversal_buffers(
        fn_globals,
        scope_ctx,
        pre_bound=pre_bound,
        unit_mutations=unit_mutations,
        initial_suppress_aliases=initial_sup,
        strict_with_suppression=strict_with_suppression,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    if isinstance(fn_node, _COMPREHENSION_TYPES):
        bufs.state.loop_mutated.update(comp_targets | comp_walrus | set(unit_mutations))
    delta_aux_nodes = tuple(n for n in scope_ctx.cache_aux_nodes() if n is not fn_node)
    stmt_delta_owner: Optional[ast.AST] = (
        fn_node
        if enclosed_fn is None
        and use_stmt_deltas
        and isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef))
        else None
    )
    if isinstance(fn_node, ast.Lambda):
        stack: List[_StackFrame] = (
            [_StackFrame(fn_node.body, False, False, None)]
            if isinstance(fn_node.body, ast.AST)
            else []
        )
    elif isinstance(fn_node, _COMPREHENSION_TYPES):
        comp_frames: List[Tuple[ast.AST, bool]] = []
        has_ifs = False
        for gen_idx, gen in enumerate(fn_node.generators):
            if gen_idx > 0:
                comp_frames.append((gen.iter, has_ifs))
            comp_frames.append((gen.target, has_ifs))
            for if_expr in gen.ifs:
                comp_frames.append((if_expr, True))
                has_ifs = True
        if isinstance(fn_node, ast.DictComp):
            comp_frames.append((fn_node.key, has_ifs))
            comp_frames.append((fn_node.value, has_ifs))
        else:
            comp_frames.append((fn_node.elt, has_ifs))
        span_frame_idx: Optional[int] = None
        for f_idx, (expr_node, _) in enumerate(comp_frames):
            if _node_contains_or_encloses_span(expr_node, span):
                span_frame_idx = f_idx
                break
        stack = [
            _StackFrame(
                expr_node,
                is_br,
                True,
                None,
                force_after_span=(span_frame_idx is not None and f_idx > span_frame_idx),
            )
            for f_idx, (expr_node, is_br) in reversed(list(enumerate(comp_frames)))
        ]
    else:
        body_seq = getattr(fn_node, "body", ())
        stack = [
            _StackFrame(stmt, False, False, None)
            for stmt in reversed(body_seq if isinstance(body_seq, (list, tuple)) else ())
        ]
    with collect_heuristic_ctx_managers() as fn_heuristics, collect_wildcard_ctx_managers() as fn_wildcards:
        enclosed_fn_multi_invoked = _traverse_fn_cell_frames(
            stack,
            span,
            bufs,
            enclosed_fn=enclosed_fn,
            stmt_delta_owner=stmt_delta_owner,
            stmt_delta_aux_nodes=delta_aux_nodes,
        )

    if enclosed_fn is not None and enclosed_fn_multi_invoked:
        enc_muts, enc_dels = _extract_closure_nonlocal_mutations_and_deletions(enclosed_fn)
        bufs.state.loop_mutated.update(unit_mutations)
        bufs.state.loop_mutated.update(enc_muts)
        if enc_dels:
            bufs.state.pre_bound.difference_update(enc_dels)
            bufs.state.pre_unbound.update(enc_dels)

    if bufs.sibling_nl_deletions:
        bufs.state.pre_bound.difference_update(bufs.sibling_nl_deletions)
        bufs.state.pre_unbound.update(bufs.sibling_nl_deletions)

    _resolve_call_carrier_alias_edges(bufs)
    prev_alias_len = len(bufs.alias_edges)
    _resolve_helper_param_carrier_calls(bufs)
    if len(bufs.alias_edges) > prev_alias_len:
        _resolve_call_carrier_alias_edges(bufs)
    rebound_alias_edges: List[Tuple[str, Set[str]]] = [
        (edge.target, set(edge.sources))
        for edge in bufs.alias_edges
        if not edge.is_mutation
    ]
    mutation_edges: List[Tuple[str, Set[str]]] = [
        (edge.target, set(edge.sources))
        for edge in bufs.alias_edges
        if edge.is_mutation
    ]
    direct_post_reads = frozenset(bufs.state.post_reads)
    propagated_closures = _propagate_sibling_closures(
        bufs.sibling_closures,
        post_reads=bufs.state.post_reads,
        alias_edges=rebound_alias_edges,
        mutation_edges=mutation_edges,
    )
    concurrent_sib_vars: Set[str] = set()
    for s_idx in bufs.concurrent_sib_indices:
        _, s_reads, s_muts = propagated_closures[s_idx]
        concurrent_sib_vars.update(s_reads)
        concurrent_sib_vars.update(s_muts)
    all_sib_nl = (
        set().union(*(nl for _, _, nl in propagated_closures)) if propagated_closures else set()
    )
    ext_closures, ext_targets, ext_alias_edges, ext_mut_edges = (
        _collect_enclosing_cls_external_closures_and_targets(fn_node, enclosed_fn, bufs)
        if enclosed_fn is not None
        else ((frozenset(), frozenset()), frozenset(), (), ())
    )
    return _EnclosingFnCellInfo(
        fn_locals=frozenset(fn_locals),
        pre_bound=frozenset(bufs.state.pre_bound),
        pre_mutated=frozenset(bufs.state.pre_mutated),
        post_mutated=frozenset(bufs.state.post_mutated),
        post_reads=frozenset(bufs.state.post_reads),
        loop_mutated=frozenset(bufs.state.loop_mutated),
        sibling_closures=tuple(
            (name, frozenset(reads), frozenset(muts)) for name, reads, muts in propagated_closures
        ),
        all_sibling_nonlocal_mutations=frozenset(all_sib_nl),
        alias_edges=tuple((t_name, frozenset(srcs)) for t_name, srcs in rebound_alias_edges),
        pre_unbound=frozenset(bufs.state.pre_unbound),
        concurrent_sibling_vars=frozenset(concurrent_sib_vars),
        heuristic_ctx_managers=tuple(sorted(fn_heuristics)),
        wildcard_ctx_managers=tuple(sorted(fn_wildcards)),
        mutation_edges=tuple((t_name, frozenset(srcs)) for t_name, srcs in mutation_edges),
        receiver_external_closures=ext_closures,
        receiver_carrier_targets=ext_targets,
        external_alias_edges=ext_alias_edges,
        external_mutation_edges=ext_mut_edges,
        direct_post_reads=direct_post_reads,
    )


def _collect_receiver_carrier_names(
    cls_names: Union[str, Iterable[str]],
    bufs: _CellTraversalBuffers,
) -> Set[str]:
    """Collects cls_names, aliases, instantiated bindings, and returned aliases in bufs."""
    targets: Set[str] = (
        {cls_names} if isinstance(cls_names, str) else {n for n in cls_names if n}
    )
    factory_targets: Set[str] = set()
    changed = True
    while changed:
        changed = False
        for edge in bufs.alias_edges:
            if (
                edge.target
                and not edge.is_mutation
                and bool(edge.sources & targets)
                and edge.target not in targets
            ):
                targets.add(edge.target)
                changed = True
        for ret_fn, (ret_loads, ret_calls) in bufs.fn_return_refs.items():
            if ret_fn not in factory_targets and (
                bool(ret_calls & targets)
                or bool(ret_loads & targets)
                or bool(ret_calls & factory_targets)
                or bool(ret_loads & factory_targets)
            ):
                factory_targets.add(ret_fn)
                changed = True
        for c_edge in bufs.call_edges:
            if (
                c_edge.target
                and not c_edge.is_mutation
                and (
                    bool(c_edge.sources & targets)
                    or bool(c_edge.sources & factory_targets)
                )
                and c_edge.target not in targets
            ):
                targets.add(c_edge.target)
                changed = True
    return targets


def _index_sibling_closures_by_name(
    closures: Sequence[Tuple[Optional[str], AbstractSet[str], AbstractSet[str]]],
) -> Dict[str, Tuple[Set[str], Set[str]]]:
    """Indexes named sibling closures into {name: (reads, muts)}."""
    sib_map: Dict[str, Tuple[Set[str], Set[str]]] = {}
    for c_name, c_reads, c_muts in closures:
        if c_name is not None:
            r_set, m_set = sib_map.setdefault(c_name, (set(), set()))
            r_set.update(c_reads)
            m_set.update(c_muts)
    return sib_map


def _collect_direct_ctor_arg_closures(
    fn_node: ast.AST,
    cls_node: ast.ClassDef,
    targets: AbstractSet[str],
    propagated_sibs: Sequence[Tuple[Optional[str], AbstractSet[str], AbstractSet[str]]],
    scope_ctx: Optional[_FnScopeContext] = None,
) -> Tuple[Set[str], Set[str]]:
    """Extracts reads and nonlocal mutations from closures passed as constructor arguments to cls_node."""
    sib_map = _index_sibling_closures_by_name(propagated_sibs)
    reads: Set[str] = set()
    muts: Set[str] = set()
    stack: List[ast.AST] = [fn_node]
    while stack:
        curr = stack.pop()
        if curr is cls_node:
            continue
        if isinstance(curr, ast.Call):
            if bool(_extract_receiver_root_names(curr.func) & targets):
                arg_exprs: List[ast.AST] = [
                    *curr.args,
                    *(kw.value for kw in curr.keywords if kw.value is not None),
                ]
                if arg_exprs:
                    c_reads, c_muts, _ = _extract_resolved_carrier_closures(
                        arg_exprs, sib_map, scope_ctx=scope_ctx
                    )
                    reads.update(c_reads)
                    muts.update(c_muts)
        stack.extend(ast.iter_child_nodes(curr))
    return reads, muts


def _collect_enclosing_cls_external_closures_and_targets(
    fn_node: ast.AST,
    enclosed_fn: ast.AST,
    bufs: _CellTraversalBuffers,
) -> Tuple[
    Tuple[frozenset[str], frozenset[str]],
    frozenset[str],
    Tuple[Tuple[str, frozenset[str]], ...],
    Tuple[Tuple[str, frozenset[str]], ...],
]:
    """Collects external closures, carrier target names, and non-class-body edges for enclosed_fn's class."""
    cls_chain = _find_enclosing_method_class_chain(fn_node, enclosed_fn)
    ext_rebound_edges: List[Tuple[str, Set[str]]] = []
    ext_mut_edges: List[Tuple[str, Set[str]]] = []
    for idx, edge in enumerate(bufs.alias_edges):
        if cls_chain and idx in bufs.class_body_alias_edge_indices:
            continue
        if edge.is_mutation:
            ext_mut_edges.append((edge.target, set(edge.sources)))
        else:
            ext_rebound_edges.append((edge.target, set(edge.sources)))
    ext_rebound_tuple = tuple((t_name, frozenset(srcs)) for t_name, srcs in ext_rebound_edges)
    ext_mut_tuple = tuple((t_name, frozenset(srcs)) for t_name, srcs in ext_mut_edges)
    if not cls_chain:
        if isinstance(enclosed_fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ret_targets = _collect_receiver_carrier_names(enclosed_fn.name, bufs) - {
                enclosed_fn.name
            }
            if ret_targets:
                return (
                    (frozenset(), frozenset()),
                    frozenset(ret_targets),
                    ext_rebound_tuple,
                    ext_mut_tuple,
                )
        return ((frozenset(), frozenset()), frozenset(), (), ())
    cls_node = cls_chain[0]
    ext_sibs = [
        (s_name, set(s_reads), set(s_muts))
        for idx, (s_name, s_reads, s_muts) in enumerate(bufs.sibling_closures)
        if idx not in bufs.class_body_sib_indices
    ]
    targets = _collect_receiver_carrier_names((c.name for c in cls_chain), bufs)
    propagated_ext = (
        _propagate_sibling_closures(
            ext_sibs,
            alias_edges=ext_rebound_edges,
            mutation_edges=ext_mut_edges,
        )
        if ext_sibs
        else []
    )
    ext_reads: Set[str] = set()
    ext_muts: Set[str] = set()
    for p_name, p_reads, p_muts in propagated_ext:
        if p_name is not None and p_name in targets:
            ext_reads.update(p_reads)
            ext_muts.update(p_muts)
    ctor_reads, ctor_muts = _collect_direct_ctor_arg_closures(
        fn_node, cls_node, targets, propagated_ext, scope_ctx=bufs.scope_ctx
    )
    ext_reads.update(ctor_reads)
    ext_muts.update(ctor_muts)
    ext_closures = (
        (frozenset(ext_reads), frozenset(ext_muts))
        if (ext_reads or ext_muts)
        else (frozenset(), frozenset())
    )
    return (
        ext_closures,
        frozenset(targets),
        ext_rebound_tuple,
        ext_mut_tuple,
    )


def _resolve_call_carrier_alias_edges(bufs: _CellTraversalBuffers) -> None:
    """Resolves multi-layer and aliased factory/carrier calls into bufs.alias_edges."""
    if not bufs.call_edges:
        return
    mutated_carrier_targets: Set[str] = {
        edge.target for edge in bufs.alias_edges if edge.is_mutation
    } | {edge.target for edge in bufs.call_edges if edge.is_mutation}
    closure_carrier_names: Set[str] = (
        {name for name, _, _ in bufs.sibling_closures if name is not None}
        | bufs.factory_names
        | (set(bufs.helper_param_carriers) if bufs.helper_param_carriers else set())
        | {edge.target for edge in bufs.alias_edges}
        | {edge.target for edge in bufs.call_edges}
    )
    var_alias_map: Dict[str, Set[str]] = {}
    for edge in bufs.alias_edges:
        var_alias_map.setdefault(edge.target, set()).update(edge.sources)
    resolved_call_targets: List[Set[str]] = [set() for _ in bufs.call_edges]
    call_changed = True
    while call_changed:
        call_changed = False
        for idx, c_edge in enumerate(bufs.call_edges):
            alias_targets = resolved_call_targets[idx]
            visited_fn_refs: Set[str] = set()
            pending_fn_refs = list(c_edge.sources)
            while pending_fn_refs:
                fn_ref = pending_fn_refs.pop()
                if fn_ref in visited_fn_refs:
                    continue
                visited_fn_refs.add(fn_ref)
                for aliased_fn in var_alias_map.get(fn_ref, ()):
                    if aliased_fn not in visited_fn_refs:
                        pending_fn_refs.append(aliased_fn)
                if fn_ref in bufs.factory_names or fn_ref in mutated_carrier_targets:
                    if fn_ref not in alias_targets:
                        alias_targets.add(fn_ref)
                        call_changed = True
                ret_loads_set, ret_calls_set = bufs.fn_return_refs.get(fn_ref, (set(), set()))
                for ret_ref in ret_loads_set:
                    if ret_ref in closure_carrier_names and ret_ref not in alias_targets:
                        alias_targets.add(ret_ref)
                        call_changed = True
                for call_ref in ret_calls_set:
                    if call_ref in bufs.factory_names and call_ref not in alias_targets:
                        alias_targets.add(call_ref)
                        call_changed = True
                    if (
                        call_ref in bufs.fn_return_refs
                        or call_ref in bufs.factory_names
                        or call_ref in var_alias_map
                    ) and call_ref not in visited_fn_refs:
                        pending_fn_refs.append(call_ref)
            if alias_targets:
                closure_carrier_names.add(c_edge.target)
                tgt_aliases = var_alias_map.setdefault(c_edge.target, set())
                if not alias_targets.issubset(tgt_aliases):
                    tgt_aliases.update(alias_targets)
                    call_changed = True
    existing_edges: Set[_CarrierEdge] = set(bufs.alias_edges)
    for idx, c_edge in enumerate(bufs.call_edges):
        if resolved_call_targets[idx]:
            new_edge = _CarrierEdge(
                c_edge.target,
                frozenset(resolved_call_targets[idx]),
                is_mutation=c_edge.is_mutation,
            )
            if new_edge not in existing_edges:
                bufs.alias_edges.append(new_edge)
                existing_edges.add(new_edge)


def _analyze_enclosing_fn_cells(
    fn_node: ast.AST,
    span: Union[_SpanBounds, Tuple[int, int, Optional[int], Optional[int]]],
    *,
    unit_mutations: AbstractSet[str] = frozenset(),
    enclosed_fn: Optional[ast.AST] = None,
    mod_tree: Optional[ast.AST] = None,
    enclosing_scopes: Sequence[ast.AST] = (),
    strict_with_suppression: bool = False,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> _EnclosingFnCellInfo:
    """Analyzes and caches cell bindings, post-span mutations, loop mutations, and closures."""
    norm_span = span if isinstance(span, _SpanBounds) else _SpanBounds(*span)
    norm_enclosing = tuple(
        n for n in enclosing_scopes if isinstance(n, ast.AST) and n is not fn_node
    )
    aux_nodes: Tuple[ast.AST, ...] = (
        *(n for n in (enclosed_fn, mod_tree) if n is not None),
        *norm_enclosing,
    )
    extra_non_sup = frozenset(extra_non_suppressing_ctx_managers)
    params: Tuple[Any, ...] = (
        norm_span,
        frozenset(unit_mutations),
        enclosed_fn is not None,
        bool(strict_with_suppression),
        extra_non_sup,
    )
    cache_key = _make_trusted_scope_cache_key(
        owner=fn_node,
        kind="enclosing_fn_cells",
        params=params,
        aux_ast_nodes=aux_nodes,
    )
    was_computed = [False]

    def _compute_cells() -> _EnclosingFnCellInfo:
        was_computed[0] = True
        return _analyze_enclosing_fn_cells_uncached(
            fn_node,
            norm_span,
            unit_mutations=unit_mutations,
            enclosed_fn=enclosed_fn,
            mod_tree=mod_tree,
            enclosing_scopes=norm_enclosing,
            strict_with_suppression=strict_with_suppression,
            extra_non_suppressing_ctx_managers=extra_non_sup,
        )

    with analysis_session():
        info = _get_or_compute_scope_cached(
            _SessionBucket.CELL_INFO,
            cache_key,
            _compute_cells,
        )
    if not was_computed[0]:
        if not strict_with_suppression and info.heuristic_ctx_managers:
            for mgr_name in info.heuristic_ctx_managers:
                record_heuristic_non_suppressing_ctx_manager(mgr_name)
        if info.wildcard_ctx_managers:
            for wc_pat, mgr_name in info.wildcard_ctx_managers:
                record_wildcard_ctx_manager_match(wc_pat, mgr_name)
    return info


def _expr_contains_attr_named(expr: ast.AST, attr_name: str) -> bool:
    """Returns True if expr is or contains an attribute access matching attr_name inside literal/conditional forms."""
    stack: List[ast.AST] = [expr]
    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.Attribute) and curr.attr == attr_name:
            return True
        if isinstance(curr, (ast.Tuple, ast.List, ast.Set)):
            stack.extend(curr.elts)
        elif isinstance(curr, ast.Dict):
            stack.extend(k for k in curr.keys if k is not None)
            stack.extend(curr.values)
        elif isinstance(curr, ast.IfExp):
            stack.append(curr.body)
            stack.append(curr.orelse)
        elif isinstance(curr, ast.BoolOp):
            stack.extend(curr.values)
        elif isinstance(curr, (ast.NamedExpr, ast.Starred)):
            stack.append(curr.value)
        elif isinstance(curr, ast.Call):
            stack.extend(curr.args)
            stack.extend(kw.value for kw in curr.keywords if kw.value is not None)
    return False


def _expand_alias_closure(
    seeds: Set[str],
    alias_edges: Sequence[Tuple[str, AbstractSet[str]]],
) -> Set[str]:
    """Expands a seed set of variable names transitively along alias edges."""
    expanded = set(seeds)
    changed = True
    while changed:
        changed = False
        for t_name, srcs in alias_edges:
            if t_name and t_name not in expanded and bool(srcs & expanded):
                expanded.add(t_name)
                changed = True
    return expanded


def _expr_calls_any_alias(expr: ast.AST, aliases: AbstractSet[str]) -> bool:
    """Returns True when expr invokes any callee whose receiver root is in aliases."""
    stack: List[ast.AST] = [expr]
    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.Call) and bool(
            _extract_receiver_root_names(curr.func) & aliases
        ):
            return True
        if isinstance(
            curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            continue
        stack.extend(ast.iter_child_nodes(curr))
    return False


def _collect_outer_returned_callee_aliases(
    outer_fn: ast.AST,
    factory_name: str,
    outer_alias_edges: Sequence[Tuple[str, AbstractSet[str]]],
    *,
    max_hops: int = 1,
) -> Tuple[Set[str], Set[str]]:
    """Collects (returned_callee_aliases, factory_aliases) in outer_fn for calls to factory_name."""
    factory_aliases = _expand_alias_closure({factory_name}, outer_alias_edges)
    returned_aliases: Set[str] = set()
    hop_limit = max(1, max_hops)
    for hop in range(hop_limit):
        hop_returned: Set[str] = set()
        scan: List[ast.AST] = [outer_fn]
        while scan:
            curr = scan.pop()
            for _is_reb, c_targets, c_values in _iter_carrier_target_entries(curr):
                if any(_expr_calls_any_alias(val, factory_aliases) for val in c_values):
                    hop_returned.update(c_targets)
            scan.extend(ast.iter_child_nodes(curr))
        hop_returned = _expand_alias_closure(hop_returned, outer_alias_edges)
        new_returned = hop_returned - returned_aliases
        if not new_returned:
            break
        returned_aliases.update(new_returned)
        if hop + 1 < hop_limit:
            factory_aliases.update(new_returned)
    return returned_aliases, factory_aliases


def _collect_enclosed_fn_call_arg_closures(
    fn_node: ast.AST,
    enc_child: ast.AST,
    sibling_closures: Sequence[Tuple[Optional[str], AbstractSet[str], AbstractSet[str]]],
    alias_edges: Sequence[Tuple[str, AbstractSet[str]]],
    *,
    is_bound_method: bool = False,
    shadowed_builtins: AbstractSet[str] = frozenset(),
    extra_callee_names: Optional[AbstractSet[str]] = None,
    extra_factory_callees: AbstractSet[str] = frozenset(),
) -> Tuple[Tuple[str, frozenset[str], frozenset[str]], ...]:
    """Propagates closure/carrier arguments passed to enc_child calls or defaults onto enc_child's parameters."""
    if not isinstance(enc_child, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ()
    fn_args = enc_child.args
    pos_params = [a.arg for a in list(getattr(fn_args, "posonlyargs", ())) + list(fn_args.args)]
    kwonly_params = {a.arg for a in fn_args.kwonlyargs}
    kw_bindable_params = {a.arg for a in fn_args.args} | kwonly_params
    vararg_name = fn_args.vararg.arg if fn_args.vararg is not None else None
    kwarg_name = fn_args.kwarg.arg if fn_args.kwarg is not None else None
    all_params: Set[str] = set(pos_params) | kwonly_params
    if vararg_name is not None:
        all_params.add(vararg_name)
    if kwarg_name is not None:
        all_params.add(kwarg_name)
    if not all_params:
        return ()

    sib_map = _index_sibling_closures_by_name(sibling_closures)

    callee_names: Set[str] = (
        set(extra_callee_names) if extra_callee_names is not None else {enc_child.name}
    )
    bound_method_aliases: Set[str] = set()
    if is_bound_method:
        alias_scan: List[ast.AST] = [fn_node]
        while alias_scan:
            a_curr = alias_scan.pop()
            if a_curr is enc_child:
                continue
            if isinstance(a_curr, ast.Assign):
                if _expr_contains_attr_named(a_curr.value, enc_child.name):
                    for tgt in a_curr.targets:
                        bound_method_aliases.update(_extract_target_bound_names(tgt))
            elif (
                isinstance(a_curr, ast.AnnAssign)
                and a_curr.value is not None
                and _expr_contains_attr_named(a_curr.value, enc_child.name)
            ):
                bound_method_aliases.update(_extract_target_bound_names(a_curr.target))
            elif (
                isinstance(a_curr, ast.NamedExpr)
                and isinstance(a_curr.target, ast.Name)
                and _expr_contains_attr_named(a_curr.value, enc_child.name)
            ):
                bound_method_aliases.add(a_curr.target.id)
            alias_scan.extend(ast.iter_child_nodes(a_curr))
    callee_names = _expand_alias_closure(callee_names, alias_edges)
    bound_method_aliases = _expand_alias_closure(bound_method_aliases, alias_edges)

    is_classmethod = _has_unshadowed_single_builtin_decorator(
        enc_child, "classmethod", shadowed_builtins=shadowed_builtins
    )
    cls_chain_names: Set[str] = (
        {c.name for c in _find_enclosing_method_class_chain(fn_node, enc_child)}
        if is_bound_method
        else set()
    )
    enc_child_own_locals = _extract_strict_fn_local_names(enc_child)
    can_self_recurse = enc_child.name not in enc_child_own_locals
    rec_param_self = pos_params[0] if (is_bound_method and pos_params) else None

    param_closures: Dict[str, Tuple[Set[str], Set[str]]] = {}

    def _record_exprs_for_params(target_params: Iterable[str], exprs: Sequence[ast.AST]) -> None:
        if not exprs:
            return
        eff_r, eff_m, _ = _extract_resolved_carrier_closures(exprs, sib_map)
        if not eff_r and not eff_m:
            return
        for p_name in target_params:
            if p_name in all_params:
                pr, pm = param_closures.setdefault(p_name, (set(), set()))
                pr.update(eff_r)
                pm.update(eff_m)

    def _map_call_args_to_params(call_node: ast.Call, eff_pos_lists: Sequence[List[str]]) -> None:
        has_star = any(isinstance(a, ast.Starred) for a in call_node.args) or any(
            kw.arg is None for kw in call_node.keywords
        )
        if has_star:
            all_exprs: List[ast.AST] = [
                *call_node.args,
                *(kw.value for kw in call_node.keywords if kw.value is not None),
            ]
            _record_exprs_for_params(all_params, all_exprs)
            return
        for eff_pos in eff_pos_lists:
            for a_idx, arg_expr in enumerate(call_node.args):
                tgt_p = eff_pos[a_idx] if a_idx < len(eff_pos) else vararg_name
                if tgt_p is not None:
                    _record_exprs_for_params((tgt_p,), (arg_expr,))
        for kw in call_node.keywords:
            if kw.value is None:
                continue
            tgt_p = kw.arg if (kw.arg in kw_bindable_params) else kwarg_name
            if tgt_p is not None:
                _record_exprs_for_params((tgt_p,), (kw.value,))

    for p_name, default_expr in _iter_fn_param_defaults(enc_child):
        _record_exprs_for_params((p_name,), (default_expr,))

    stack: List[Tuple[ast.AST, bool]] = [(fn_node, False)]
    while stack:
        curr, in_self_body = stack.pop()
        if curr is enc_child:
            if can_self_recurse or is_bound_method:
                for stmt in enc_child.body:
                    stack.append((stmt, True))
            continue
        if isinstance(curr, ast.Call):
            eff_pos_lists: List[List[str]] = []
            if in_self_body:
                if (
                    can_self_recurse
                    and isinstance(curr.func, ast.Name)
                    and curr.func.id == enc_child.name
                ):
                    eff_pos_lists.append(pos_params)
                elif (
                    is_bound_method
                    and isinstance(curr.func, ast.Attribute)
                    and curr.func.attr == enc_child.name
                    and (
                        (
                            rec_param_self is not None
                            and isinstance(curr.func.value, ast.Name)
                            and curr.func.value.id == rec_param_self
                        )
                        or bool(_extract_receiver_root_names(curr.func.value) & cls_chain_names)
                    )
                ):
                    eff_pos_lists.append(pos_params[1:])
                    if not is_classmethod and (
                        len(curr.args) >= len(pos_params)
                        or bool(_extract_receiver_root_names(curr.func.value) & cls_chain_names)
                    ):
                        eff_pos_lists.append(pos_params)
            else:
                callee_roots = _extract_receiver_root_names(curr.func)
                if isinstance(curr.func, ast.Name) and curr.func.id in callee_names:
                    eff_pos_lists.append(pos_params)
                elif isinstance(curr.func, ast.Name) and curr.func.id in bound_method_aliases:
                    eff_pos_lists.append(pos_params[1:])
                    if not is_classmethod:
                        eff_pos_lists.append(pos_params)
                elif (
                    is_bound_method
                    and isinstance(curr.func, ast.Attribute)
                    and curr.func.attr == enc_child.name
                ):
                    eff_pos_lists.append(pos_params[1:])
                    if not is_classmethod and (
                        len(curr.args) >= len(pos_params)
                        or bool(_extract_receiver_root_names(curr.func.value) & cls_chain_names)
                    ):
                        eff_pos_lists.append(pos_params)
                elif (
                    extra_factory_callees
                    and isinstance(curr.func, ast.Call)
                    and bool(_extract_receiver_root_names(curr.func.func) & extra_factory_callees)
                ):
                    eff_pos_lists.append(pos_params)
                elif bool(callee_roots & callee_names):
                    eff_pos_lists.append(pos_params)
                    if is_bound_method:
                        eff_pos_lists.append(pos_params[1:])
                elif bool(callee_roots & bound_method_aliases):
                    eff_pos_lists.append(pos_params[1:])
                    if not is_classmethod:
                        eff_pos_lists.append(pos_params)
            if eff_pos_lists:
                _map_call_args_to_params(curr, eff_pos_lists)
        for child in ast.iter_child_nodes(curr):
            stack.append((child, in_self_body))

    return tuple(
        (p_name, frozenset(pr), frozenset(pm))
        for p_name, (pr, pm) in sorted(param_closures.items())
        if pr or pm
    )


def _attach_extra_closures_to_info(
    child_info: _EnclosingFnCellInfo,
    extra_sibs: Sequence[Tuple[str, frozenset[str], frozenset[str]]],
) -> _EnclosingFnCellInfo:
    """Attaches parameter or receiver sibling closures onto child_info."""
    if not extra_sibs:
        return child_info
    return child_info._replace(
        sibling_closures=(*child_info.sibling_closures, *extra_sibs),
        all_sibling_nonlocal_mutations=frozenset(
            set(child_info.all_sibling_nonlocal_mutations)
            | set().union(*(m for _, _, m in extra_sibs))
        ),
    )


def _build_enclosing_chain_cell_infos(
    enclosing_chain: Sequence[Tuple[int, int, ast.AST]],
    u_start: int,
    u_end: int,
    u_start_col: Optional[int],
    u_end_col: Optional[int],
    unit_mutations: AbstractSet[str],
    mod_tree: Optional[ast.AST] = None,
    *,
    strict_with_suppression: bool = False,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> List[_EnclosingFnCellInfo]:
    """Builds _EnclosingFnCellInfo summaries for each function in enclosing_chain."""
    rev_infos: List[_EnclosingFnCellInfo] = []
    escaping_muts: Set[str] = set(unit_mutations)
    level_meta: Dict[int, Tuple[ast.AST, ast.AST, Optional[str], bool]] = {}
    for idx in range(len(enclosing_chain) - 1, -1, -1):
        _estart, _nend, fn_node = enclosing_chain[idx]
        if idx == len(enclosing_chain) - 1:
            span = _SpanBounds(u_start, u_end, u_start_col, u_end_col)
            enc_child: Optional[ast.AST] = None
        else:
            next_start, next_end, next_fn = enclosing_chain[idx + 1]
            next_body = getattr(next_fn, "body", None)
            first_stmt: ast.AST = (
                next_body[0]
                if isinstance(next_body, (list, tuple)) and next_body
                else next_body if isinstance(next_body, ast.AST) else next_fn
            )
            f_line, f_col = _node_earliest_start_pos(first_stmt)
            span = _SpanBounds(
                int(f_line or next_start),
                next_end,
                f_col,
                getattr(next_fn, "end_col_offset", None),
            )
            enc_child = next_fn
        info = _analyze_enclosing_fn_cells(
            fn_node,
            span,
            unit_mutations=escaping_muts,
            enclosed_fn=enc_child,
            mod_tree=mod_tree,
            enclosing_scopes=tuple(n for _, _, n in enclosing_chain[:idx]),
            strict_with_suppression=strict_with_suppression,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        )
        enc_cls_chain = (
            _find_enclosing_method_class_chain(fn_node, enc_child)
            if enc_child is not None
            else ()
        )
        enc_shadowed = _resolve_enclosing_receiver_shadowed_builtins(
            fn_node,
            mod_tree,
            tuple(n for _, _, n in enclosing_chain[:idx]),
            enclosing_classes=enc_cls_chain,
        )
        is_static_enc = _has_staticmethod_decorator(
            enc_child, shadowed_builtins=enc_shadowed
        )
        is_bound_method = False
        rec_param: Optional[str] = None
        if enc_child is not None and not is_static_enc and rev_infos:
            rec_param, _ = _extract_method_receiver_param(enc_child)
            if rec_param is not None:
                is_bound_method = bool(enc_cls_chain)
                extra_sibs = _collect_method_receiver_sibling_closures(
                    fn_node,
                    enc_child,
                    rec_param,
                    info.sibling_closures,
                    info.receiver_external_closures,
                    shadowed_builtins=enc_shadowed,
                )
                if extra_sibs:
                    rev_infos[-1] = _attach_receiver_closures_to_info(
                        rev_infos[-1], rec_param, extra_sibs
                    )
        if (
            enc_child is not None
            and isinstance(enc_child, (ast.FunctionDef, ast.AsyncFunctionDef))
            and rev_infos
        ):
            arg_sibs = _collect_enclosed_fn_call_arg_closures(
                fn_node,
                enc_child,
                info.sibling_closures,
                info.alias_edges,
                is_bound_method=is_bound_method,
                shadowed_builtins=enc_shadowed,
            )
            if arg_sibs:
                rev_infos[-1] = _attach_extra_closures_to_info(rev_infos[-1], arg_sibs)
        if enc_child is not None and idx > 0:
            level_meta[idx] = (fn_node, enc_child, rec_param, is_bound_method)
        rev_infos.append(info)
        own_bound_locals = (
            _extract_single_node_local_names(fn_node)
            if isinstance(fn_node, _COMPREHENSION_TYPES)
            else info.fn_locals
        )
        escaping_muts = escaping_muts - own_bound_locals
    rev_infos.reverse()
    for idx in range(1, len(enclosing_chain) - 1):
        meta = level_meta.get(idx)
        if meta is None:
            continue
        fn_node, enc_child, rec_param, is_bound_method = meta
        chain_sibs = _collect_propagated_prefix_closures(rev_infos, idx)
        cls_chain = _find_enclosing_method_class_chain(fn_node, enc_child)
        enc_shadowed = _resolve_enclosing_receiver_shadowed_builtins(
            fn_node,
            mod_tree,
            tuple(n for _, _, n in enclosing_chain[:idx]),
            enclosing_classes=cls_chain,
        )
        if is_bound_method and rec_param is not None:
            ext_r = set(rev_infos[idx].receiver_external_closures[0])
            ext_m = set(rev_infos[idx].receiver_external_closures[1])
            if cls_chain:
                cls_node = cls_chain[0]
                cls_targets: Set[str] = (
                    set(rev_infos[idx].receiver_carrier_targets)
                    | {c.name for c in cls_chain}
                )
                changed_t = True
                while changed_t:
                    changed_t = False
                    for t_name, srcs in rev_infos[idx].alias_edges:
                        if t_name and t_name not in cls_targets and bool(srcs & cls_targets):
                            cls_targets.add(t_name)
                            changed_t = True
                # Propagate outer-prefix closures (levels 0..idx-1) through this level's
                # external (non-class-body) edges so attachments like Box.cb = bump or
                # inst.cb = bump reach rec_param without pulling in pruned sibling methods.
                outer_prefix_sibs = _collect_propagated_prefix_closures(
                    rev_infos, idx - 1
                )
                if outer_prefix_sibs:
                    propagated_outer_ext = _propagate_sibling_closures(
                        [
                            (n, set(r), set(m))
                            for n, r, m in outer_prefix_sibs
                        ],
                        alias_edges=[
                            (t_name, set(srcs))
                            for t_name, srcs in rev_infos[idx].external_alias_edges
                        ],
                        mutation_edges=[
                            (t_name, set(srcs))
                            for t_name, srcs in rev_infos[idx].external_mutation_edges
                        ],
                    )
                    for p_name, p_reads, p_muts in propagated_outer_ext:
                        if p_name is not None and p_name in cls_targets:
                            ext_r.update(p_reads)
                            ext_m.update(p_muts)
                for outer_idx in range(idx):
                    outer_targets = rev_infos[outer_idx].receiver_carrier_targets
                    if not outer_targets:
                        continue
                    outer_sibs = _collect_propagated_prefix_closures(
                        rev_infos, outer_idx
                    )
                    for o_name, o_reads, o_muts in outer_sibs:
                        if o_name is not None and o_name in outer_targets:
                            ext_r.update(o_reads)
                            ext_m.update(o_muts)
                    outer_ctor_r, outer_ctor_m = _collect_direct_ctor_arg_closures(
                        enclosing_chain[outer_idx][2],
                        cls_node,
                        outer_targets,
                        outer_sibs,
                    )
                    ext_r.update(outer_ctor_r)
                    ext_m.update(outer_ctor_m)
                for c_name, c_reads, c_muts in chain_sibs:
                    if c_name is not None and c_name in cls_targets and c_name != cls_node.name:
                        ext_r.update(c_reads)
                        ext_m.update(c_muts)
                ctor_r, ctor_m = _collect_direct_ctor_arg_closures(
                    fn_node, cls_node, cls_targets, chain_sibs
                )
                ext_r.update(ctor_r)
                ext_m.update(ctor_m)
            extra_sibs = _collect_method_receiver_sibling_closures(
                fn_node,
                enc_child,
                rec_param,
                chain_sibs,
                (frozenset(ext_r), frozenset(ext_m)),
                shadowed_builtins=enc_shadowed,
            )
            if extra_sibs:
                rev_infos[idx + 1] = _attach_receiver_closures_to_info(
                    rev_infos[idx + 1], rec_param, extra_sibs
                )
        if isinstance(enc_child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_sibs = _collect_enclosed_fn_call_arg_closures(
                fn_node,
                enc_child,
                chain_sibs,
                rev_infos[idx].alias_edges,
                is_bound_method=is_bound_method,
                shadowed_builtins=enc_shadowed,
            )
            if arg_sibs:
                rev_infos[idx + 1] = _attach_extra_closures_to_info(
                    rev_infos[idx + 1], arg_sibs
                )
            for outer_idx in range(idx):
                outer_fn = enclosing_chain[outer_idx][2]
                outer_child = enclosing_chain[outer_idx + 1][2]
                outer_sibs = _collect_propagated_prefix_closures(rev_infos, outer_idx)
                outer_edges = (
                    *rev_infos[outer_idx].alias_edges,
                    *rev_infos[outer_idx].mutation_edges,
                )
                outer_factory_name = getattr(outer_child, "name", None)
                if is_bound_method:
                    outer_arg_sibs = _collect_enclosed_fn_call_arg_closures(
                        outer_fn,
                        enc_child,
                        outer_sibs,
                        outer_edges,
                        is_bound_method=True,
                        shadowed_builtins=enc_shadowed,
                        extra_callee_names=frozenset(),
                    )
                elif isinstance(outer_factory_name, str) and outer_factory_name:
                    ret_aliases, fac_aliases = _collect_outer_returned_callee_aliases(
                        outer_fn,
                        outer_factory_name,
                        outer_edges,
                        max_hops=idx - outer_idx,
                    )
                    if not ret_aliases and not fac_aliases:
                        continue
                    outer_arg_sibs = _collect_enclosed_fn_call_arg_closures(
                        outer_fn,
                        enc_child,
                        outer_sibs,
                        outer_edges,
                        is_bound_method=False,
                        shadowed_builtins=enc_shadowed,
                        extra_callee_names=ret_aliases,
                        extra_factory_callees=fac_aliases,
                    )
                else:
                    outer_arg_sibs = ()
                if outer_arg_sibs:
                    rev_infos[idx + 1] = _attach_extra_closures_to_info(
                        rev_infos[idx + 1], outer_arg_sibs
                    )
    return rev_infos


def _find_enclosing_chain_definite_pre_bound(
    enclosing_chain: Sequence[Tuple[int, int, ast.AST]],
    u_start: int,
    u_end: int,
    u_start_col: Optional[int] = None,
    u_end_col: Optional[int] = None,
    mod_tree: Optional[ast.AST] = None,
    *,
    strict_with_suppression: bool = False,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> Set[str]:
    """Computes variables must-bound (definitely assigned) on all paths prior to the unit.

    Complements ``_find_enclosing_pre_bound_names`` (which computes may-bound names
    across module, class, and function scopes) by performing branch-sensitive definite
    assignment analysis across the enclosing function/comprehension chain.
    """
    chain_infos = _build_enclosing_chain_cell_infos(
        enclosing_chain,
        u_start,
        u_end,
        u_start_col,
        u_end_col,
        frozenset(),
        mod_tree=mod_tree,
        strict_with_suppression=strict_with_suppression,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    acc_pre_bound: Set[str] = set()
    acc_pre_unbound: Set[str] = set()
    for idx in range(len(chain_infos) - 1, -1, -1):
        info = chain_infos[idx]
        acc_pre_bound.update(info.pre_bound - acc_pre_unbound)
        acc_pre_unbound.update((set(info.pre_unbound) | info.fn_locals) - info.pre_bound)
    return acc_pre_bound


def _find_scope_definite_pre_bound(
    scope_node: ast.AST,
    u_start: int,
    u_end: int,
    u_start_col: Optional[int] = None,
    u_end_col: Optional[int] = None,
    mod_tree: Optional[ast.AST] = None,
    *,
    enclosing_scopes: Sequence[ast.AST] = (),
    strict_with_suppression: bool = False,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> Set[str]:
    """Computes variables definitely bound in a Module or ClassDef body prior to the unit span."""
    info = _analyze_enclosing_fn_cells(
        scope_node,
        _SpanBounds(u_start, u_end, u_start_col, u_end_col),
        mod_tree=mod_tree,
        enclosing_scopes=enclosing_scopes,
        strict_with_suppression=strict_with_suppression,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    return set(info.pre_bound)
