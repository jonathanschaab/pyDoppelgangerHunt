"""Expression, walrus, assignment-target, for-header, and import suppression provenance updates."""

from __future__ import annotations

import ast
from dataclasses import replace
from typing import (
    AbstractSet,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

from pydoppelgangerhunt.fixer._df_cfg import (
    _CompoundClause,
    _extract_target_bound_names,
    _iter_target_leaves,
)
from pydoppelgangerhunt.fixer._df_closures import (
    _COMPREHENSION_TYPES,
    _INNER_SCOPE_TYPES,
)
from pydoppelgangerhunt.fixer._df_exit_protocol import _STDLIB_NON_SUPPRESSING_MODULES
from pydoppelgangerhunt.fixer._df_suppress_prov import (
    _SHADOWABLE_BUILTIN_CTX_NAMES,
    _SUPPRESSING_CTX_MANAGER_NAMES,
    _SuppressProvenance,
    _ident_has_suspicious_suppress_token,
)
from pydoppelgangerhunt.fixer._df_with_rules import (
    _find_ctx_manager_wildcard_match,
    _format_ctx_manager_display_name,
    _is_builtin_or_io_open_target,
    _is_direct_suppressor_expr,
    _is_pathlib_path_expr,
    _is_proven_non_suppressing_call,
    _is_proven_non_suppressing_target_expr,
    _is_pure_literal_iter_expr,
    _is_pure_non_mutating_ctx_call,
    _is_pure_non_mutating_ctx_expr,
    _is_suppress_alias_target_expr,
    _iter_comp_target_eval_exprs,
    _looks_like_suppressing_ctx_manager,
    _match_sequence_unpack_pairs,
    _resolve_tracked_factory_qualname,
    _unpack_fallback_rhs_is_suspicious,
)
from pydoppelgangerhunt.parser import (
    iter_nested_scope_header_nodes,
    iter_shallow_scope_nodes,
)


def _comp_body_has_named_expr(
    comp: Union[ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp],
) -> bool:
    """Returns True when a comprehension contains any NamedExpr outside generators[0].iter."""
    roots: List[ast.AST] = (
        [comp.key, comp.value] if isinstance(comp, ast.DictComp) else [comp.elt]
    )
    for idx, gen in enumerate(comp.generators):
        if idx > 0:
            roots.append(gen.iter)
        roots.extend(_iter_comp_target_eval_exprs(gen.target))
        roots.extend(gen.ifs)
    return any(isinstance(curr, ast.NamedExpr) for curr in iter_shallow_scope_nodes(roots))


def _collect_comp_walrus_targets(
    comp: Union[ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp],
) -> List[str]:
    """Collects all NamedExpr target variable names inside comp (outside inner def/class/lambda)."""
    names: List[str] = []
    stack: List[ast.AST] = [comp]
    while stack:
        curr = stack.pop()
        if isinstance(curr, ast.NamedExpr) and isinstance(curr.target, ast.Name):
            names.append(curr.target.id)
        if curr is not comp and isinstance(
            curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            stack.extend(iter_nested_scope_header_nodes(curr))
            continue
        stack.extend(ast.iter_child_nodes(curr))
    return names


def _classify_iter_target_leaf_mode(
    iter_expr: ast.expr,
    target_expr: ast.AST,
    iter_prov: _SuppressProvenance,
) -> str:
    """Classifies how iterator element taint flows into loop or comprehension target names."""
    iter_is_sup = _is_suppress_alias_target_expr(iter_expr, iter_prov)
    iter_is_susp = not iter_is_sup and _unpack_fallback_rhs_is_suspicious(
        iter_expr, iter_prov
    )
    if iter_is_sup and isinstance(target_expr, ast.Name):
        return "suppress"
    if iter_is_sup or iter_is_susp:
        return "suspicious"
    return "clear"


def _restore_comp_local_names(
    updated: _SuppressProvenance,
    original: _SuppressProvenance,
    comp_targets: AbstractSet[str],
) -> _SuppressProvenance:
    """Restores comprehension-local target names from original onto updated provenance."""
    if not comp_targets:
        return updated
    restore_src = (
        original.apply_cross_scope_invalidation()
        if (comp_targets & original.cross_scope_mutated)
        else original
    )

    def _restore_str_set(
        upd: frozenset[str], orig: frozenset[str]
    ) -> frozenset[str]:
        return (upd - comp_targets) | (orig & comp_targets)

    def _restore_pair_set(
        upd: frozenset[Tuple[str, str]], orig: frozenset[Tuple[str, str]]
    ) -> frozenset[Tuple[str, str]]:
        return frozenset(p for p in upd if p[0] not in comp_targets) | frozenset(
            p for p in orig if p[0] in comp_targets
        )

    return replace(
        updated,
        suppressors=_restore_str_set(updated.suppressors, restore_src.suppressors),
        non_suppressors=_restore_str_set(
            updated.non_suppressors, restore_src.non_suppressors
        ),
        stdlib_modules=_restore_pair_set(
            updated.stdlib_modules, restore_src.stdlib_modules
        ),
        shadowed_builtins=_restore_str_set(
            updated.shadowed_builtins, restore_src.shadowed_builtins
        ),
        imported_symbols=_restore_pair_set(
            updated.imported_symbols, restore_src.imported_symbols
        ),
        shadowed_names=_restore_str_set(
            updated.shadowed_names, restore_src.shadowed_names
        ),
        non_suppressor_instances=_restore_str_set(
            updated.non_suppressor_instances, restore_src.non_suppressor_instances
        ),
        suspicious_aliases=_restore_str_set(
            updated.suspicious_aliases, restore_src.suspicious_aliases
        ),
        wildcard_aliases=_restore_pair_set(
            updated.wildcard_aliases, restore_src.wildcard_aliases
        ),
        pure_non_mutating_instances=_restore_str_set(
            updated.pure_non_mutating_instances,
            restore_src.pure_non_mutating_instances,
        ),
    )


def _eval_comp_body_pass(
    comp: Union[ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp],
    prov: _SuppressProvenance,
    *,
    extra_non_suppressing_ctx_managers: AbstractSet[str],
    _comp_depth: int,
    g0_iter_prov: Optional[_SuppressProvenance] = None,
) -> _SuppressProvenance:
    """Evaluates one conservative iteration of comprehension clauses after generators[0].iter."""
    cur = prov
    is_genexp = isinstance(comp, ast.GeneratorExp)
    comp_targets: Set[str] = set()
    for idx, gen in enumerate(comp.generators):
        if idx > 0:
            cur, gen_mid = _update_suppress_provenance_from_expr_walrus_with_mid(
                (gen.iter,),
                cur,
                allow_positive=False,
                extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                _comp_depth=_comp_depth + 1,
            )
            if not is_genexp and cur.cross_scope_mutated and (
                gen.is_async or not _is_pure_literal_iter_expr(gen.iter)
            ):
                cur = cur.apply_cross_scope_invalidation()
                gen_mid = gen_mid.merge_branch_conservative(cur)
            iter_prov = gen_mid.merge_branch_conservative(cur)
        else:
            iter_prov = (
                cur
                if g0_iter_prov is None
                else g0_iter_prov.merge_branch_conservative(cur)
            )
        tgt_exprs = tuple(_iter_comp_target_eval_exprs(gen.target))
        if tgt_exprs:
            cur = _update_suppress_provenance_from_expr_walrus(
                tgt_exprs,
                cur,
                allow_positive=False,
                extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                _comp_depth=_comp_depth + 1,
            )
        leaf_mode = _classify_iter_target_leaf_mode(gen.iter, gen.target, iter_prov)
        tgt_names = _extract_target_bound_names(gen.target)
        for t_name in tgt_names:
            if leaf_mode == "suppress":
                cur = cur.with_suppressor(t_name, allow_positive=True)
            elif leaf_mode == "suspicious":
                cur = cur.with_suspicious_alias(t_name)
            else:
                cur = cur.clear_name(t_name)
        comp_targets.update(tgt_names)
        if gen.ifs:
            cur = _update_suppress_provenance_from_expr_walrus(
                gen.ifs,
                cur,
                allow_positive=False,
                extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                _comp_depth=_comp_depth + 1,
            )
    elt_exprs: Tuple[ast.AST, ...] = (
        (comp.key, comp.value) if isinstance(comp, ast.DictComp) else (comp.elt,)
    )
    out = _update_suppress_provenance_from_expr_walrus(
        elt_exprs,
        cur,
        allow_positive=False,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        _comp_depth=_comp_depth + 1,
    )
    return _restore_comp_local_names(out, prov, comp_targets)


def _update_suppress_provenance_from_expr_walrus_with_mid(
    expr_roots: Iterable[ast.AST],
    prov: _SuppressProvenance,
    *,
    allow_positive: bool = True,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
    _comp_depth: int = 0,
) -> Tuple[_SuppressProvenance, _SuppressProvenance]:
    """Returns (post_prov, mid_prov) capturing both final and intermediate states across expression evaluation."""
    # Phase codes:
    # 0 = visit node
    # 1 = bind NamedExpr target
    # 2 = snapshot Call callee provenance
    # 3 = post-Call cross-scope invalidation (using pre-arg callee provenance)
    # 4 = post-Await/Yield/YieldFrom/comprehension-iter cross-scope invalidation
    w_stack: List[Tuple[ast.AST, bool, int]] = [
        (root, allow_positive, 0) for root in reversed(tuple(expr_roots))
    ]
    call_func_provs: Dict[int, _SuppressProvenance] = {}
    mid_prov = prov
    while w_stack:
        w_curr, cur_allow_pos, phase = w_stack.pop()
        if phase == 2:
            call_func_provs[id(w_curr)] = prov
            continue
        if phase == 3:
            callee_prov = call_func_provs.get(id(w_curr), prov)
            if prov.cross_scope_mutated and not _is_pure_non_mutating_ctx_call(
                w_curr, callee_prov
            ):
                prov = prov.apply_cross_scope_invalidation()
                mid_prov = mid_prov.merge_branch_conservative(prov)
            continue
        if phase == 4:
            if prov.cross_scope_mutated:
                prov = prov.apply_cross_scope_invalidation()
                mid_prov = mid_prov.merge_branch_conservative(prov)
            continue
        if phase == 1:
            if isinstance(w_curr, ast.NamedExpr) and isinstance(
                w_curr.target, ast.Name
            ):
                val_head: ast.AST = w_curr.value
                while isinstance(val_head, ast.NamedExpr):
                    val_head = val_head.value
                eval_prov = call_func_provs.get(id(val_head), prov)
                bound_prov = _bind_expr_target_provenance(
                    eval_prov,
                    w_curr.target.id,
                    w_curr.value,
                    allow_positive=cur_allow_pos,
                    extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                    target_prov=prov,
                )
                prov = (
                    bound_prov
                    if cur_allow_pos
                    else prov.merge_branch_conservative(bound_prov)
                )
                mid_prov = mid_prov.merge_branch_conservative(prov)
            continue
        if isinstance(w_curr, _COMPREHENSION_TYPES):
            is_genexp = isinstance(w_curr, ast.GeneratorExp)
            if _comp_body_has_named_expr(w_curr):
                if _comp_depth < 6:
                    g0_iter_mid: Optional[_SuppressProvenance] = None
                    if w_curr.generators:
                        g0 = w_curr.generators[0]
                        prov, g0_iter_mid = _update_suppress_provenance_from_expr_walrus_with_mid(
                            (g0.iter,),
                            prov,
                            allow_positive=cur_allow_pos,
                            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                            _comp_depth=_comp_depth + 1,
                        )
                        if prov.cross_scope_mutated and (
                            g0.is_async or not _is_pure_literal_iter_expr(g0.iter)
                        ):
                            prov = prov.apply_cross_scope_invalidation()
                            g0_iter_mid = g0_iter_mid.merge_branch_conservative(prov)
                        mid_prov = mid_prov.merge_branch_conservative(g0_iter_mid)
                    comp_entry = prov
                    converged = False
                    for _ in range(8):
                        iter_prov = _eval_comp_body_pass(
                            w_curr,
                            comp_entry,
                            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                            _comp_depth=_comp_depth,
                            g0_iter_prov=g0_iter_mid,
                        )
                        back_edge = comp_entry.merge_branch_conservative(iter_prov)
                        if back_edge == comp_entry:
                            converged = True
                            break
                        comp_entry = back_edge
                else:
                    comp_entry = prov
                    converged = False
                if not converged:
                    if comp_entry.cross_scope_mutated:
                        comp_entry = comp_entry.apply_cross_scope_invalidation()
                    for t_name in _collect_comp_walrus_targets(w_curr):
                        if t_name not in comp_entry.suppressors:
                            comp_entry = comp_entry.with_suspicious_alias(t_name)
                prov = comp_entry
                mid_prov = mid_prov.merge_branch_conservative(prov)
                continue
            if isinstance(w_curr, ast.DictComp):
                w_stack.append((w_curr.value, False, 0))
                w_stack.append((w_curr.key, False, 0))
            else:
                w_stack.append((w_curr.elt, False, 0))
            if w_curr.generators:
                for idx in range(len(w_curr.generators) - 1, -1, -1):
                    gen = w_curr.generators[idx]
                    for if_e in reversed(gen.ifs):
                        w_stack.append((if_e, False, 0))
                    for tgt_sub in reversed(
                        tuple(_iter_comp_target_eval_exprs(gen.target))
                    ):
                        w_stack.append((tgt_sub, False, 0))
                    if (
                        (idx == 0 or not is_genexp)
                        and (gen.is_async or not _is_pure_literal_iter_expr(gen.iter))
                    ):
                        w_stack.append((gen.iter, False, 4))
                    w_stack.append((gen.iter, cur_allow_pos and idx == 0, 0))
            continue
        if isinstance(w_curr, _INNER_SCOPE_TYPES):
            for hdr in reversed(tuple(iter_nested_scope_header_nodes(w_curr))):
                w_stack.append((hdr, cur_allow_pos, 0))
            continue
        if isinstance(w_curr, (ast.Await, ast.Yield, ast.YieldFrom)):
            w_stack.append((w_curr, cur_allow_pos, 4))
            if w_curr.value is not None:
                w_stack.append((w_curr.value, cur_allow_pos, 0))
            continue
        if isinstance(w_curr, ast.NamedExpr):
            if isinstance(w_curr.target, ast.Name):
                w_stack.append((w_curr, cur_allow_pos, 1))
            w_stack.append((w_curr.value, cur_allow_pos, 0))
            continue
        if isinstance(w_curr, ast.Call):
            w_stack.append((w_curr, cur_allow_pos, 3))
            for kw in reversed(w_curr.keywords):
                if kw.value is not None:
                    w_stack.append((kw.value, cur_allow_pos, 0))
            for arg in reversed(w_curr.args):
                w_stack.append((arg, cur_allow_pos, 0))
            w_stack.append((w_curr, cur_allow_pos, 2))
            w_stack.append((w_curr.func, cur_allow_pos, 0))
            continue
        if isinstance(w_curr, ast.BoolOp):
            for idx in range(len(w_curr.values) - 1, -1, -1):
                w_stack.append((w_curr.values[idx], cur_allow_pos and idx == 0, 0))
            continue
        if isinstance(w_curr, ast.Compare):
            for idx in range(len(w_curr.comparators) - 1, -1, -1):
                w_stack.append(
                    (
                        w_curr.comparators[idx],
                        cur_allow_pos and idx == 0,
                        0,
                    )
                )
            w_stack.append((w_curr.left, cur_allow_pos, 0))
            continue
        if isinstance(w_curr, ast.IfExp):
            w_stack.append((w_curr.orelse, False, 0))
            w_stack.append((w_curr.body, False, 0))
            w_stack.append((w_curr.test, cur_allow_pos, 0))
            continue
        if isinstance(w_curr, ast.Dict):
            for k_node, v_node in reversed(list(zip(w_curr.keys, w_curr.values))):
                if v_node is not None:
                    w_stack.append((v_node, cur_allow_pos, 0))
                if k_node is not None:
                    w_stack.append((k_node, cur_allow_pos, 0))
            continue
        for ch in reversed(tuple(ast.iter_child_nodes(w_curr))):
            if not isinstance(ch, ast.stmt):
                w_stack.append((ch, cur_allow_pos, 0))
    return prov, mid_prov


def _update_suppress_provenance_from_expr_walrus(
    expr_roots: Iterable[ast.AST],
    prov: _SuppressProvenance,
    *,
    allow_positive: bool = True,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
    _comp_depth: int = 0,
) -> _SuppressProvenance:
    """Updates provenance from walrus bindings and cross-scope calls/suspensions in evaluation order."""
    return _update_suppress_provenance_from_expr_walrus_with_mid(
        expr_roots,
        prov,
        allow_positive=allow_positive,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        _comp_depth=_comp_depth,
    )[0]


def _bind_expr_target_provenance(
    prov: _SuppressProvenance,
    name: str,
    value_expr: Optional[ast.AST],
    *,
    allow_positive: bool = True,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
    target_prov: Optional[_SuppressProvenance] = None,
) -> _SuppressProvenance:
    """Updates target_prov (defaulting to prov) when name is directly bound to value_expr evaluated in prov."""
    out_prov = prov if target_prov is None else target_prov
    while isinstance(value_expr, ast.NamedExpr):
        value_expr = value_expr.value
    target_src_expr = (
        value_expr.func if isinstance(value_expr, ast.Call) else value_expr
    )
    target_qual = (
        _resolve_tracked_factory_qualname(target_src_expr, prov)
        if allow_positive
        else None
    )
    if _is_direct_suppressor_expr(value_expr, prov):
        return out_prov.with_suppressor(
            name,
            allow_positive=allow_positive,
            imported_qualname=(None if isinstance(value_expr, ast.Call) else target_qual),
        )
    if value_expr is not None:
        matched_wc = (
            _find_ctx_manager_wildcard_match(
                value_expr, prov, extra_non_suppressing_ctx_managers
            )
            if (allow_positive and extra_non_suppressing_ctx_managers)
            else None
        )
        wc_qual = (
            _format_ctx_manager_display_name(value_expr, prov)
            if matched_wc is not None
            else None
        )
        if _is_proven_non_suppressing_call(
            value_expr,
            prov,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        ) or (
            isinstance(value_expr, ast.Name)
            and value_expr.id in prov.non_suppressor_instances
            and value_expr.id not in prov.suppressors
        ):
            is_pure_inst = _is_pure_non_mutating_ctx_expr(value_expr, prov)
            inst_qual = target_qual or wc_qual
            if (
                inst_qual is None
                and allow_positive
                and isinstance(value_expr, ast.Name)
                and value_expr.id in prov.non_suppressor_instances
            ):
                for alias, qual in prov.imported_symbols:
                    if alias == value_expr.id and qual:
                        inst_qual = qual
                        break
            return out_prov.with_non_suppressor_instance(
                name,
                allow_positive=allow_positive,
                imported_qualname=inst_qual,
                wildcard_pattern=matched_wc,
                is_pure_non_mutating=is_pure_inst,
            )
        if _is_proven_non_suppressing_target_expr(
            value_expr,
            prov,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        ):
            open_qual = (
                "builtins.open"
                if (
                    allow_positive
                    and target_qual is None
                    and _is_builtin_or_io_open_target(value_expr, prov)
                )
                else (target_qual or wc_qual)
            )
            return out_prov.with_non_suppressor(
                name,
                allow_positive=allow_positive,
                imported_qualname=open_qual,
                wildcard_pattern=matched_wc,
            )
        if allow_positive and _is_pathlib_path_expr(value_expr, prov):
            return out_prov.with_imported_symbol(
                name, "pathlib.Path", allow_positive=True
            )
        if _looks_like_suppressing_ctx_manager(value_expr, prov):
            return out_prov.with_suspicious_alias(name)
    return out_prov.clear_name(name)


def _snapshot_rhs_expr_provs(
    value_expr: ast.AST,
    prov: _SuppressProvenance,
    *,
    allow_positive: bool,
    extra_non_suppressing_ctx_managers: AbstractSet[str],
    _depth: int = 0,
) -> Tuple[_SuppressProvenance, Dict[int, _SuppressProvenance]]:
    """Evaluates value_expr left-to-right, snapshotting per-element and call-callee provenance."""
    snapshots: Dict[int, _SuppressProvenance] = {}
    if _depth > 32:
        post, mid = _update_suppress_provenance_from_expr_walrus_with_mid(
            (value_expr,),
            prov,
            allow_positive=allow_positive,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        )
        snapshots[id(value_expr)] = mid
        return post, snapshots
    if isinstance(value_expr, ast.NamedExpr):
        val_post, val_snaps = _snapshot_rhs_expr_provs(
            value_expr.value,
            prov,
            allow_positive=allow_positive,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
            _depth=_depth + 1,
        )
        snapshots.update(val_snaps)
        val_head_prov = val_snaps.get(id(value_expr.value), val_post)
        if isinstance(value_expr.target, ast.Name):
            bound = _bind_expr_target_provenance(
                val_head_prov,
                value_expr.target.id,
                value_expr.value,
                allow_positive=allow_positive,
                extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                target_prov=val_post,
            )
            post = (
                bound
                if allow_positive
                else val_post.merge_branch_conservative(bound)
            )
        else:
            post = val_post
        snapshots[id(value_expr)] = val_head_prov
        return post, snapshots
    if isinstance(value_expr, ast.Call):
        func_prov, func_mid = _update_suppress_provenance_from_expr_walrus_with_mid(
            (value_expr.func,),
            prov,
            allow_positive=allow_positive,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        )
        arg_exprs = tuple(value_expr.args) + tuple(
            kw.value for kw in value_expr.keywords if kw.value is not None
        )
        post, arg_mid = _update_suppress_provenance_from_expr_walrus_with_mid(
            arg_exprs,
            func_prov,
            allow_positive=allow_positive,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        )
        if post.cross_scope_mutated and not _is_pure_non_mutating_ctx_call(
            value_expr, func_prov
        ):
            post = post.apply_cross_scope_invalidation()
        if isinstance(
            value_expr.func, (ast.Name, ast.Attribute)
        ) and _is_proven_non_suppressing_call(
            value_expr,
            func_prov,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        ):
            snapshots[id(value_expr)] = func_prov
        else:
            snapshots[id(value_expr)] = func_mid.merge_branch_conservative(arg_mid)
        return post, snapshots
    if isinstance(value_expr, (ast.Tuple, ast.List)):
        cur_prov = prov
        merged_prov = prov
        for elt in value_expr.elts:
            elt_inner = elt.value if isinstance(elt, ast.Starred) else elt
            cur_prov, elt_snaps = _snapshot_rhs_expr_provs(
                elt_inner,
                cur_prov,
                allow_positive=allow_positive,
                extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                _depth=_depth + 1,
            )
            snapshots.update(elt_snaps)
            elt_snap = elt_snaps.get(id(elt_inner))
            if elt_snap is not None:
                merged_prov = merged_prov.merge_branch_conservative(elt_snap)
            merged_prov = merged_prov.merge_branch_conservative(cur_prov)
        snapshots[id(value_expr)] = merged_prov
        return cur_prov, snapshots
    post, mid = _update_suppress_provenance_from_expr_walrus_with_mid(
        (value_expr,),
        prov,
        allow_positive=allow_positive,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    snapshots[id(value_expr)] = mid
    return post, snapshots


def _bind_assign_target_provenance(
    rhs_prov: _SuppressProvenance,
    target: ast.AST,
    value_expr: Optional[ast.AST],
    *,
    allow_positive: bool,
    extra_non_suppressing_ctx_managers: AbstractSet[str],
    target_prov: _SuppressProvenance,
    expr_prov_snapshots: Optional[Mapping[int, _SuppressProvenance]] = None,
) -> _SuppressProvenance:
    """Binds assignment target provenance left-to-right, advancing non-Name target expressions in order."""
    prov = target_prov
    stack: List[Tuple[ast.AST, Optional[ast.AST], bool, _SuppressProvenance]] = [
        (target, value_expr, False, rhs_prov)
    ]
    while stack:
        curr_target, curr_value, fallback_susp, fallback_prov = stack.pop()
        while isinstance(curr_value, ast.NamedExpr):
            curr_value = curr_value.value
        val_prov = (
            expr_prov_snapshots.get(id(curr_value), fallback_prov)
            if (expr_prov_snapshots is not None and curr_value is not None)
            else fallback_prov
        )
        if isinstance(curr_target, ast.Starred):
            elt_susp = fallback_susp or _unpack_fallback_rhs_is_suspicious(
                curr_value, val_prov
            )
            stack.append((curr_target.value, None, elt_susp, val_prov))
            continue
        if isinstance(curr_target, ast.Name):
            if curr_value is not None:
                prov = _bind_expr_target_provenance(
                    val_prov,
                    curr_target.id,
                    curr_value,
                    allow_positive=allow_positive,
                    extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                    target_prov=prov,
                )
            elif fallback_susp:
                prov = prov.with_suspicious_alias(curr_target.id)
            else:
                prov = prov.clear_name(curr_target.id)
            continue
        if isinstance(curr_target, (ast.Tuple, ast.List)):
            matched_pairs = (
                _match_sequence_unpack_pairs(
                    curr_target, curr_value, allow_starred_target=True
                )
                if curr_value is not None
                else None
            )
            if matched_pairs is not None:
                stack.extend(
                    (t_elt, v_elt, False, val_prov)
                    for t_elt, v_elt in reversed(matched_pairs)
                )
            else:
                elt_susp = fallback_susp or _unpack_fallback_rhs_is_suspicious(
                    curr_value, val_prov
                )
                stack.extend(
                    (elt, None, elt_susp, val_prov)
                    for elt in reversed(curr_target.elts)
                )
            continue
        prov = _advance_prov_through_exprs(
            (curr_target,),
            prov,
            allow_positive=allow_positive,
            extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
        )
    return prov


def _advance_clause_entry_prov(
    prov: _SuppressProvenance,
    header_expr: Any,
    bound_names: Iterable[str],
    *,
    bind_before_header: bool = False,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> _SuppressProvenance:
    """Advances provenance through a clause header expression and clears clause-bound names."""
    if bind_before_header:
        for b_name in bound_names:
            prov = prov.clear_name(b_name)
    prov = _advance_prov_through_opt_expr(
        header_expr,
        prov,
        allow_positive=False,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    if not bind_before_header:
        for b_name in bound_names:
            prov = prov.clear_name(b_name)
    return prov


def _merge_prior_clause_guard_and_binds(
    prov: _SuppressProvenance,
    prior_hdr: Any,
    prior_bound: Iterable[str],
    *,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> _SuppressProvenance:
    """Conservatively merges effects of evaluating a prior failed clause's bindings and guard/type."""
    branch = prov
    for b_name in prior_bound:
        branch = branch.clear_name(b_name)
    branch = _advance_clause_entry_prov(
        branch,
        prior_hdr,
        (),
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    return prov if branch is prov else prov.merge_branch_conservative(branch)


def _advance_prov_through_exprs(
    exprs: Sequence[ast.AST],
    prov: _SuppressProvenance,
    *,
    allow_positive: bool,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> _SuppressProvenance:
    """Updates provenance across shallow expression roots in evaluation order."""
    if not exprs:
        return prov
    return _update_suppress_provenance_from_expr_walrus(
        exprs,
        prov,
        allow_positive=allow_positive,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )


def _advance_prov_through_opt_expr(
    expr: Any,
    prov: _SuppressProvenance,
    *,
    allow_positive: bool,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> _SuppressProvenance:
    """Updates provenance across an optional header expression (walrus + cross-scope call check)."""
    if not isinstance(expr, ast.AST):
        return prov
    return _advance_prov_through_exprs(
        (expr,),
        prov,
        allow_positive=allow_positive,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )


def _advance_prov_through_match_subject(
    stmt: ast.AST,
    prov: _SuppressProvenance,
    *,
    allow_positive: bool,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> Tuple[_SuppressProvenance, _SuppressProvenance]:
    """Evaluates a Match statement subject, returning (post_prov, conservative_subject_prov)."""
    subj = getattr(stmt, "subject", None)
    if not isinstance(subj, ast.AST):
        return prov, prov
    post_prov, subj_mid = _update_suppress_provenance_from_expr_walrus_with_mid(
        (subj,),
        prov,
        allow_positive=allow_positive,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    return post_prov, subj_mid.merge_branch_conservative(post_prov)


def _is_literal_non_mutating_iter(expr: ast.AST) -> bool:
    """Returns True when iterating expr cannot invoke user __iter__/__next__ callbacks."""
    if isinstance(expr, ast.Constant):
        return isinstance(expr.value, (str, bytes))
    if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
        return not any(isinstance(elt, ast.Starred) for elt in expr.elts)
    if isinstance(expr, ast.Dict):
        return all(k is not None for k in expr.keys)
    return False


def _advance_prov_through_target_leaves(
    targets: Sequence[ast.AST],
    prov: _SuppressProvenance,
    *,
    allow_positive: bool,
    is_conditional: bool = False,
    leaf_name_mode: str = "clear",
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> _SuppressProvenance:
    """Evaluates target expressions and updates bound Name leaves in exact left-to-right Python order."""
    cur = prov
    for target in targets:
        for leaf in _iter_target_leaves(target):
            if isinstance(leaf, ast.Name):
                if leaf_name_mode == "suppress":
                    next_p = cur.with_suppressor(leaf.id, allow_positive=True)
                elif leaf_name_mode == "suspicious":
                    next_p = cur.with_suspicious_alias(leaf.id)
                else:
                    next_p = cur.clear_name(leaf.id)
                cur = cur.merge_branch_conservative(next_p) if is_conditional else next_p
            else:
                expr_p = _advance_prov_through_exprs(
                    (leaf,),
                    cur,
                    allow_positive=allow_positive and not is_conditional,
                    extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
                )
                cur = cur.merge_branch_conservative(expr_p) if is_conditional else expr_p
    return cur


def _advance_prov_through_for_header(
    stmt: Union[ast.For, ast.AsyncFor],
    prov: _SuppressProvenance,
    *,
    allow_positive: bool,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> Tuple[_SuppressProvenance, _SuppressProvenance]:
    """Returns (post_iter_prov, post_target_prov) after evaluating a For/AsyncFor header."""
    post_iter, mid_iter = _update_suppress_provenance_from_expr_walrus_with_mid(
        (stmt.iter,),
        prov,
        allow_positive=allow_positive,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    if post_iter.cross_scope_mutated and (
        isinstance(stmt, ast.AsyncFor) or not _is_literal_non_mutating_iter(stmt.iter)
    ):
        post_iter = post_iter.apply_cross_scope_invalidation()
    iter_eval_prov = mid_iter.merge_branch_conservative(post_iter)
    leaf_mode = _classify_iter_target_leaf_mode(stmt.iter, stmt.target, iter_eval_prov)
    post_target = _advance_prov_through_target_leaves(
        (stmt.target,),
        post_iter,
        allow_positive=False,
        is_conditional=False,
        leaf_name_mode=leaf_mode,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    return post_iter, post_target


def _update_import_stmt_provenance(
    stmt: Union[ast.Import, ast.ImportFrom],
    prov: _SuppressProvenance,
    *,
    allow_positive: bool,
) -> _SuppressProvenance:
    """Updates provenance for ast.Import and ast.ImportFrom statements."""
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            if bound == "*":
                prov = prov.with_star_import()
                continue
            target_qual = (
                alias.name if alias.asname is not None else alias.name.split(".", 1)[0]
            )
            if alias.name in _STDLIB_NON_SUPPRESSING_MODULES and (
                alias.asname is not None or "." not in alias.name
            ):
                prov = prov.with_stdlib_module(
                    bound, alias.name, allow_positive=allow_positive
                )
            elif allow_positive and bound not in _SHADOWABLE_BUILTIN_CTX_NAMES:
                prov = prov.with_imported_symbol(
                    bound, target_qual, allow_positive=allow_positive
                )
            else:
                prov = prov.clear_name(bound)
        return prov

    level = int(getattr(stmt, "level", 0) or 0)
    mod_name = stmt.module or ""
    is_abs_mod = level == 0 and bool(mod_name)
    rel_prefix = "." * level if level > 0 else ""
    allowed_nonsup = (
        _STDLIB_NON_SUPPRESSING_MODULES.get(mod_name, frozenset())
        if is_abs_mod
        else frozenset()
    )
    for alias in stmt.names:
        if alias.name == "*":
            prov = prov.with_star_import()
            continue
        bound = alias.asname or alias.name
        if is_abs_mod:
            imp_qual: Optional[str] = f"{mod_name}.{alias.name}"
        elif level > 0:
            imp_qual = (
                f"{rel_prefix}{mod_name}.{alias.name}"
                if mod_name
                else f"{rel_prefix}{alias.name}"
            )
        else:
            imp_qual = None
        if alias.name in allowed_nonsup:
            prov = prov.with_non_suppressor(
                bound,
                allow_positive=allow_positive,
                imported_qualname=imp_qual,
            )
        elif alias.name in _SUPPRESSING_CTX_MANAGER_NAMES:
            prov = prov.with_suppressor(
                bound,
                allow_positive=allow_positive,
                imported_qualname=imp_qual,
            )
        elif is_abs_mod and imp_qual in _STDLIB_NON_SUPPRESSING_MODULES:
            prov = prov.with_stdlib_module(
                bound,
                cast(str, imp_qual),
                allow_positive=allow_positive,
            )
        elif (
            alias.name != "catch_warnings"
            and _ident_has_suspicious_suppress_token(alias.name)
        ):
            prov = prov.with_suspicious_alias(
                bound,
                allow_positive=allow_positive,
                imported_qualname=(
                    imp_qual
                    if (
                        imp_qual is not None
                        and bound not in _SHADOWABLE_BUILTIN_CTX_NAMES
                    )
                    else None
                ),
            )
        elif (
            imp_qual is not None
            and allow_positive
            and bound not in _SHADOWABLE_BUILTIN_CTX_NAMES
        ):
            prov = prov.with_imported_symbol(
                bound,
                imp_qual,
                allow_positive=allow_positive,
            )
        else:
            prov = prov.clear_name(bound)
    return prov


def _apply_match_subject_taint(
    prov: _SuppressProvenance,
    subject: Optional[ast.AST],
    pattern: Optional[ast.AST],
    bound_names: Iterable[str],
    *,
    subject_prov: Optional[_SuppressProvenance] = None,
) -> Tuple[_SuppressProvenance, Tuple[str, ...]]:
    """Propagates suppressor or suspicious-alias taint from a Match subject into pattern-bound names."""
    names_tuple = tuple(bound_names)
    if not names_tuple or not isinstance(subject, ast.AST):
        return prov, names_tuple
    eval_prov = prov if subject_prov is None else subject_prov
    subj_is_sup = _is_suppress_alias_target_expr(subject, eval_prov)
    subj_is_susp = not subj_is_sup and _unpack_fallback_rhs_is_suspicious(
        subject, eval_prov
    )
    if not (subj_is_sup or subj_is_susp):
        return prov, names_tuple
    is_direct_capture = (
        subj_is_sup
        and pattern is not None
        and type(pattern).__name__ == "MatchAs"
        and getattr(pattern, "pattern", None) is None
        and isinstance(getattr(pattern, "name", None), str)
    )
    tainted = prov
    for b_name in names_tuple:
        if is_direct_capture:
            tainted = tainted.with_suppressor(b_name, allow_positive=True)
        else:
            tainted = tainted.with_suspicious_alias(b_name)
    return tainted, ()


def _advance_match_prior_clause_prov(
    prior_prov: _SuppressProvenance,
    clause: _CompoundClause,
    subject: Optional[ast.AST],
    *,
    subject_prov: _SuppressProvenance,
    extra_non_suppressing_ctx_managers: AbstractSet[str] = frozenset(),
) -> _SuppressProvenance:
    """Advances prior-case match provenance across a failed case clause and subject taint."""
    branch, rem_binds = _apply_match_subject_taint(
        prior_prov,
        subject,
        clause.pattern,
        clause.bound_names,
        subject_prov=subject_prov,
    )
    branch = _advance_clause_entry_prov(
        branch,
        clause.guard_or_header,
        rem_binds,
        bind_before_header=True,
        extra_non_suppressing_ctx_managers=extra_non_suppressing_ctx_managers,
    )
    return (
        prior_prov
        if branch is prior_prov
        else prior_prov.merge_branch_conservative(branch)
    )


def _finalize_handler_provenance(
    handler_prov: _SuppressProvenance,
    handler_mid_prov: _SuppressProvenance,
    handler_name: Optional[str],
    final_prov: _SuppressProvenance,
    mid_prov: _SuppressProvenance,
) -> Tuple[
    _SuppressProvenance,
    _SuppressProvenance,
    _SuppressProvenance,
    _SuppressProvenance,
]:
    """Clears an except-handler bound name and folds exit/mid provenance into accumulators."""
    h_exit = (
        handler_prov.clear_name(handler_name)
        if isinstance(handler_name, str)
        else handler_prov
    )
    h_mid = (
        handler_mid_prov.clear_name(handler_name)
        if isinstance(handler_name, str)
        else handler_mid_prov
    )
    next_final = final_prov.merge_branch_conservative(h_exit)
    next_mid = mid_prov.merge_branch_conservative(h_mid).merge_branch_conservative(
        h_exit
    )
    return h_exit, h_mid, next_final, next_mid
