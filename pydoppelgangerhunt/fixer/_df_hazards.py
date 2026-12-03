"""Control flow, enclosing block hazards, and downstream read collection.

Provides hazard checks for try/except/finally, with-blocks, and loop-carried
dependencies, as well as downstream read identification within lexical scopes.
"""

from __future__ import annotations

import ast
import builtins
import logging
from typing import AbstractSet, Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from pydoppelgangerhunt.config import (
    resolve_closure_strictness_mode,
    should_warn_closure_event,
)
from pydoppelgangerhunt._ast_compat import (
    is_try_or_trystar_node,
    is_trystar_node,
)
from pydoppelgangerhunt.fixer._df_cfg import (
    _block_unconditionally_terminates,
    _finally_may_suppress_active_exception,
)
from pydoppelgangerhunt.fixer._df_cache import (
    _CALLABLE_UNIT_KINDS,
    _MAX_DOWNSTREAM_CACHE_SIZE,
    _SessionBucket,
    _build_downstream_cache_key,
    _coerce_string_frozenset,
    _downstream_cache_lock,
    _downstream_reads_cache,
    _extract_unit_end_col,
    _extract_unit_start_col,
    _get_or_compute_scope_cached,
    _get_or_parse_tree,
    _get_valid_unit_bounds,
    _parse_source_tree,
    _store_lru_cache_entry,
    analysis_session,
)
from pydoppelgangerhunt.parser import iter_nested_scope_header_nodes
from pydoppelgangerhunt.fixer._df_span_index import _resolve_unit_ast_end_col
from pydoppelgangerhunt.fixer._df_closures import (
    _collect_pre_unit_closures,
    _extract_scope_escaping_bindings,
    _extract_scope_local_names,
    _extract_single_node_local_names,
    _node_strictly_encloses_bounds,
)
from pydoppelgangerhunt.fixer._df_visitors import (
    _DownstreamReadVisitor,
    _StrictPostLineVisitor,
    _VisitorPassMode,
    _extract_direct_or_builtin_callee_name,
    _extract_scope_stmts,
    _extract_unit_live_in_names,
    _is_ast_node_within_unit_bounds,
)
from pydoppelgangerhunt.fixer.source import _find_innermost_enclosing_node
from pydoppelgangerhunt.unit_boundary import resolve_unit_kind

logger = logging.getLogger(__name__)

_BUILTIN_NAMES: Set[str] = set(dir(builtins))


def _unit_lies_in_callable_header_expr(
    node: ast.AST,
    u_start: int,
    u_end: int,
    u_start_col: Optional[int],
    u_end_col: Optional[int],
) -> bool:
    """Returns True when unit lies on a decorator line before def or within a callable header expression."""
    def_lineno = getattr(node, "lineno", None)
    if isinstance(def_lineno, int) and u_end < def_lineno:
        return True
    return any(
        _is_ast_node_within_unit_bounds(
            hdr,
            u_start,
            u_end,
            u_end_col=u_end_col,
            u_start_col=u_start_col,
        )
        or _node_strictly_encloses_bounds(
            hdr,
            u_start,
            u_end,
            u_start_col=u_start_col,
            u_end_col=u_end_col,
        )
        for hdr in (
            *iter_nested_scope_header_nodes(node),
            *getattr(node, "type_params", ()),
        )
    )


def _resolve_downstream_scope_node(
    source_text: str,
    unit: Dict[str, Any],
    tree: Optional[ast.AST],
) -> Optional[ast.AST]:
    """Resolves the innermost enclosing function AST node whose body encloses unit, or falls back to module scope."""
    parsed = _parse_source_tree(source_text, tree=tree)
    if parsed is None:
        return None
    bounds = _get_valid_unit_bounds(unit)
    if bounds is None:
        enc = _find_innermost_enclosing_node(
            source_text, unit, (ast.FunctionDef, ast.AsyncFunctionDef), tree=parsed
        )
        return enc[0] if enc is not None else parsed
    u_start, u_end = bounds
    u_start_col = _extract_unit_start_col(unit)
    u_end_col = _extract_unit_end_col(unit)
    best_node: Optional[ast.AST] = None
    best_span: Optional[int] = None
    for node in ast.walk(parsed):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        decs = getattr(node, "decorator_list", ())
        n_start = min(
            [getattr(node, "lineno", 0) or 0]
            + [getattr(d, "lineno", 0) or 0 for d in decs if getattr(d, "lineno", None)]
        )
        n_end = getattr(node, "end_lineno", None) or getattr(node, "lineno", 0) or 0
        if not (n_start <= u_start and u_end <= n_end):
            continue
        def_lineno = getattr(node, "lineno", n_start) or n_start
        node_col = getattr(node, "col_offset", 0) or 0
        matches_whole_callable = (
            u_start in (n_start, def_lineno)
            and u_end == n_end
            and (
                def_lineno < n_end
                or u_start_col is None
                or u_start_col <= node_col
            )
        )
        is_callable_unit = resolve_unit_kind(unit) in _CALLABLE_UNIT_KINDS
        if matches_whole_callable and not is_callable_unit:
            continue
        if not (
            matches_whole_callable and is_callable_unit
        ) and _unit_lies_in_callable_header_expr(
            node, u_start, u_end, u_start_col, u_end_col
        ):
            continue
        span = n_end - n_start
        if best_span is None or span < best_span:
            best_span = span
            best_node = node
    return best_node if best_node is not None else parsed


def _find_enclosing_loops(
    scope_node: ast.AST,
    u_start: int,
    u_end: int,
    u_start_col: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Detects loops enclosing the unit boundaries for loop-carried dependence analysis."""
    def _compute() -> List[Tuple[int, int, int]]:
        loops: List[Tuple[int, int, int]] = []
        for node in ast.walk(scope_node):
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                l_start = getattr(node, "lineno", None) or 0
                l_end = getattr(node, "end_lineno", None) or l_start
                l_col = getattr(node, "col_offset", 0) or 0
                if l_start <= 0 or l_end <= 0:
                    continue
                loops.append((int(l_start), int(l_end), int(l_col)))
        return loops

    cached_loops = _get_or_compute_scope_cached(
        _SessionBucket.LOOPS, scope_node, _compute
    )
    return [
        (l_start, l_end)
        for l_start, l_end, l_col in cached_loops
        if l_start <= u_start
        and u_end <= l_end
        and (
            (l_start, l_end) != (u_start, u_end)
            or (u_start_col is not None and l_col < u_start_col)
        )
    ]


def _stmt_definitely_terminates(stmt: ast.stmt, *, _depth: int = 0) -> bool:
    """Checks whether an AST statement unconditionally exits execution."""
    return _block_unconditionally_terminates(
        (stmt,), include_try=True, _depth=_depth
    )


def _block_definitely_terminates(stmts: Sequence[ast.stmt], *, _depth: int = 0) -> bool:
    """Checks whether any statement in a sequence unconditionally terminates execution."""
    return _block_unconditionally_terminates(stmts, include_try=True, _depth=_depth)


def _stmts_enclose_unit(stmts: Sequence[ast.stmt], u_start: int, u_end: int) -> bool:
    """Checks whether a sequence of AST statements spans and encloses the unit's line range."""
    if not stmts:
        return False
    valid_starts = [
        int(getattr(s, "lineno", 0))
        for s in stmts
        if getattr(s, "lineno", None) is not None and getattr(s, "lineno", 0) > 0
    ]
    if not valid_starts:
        return False
    s_start = min(valid_starts)
    valid_ends = [
        int(getattr(s, "end_lineno", None) or getattr(s, "lineno", None) or s_start)
        for s in stmts
        if getattr(s, "end_lineno", None) is not None or getattr(s, "lineno", None) is not None
    ]
    if not valid_ends:
        return False
    s_end = max(valid_ends)
    return s_start <= u_start and u_end <= s_end


def _collect_scope_dynamic_read_aliases(
    scope_node: ast.AST,
    *,
    is_module_scope: bool,
) -> FrozenSet[str]:
    """Collects local alias names bound to dynamic-read builtins or frame inspection helpers."""
    vis = _DownstreamReadVisitor(
        0,
        0,
        None,
        is_module_scope=is_module_scope,
    )
    _seed_downstream_visitor_locals(vis, scope_node, is_module=is_module_scope)
    for stmt in _extract_scope_stmts(scope_node):
        vis.visit(stmt)
    return frozenset(
        vis._dynamic_read_aliases | vis._activated_module_fn_refs  # pylint: disable=protected-access
    )


def _nodes_load_any_name(
    nodes: Iterable[ast.AST],
    names: Set[str],
    *,
    is_module_scope: bool = False,
    pre_unit_captured: AbstractSet[str] = frozenset(),
    dynamic_aliases: AbstractSet[str] = frozenset(),
) -> bool:
    """Checks whether any AST node observes names via load, deletion, aug-assign, reflection, or pre-unit closure."""
    has_captured_output = bool(pre_unit_captured and not names.isdisjoint(pre_unit_captured))
    dynamic_funcs = _DownstreamReadVisitor._DYNAMIC_READ_FUNCS  # pylint: disable=protected-access
    frame_attrs = _DownstreamReadVisitor._FRAME_INSPECT_ATTRS  # pylint: disable=protected-access
    for node in nodes:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if sub.id in names and isinstance(sub.ctx, (ast.Load, ast.Del)):
                    return True
                if isinstance(sub.ctx, ast.Load) and (
                    (
                        sub.id in dynamic_funcs
                        and (sub.id != "globals" or is_module_scope)
                    )
                    or sub.id in dynamic_aliases
                ):
                    return True
            elif (
                isinstance(sub, ast.AugAssign)
                and isinstance(sub.target, ast.Name)
                and sub.target.id in names
            ):
                return True
            elif isinstance(sub, ast.ImportFrom):
                if any(alias.name == "*" for alias in sub.names):
                    return True
                if sub.module in ("builtins", "__builtins__") and any(
                    a.name in dynamic_funcs and (a.name != "globals" or is_module_scope)
                    for a in sub.names
                ):
                    return True
                if (sub.module == "sys" and any(a.name == "_getframe" for a in sub.names)) or (
                    sub.module == "inspect" and any(a.name == "currentframe" for a in sub.names)
                ):
                    return True
            elif isinstance(sub, ast.Call):
                if has_captured_output:
                    return True
                func_name = _extract_direct_or_builtin_callee_name(sub.func)
                if func_name in dynamic_funcs and (
                    func_name != "globals" or is_module_scope
                ):
                    return True
            elif isinstance(sub, ast.Attribute):
                if sub.attr in frame_attrs:
                    return True
                if (
                    isinstance(sub.value, ast.Name)
                    and sub.value.id in ("builtins", "__builtins__")
                    and sub.attr in dynamic_funcs
                    and (sub.attr != "globals" or is_module_scope)
                ):
                    return True
                if has_captured_output:
                    return True
            elif has_captured_output and isinstance(
                sub,
                (
                    ast.Await,
                    ast.With,
                    ast.AsyncWith,
                    ast.For,
                    ast.AsyncFor,
                    ast.Subscript,
                ),
            ):
                return True
    return False


def _get_scope_try_and_with_blocks(
    scope_node: ast.AST,
) -> List[ast.AST]:
    """Caches all Try, TryStar, With, and AsyncWith blocks within scope."""
    def _compute() -> List[ast.AST]:
        blocks: List[ast.AST] = []
        for node in ast.walk(scope_node):
            if node is scope_node:
                continue
            if isinstance(node, (ast.With, ast.AsyncWith)) or is_try_or_trystar_node(node):
                blocks.append(node)
        return blocks

    return _get_or_compute_scope_cached(_SessionBucket.TRY_WITH, scope_node, _compute)


def _seed_downstream_visitor_locals(
    visitor: _DownstreamReadVisitor,
    scope_node: ast.AST,
    *,
    is_module: bool,
) -> None:
    """Seeds outer_bound and function-scoped shadowed dynamic builtins for a downstream visitor."""
    local_names = _extract_single_node_local_names(scope_node, include_self_name=False)
    visitor.outer_bound.update(local_names)
    if not is_module and isinstance(scope_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        fn_args = scope_node.args
        pos_params = list(getattr(fn_args, "posonlyargs", ())) + list(fn_args.args)
        pos_defaults = list(fn_args.defaults)
        default_pairs = list(
            zip(pos_params[len(pos_params) - len(pos_defaults) :], pos_defaults)
        ) + list(zip(fn_args.kwonlyargs, fn_args.kw_defaults))
        for param, default_expr in default_pairs:
            if default_expr is not None and visitor._expr_is_dynamic_read_ref(  # pylint: disable=protected-access
                default_expr
            ):
                visitor._dynamic_read_aliases.add(param.arg)  # pylint: disable=protected-access
        strict_locals = _extract_single_node_local_names(
            scope_node,
            include_globals=False,
            include_nonlocals=False,
            include_self_name=False,
        )
        visitor._shadowed_dynamic_builtins.update(  # pylint: disable=protected-access
            strict_locals & visitor._DYNAMIC_READ_FUNCS  # pylint: disable=protected-access
        )


def _execute_read_pass_with_dynamic(
    scope_node: ast.AST,
    visitor_cls: type,
    u_start: int,
    u_end: int,
    u_end_col: Optional[int],
    candidates: Optional[Set[str]],
    enclosing_loops: Sequence[Tuple[int, int]],
    pass_mode: _VisitorPassMode,
    is_module: bool,
    u_start_col: Optional[int] = None,
) -> Tuple[Set[str], bool]:
    """Runs a downstream read visitor pass over a scope node and returns (loaded_names, has_dynamic_read)."""
    visitor = visitor_cls(
        u_start,
        u_end,
        u_end_col,
        candidates=candidates,
        enclosing_loops=enclosing_loops,
        pass_mode=pass_mode,
        is_module_scope=is_module,
        u_start_col=u_start_col,
    )
    _seed_downstream_visitor_locals(visitor, scope_node, is_module=is_module)
    for stmt in _extract_scope_stmts(scope_node):
        visitor.visit(stmt)
    return set(visitor.loaded), bool(visitor.has_dynamic_read)


def _execute_read_pass(
    scope_node: ast.AST,
    visitor_cls: type,
    u_start: int,
    u_end: int,
    u_end_col: Optional[int],
    candidates: Optional[Set[str]],
    enclosing_loops: Sequence[Tuple[int, int]],
    pass_mode: _VisitorPassMode,
    is_module: bool,
    u_start_col: Optional[int] = None,
) -> Set[str]:
    """Runs a downstream read visitor pass over a scope node and returns loaded names."""
    return _execute_read_pass_with_dynamic(
        scope_node,
        visitor_cls,
        u_start,
        u_end,
        u_end_col,
        candidates,
        enclosing_loops,
        pass_mode,
        is_module,
        u_start_col=u_start_col,
    )[0]


def _scope_reads_outputs_after_line(
    scope_node: ast.AST,
    line: int,
    outputs: Set[str],
    end_col: Optional[int] = None,
    start_line: Optional[int] = None,
    start_col: Optional[int] = None,
) -> bool:
    """Checks whether any statement in the scope loads outputs after the given line,
    including loop-carried reads if the statement sits inside an enclosing loop."""
    output_set = (
        outputs if isinstance(outputs, (set, frozenset)) else set(outputs)
    )
    stmt_start = start_line if start_line is not None else line
    stmt_end = line
    escaping_bindings = _extract_scope_escaping_bindings(
        scope_node,
        stmt_start,
        stmt_end,
        u_start_col=start_col,
        u_end_col=end_col,
    )
    if not output_set.isdisjoint(escaping_bindings):
        return True
    pre_unit_captured = _collect_pre_unit_closures(
        scope_node,
        stmt_start,
        candidates=output_set,
        u_start_col=start_col,
    )
    if not output_set.isdisjoint(pre_unit_captured):
        return True
    enclosing_loops = _find_enclosing_loops(scope_node, stmt_start, stmt_end)
    is_module = isinstance(scope_node, ast.Module)

    after_reads, after_has_dynamic = _execute_read_pass_with_dynamic(
        scope_node,
        _StrictPostLineVisitor,
        stmt_end,
        stmt_end,
        end_col,
        output_set,
        enclosing_loops,
        _VisitorPassMode.AFTER_UNIT,
        is_module,
    )
    if after_has_dynamic or not output_set.isdisjoint(after_reads):
        return True

    if enclosing_loops:
        loop_visitor = _DownstreamReadVisitor(
            stmt_start,
            stmt_end,
            end_col,
            candidates=output_set,
            enclosing_loops=enclosing_loops,
            pass_mode=_VisitorPassMode.LOOP_CARRIED,
            is_module_scope=is_module,
        )
        _seed_downstream_visitor_locals(loop_visitor, scope_node, is_module=is_module)
        for stmt in _extract_scope_stmts(scope_node):
            loop_visitor.visit(stmt)
        if not output_set.isdisjoint(loop_visitor.loaded):
            return True
        if loop_visitor.has_dynamic_read:
            return True
        live_ins = _extract_unit_live_in_names(
            scope_node,
            stmt_start,
            stmt_end,
            end_col,
            candidates=output_set,
        )
        loop_killed = (
            loop_visitor.unit_entry_killed
            if loop_visitor.unit_entry_killed is not None
            else set()
        )
        if not output_set.isdisjoint(live_ins - loop_killed):
            return True

    return False


def _compound_stmt_reads_outputs_after(
    scope_node: ast.AST,
    node: ast.AST,
    stmts: Sequence[ast.AST],
    outputs: Set[str],
) -> bool:
    """Checks whether outputs are read downstream of an enclosing compound statement."""
    end_raw = getattr(node, "end_lineno", None)
    end_col_raw = getattr(node, "end_col_offset", None)
    start_col_raw = getattr(node, "col_offset", None)
    b_end = max(
        (
            int(getattr(s, "end_lineno", None) or getattr(s, "lineno", 0) or 0)
            for s in stmts
        ),
        default=0,
    )
    s_start = getattr(node, "lineno", None) or 1
    s_end = end_raw if isinstance(end_raw, int) else b_end
    s_end_col = end_col_raw if isinstance(end_col_raw, int) else None
    s_start_col = start_col_raw if isinstance(start_col_raw, int) else None
    return _scope_reads_outputs_after_line(
        scope_node,
        s_end,
        outputs,
        end_col=s_end_col,
        start_line=s_start,
        start_col=s_start_col,
    )


def _enclosing_try_reads_outputs(
    scope_node: Optional[ast.AST],
    u_start: int,
    u_end: int,
    outputs: Set[str],
) -> bool:
    """Returns True if unit is inside an enclosing try, else, or except block whose
    handlers/finally read outputs, or whose handlers fall through and outputs are read
    downstream of the try block, or inside any enclosing with or async with block whose
    outputs are read downstream. Any enclosing with block whose outputs are read downstream
    fails closed because context manager exit on premature termination or cleanup hazards
    cannot be assumed safe across arbitrary context managers (including locks, transactions,
    and streams)."""
    if scope_node is None or not outputs:
        return False
    is_module_scope = isinstance(scope_node, ast.Module)
    dynamic_aliases = _collect_scope_dynamic_read_aliases(
        scope_node, is_module_scope=is_module_scope
    )
    pre_unit_captured = _collect_pre_unit_closures(
        scope_node,
        u_start,
        candidates=outputs,
    )
    try:
        for node in _get_scope_try_and_with_blocks(scope_node):
            if isinstance(node, (ast.With, ast.AsyncWith)):
                with_body = getattr(node, "body", [])
                if _stmts_enclose_unit(with_body, u_start, u_end):
                    if pre_unit_captured and not outputs.isdisjoint(pre_unit_captured):
                        return True
                    # Check if outputs are read downstream of the with block
                    # (where an exception-swallowing context manager resumes)
                    if _compound_stmt_reads_outputs_after(
                        scope_node, node, with_body, outputs
                    ):
                        return True
                continue

            if is_try_or_trystar_node(node):
                body_nodes = getattr(node, "body", [])
                orelse_nodes = getattr(node, "orelse", [])
                handlers = getattr(node, "handlers", [])
                finalbody_nodes = getattr(node, "finalbody", [])

                in_body = _stmts_enclose_unit(body_nodes, u_start, u_end)
                in_orelse = _stmts_enclose_unit(orelse_nodes, u_start, u_end)
                in_handler_idx: Optional[int] = None
                for h_idx, h_node in enumerate(handlers):
                    if _stmts_enclose_unit(getattr(h_node, "body", []), u_start, u_end):
                        in_handler_idx = h_idx
                        break
                in_handler = in_handler_idx is not None

                if not (in_body or in_orelse or in_handler):
                    continue

                def _reads_any(target_nodes: Sequence[ast.AST]) -> bool:
                    return _nodes_load_any_name(
                        target_nodes,
                        outputs,
                        is_module_scope=is_module_scope,
                        pre_unit_captured=pre_unit_captured,
                        dynamic_aliases=dynamic_aliases,
                    )

                # In body, else, or except blocks, finally executes on abnormal exit (e.g. gen.close()).
                # If finally reads needed outputs, reject to prevent silent data loss or
                # UnboundLocalError.
                if _reads_any(finalbody_nodes):
                    return True

                all_try_stmts = (
                    list(body_nodes)
                    + [s for h in handlers for s in getattr(h, "body", [])]
                    + list(orelse_nodes)
                    + list(finalbody_nodes)
                )

                # A finally block containing break/continue/return cancels pending exceptions
                # (including gen.throw / GeneratorExit) and can resume execution downstream.
                if finalbody_nodes and _finally_may_suppress_active_exception(
                    finalbody_nodes
                ):
                    if _compound_stmt_reads_outputs_after(
                        scope_node, node, all_try_stmts, outputs
                    ):
                        return True

                # If unit is inside try body (or a TryStar handler with subsequent handlers),
                # exceptions can jump to subsequent handlers.
                reachable_handlers = (
                    handlers
                    if in_body
                    else (
                        handlers[in_handler_idx + 1 :]
                        if (in_handler_idx is not None and is_trystar_node(node))
                        else []
                    )
                )
                if reachable_handlers:
                    handler_nodes: List[ast.AST] = []
                    for handler in reachable_handlers:
                        handler_nodes.extend(getattr(handler, "body", []))
                        if getattr(handler, "type", None):
                            handler_nodes.append(handler.type)
                    if _reads_any(handler_nodes):
                        return True

                    # If any reachable handler can fall through (e.g. swallows GeneratorExit or
                    # exceptions without re-raising or returning), check if any needed output is
                    # read downstream of the enclosing try block.
                    if any(
                        not _block_definitely_terminates(h.body)
                        for h in reachable_handlers
                    ):
                        if _compound_stmt_reads_outputs_after(
                            scope_node, node, all_try_stmts, outputs
                        ):
                            return True
        return False
    except RecursionError:
        return True


def _merge_pre_unit_closure_reads(
    loaded: Set[str],
    pre_unit_captured_reads: Set[str],
    candidates: Optional[Set[str]],
) -> None:
    """Merges escaping pre-unit closure free reads into live downstream names fail-closed."""
    if candidates is not None:
        effective_captured = pre_unit_captured_reads & candidates
        if effective_captured:
            logger.debug(
                "Captured pre-unit closure candidate reads (fail-closed callback protection): %s",
                sorted(effective_captured),
            )
        loaded.update(effective_captured)
    else:
        if pre_unit_captured_reads:
            logger.debug(
                "Captured pre-unit closure reads (fail-closed callback protection): %s",
                sorted(pre_unit_captured_reads),
            )
        loaded.update(pre_unit_captured_reads)


def collect_downstream_read_names(
    source_text: str,
    unit: Dict[str, Any],
    candidates: Optional[Set[str]] = None,
    *,
    tree: Optional[ast.AST] = None,
    closure_strictness: str = "strict",
    source_digest: Optional[str] = None,
    unit_inputs: Optional[Set[str]] = None,
) -> Optional[Set[str]]:
    """Identifies variable names loaded downstream of a unit within its lexical execution scope.

    Module-Level Fallback:
    When a unit is defined at top-level module scope (having no enclosing FunctionDef),
    `scope_node` defaults to the module AST. All top-level function and class definitions
    prior to the unit in the module contribute their free global reads into the live candidate
    set. If an output candidate matches one of these captured names without a definite store
    beforehand, the generator subroutine will fail the definiteness check and fail closed
    (skipped during refactoring patch synthesis with a diagnostic DEBUG log).

    Args:
        source_text: The complete original Python source code.
        unit: AST unit mapping containing start and end coordinates.
        candidates: Optional set of variable names to restrict analysis to.
        tree: Optional pre-parsed module AST.
        closure_strictness: Closure strictness mode ('lenient', 'strict', or 'pedantic').
        source_digest: Optional hex SHA-256 digest of source_text (must match
            hashlib.sha256(source_text.encode('utf-8', 'replace')).hexdigest()).
        unit_inputs: Precomputed live unit inputs.
    """
    # Invariant: downstream live names originate from three distinct sources:
    # (1) post-unit statements, (2) enclosing loop-carried paths, (3) escaping pre-unit closures.
    bounds = _get_valid_unit_bounds(unit)
    if bounds is None:
        return None
    u_start, u_end = bounds
    is_lenient = resolve_closure_strictness_mode(closure_strictness) == "lenient"

    # Fast-path early out: if candidate set is explicitly empty, no outputs can match
    if candidates is not None and not candidates:
        return set()

    try:
        with analysis_session() as active_sess:
            caller_supplied_tree = tree is not None
            effective_tree = tree
            if effective_tree is None:
                effective_tree = _get_or_parse_tree(
                    source_text, source_digest=source_digest
                )

            u_end_col = _extract_unit_end_col(unit)
            scope_node: Optional[ast.AST] = None
            if u_end_col is None:
                scope_node = _resolve_downstream_scope_node(
                    source_text, unit, effective_tree
                )
                if scope_node is None:
                    return None
                u_end_col = _resolve_unit_ast_end_col(scope_node, unit)

            effective_unit_inputs = unit_inputs
            if (
                effective_unit_inputs is None
                and "inputs" in unit
                and unit["inputs"] is not None
            ):
                coerced_inputs = _coerce_string_frozenset(unit["inputs"])
                effective_unit_inputs = (
                    set(coerced_inputs) if coerced_inputs is not None else None
                )

            cache_key = _build_downstream_cache_key(
                source_text,
                unit,
                u_start,
                u_end,
                candidates,
                is_lenient,
                source_digest=source_digest,
                resolved_end_col=u_end_col,
                unit_inputs=effective_unit_inputs,
            )
            if not caller_supplied_tree:
                with _downstream_cache_lock:
                    if cache_key in _downstream_reads_cache:
                        cached = _downstream_reads_cache[cache_key]
                        _downstream_reads_cache.move_to_end(cache_key)
                        return set(cached)
            else:
                sess_key = (effective_tree, cache_key)
                cached_sess = active_sess.get(_SessionBucket.DOWNSTREAM_READS, sess_key)
                if cached_sess is not None:
                    return set(cached_sess)

            if scope_node is None:
                scope_node = _resolve_downstream_scope_node(
                    source_text, unit, effective_tree
                )
                if scope_node is None:
                    return None

            u_start_col = _extract_unit_start_col(unit)
            enclosing_loops = _find_enclosing_loops(
                scope_node,
                u_start,
                u_end,
                u_start_col=u_start_col,
            )

            if is_lenient:
                pre_unit_captured_reads: Set[str] = set()
                if should_warn_closure_event("lenient_closure_mode"):
                    logger.debug(
                        "Lenient closure mode active: suppressed pre-unit "
                        "closure read capture; escaping callback mutations "
                        "may be unobserved"
                    )
            else:
                pre_unit_captured_reads = _collect_pre_unit_closures(
                    scope_node,
                    u_start,
                    candidates=candidates,
                    u_start_col=u_start_col,
                    module_tree=effective_tree,
                )

            is_module = isinstance(scope_node, ast.Module)
            outer_locals = _extract_scope_local_names(
                scope_node,
                effective_tree,
                include_classes=False,
                include_self_name=False,
            )

            visitor = _DownstreamReadVisitor(
                u_start,
                u_end,
                u_end_col,
                candidates=candidates,
                enclosing_loops=enclosing_loops,
                pass_mode=_VisitorPassMode.AFTER_UNIT,
                is_module_scope=is_module,
                u_start_col=u_start_col,
            )
            visitor.outer_bound.update(outer_locals)
            _seed_downstream_visitor_locals(visitor, scope_node, is_module=is_module)
            scope_stmts = _extract_scope_stmts(scope_node)
            for stmt in scope_stmts:
                visitor.visit(stmt)

            loaded = set(visitor.loaded)
            loop_visitor: Optional[_DownstreamReadVisitor] = None
            if enclosing_loops:
                loop_visitor = _DownstreamReadVisitor(
                    u_start,
                    u_end,
                    u_end_col,
                    candidates=candidates,
                    enclosing_loops=enclosing_loops,
                    pass_mode=_VisitorPassMode.LOOP_CARRIED,
                    is_module_scope=is_module,
                    u_start_col=u_start_col,
                )
                loop_visitor.outer_bound.update(outer_locals)
                _seed_downstream_visitor_locals(
                    loop_visitor, scope_node, is_module=is_module
                )
                for stmt in scope_stmts:
                    loop_visitor.visit(stmt)
                loaded.update(loop_visitor.loaded)

                eff_inputs = (
                    effective_unit_inputs
                    if effective_unit_inputs is not None
                    else _extract_unit_live_in_names(
                        scope_node,
                        u_start,
                        u_end,
                        u_end_col,
                        candidates=candidates,
                        u_start_col=u_start_col,
                    )
                )
                cand_inputs = (
                    set(candidates) & eff_inputs
                    if candidates is not None
                    else set(eff_inputs)
                )
                loop_killed = (
                    loop_visitor.unit_entry_killed
                    if loop_visitor.unit_entry_killed is not None
                    else set()
                )
                loaded.update(cand_inputs - loop_killed)

            has_dynamic = visitor.has_dynamic_read or (
                loop_visitor is not None and loop_visitor.has_dynamic_read
            )
            if has_dynamic:
                if candidates is not None:
                    loaded.update(candidates)
                else:
                    explicit_locals = _extract_scope_local_names(scope_node)
                    loaded.update(explicit_locals)
                    for subnode in ast.walk(scope_node):
                        if isinstance(subnode, ast.Name) and isinstance(
                            subnode.ctx, (ast.Store, ast.Load)
                        ):
                            if subnode.id in explicit_locals or (
                                subnode.id not in _BUILTIN_NAMES
                                and not subnode.id.startswith("__")
                            ):
                                loaded.add(subnode.id)

            _merge_pre_unit_closure_reads(loaded, pre_unit_captured_reads, candidates)
            escaping_bindings = _extract_scope_escaping_bindings(
                scope_node,
                u_start,
                u_end,
                u_end_col=u_end_col,
                u_start_col=u_start_col,
            )
            if escaping_bindings:
                if candidates is not None:
                    loaded.update(escaping_bindings & candidates)
                else:
                    loaded.update(escaping_bindings - _BUILTIN_NAMES)

            if not caller_supplied_tree:
                _store_lru_cache_entry(
                    _downstream_reads_cache,
                    cache_key,
                    frozenset(loaded),
                    _MAX_DOWNSTREAM_CACHE_SIZE,
                )
            else:
                active_sess.get_or_compute(
                    _SessionBucket.DOWNSTREAM_READS,
                    (effective_tree, cache_key),
                    lambda: frozenset(loaded),
                )

            return loaded
    except RecursionError:
        return None


def has_async_generator_delegation_hazard(
    *scopes: Optional[Dict[str, Any]],
    has_outputs: bool = False,
) -> bool:
    """Checks whether scopes represent an async generator that cannot safely be delegated
    via PEP 525 async for ...: yield delegation without semantic loss (including return values,
    unpaired outputs, bidirectional yield assignments, or try/with/async with cleanup blocks
    that lose athrow/aclose propagation).

    Applies to both subroutine and whole-function async generator refactorings.
    """
    has_async_gen = any(
        bool(s.get("has_yield")) and bool(s.get("is_async"))
        for s in scopes
        if s is not None
    )
    if not has_async_gen:
        return False
    has_ret = has_outputs or any(
        bool(s.get("has_return_value")) for s in scopes if s is not None
    )
    if has_ret:
        return True
    if any(bool(s.get("has_yield_assignment")) for s in scopes if s is not None):
        return True
    if any(bool(s.get("has_try_or_with")) for s in scopes if s is not None):
        return True
    return False


is_async_generator_with_return_value = has_async_generator_delegation_hazard
