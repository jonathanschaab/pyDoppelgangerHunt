"""AST scope and downstream read visitors for lexical dataflow analysis."""

from __future__ import annotations

import ast
import builtins
from enum import Enum
import logging
from typing import (
    AbstractSet,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from pydoppelgangerhunt._ast_compat import is_trystar_node
from pydoppelgangerhunt.parser import (
    iter_func_def_annotation_nodes,
    iter_nested_scope_header_nodes,
    iter_shallow_scope_nodes,
)
from pydoppelgangerhunt.fixer._df_cfg import (  # pylint: disable=unused-import,useless-import-alias
    _CompoundClause,
    _MAX_AST_RECURSION_DEPTH as _MAX_AST_RECURSION_DEPTH,
    _block_unconditionally_terminates,
    _extract_import_bound_names,
    _extract_pattern_bound_name,
    _extract_target_bound_names,
    _extract_type_alias_name,
    _extract_type_param_names,
    _iter_target_leaves as _iter_target_leaves,
    _lower_compound_clauses,
    _scan_stmts_shallow_exits,
)

_BUILTIN_NAMES: Set[str] = set(dir(builtins))
logger = logging.getLogger(__name__)


def _record_import_names(
    node: Union[ast.Import, ast.ImportFrom], store_set: Set[str]
) -> None:
    """Extracts bound symbol names from Import or ImportFrom statements, ignoring '*'.

    Note:
        Wildcard star imports (e.g., ``from numpy import *``) cannot statically reveal their
        bound symbols without executing or resolving the module namespace. Dropping ``'*'``
        avoids polluting symbol sets with invalid identifiers. In strict closure mode,
        scopes containing wildcard imports are treated as having dynamic scope reflection,
        failing closed rather than optimistically assuming built-ins are untouched.
    """
    store_set.update(_extract_import_bound_names(node))
    if any(alias.name == "*" for alias in node.names):
        mod = getattr(node, "module", None) or "<unknown>"
        logger.debug(
            "Wildcard import detected ('from %s import *'); built-in symbol "
            "shadowing analysis remains optimistic for this scope",
            mod,
        )


def _collect_reachable_names(
    seed: str, adjacency: Mapping[str, Iterable[str]]
) -> Set[str]:
    """Computes reflexive-transitive reachable symbol names from seed in adjacency."""
    visited: Set[str] = {seed}
    worklist: List[str] = [seed]
    while worklist:
        curr = worklist.pop()
        for neighbor in adjacency.get(curr, ()):
            if neighbor not in visited:
                visited.add(neighbor)
                worklist.append(neighbor)
    return visited


def _extract_scope_stmts(scope_node: ast.AST) -> List[ast.AST]:
    """Defensively extracts statements or expression nodes from a scope's body attribute."""
    raw_body = getattr(scope_node, "body", [])
    if isinstance(raw_body, list):
        return raw_body
    if isinstance(raw_body, ast.AST):
        return [raw_body]
    return []


class _BaseScopeVisitor(ast.NodeVisitor):
    """Shared helpers for scope visitors."""

    _record_import_names = staticmethod(_record_import_names)
    _extract_pattern_bound_name = staticmethod(_extract_pattern_bound_name)

    def __init__(self) -> None:
        self._comp_targets: List[Set[str]] = []
        self._in_comp_body: int = 0
        self.globals: Set[str] = set()
        self.nonlocals: Set[str] = set()
        self.stored: Set[str] = set()
        self.load_nodes: List[ast.Name] = []

    def visit_Global(self, node: ast.Global) -> None:
        self.globals.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.nonlocals.update(node.names)

    def _is_in_comp(self, name: str) -> bool:
        return any(name in targets for targets in self._comp_targets)

    def _visit_short_circuit_boolop(self, node: ast.BoolOp, state_attr: str) -> None:
        if not node.values:
            return
        self.visit(node.values[0])
        after_first = set(getattr(self, state_attr))
        for val in node.values[1:]:
            self.visit(val)
        setattr(self, state_attr, after_first)

    def _visit_short_circuit_ifexp(self, node: ast.IfExp, state_attr: str) -> None:
        self.visit(node.test)
        before = set(getattr(self, state_attr))
        self.visit(node.body)
        body_state = set(getattr(self, state_attr))
        setattr(self, state_attr, set(before))
        self.visit(node.orelse)
        setattr(self, state_attr, body_state & set(getattr(self, state_attr)))

    def _visit_short_circuit_compare(self, node: ast.Compare, state_attr: str) -> None:
        self.visit(node.left)
        if not node.comparators:
            return
        self.visit(node.comparators[0])
        if len(node.comparators) == 1:
            return
        after_first = set(getattr(self, state_attr))
        for comp in node.comparators[1:]:
            self.visit(comp)
        setattr(self, state_attr, after_first)

    def _collect_pattern_capture_nodes(
        self, pattern: Optional[ast.AST]
    ) -> List[Tuple[str, ast.AST]]:
        if not isinstance(pattern, ast.AST):
            return []
        captures: List[Tuple[str, ast.AST]] = []
        for p_node in ast.walk(pattern):
            bound = self._extract_pattern_bound_name(p_node)
            if bound is not None:
                captures.append((bound, p_node))
        return captures

    def _traverse_isolated_cases(
        self,
        node: ast.AST,
        save_state: Callable[[], Set[str]],
        restore_state: Callable[[Set[str]], None],
        commit_pattern_binds: Optional[Callable[[_CompoundClause], None]] = None,
    ) -> None:
        self.visit(getattr(node, "subject"))
        base_state = save_state()
        for clause in _lower_compound_clauses(node):
            restore_state(set(base_state))
            if clause.pattern is not None:
                self.visit(clause.pattern)
            if commit_pattern_binds is not None:
                commit_pattern_binds(clause)
            if clause.guard_or_header is not None:
                self.visit(clause.guard_or_header)
            for stmt in clause.body:
                self.visit(stmt)
        restore_state(base_state)

    def _visit_comp_target(self, target: ast.AST, comp_set: Set[str]) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._visit_comp_target(elt, comp_set)
        elif isinstance(target, ast.Starred):
            self._visit_comp_target(target.value, comp_set)
        else:
            if isinstance(target, ast.Name):
                comp_set.add(target.id)
            self.visit(target)

    def _visit_comprehension(
        self,
        node: Union[ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp],
        *,
        include_first_iter: bool = True,
    ) -> None:
        if not node.generators:
            return
        # First generator's iter evaluates in enclosing scope (class scope if in class body)
        if include_first_iter:
            self.visit(node.generators[0].iter)
        stored_before = set(self.stored)
        comp_set: Set[str] = set()
        self._comp_targets.append(comp_set)
        self._in_comp_body += 1
        try:
            for idx, gen in enumerate(node.generators):
                if idx > 0:
                    self.visit(gen.iter)
                self._visit_comp_target(gen.target, comp_set)
                for if_expr in gen.ifs:
                    self.visit(if_expr)
            if isinstance(node, ast.DictComp):
                self.visit(node.key)
                self.visit(node.value)
            else:
                self.visit(node.elt)
        finally:
            self._in_comp_body -= 1
            self._comp_targets.pop()
            self.stored = stored_before

    def visit_comp_expr(
        self,
        node: Union[ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp],
        *,
        include_first_iter: bool = True,
    ) -> None:
        self._visit_comprehension(node, include_first_iter=include_first_iter)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node)

    def _can_store_in_class_scope(self, name: str) -> bool:
        return (
            not self._is_in_comp(name)
            and self._in_comp_body == 0
            and name not in (self.globals | self.nonlocals)
        )

    def _visit_named_expr(
        self,
        node: ast.NamedExpr,
        store_set: Set[str],
        check_comp: bool = False,
    ) -> None:
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            if not check_comp or self._can_store_in_class_scope(node.target.id):
                store_set.add(node.target.id)
        else:
            self.visit(node.target)


    @staticmethod
    def _collect_header_walrus_targets(node: ast.AST) -> Set[str]:
        """Collects NamedExpr target names in nested def/class/lambda headers (which bind in enclosing scope)."""
        return {
            curr.target.id
            for curr in iter_shallow_scope_nodes(iter_nested_scope_header_nodes(node))
            if isinstance(curr, ast.NamedExpr) and isinstance(curr.target, ast.Name)
        }

    def _visit_nested_named_scope(
        self,
        node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef],
        store_set: Set[str],
        reads_set: Set[str],
    ) -> None:
        store_set.add(node.name)
        store_set.update(self._collect_header_walrus_targets(node))
        free_reads, free_nodes = _extract_nested_scope_free_reads_with_nodes(node)
        reads_set.update(r for r in free_reads if not self._is_in_comp(r))
        self.load_nodes.extend(n for n in free_nodes if not self._is_in_comp(n.id))

    def _visit_nested_lambda(
        self,
        node: ast.Lambda,
        reads_set: Set[str],
        store_set: Optional[Set[str]] = None,
    ) -> None:
        if store_set is not None:
            store_set.update(self._collect_header_walrus_targets(node))
        free_reads, free_nodes = _extract_nested_scope_free_reads_with_nodes(node)
        reads_set.update(r for r in free_reads if not self._is_in_comp(r))
        self.load_nodes.extend(n for n in free_nodes if not self._is_in_comp(n.id))

    def _record_pattern_binding(self, node: ast.AST, store_set: Set[str]) -> None:
        self.generic_visit(node)
        bound = self._extract_pattern_bound_name(node)
        if bound is not None and not self._is_in_comp(bound):
            store_set.add(bound)

    def visit_MatchStar(self, node: ast.AST) -> None:
        self.visit_MatchAs(node)

    def visit_MatchMapping(self, node: ast.AST) -> None:
        self.visit_MatchAs(node)

    def visit_MatchAs(self, node: ast.AST) -> None:
        self.generic_visit(node)

    def _visit_type_alias_node(
        self,
        node: ast.AST,
        store_set: Set[str],
        on_free_read: Callable[[str], None],
    ) -> None:
        alias_name = _extract_type_alias_name(node)
        if alias_name is not None:
            store_set.add(alias_name)
        free_reads, free_nodes = _extract_type_alias_free_reads_with_nodes(node)
        for free in free_reads:
            on_free_read(free)
        self.load_nodes.extend(n for n in free_nodes if not self._is_in_comp(n.id))


class _FuncScopeVisitor(_BaseScopeVisitor):
    """Tracks local bindings and free variable loads escaping a nested function or lambda scope."""

    def __init__(self) -> None:
        super().__init__()
        self.params: Set[str] = set()
        self.local_stores: Set[str] = set()
        self.direct_loads: Set[str] = set()
        self.nested_free_reads: Set[str] = set()

    def visit_FunctionDef(
        self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef]
    ) -> None:
        self._visit_nested_named_scope(node, self.local_stores, self.nested_free_reads)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_nested_named_scope(node, self.local_stores, self.nested_free_reads)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_nested_lambda(node, self.nested_free_reads, self.local_stores)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._visit_named_expr(node, self.local_stores, check_comp=False)

    def visit_MatchAs(self, node: ast.AST) -> None:
        self._record_pattern_binding(node, self.local_stores)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name and not self._is_in_comp(node.name):
            self.local_stores.add(node.name)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            if not self._is_in_comp(node.target.id):
                self.direct_loads.add(node.target.id)
                self.load_nodes.append(node.target)
                self.local_stores.add(node.target.id)
        else:
            self.visit(node.target)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
            self.visit(node.target)
        elif isinstance(node.target, ast.Name):
            if bool(getattr(node, "simple", 1)) and not self._is_in_comp(
                node.target.id
            ):
                self.local_stores.add(node.target.id)
        else:
            self.visit(node.target)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            if not self._is_in_comp(node.id):
                self.local_stores.add(node.id)
        elif isinstance(node.ctx, ast.Load):
            if not self._is_in_comp(node.id):
                self.direct_loads.add(node.id)
                self.load_nodes.append(node)

    def visit_Import(self, node: ast.Import) -> None:
        self._record_import_names(node, self.local_stores)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._record_import_names(node, self.local_stores)

    def visit_TypeAlias(self, node: ast.AST) -> None:
        self._visit_type_alias_node(
            node, self.local_stores, self.nested_free_reads.add
        )


_CLASS_BODY_NESTED_SCOPE_TYPES: Tuple[type, ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _extract_direct_or_builtin_callee_name(func: ast.AST) -> Optional[str]:
    """Returns callee name when func is a bare Name or builtins/__builtins__ attribute."""
    if isinstance(func, ast.Name):
        return func.id
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in ("builtins", "__builtins__")
    ):
        return func.attr
    return None


def _collect_class_body_shallow_deletions(stmts: Sequence[ast.AST]) -> Set[str]:
    """Collects names deleted in class-body statements outside nested scopes."""
    deleted: Set[str] = set()
    stack: List[ast.AST] = list(stmts)
    while stack:
        curr = stack.pop()
        if isinstance(curr, _CLASS_BODY_NESTED_SCOPE_TYPES):
            continue
        if isinstance(curr, ast.Delete):
            for target in curr.targets:
                for leaf in _iter_target_leaves(target):
                    if isinstance(leaf, ast.Name) and isinstance(leaf.ctx, ast.Del):
                        deleted.add(leaf.id)
        elif isinstance(curr, ast.ExceptHandler):
            if curr.name:
                deleted.add(curr.name)
            stack.extend(curr.body)
            continue
        stack.extend(ast.iter_child_nodes(curr))
    return deleted


class _ClassScopeVisitor(_BaseScopeVisitor):
    """Tracks class attributes and free variable reads escaping an executed class body."""

    def __init__(self) -> None:
        super().__init__()
        self.class_stores: Set[str] = set()
        self._ever_class_stores: Set[str] = set()
        self.free_reads: Set[str] = set()
        self.nested_free_reads: Set[str] = set()
        self.eager_nested_free_reads: Set[str] = set()
        self.deferred_free_reads: Set[str] = set()
        self.nested_load_nodes: List[ast.Name] = []
        self._deferred_by_binding: Dict[str, Set[str]] = {}
        self._defer_value_target: Optional[str] = None
        self._pending_deferred_reads: Optional[Set[str]] = None

    def _promote_deferred_binding(self, name: str) -> None:
        """Promotes deferred reads of a class-body callable/generator when loaded during class execution."""
        pending = [name]
        visited: Set[str] = set()
        while pending:
            curr = pending.pop()
            if curr in visited:
                continue
            visited.add(curr)
            reads = self._deferred_by_binding.get(curr)
            if not reads:
                continue
            for r in reads:
                self.eager_nested_free_reads.add(r)
                if r in self._deferred_by_binding and r not in visited:
                    pending.append(r)

    def _record_class_load(self, name: str, node: Optional[ast.Name] = None) -> None:
        if self._is_in_comp(name):
            return
        self._promote_deferred_binding(name)
        if self._in_comp_body > 0:
            # Comprehensions in class bodies execute in their own nested scope and
            # do not resolve class attributes or class-body globals (PEP 227).
            self.nested_free_reads.add(name)
            self.eager_nested_free_reads.add(name)
            if node is not None:
                self.nested_load_nodes.append(node)
        elif name not in (self.class_stores | self.globals):
            self.free_reads.add(name)
            if node is not None:
                self.load_nodes.append(node)

    def _record_class_store(self, name: str) -> None:
        if self._can_store_in_class_scope(name):
            self.class_stores.add(name)
            self._ever_class_stores.add(name)

    def _record_class_nested_body_reads(
        self,
        body_reads: Set[str],
        body_nodes: List[ast.Name],
        *,
        is_deferred: bool,
        bind_name: Optional[str] = None,
    ) -> None:
        filtered = {r for r in body_reads if not self._is_in_comp(r)}
        self.nested_free_reads.update(filtered)
        if is_deferred:
            self.deferred_free_reads.update(filtered)
            if bind_name is not None and filtered:
                self._deferred_by_binding.setdefault(bind_name, set()).update(filtered)
            elif self._pending_deferred_reads is not None:
                self._pending_deferred_reads.update(filtered)
        else:
            self.eager_nested_free_reads.update(filtered)
        self.nested_load_nodes.extend(
            n for n in body_nodes if not self._is_in_comp(n.id)
        )

    def _visit_class_nested_scope(
        self,
        node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda],
    ) -> None:
        defer_target = self._defer_value_target if isinstance(node, ast.Lambda) else None
        prev_defer = self._defer_value_target
        self._defer_value_target = None
        try:
            hdr_reads, hdr_nodes = _extract_nested_scope_free_reads_with_nodes(
                node, include_header=True, include_body=False
            )
            seen_hdr: Set[str] = set()
            for n in hdr_nodes:
                self._record_class_load(n.id, n)
                seen_hdr.add(n.id)
            for r in hdr_reads - seen_hdr:
                self._record_class_load(r)
            for walrus_name in self._collect_header_walrus_targets(node):
                self._record_class_store(walrus_name)
            if not isinstance(node, ast.Lambda):
                self._record_class_store(node.name)
            if isinstance(node, ast.ClassDef):
                eager_b, deferred_b, body_nodes = _extract_class_body_split_free_reads(node)
                is_plain_cls = not (node.decorator_list or node.bases or node.keywords)
                self._record_class_nested_body_reads(eager_b, body_nodes, is_deferred=False)
                self._record_class_nested_body_reads(
                    deferred_b,
                    [],
                    is_deferred=is_plain_cls,
                    bind_name=node.name if is_plain_cls else None,
                )
                return
            body_reads, body_nodes = _extract_nested_scope_free_reads_with_nodes(
                node, include_header=False, include_body=True
            )
            if isinstance(node, ast.Lambda):
                self._record_class_nested_body_reads(
                    body_reads, body_nodes, is_deferred=defer_target is not None
                )
            else:
                is_plain_method = all(
                    isinstance(dec, ast.Name)
                    and dec.id in ("staticmethod", "classmethod", "property")
                    and dec.id not in (self._ever_class_stores | self.globals | self.nonlocals)
                    for dec in node.decorator_list
                )
                self._record_class_nested_body_reads(
                    body_reads,
                    body_nodes,
                    is_deferred=is_plain_method,
                    bind_name=node.name if is_plain_method else None,
                )
        finally:
            self._defer_value_target = prev_defer

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        defer_target = self._defer_value_target
        prev_defer = self._defer_value_target
        self._defer_value_target = None
        try:
            if node.generators:
                self.visit(node.generators[0].iter)
            body_reads, body_nodes = _extract_nested_scope_free_reads_with_nodes(
                node, include_header=False, include_body=True
            )
            self._record_class_nested_body_reads(
                body_reads, body_nodes, is_deferred=defer_target is not None
            )
        finally:
            self._defer_value_target = prev_defer

    def visit_FunctionDef(
        self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef]
    ) -> None:
        self._visit_class_nested_scope(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_class_nested_scope(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_class_nested_scope(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._record_class_store(node.name)
        for stmt in node.body:
            self.visit(stmt)
        if node.name and self._in_comp_body == 0:
            self.class_stores.discard(node.name)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            for leaf in _iter_target_leaves(target):
                if isinstance(leaf, ast.Name) and isinstance(leaf.ctx, ast.Del):
                    if self._in_comp_body == 0:
                        self.class_stores.discard(leaf.id)
                else:
                    self.visit(leaf)

    def _visit_class_assigned_value(
        self, value: ast.AST, targets: Sequence[ast.AST]
    ) -> None:
        defer_name = (
            targets[0].id
            if (
                self._in_comp_body == 0
                and len(targets) == 1
                and isinstance(targets[0], ast.Name)
                and isinstance(value, (ast.Lambda, ast.GeneratorExp))
            )
            else None
        )
        pending_reads: Optional[Set[str]] = set() if defer_name is not None else None
        prev_defer = self._defer_value_target
        prev_pending = self._pending_deferred_reads
        self._defer_value_target = defer_name
        self._pending_deferred_reads = pending_reads
        try:
            self.visit(value)
        finally:
            self._defer_value_target = prev_defer
            self._pending_deferred_reads = prev_pending
        for t in targets:
            self.visit(t)
        if defer_name is not None and pending_reads:
            self._deferred_by_binding.setdefault(defer_name, set()).update(pending_reads)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._visit_class_assigned_value(node.value, node.targets)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            self._record_class_load(node.target.id, node.target)
            self.visit(node.value)
            self._record_class_store(node.target.id)
        else:
            self.visit(node.target)
            self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        before_ann = set(self.class_stores)
        self.visit(node.annotation)
        self.class_stores = before_ann
        if node.value is not None:
            self._visit_class_assigned_value(node.value, (node.target,))
        elif not isinstance(node.target, ast.Name):
            before_t = set(self.class_stores)
            self.visit(node.target)
            self.class_stores = before_t

    def visit_Assert(self, node: ast.Assert) -> None:
        before = set(self.class_stores)
        self.visit(node.test)
        if node.msg is not None:
            self.visit(node.msg)
        self.class_stores = before

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        before = set(self.class_stores)
        for stmt in node.body:
            self.visit(stmt)
        then_stores = set(self.class_stores)
        self.class_stores = set(before)
        for stmt in node.orelse:
            self.visit(stmt)
        else_stores = set(self.class_stores)
        self.class_stores = (
            (then_stores & else_stores) if node.orelse else (before & then_stores)
        )

    def _visit_loop_stores(
        self,
        header_expr: ast.AST,
        body: Sequence[ast.stmt],
        orelse: Sequence[ast.stmt],
        target: Optional[ast.AST] = None,
    ) -> None:
        body_dels = _collect_class_body_shallow_deletions(body)
        if target is None:
            before_hdr = set(self.class_stores)
            self.class_stores = before_hdr - body_dels
            self.visit(header_expr)
            before = before_hdr | self.class_stores
        else:
            self.visit(header_expr)
            before = set(self.class_stores)
            self.class_stores = before - body_dels
            self.visit(target)
        for stmt in body:
            self.visit(stmt)
        body_stores = set(self.class_stores)
        body_exits = _scan_stmts_shallow_exits(body)
        orelse_dels = body_dels if body_exits.has_continue else set()
        exit_dels = (
            body_dels
            if (body_exits.has_break or body_exits.has_continue)
            else set()
        )
        self.class_stores = (before & body_stores) - orelse_dels
        for stmt in orelse:
            self.visit(stmt)
        self.class_stores = (
            before & body_stores & set(self.class_stores)
        ) - exit_dels

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop_stores(node.test, node.body, node.orelse)

    def visit_For(self, node: Union[ast.For, ast.AsyncFor]) -> None:
        self._visit_loop_stores(node.iter, node.body, node.orelse, node.target)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)

    def visit_With(self, node: Union[ast.With, ast.AsyncWith]) -> None:
        before = set(self.class_stores)
        body_dels = _collect_class_body_shallow_deletions(node.body)
        self.generic_visit(node)
        self.class_stores = (before - body_dels) & set(self.class_stores)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_With(node)

    def visit_Try(self, node: Union[ast.Try, ast.AST]) -> None:
        before = set(self.class_stores)
        try_body = getattr(node, "body", [])
        handlers = getattr(node, "handlers", [])
        orelse = getattr(node, "orelse", [])
        finalbody = getattr(node, "finalbody", [])
        try_dels = _collect_class_body_shallow_deletions(try_body)

        for stmt in try_body:
            self.visit(stmt)
        body_stores = set(self.class_stores)

        handler_stores: List[Set[str]] = []
        handler_dels: Set[str] = set()
        is_trystar = is_trystar_node(node)
        prior_trystar_dels: Set[str] = set()
        for handler in handlers:
            self.class_stores = (
                before - try_dels - (prior_trystar_dels if is_trystar else set())
            )
            self.visit(handler)
            handler_stores.append(set(self.class_stores))
            h_dels = _collect_class_body_shallow_deletions((handler,))
            handler_dels.update(h_dels)
            if is_trystar:
                prior_trystar_dels.update(h_dels)

        self.class_stores = set(body_stores)
        for stmt in orelse:
            self.visit(stmt)
        else_stores = set(self.class_stores)
        orelse_dels = _collect_class_body_shallow_deletions(orelse)

        surviving = set(else_stores)
        for h_s in handler_stores:
            surviving = surviving & h_s

        if finalbody:
            final_dels = _collect_class_body_shallow_deletions(finalbody)
            self.class_stores = (before & surviving) - (try_dels | orelse_dels | handler_dels)
            for stmt in finalbody:
                self.visit(stmt)
            final_after = set(self.class_stores)
            self.class_stores = (surviving - final_dels) | final_after
        else:
            self.class_stores = surviving

    def visit_TryStar(self, node: ast.AST) -> None:
        self.visit_Try(node)

    def visit_Match(self, node: ast.AST) -> None:
        self.visit(getattr(node, "subject"))
        before = set(self.class_stores)
        clauses = _lower_compound_clauses(node)
        post_states: List[Set[str]] = []
        has_irrefutable = False
        for clause in clauses:
            self.class_stores = set(before)
            if clause.pattern is not None:
                self.visit(clause.pattern)
            for bound in clause.bound_names:
                self._record_class_store(bound)
            if clause.guard_or_header is not None:
                self.visit(clause.guard_or_header)
            for stmt in clause.body:
                self.visit(stmt)
            post_states.append(set(self.class_stores))
            if clause.is_irrefutable:
                has_irrefutable = True
        surviving = set(post_states[0]) if (post_states and has_irrefutable) else set(before)
        for state in post_states:
            surviving &= state
        self.class_stores = surviving

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self._visit_short_circuit_boolop(node, "class_stores")

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._visit_short_circuit_ifexp(node, "class_stores")

    def visit_Compare(self, node: ast.Compare) -> None:
        self._visit_short_circuit_compare(node, "class_stores")

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._visit_named_expr(node, self.class_stores, check_comp=True)
        self._ever_class_stores.update(self.class_stores)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._record_class_load(node.id, node)
        elif isinstance(node.ctx, ast.Store):
            self._record_class_store(node.id)

    def visit_Import(self, node: ast.Import) -> None:
        self._record_import_names(node, self.class_stores)
        self._ever_class_stores.update(self.class_stores)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._record_import_names(node, self.class_stores)
        self._ever_class_stores.update(self.class_stores)

    def visit_TypeAlias(self, node: ast.AST) -> None:
        self._visit_type_alias_node(
            node, self.class_stores, self._record_class_load
        )
        self._ever_class_stores.update(self.class_stores)


def _collect_func_args(args: ast.arguments) -> List[ast.arg]:
    """Collects all arg objects declared in a function or lambda signature."""
    all_args = (
        list(getattr(args, "posonlyargs", []))
        + list(args.args)
        + list(args.kwonlyargs)
    )
    if args.vararg:
        all_args.append(args.vararg)
    if args.kwarg:
        all_args.append(args.kwarg)
    return all_args


def _collect_func_params(args: ast.arguments) -> Set[str]:
    """Collects parameter names declared in a function or lambda signature."""
    return {a.arg for a in _collect_func_args(args)}


class _OuterExprVisitor(_BaseScopeVisitor):
    """Collects loaded names from outer-scope expressions (defaults, decorators,
    annotations, bases)."""

    def __init__(self) -> None:
        super().__init__()
        self.names: Set[str] = set()
        self.ordered_names: List[str] = []
        self.stored: Set[str] = set()

    def _record_name(self, name: str) -> None:
        if name not in self.names:
            self.ordered_names.append(name)
        self.names.add(name)

    def _sync_added_names(self, before: Set[str], before_nodes_len: int) -> None:
        added = self.names - before
        if not added:
            return
        load_nodes = [
            child
            for child in self.load_nodes[before_nodes_len:]
            if child.id in added and not self._is_in_comp(child.id)
        ]
        load_nodes.sort(
            key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))
        )
        for child in load_nodes:
            if child.id not in self.ordered_names:
                self.ordered_names.append(child.id)
        for name in sorted(added):
            if name not in self.ordered_names:
                self.ordered_names.append(name)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        if not node.generators:
            return
        self.visit(node.generators[0].iter)
        saved_stored = self.stored
        self.stored = set()
        try:
            self._visit_comprehension(node, include_first_iter=False)
        finally:
            self.stored = saved_stored

    def visit_Name(self, node: ast.Name) -> None:
        if (
            isinstance(node.ctx, ast.Load)
            and not self._is_in_comp(node.id)
            and node.id not in self.stored
        ):
            self._record_name(node.id)
            self.load_nodes.append(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self.stored.add(node.target.id)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self._visit_short_circuit_boolop(node, "stored")

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._visit_short_circuit_ifexp(node, "stored")

    def visit_Compare(self, node: ast.Compare) -> None:
        self._visit_short_circuit_compare(node, "stored")

    def visit_FunctionDef(
        self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef]
    ) -> None:
        before = set(self.names)
        before_nodes_len = len(self.load_nodes)
        dummy_stores: Set[str] = set()
        self._visit_nested_named_scope(node, dummy_stores, self.names)
        self._sync_added_names(before, before_nodes_len)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        before = set(self.names)
        before_nodes_len = len(self.load_nodes)
        self._visit_nested_lambda(node, self.names)
        self._sync_added_names(before, before_nodes_len)

    def visit_TypeAlias(self, node: ast.AST) -> None:
        before = set(self.names)
        before_nodes_len = len(self.load_nodes)
        dummy_stores: Set[str] = set()
        self._visit_type_alias_node(
            node,
            dummy_stores,
            lambda free: self.names.add(free) if not self._is_in_comp(free) else None,
        )
        self._sync_added_names(before, before_nodes_len)


def _extract_type_alias_free_reads_with_nodes(
    node: ast.AST,
    *,
    include_own_name: bool = False,
) -> Tuple[Set[str], List[ast.Name]]:
    """Extracts free variable references and their AST load nodes from a TypeAlias."""
    tp_names = set(_extract_type_param_names(node))
    alias_name_node = getattr(node, "name", None)
    own_name = (
        {alias_name_node.id}
        if (not include_own_name and isinstance(alias_name_node, ast.Name))
        else set()
    )
    sub_visitor = _OuterExprVisitor()
    for tp in getattr(node, "type_params", []):
        sub_visitor.visit(tp)
    if hasattr(node, "value"):
        sub_visitor.visit(getattr(node, "value"))
    allowed = sub_visitor.names - tp_names - own_name
    return allowed, [n for n in sub_visitor.load_nodes if n.id in allowed]


def _extract_type_alias_free_reads(
    node: ast.AST,
    *,
    include_own_name: bool = False,
) -> Set[str]:
    """Extracts free variable references escaping a TypeAlias definition."""
    return _extract_type_alias_free_reads_with_nodes(
        node, include_own_name=include_own_name
    )[0]


def _extract_class_body_split_free_reads(
    node: ast.ClassDef,
) -> Tuple[Set[str], Set[str], List[ast.Name]]:
    """Extracts (eager_free, deferred_free, load_nodes) escaping a class body."""
    type_param_names: Set[str] = set(_extract_type_param_names(node))
    class_visitor = _ClassScopeVisitor()
    for tp_name in type_param_names:
        class_visitor.class_stores.add(tp_name)
    for stmt in node.body:
        class_visitor.visit(stmt)
    direct_free = (
        (class_visitor.free_reads | class_visitor.nonlocals)
        - class_visitor.globals
        - type_param_names
    )
    eager_nested = class_visitor.eager_nested_free_reads - type_param_names
    deferred_nested = class_visitor.deferred_free_reads - type_param_names
    nested_free = class_visitor.nested_free_reads - type_param_names
    body_nodes = [
        n for n in class_visitor.load_nodes if n.id in direct_free
    ] + [
        n for n in class_visitor.nested_load_nodes if n.id in nested_free
    ]
    return direct_free | eager_nested, deferred_nested, body_nodes


def _extract_nested_scope_free_reads_with_nodes(
    node: Union[
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.Lambda,
        ast.ClassDef,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
    ],
    candidates: Optional[Set[str]] = None,
    *,
    include_header: bool = True,
    include_body: bool = True,
    include_annotations: bool = True,
) -> Tuple[Set[str], List[ast.Name]]:
    """Extracts free variable references and their AST load nodes escaping a nested scope."""
    if isinstance(
        node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    ):
        gen_visitor = _OuterExprVisitor()
        if include_header and not include_body:
            if node.generators:
                gen_visitor.visit(node.generators[0].iter)
        elif include_body:
            gen_visitor.visit_comp_expr(
                node, include_first_iter=include_header
            )
        res = (
            gen_visitor.names & candidates
            if candidates is not None
            else gen_visitor.names
        )
        return res, [n for n in gen_visitor.load_nodes if n.id in res]

    type_param_names: Set[str] = set(_extract_type_param_names(node))

    unscoped_visitor = _OuterExprVisitor()
    outer_visitor = _OuterExprVisitor()
    if include_header and include_annotations:
        for tp in getattr(node, "type_params", []):
            outer_visitor.visit(tp)

    body_free: Set[str] = set()
    body_nodes: List[ast.Name] = []
    if isinstance(node, ast.ClassDef):
        if include_header:
            for b in node.bases:
                outer_visitor.visit(b)
            for kw in node.keywords:
                outer_visitor.visit(kw.value)
            for dec in node.decorator_list:
                unscoped_visitor.visit(dec)
        if include_body:
            class_visitor = _ClassScopeVisitor()
            for tp_name in type_param_names:
                class_visitor.class_stores.add(tp_name)
            for stmt in node.body:
                class_visitor.visit(stmt)
            direct_free = (
                (class_visitor.free_reads | class_visitor.nonlocals)
                - class_visitor.globals
                - type_param_names
            )
            nested_free = class_visitor.nested_free_reads - type_param_names
            body_free = direct_free | nested_free
            body_nodes = [
                n for n in class_visitor.load_nodes if n.id in direct_free
            ] + [
                n for n in class_visitor.nested_load_nodes if n.id in nested_free
            ]
    else:
        if include_header:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    unscoped_visitor.visit(dec)
            defaults = node.args.defaults + [
                kw for kw in node.args.kw_defaults if kw is not None
            ]
            for d in defaults:
                unscoped_visitor.visit(d)
            if include_annotations:
                for arg in _collect_func_args(node.args):
                    if arg.annotation is not None:
                        outer_visitor.visit(arg.annotation)
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.returns is not None
                ):
                    outer_visitor.visit(node.returns)
        if include_body:
            func_visitor = _FuncScopeVisitor()
            for tp_name in type_param_names:
                func_visitor.local_stores.add(tp_name)
            func_visitor.params = _collect_func_params(node.args)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for stmt in node.body:
                    func_visitor.visit(stmt)
            elif isinstance(node, ast.Lambda):
                func_visitor.visit(node.body)
            body_escaped = (
                (func_visitor.direct_loads | func_visitor.nested_free_reads)
                - (
                    func_visitor.params
                    | func_visitor.local_stores
                    | func_visitor.globals
                )
            )
            body_free = (
                body_escaped | func_visitor.nonlocals
            ) - func_visitor.globals
            body_nodes = [
                n for n in func_visitor.load_nodes if n.id in body_free
            ]

    all_free = (
        (
            unscoped_visitor.names
            | (outer_visitor.names - type_param_names)
            | body_free
        )
        if include_header
        else body_free
    )
    res_free = all_free & candidates if candidates is not None else all_free
    all_nodes = (
        (
            unscoped_visitor.load_nodes
            + [n for n in outer_visitor.load_nodes if n.id not in type_param_names]
        )
        if include_header
        else []
    ) + body_nodes
    return res_free, [n for n in all_nodes if n.id in res_free]


def _extract_nested_scope_free_reads(
    node: Union[
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.Lambda,
        ast.ClassDef,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
    ],
    candidates: Optional[Set[str]] = None,
    *,
    include_header: bool = True,
    include_body: bool = True,
    include_annotations: bool = True,
) -> Set[str]:
    """Extracts free variable references escaping a nested function, genexp, or class body."""
    return _extract_nested_scope_free_reads_with_nodes(
        node,
        candidates=candidates,
        include_header=include_header,
        include_body=include_body,
        include_annotations=include_annotations,
    )[0]


def _extract_assigned_names(target: ast.AST) -> List[str]:
    """Extracts bare variable names bound by an assignment target."""
    return list(_extract_target_bound_names(target))


class _VisitorPassMode(str, Enum):
    """Execution pass mode for downstream AST read analysis."""

    AFTER_UNIT = "after_unit"
    LOOP_CARRIED = "loop_carried"


def _is_ast_node_within_unit_bounds(
    node: ast.AST,
    u_start: int,
    u_end: int,
    u_end_col: Optional[int] = None,
    u_start_col: Optional[int] = None,
) -> bool:
    """Determines whether an AST node is positioned inside unit line and column bounds.

    Note:
        Parameter order places ``u_end_col`` before ``u_start_col`` for historical
        positional compatibility with ``_DownstreamReadVisitor(u_start, u_end, u_end_col)``.
        Callers should pass ``u_end_col`` and ``u_start_col`` as keyword arguments.
        When ``u_end_col`` is None, falls back to whole-line containment on ``u_end``.
    """
    lineno = getattr(node, "lineno", None)
    if lineno is None:
        return False
    if lineno < u_start or lineno > u_end:
        return False
    if lineno == u_start and u_start_col is not None:
        col = getattr(node, "col_offset", None)
        if col is not None and int(col) < int(u_start_col):
            return False
    if lineno == u_end and u_end_col is not None:
        col = getattr(node, "col_offset", None)
        if col is None:
            return True
        return bool(int(col) < int(u_end_col))
    return True


class _DownstreamReadVisitor(_BaseScopeVisitor):
    """Walks AST statements in a lexical scope tracking direct, nested, and loop-carried reads."""

    def __init__(
        self,
        u_start: int,
        u_end: int,
        u_end_col: Optional[int],
        candidates: Optional[Set[str]] = None,
        enclosing_loops: Optional[List[Tuple[int, int]]] = None,
        pass_mode: Union[_VisitorPassMode, str] = _VisitorPassMode.AFTER_UNIT,
        is_module_scope: bool = False,
        u_start_col: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.u_start = u_start
        self.u_end = u_end
        self.u_end_col = u_end_col
        self.u_start_col = u_start_col
        self.candidates = candidates
        self.enclosing_loops = enclosing_loops or []
        self.pass_mode = (
            _VisitorPassMode(pass_mode)
            if isinstance(pass_mode, str)
            else pass_mode
        )
        self.loaded: Set[str] = set()
        self.killed: Set[str] = set()
        self._nonclass_killed: Optional[Set[str]] = None
        self.outer_bound: Set[str] = set()
        self._shadowed_dynamic_builtins: Set[str] = set()
        self.unit_entry_killed: Optional[Set[str]] = None
        self.has_dynamic_read: bool = False
        self.is_module_scope = is_module_scope
        self._dynamic_read_aliases: Set[str] = set()
        self._module_fn_dyn_refs: Dict[str, Set[str]] = {}
        self._module_fn_callees: Dict[str, Set[str]] = {}
        self._activated_module_fn_refs: Set[str] = set()
        self._active_class_globals: Set[str] = set()

    _DYNAMIC_READ_FUNCS = frozenset({"locals", "vars", "eval", "exec", "dir", "globals"})
    _MODULE_NESTED_DYNAMIC_FUNCS = frozenset({"globals", "eval", "exec", "vars"})
    _FRAME_INSPECT_ATTRS = frozenset({"_getframe", "currentframe"})

    def _resolve_module_fn_dyn_refs(self, name: str) -> Tuple[Set[str], bool]:
        if name not in self._module_fn_dyn_refs and name not in self._module_fn_callees:
            return set(), False
        reachable = _collect_reachable_names(name, self._module_fn_callees)
        refs: Set[str] = set()
        has_uncond = False
        for fn_name in reachable:
            if fn_name in self._dynamic_read_aliases and fn_name != name:
                has_uncond = True
            refs.update(self._module_fn_dyn_refs.get(fn_name, ()))
        return refs, has_uncond

    def _is_active_module_fn_dyn_ref(self, name: str) -> bool:
        refs, has_uncond = self._resolve_module_fn_dyn_refs(name)
        return has_uncond or bool(refs - self._shadowed_dynamic_builtins)

    def _is_unshadowed_dynamic_name(self, name: str) -> bool:
        return (
            name in self._DYNAMIC_READ_FUNCS
            and (name != "globals" or self.is_module_scope)
            and name not in self._shadowed_dynamic_builtins
            and not self._is_in_comp(name)
        )

    def _record_module_shadow_names(self, names: Iterable[str]) -> None:
        if (
            self.is_module_scope
            and self._nonclass_killed is None
            and self._in_comp_body == 0
        ):
            for name in names:
                if name in self._DYNAMIC_READ_FUNCS:
                    self._shadowed_dynamic_builtins.add(name)

    def _mark_dynamic_read(self) -> None:
        self.has_dynamic_read = True
        if self.candidates is not None:
            for name in self.candidates:
                self._record_downstream_read(name)

    def _expr_is_dynamic_read_ref(self, expr: Optional[ast.AST]) -> bool:
        if isinstance(expr, ast.Name):
            return (
                self._is_unshadowed_dynamic_name(expr.id)
                or expr.id in self._dynamic_read_aliases
                or self._is_active_module_fn_dyn_ref(expr.id)
            )
        if isinstance(expr, ast.Attribute):
            if expr.attr in self._FRAME_INSPECT_ATTRS:
                return True
            if (
                isinstance(expr.value, ast.Name)
                and expr.value.id in ("builtins", "__builtins__")
                and expr.attr in self._DYNAMIC_READ_FUNCS
                and (expr.attr != "globals" or self.is_module_scope)
            ):
                return True
        if isinstance(expr, ast.NamedExpr):
            return self._expr_is_dynamic_read_ref(expr.value)
        if isinstance(expr, ast.IfExp):
            return self._expr_is_dynamic_read_ref(
                expr.body
            ) or self._expr_is_dynamic_read_ref(expr.orelse)
        if isinstance(expr, ast.BoolOp):
            return any(self._expr_is_dynamic_read_ref(v) for v in expr.values)
        if isinstance(expr, ast.Starred):
            return self._expr_is_dynamic_read_ref(expr.value)
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            return any(self._expr_is_dynamic_read_ref(e) for e in expr.elts)
        return False

    def _record_dynamic_alias_binding(self, target: ast.AST, value: ast.AST) -> None:
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(
            value, (ast.Tuple, ast.List)
        ):
            has_starred = any(
                isinstance(e, ast.Starred) for e in target.elts
            ) or any(isinstance(e, ast.Starred) for e in value.elts)
            if not has_starred and len(target.elts) == len(value.elts):
                for t_elt, v_elt in zip(target.elts, value.elts):
                    self._record_dynamic_alias_binding(t_elt, v_elt)
                return
        if self._expr_is_dynamic_read_ref(value):
            self._dynamic_read_aliases.update(_extract_assigned_names(target))
        if self.is_module_scope:
            target_names = _extract_assigned_names(target)
            if isinstance(value, ast.Lambda):
                self._record_module_callable_dyn_refs(value, target_names)
            elif isinstance(value, ast.Name) and (
                value.id in self._module_fn_dyn_refs
                or value.id in self._module_fn_callees
            ):
                for t_name in target_names:
                    self._module_fn_callees.setdefault(t_name, set()).add(value.id)

    def _record_module_callable_dyn_refs(
        self, node: ast.AST, target_names: Iterable[str]
    ) -> bool:
        """Records dynamic builtin and callee references for a module-scope callable."""
        dyn_names, has_uncond = self._extract_module_dynamic_refs(node)
        is_active = has_uncond or bool(dyn_names - self._shadowed_dynamic_builtins)
        callees = {
            sub.id
            for sub in ast.walk(node)
            if isinstance(sub, ast.Name)
            and isinstance(sub.ctx, ast.Load)
            and sub.id not in self._MODULE_NESTED_DYNAMIC_FUNCS
        }
        for name_attr in target_names:
            if is_active:
                self._dynamic_read_aliases.add(name_attr)
            if dyn_names:
                self._module_fn_dyn_refs.setdefault(name_attr, set()).update(dyn_names)
            if callees:
                self._module_fn_callees.setdefault(name_attr, set()).update(callees)
        return is_active

    def _extract_module_dynamic_refs(self, node: ast.AST) -> Tuple[Set[str], bool]:
        """Returns (dynamic_builtin_names, has_unconditional_dynamic_read) inside a module-level nested scope."""
        dyn_names: Set[str] = set()
        has_uncond = False
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                if sub.id in self._MODULE_NESTED_DYNAMIC_FUNCS:
                    dyn_names.add(sub.id)
                if sub.id in self._dynamic_read_aliases:
                    has_uncond = True
                elif sub.id in self._module_fn_dyn_refs:
                    dyn_names.update(self._module_fn_dyn_refs[sub.id])
            elif isinstance(sub, ast.Attribute):
                if sub.attr in self._FRAME_INSPECT_ATTRS:
                    has_uncond = True
                elif (
                    isinstance(sub.value, ast.Name)
                    and sub.value.id in ("builtins", "__builtins__")
                    and sub.attr in self._MODULE_NESTED_DYNAMIC_FUNCS
                ):
                    has_uncond = True
            elif isinstance(sub, ast.ImportFrom):
                if any(a.name == "*" for a in sub.names):
                    has_uncond = True
                elif sub.module in ("builtins", "__builtins__") and any(
                    a.name in self._MODULE_NESTED_DYNAMIC_FUNCS for a in sub.names
                ):
                    has_uncond = True
                elif (sub.module == "sys" and any(a.name == "_getframe" for a in sub.names)) or (
                    sub.module == "inspect" and any(a.name == "currentframe" for a in sub.names)
                ):
                    has_uncond = True
        return dyn_names, has_uncond

    def visit(self, node: ast.AST) -> Any:
        if self.unit_entry_killed is None and self._is_node_inside_unit(node):
            self.unit_entry_killed = set(self.killed)
        return super().visit(node)

    def _is_node_after_unit(self, node: ast.AST) -> bool:
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            return False
        if lineno > self.u_end:
            return True
        if lineno == self.u_end:
            if self.u_end_col is not None:
                col = getattr(node, "col_offset", None)
                if col is None:
                    return True
                return bool(int(col) >= int(self.u_end_col))
            # When u_end_col cannot be resolved, fail-closed by treating
            # same-line nodes on u_end as downstream.
            return True
        return False

    def _is_node_inside_unit(self, node: ast.AST) -> bool:
        return _is_ast_node_within_unit_bounds(
            node,
            self.u_start,
            self.u_end,
            u_end_col=self.u_end_col,
            u_start_col=self.u_start_col,
        )

    def _is_loop_carried(self, node: ast.AST) -> bool:
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            return False
        if self._is_node_inside_unit(node) or self._is_node_after_unit(node):
            return False
        return any(l_start <= lineno <= l_end for l_start, l_end in self.enclosing_loops)

    def _loop_encloses_unit(self, node: ast.AST) -> bool:
        n_start = getattr(node, "lineno", 0) or 0
        n_end = getattr(node, "end_lineno", None) or n_start
        if not (n_start <= self.u_start and self.u_end <= n_end):
            return False
        if n_start < self.u_start or n_end > self.u_end:
            return True
        if self.u_start_col is not None:
            col = getattr(node, "col_offset", None)
            if col is not None and int(col) < int(self.u_start_col):
                return True
        return False

    def _should_inspect_read(self, node: ast.AST) -> bool:
        if self.pass_mode is _VisitorPassMode.LOOP_CARRIED:
            return self._is_loop_carried(node)
        return self._is_node_after_unit(node)

    def _record_killed_targets(self, targets: Iterable[ast.AST]) -> None:
        for t in targets:
            extracted = _extract_assigned_names(t)
            if self._nonclass_killed is None:
                self.outer_bound.update(extracted)
            if self._should_inspect_read(t):
                lineno = getattr(t, "lineno", None)
                if lineno == self.u_end and self.u_end_col is None:
                    continue
                for name in extracted:
                    if not self._is_in_comp(name):
                        self.killed.add(name)

    def _record_downstream_read(
        self, name: str, *, ignore_class_kills: bool = False
    ) -> None:
        bypass_class_kills = ignore_class_kills or (
            self._in_comp_body > 0 and name in self.outer_bound
        )
        active_killed = (
            self._nonclass_killed
            if bypass_class_kills and self._nonclass_killed is not None
            else self.killed
        )
        if self._is_in_comp(name) or name in active_killed:
            return
        if self.candidates is None or name in self.candidates:
            self.loaded.add(name)

    def _collect_callable_header_nodes(
        self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda]
    ) -> List[ast.AST]:
        hdrs: List[ast.AST] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            hdrs.extend(node.decorator_list)
            hdrs.extend(getattr(node, "type_params", []))
        hdrs.extend(node.args.defaults)
        hdrs.extend(kw for kw in node.args.kw_defaults if kw is not None)
        for arg in _collect_func_args(node.args):
            if arg.annotation is not None:
                hdrs.append(arg.annotation)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            hdrs.append(node.returns)
        return hdrs

    def _node_encloses_unit_span(self, node: ast.AST) -> bool:
        n_start = getattr(node, "lineno", None)
        if not isinstance(n_start, int):
            return False
        n_end = getattr(node, "end_lineno", None)
        if not isinstance(n_end, int):
            n_end = n_start
        if not (n_start <= self.u_start and self.u_end <= n_end):
            return False
        if n_start == self.u_start and self.u_start_col is not None:
            n_col = getattr(node, "col_offset", None)
            if isinstance(n_col, int) and n_col > self.u_start_col:
                return False
        if n_end == self.u_end and self.u_end_col is not None:
            n_ec = getattr(node, "end_col_offset", None)
            if isinstance(n_ec, int) and n_ec < self.u_end_col:
                return False
        return True

    @staticmethod
    def _effective_def_span(node: ast.AST) -> Tuple[int, int]:
        decs = getattr(node, "decorator_list", ())
        n_start = min(
            [getattr(node, "lineno", 0) or 0]
            + [getattr(d, "lineno", 0) or 0 for d in decs if getattr(d, "lineno", None)]
        )
        n_end = getattr(node, "end_lineno", None) or getattr(node, "lineno", 0) or 0
        return n_start, n_end

    @staticmethod
    def _collect_direct_class_globals(stmts: Sequence[ast.AST]) -> Set[str]:
        """Collects names declared `global` directly in a ClassDef body (excluding nested scopes)."""
        return {
            name
            for curr in iter_shallow_scope_nodes(stmts)
            if isinstance(curr, ast.Global)
            for name in curr.names
        }

    @classmethod
    def _collect_class_body_global_deletions(cls, stmts: Sequence[ast.AST]) -> Set[str]:
        """Collects module-global names deleted synchronously inside a ClassDef (or nested ClassDef) body."""
        cls_globals = cls._collect_direct_class_globals(stmts)
        deleted: Set[str] = (
            _collect_class_body_shallow_deletions(stmts) & cls_globals
            if cls_globals
            else set()
        )
        root_mod = ast.Module(body=[s for s in stmts if isinstance(s, ast.stmt)], type_ignores=[])
        for container in (root_mod, *iter_shallow_scope_nodes(stmts)):
            for child in ast.iter_child_nodes(container):
                if isinstance(child, ast.ClassDef):
                    deleted.update(cls._collect_class_body_global_deletions(child.body))
        return deleted

    def _visit_nested_scope_headers(
        self,
        node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef],
    ) -> None:
        """Visits header expressions of a non-enclosing nested scope in the enclosing frame."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                self.visit(dec)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for default in node.args.defaults:
                self.visit(default)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    self.visit(kw_default)
        tp_names = set(_extract_type_param_names(node))
        if tp_names:
            self._comp_targets.append(tp_names)
        try:
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    self.visit(base)
                for kw in node.keywords:
                    self.visit(kw.value)
            deferred_hdrs: List[ast.AST] = list(getattr(node, "type_params", ()))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                deferred_hdrs.extend(iter_func_def_annotation_nodes(node))
            if deferred_hdrs:
                saved_shadow = set(self._shadowed_dynamic_builtins)
                try:
                    for hdr in deferred_hdrs:
                        self.visit(hdr)
                finally:
                    self._shadowed_dynamic_builtins = saved_shadow
        finally:
            if tp_names:
                self._comp_targets.pop()

    def _record_nested_def_body_reads_and_dyn_refs(
        self,
        node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef],
    ) -> Optional[str]:
        """Records free body reads and module dynamic-read refs for a nested scope definition."""
        for name in _extract_nested_scope_free_reads(
            node,
            candidates=self.candidates,
            include_header=False,
            include_body=True,
        ):
            self._record_downstream_read(
                name, ignore_class_kills=self._nonclass_killed is not None
            )
        name_attr = getattr(node, "name", None)
        if self.is_module_scope and self._record_module_callable_dyn_refs(
            node, (name_attr,) if isinstance(name_attr, str) else ()
        ):
            self._mark_dynamic_read()
        return name_attr if isinstance(name_attr, str) else None

    def visit_FunctionDef(
        self,
        node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef],
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            n_start, n_end = self._effective_def_span(node)
            if n_start <= self.u_start and self.u_end <= n_end:
                hdr_nodes = self._collect_callable_header_nodes(node)
                if any(self._node_encloses_unit_span(h) for h in hdr_nodes):
                    for h in hdr_nodes:
                        self.visit(h)
                    name_attr = self._record_nested_def_body_reads_and_dyn_refs(node)
                    if name_attr is not None and self._nonclass_killed is None:
                        self.outer_bound.add(name_attr)
                    return
        n_start, n_end = self._effective_def_span(node)
        is_whole_unit_def = (
            n_start <= self.u_start
            and self.u_end <= n_end
            and n_start < self.u_end
        )
        if not is_whole_unit_def:
            self._visit_nested_scope_headers(node)
        if self._should_inspect_read(node) and not is_whole_unit_def:
            name_attr = self._record_nested_def_body_reads_and_dyn_refs(node)
            if name_attr is not None and self._nonclass_killed is None:
                self.outer_bound.add(name_attr)
                self._record_module_shadow_names((name_attr,))
            lineno = getattr(node, "lineno", None)
            if (
                name_attr
                and not self._is_in_comp(name_attr)
                and not (lineno == self.u_end and self.u_end_col is None)
            ):
                self.killed.add(name_attr)
        elif self.is_module_scope and not is_whole_unit_def:
            name_attr = getattr(node, "name", None)
            if isinstance(name_attr, str):
                self._record_module_shadow_names((name_attr,))
                self._record_module_callable_dyn_refs(node, (name_attr,))

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self._nonclass_killed is None:
            self.outer_bound.add(node.name)
        n_start, n_end = self._effective_def_span(node)
        if n_start <= self.u_start and self.u_end <= n_end and (
            n_start < self.u_start
            or n_end > self.u_end
            or any(
                self._node_encloses_unit_span(h)
                for h in (
                    *node.decorator_list,
                    *getattr(node, "type_params", ()),
                    *node.bases,
                    *node.keywords,
                    *node.body,
                )
            )
        ):
            for dec in node.decorator_list:
                self.visit(dec)
            for tp in getattr(node, "type_params", []):
                self.visit(tp)
            for base in node.bases:
                self.visit(base)
            for kw in node.keywords:
                self.visit(kw)
            prev_nonclass = self._nonclass_killed
            prev_cls_globals = self._active_class_globals
            killed_before_class = set(self.killed)
            if self._nonclass_killed is None:
                self._nonclass_killed = set(killed_before_class)
            self._active_class_globals = self._collect_direct_class_globals(node.body)
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._nonclass_killed = prev_nonclass
                self._active_class_globals = prev_cls_globals
                self.killed = killed_before_class
            return
        if self.is_module_scope:
            self._shadowed_dynamic_builtins.difference_update(
                self._collect_class_body_global_deletions(node.body)
            )
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        if (
            not self._should_inspect_read(node)
            and self._node_encloses_unit_span(node.body)
        ):
            for default in node.args.defaults:
                self.visit(default)
            for kw_default in node.args.kw_defaults:
                if kw_default is not None:
                    self.visit(kw_default)
            killed_before = set(self.killed)
            try:
                self.visit(node.body)
            finally:
                self.killed = killed_before
            return
        self.visit_FunctionDef(node)

    def visit_TypeAlias(self, node: ast.AST) -> None:
        name_node = getattr(node, "name", None)
        if isinstance(name_node, ast.Name) and self._nonclass_killed is None:
            self.outer_bound.add(name_node.id)
        if self._should_inspect_read(node):
            for name in _extract_type_alias_free_reads(node):
                self._record_downstream_read(name)
            if (
                isinstance(name_node, ast.Name)
                and not self._is_in_comp(name_node.id)
                and not (getattr(node, "lineno", None) == self.u_end and self.u_end_col is None)
            ):
                self.killed.add(name_node.id)

    def visit_Name(self, node: ast.Name) -> None:
        self.generic_visit(node)
        if isinstance(node.ctx, ast.Load) and self._should_inspect_read(node):
            self._record_downstream_read(node.id)
            active_mod_fn = self._is_active_module_fn_dyn_ref(node.id)
            if active_mod_fn:
                self._activated_module_fn_refs.add(node.id)
            if (
                self._is_unshadowed_dynamic_name(node.id)
                or node.id in self._dynamic_read_aliases
                or active_mod_fn
            ):
                self._mark_dynamic_read()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        if self._should_inspect_read(node) and self._expr_is_dynamic_read_ref(node):
            self._mark_dynamic_read()

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            if self._nonclass_killed is None:
                self.outer_bound.add(node.target.id)
            if self._should_inspect_read(node.target):
                self._record_downstream_read(node.target.id)
                if not self._is_in_comp(node.target.id):
                    lineno = getattr(node.target, "lineno", None)
                    if not (lineno == self.u_end and self.u_end_col is None):
                        self.killed.add(node.target.id)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for t in node.targets:
            self._record_dynamic_alias_binding(t, node.value)
            self._record_module_shadow_names(_extract_assigned_names(t))
        for t in node.targets:
            self.visit(t)
        self._record_killed_targets(node.targets)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        saved_shadow = set(self._shadowed_dynamic_builtins)
        try:
            self.visit(node.annotation)
        finally:
            self._shadowed_dynamic_builtins = saved_shadow
        if node.value is not None:
            self.visit(node.value)
            self._record_dynamic_alias_binding(node.target, node.value)
            self._record_module_shadow_names(_extract_assigned_names(node.target))
            self.visit(node.target)
            self._record_killed_targets([node.target])
        else:
            self.visit(node.target)

    def visit_Assert(self, node: ast.Assert) -> None:
        saved_shadow = set(self._shadowed_dynamic_builtins)
        try:
            self.visit(node.test)
            if node.msg is not None:
                self.visit(node.msg)
        finally:
            self._shadowed_dynamic_builtins = saved_shadow

    def _record_delete_reads(self, target: ast.AST) -> None:
        """Records variables targeted for deletion as downstream reads if downstream of
        unit boundary."""
        for subnode in ast.walk(target):
            if isinstance(subnode, ast.Name) and isinstance(subnode.ctx, ast.Del):
                if self._should_inspect_read(subnode):
                    self._record_downstream_read(subnode.id)
                if self.is_module_scope and (
                    self._nonclass_killed is None
                    or subnode.id in self._active_class_globals
                ):
                    self._shadowed_dynamic_builtins.discard(subnode.id)

    def visit_Delete(self, node: ast.Delete) -> None:
        for t in node.targets:
            self._record_delete_reads(t)
            self.visit(t)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            if self._nonclass_killed is None:
                self.outer_bound.add(node.target.id)
            self._record_dynamic_alias_binding(node.target, node.value)
            self._record_module_shadow_names((node.target.id,))

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self._visit_short_circuit_boolop(node, "_shadowed_dynamic_builtins")

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._visit_short_circuit_ifexp(node, "_shadowed_dynamic_builtins")

    def visit_Compare(self, node: ast.Compare) -> None:
        self._visit_short_circuit_compare(node, "_shadowed_dynamic_builtins")

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        killed_before = set(self.killed)
        shadow_before = set(self._shadowed_dynamic_builtins)
        for stmt in node.body:
            self.visit(stmt)
        killed_then = set(self.killed)
        shadow_then = set(self._shadowed_dynamic_builtins)

        self.killed = set(killed_before)
        self._shadowed_dynamic_builtins = set(shadow_before)
        for stmt in node.orelse:
            self.visit(stmt)
        killed_else = set(self.killed)
        shadow_else = set(self._shadowed_dynamic_builtins)

        if node.orelse:
            self.killed = killed_then & killed_else
            self._shadowed_dynamic_builtins = shadow_then & shadow_else
        else:
            self.killed = killed_before
            self._shadowed_dynamic_builtins = shadow_before & shadow_then

    def _shallow_module_dels(self, nodes: Sequence[ast.AST]) -> Set[str]:
        """Collects shallow deletions when tracking module-scope dynamic builtin shadows."""
        if self.is_module_scope and self._nonclass_killed is None and nodes:
            return _collect_class_body_shallow_deletions(nodes)
        return set()

    def _visit_loop_stmt(
        self,
        node: Union[ast.For, ast.AsyncFor, ast.While],
        header_expr: ast.AST,
        *,
        loop_target: Optional[ast.AST] = None,
    ) -> None:
        if self.pass_mode is _VisitorPassMode.LOOP_CARRIED and self._loop_encloses_unit(node):
            self.killed = set()
        body_dels = self._shallow_module_dels(node.body)
        if loop_target is None:
            killed_before = set(self.killed)
            if body_dels:
                self._shadowed_dynamic_builtins.difference_update(body_dels)
            self.visit(header_expr)
            shadow_entry = set(self._shadowed_dynamic_builtins)
        else:
            self.visit(header_expr)
            killed_before = set(self.killed)
            shadow_entry = set(self._shadowed_dynamic_builtins)
            if body_dels:
                self._shadowed_dynamic_builtins = shadow_entry - body_dels
            self.visit(loop_target)
            self._record_killed_targets([loop_target])
        if body_dels:
            self._shadowed_dynamic_builtins = shadow_entry - body_dels
        for stmt in node.body:
            self.visit(stmt)
        shadow_body = set(self._shadowed_dynamic_builtins)
        self.killed = set(killed_before)
        self._shadowed_dynamic_builtins = (shadow_entry & shadow_body) - body_dels
        for stmt in node.orelse:
            self.visit(stmt)
        self.killed = killed_before
        self._shadowed_dynamic_builtins = (
            (shadow_entry & shadow_body & self._shadowed_dynamic_builtins) - body_dels
        )

    def visit_For(self, node: Union[ast.For, ast.AsyncFor]) -> None:
        self._visit_loop_stmt(node, node.iter, loop_target=node.target)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._visit_loop_stmt(node, node.iter, loop_target=node.target)

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop_stmt(node, node.test)

    def visit_Try(self, node: Union[ast.Try, ast.AST]) -> None:  # pylint: disable=too-many-locals
        killed_before = set(self.killed)
        shadow_before = set(self._shadowed_dynamic_builtins)
        try_dels = self._shallow_module_dels(getattr(node, "body", []))
        for stmt in getattr(node, "body", []):
            self.visit(stmt)
        killed_try_body = set(self.killed)
        shadow_try_body = set(self._shadowed_dynamic_builtins)

        handler_kills: List[Set[str]] = []
        handler_shadows: List[Set[str]] = []
        all_handler_dels: Set[str] = set()
        prior_trystar_dels: Set[str] = set()
        is_trystar = is_trystar_node(node)
        for handler in getattr(node, "handlers", []):
            self.killed = set(killed_before)
            self._shadowed_dynamic_builtins = shadow_before - try_dels - prior_trystar_dels
            if handler.type is not None:
                self.visit(handler.type)
            if (
                handler.name
                and self._should_inspect_read(handler)
                and not (getattr(handler, "lineno", None) == self.u_end and self.u_end_col is None)
            ):
                self.killed.add(handler.name)
            for stmt in handler.body:
                self.visit(stmt)
            # PEP 3110: Exception variables bound via 'except ... as e:' are implicitly
            # cleared (equivalent to 'del e') at the end of the except block in Python 3.
            if handler.name:
                self.killed.discard(handler.name)
                if self.is_module_scope and self._nonclass_killed is None:
                    self._shadowed_dynamic_builtins.discard(handler.name)
            handler_kills.append(set(self.killed))
            handler_shadows.append(set(self._shadowed_dynamic_builtins))
            h_dels = self._shallow_module_dels((handler,))
            all_handler_dels.update(h_dels)
            if is_trystar:
                prior_trystar_dels.update(h_dels)

        self.killed = killed_try_body
        self._shadowed_dynamic_builtins = shadow_try_body
        for stmt in getattr(node, "orelse", []):
            self.visit(stmt)
        killed_try_else = set(self.killed)
        shadow_try_else = set(self._shadowed_dynamic_builtins)
        orelse_dels = self._shallow_module_dels(getattr(node, "orelse", []))

        surviving = set(killed_try_else)
        surviving_shadow = set(shadow_try_else)
        for hk, hs in zip(handler_kills, handler_shadows):
            surviving &= hk
            surviving_shadow &= hs

        # Seed finalbody with killed_before because exceptions in try body
        # could cause finalbody to run without executing try body assignments;
        # subtract try/orelse/handler deletions so unshadowed dynamic builtins stay unshadowed.
        self.killed = set(killed_before)
        fin_seed_shadow = (shadow_before & surviving_shadow) - (
            try_dels | orelse_dels | all_handler_dels
        )
        self._shadowed_dynamic_builtins = set(fin_seed_shadow)
        finalbody = getattr(node, "finalbody", [])
        for stmt in finalbody:
            self.visit(stmt)
        shadow_fin = set(self._shadowed_dynamic_builtins)
        fin_dels = self._shallow_module_dels(finalbody)

        self.killed = surviving | set(self.killed)
        self._shadowed_dynamic_builtins = (surviving_shadow - fin_dels) | (
            shadow_fin - fin_seed_shadow
        )

    def visit_TryStar(self, node: ast.AST) -> None:
        self.visit_Try(node)

    def visit_With(self, node: Union[ast.With, ast.AsyncWith]) -> None:
        killed_before = set(self.killed)
        shadow_before = set(self._shadowed_dynamic_builtins)
        body_dels = self._shallow_module_dels(node.body)
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self.visit(item.optional_vars)
                self._record_killed_targets([item.optional_vars])
        for stmt in node.body:
            self.visit(stmt)
        # Deliberately fail-closed: context managers may exit early or swallow exceptions
        self.killed = killed_before
        self._shadowed_dynamic_builtins = (
            (shadow_before - body_dels) & self._shadowed_dynamic_builtins
        )

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_With(node)

    def visit_Match(self, node: ast.AST) -> None:
        def _commit_downstream_pattern(clause: _CompoundClause) -> None:
            for bound, cap_node in self._collect_pattern_capture_nodes(clause.pattern):
                if (
                    self._should_inspect_read(cap_node)
                    and not self._is_in_comp(bound)
                    and not (
                        getattr(cap_node, "lineno", None) == self.u_end
                        and self.u_end_col is None
                    )
                ):
                    self.killed.add(bound)

        self.visit(getattr(node, "subject"))
        killed_before = set(self.killed)
        shadow_before = set(self._shadowed_dynamic_builtins)
        case_shadows: List[Set[str]] = []
        for clause in _lower_compound_clauses(node):
            self.killed = set(killed_before)
            self._shadowed_dynamic_builtins = set(shadow_before)
            if clause.pattern is not None:
                self.visit(clause.pattern)
            _commit_downstream_pattern(clause)
            if clause.guard_or_header is not None:
                self.visit(clause.guard_or_header)
            for stmt in clause.body:
                self.visit(stmt)
            case_shadows.append(set(self._shadowed_dynamic_builtins))
        self.killed = killed_before
        merged_shadow = set(shadow_before)
        for cs in case_shadows:
            merged_shadow &= cs
        self._shadowed_dynamic_builtins = merged_shadow

    def visit_MatchAs(self, node: ast.AST) -> None:
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self._record_module_shadow_names(_extract_import_bound_names(node))
        if self._should_inspect_read(node) and not (
            getattr(node, "lineno", None) == self.u_end and self.u_end_col is None
        ):
            self._record_import_names(node, self.killed)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        imported_dyn_aliases: Set[str] = set()
        for alias in node.names:
            bound = alias.asname or alias.name
            if node.module in ("builtins", "__builtins__") and (
                alias.name in self._DYNAMIC_READ_FUNCS
                and (alias.name != "globals" or self.is_module_scope)
            ):
                imported_dyn_aliases.add(bound)
            elif (node.module == "sys" and alias.name == "_getframe") or (
                node.module == "inspect" and alias.name == "currentframe"
            ):
                imported_dyn_aliases.add(bound)
        if imported_dyn_aliases:
            self._dynamic_read_aliases.update(imported_dyn_aliases)
        self._record_module_shadow_names(
            set(_extract_import_bound_names(node)) - imported_dyn_aliases
        )
        if self._should_inspect_read(node):
            if not (getattr(node, "lineno", None) == self.u_end and self.u_end_col is None):
                self._record_import_names(node, self.killed)
            if imported_dyn_aliases or any(alias.name == "*" for alias in node.names):
                self._mark_dynamic_read()

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        if self._should_inspect_read(node):
            func_name = _extract_direct_or_builtin_callee_name(node.func)
            if func_name in self._DYNAMIC_READ_FUNCS:
                if func_name == "globals" and not self.is_module_scope:
                    return
                if (
                    isinstance(node.func, ast.Name)
                    and not self._is_unshadowed_dynamic_name(func_name)
                    and func_name not in self._dynamic_read_aliases
                ):
                    return
                self._mark_dynamic_read()
            elif (
                isinstance(node.func, ast.Name)
                and node.func.id in self._dynamic_read_aliases
            ):
                self._mark_dynamic_read()


class _StrictPostLineVisitor(_DownstreamReadVisitor):
    """Downstream read visitor strictly checking nodes starting after a given line and column.

    Boundary Invariant:
        When ``u_end_col`` is None, same-line statements on line ``u_end`` return False
        (not after unit), whereas ``_DownstreamReadVisitor`` returns True (fail-closed).
        This distinction is deliberate: ``_StrictPostLineVisitor`` evaluates statements
        strictly occurring downstream of compound constructs (such as ``with`` or ``try``
        blocks), whereas ``_DownstreamReadVisitor`` enforces fail-closed capture on
        ambiguous unit boundaries.
    """

    def _is_node_after_unit(self, node: ast.AST) -> bool:
        """Determines if an AST node strictly occurs downstream of the unit boundary.

        When ``u_end_col`` is None, same-line statements on line ``u_end`` return False
        as they are not strictly downstream of the compound construct.
        """
        lineno = getattr(node, "lineno", None)
        if lineno is None:
            return False
        if lineno > self.u_end:
            return True
        if lineno == self.u_end and self.u_end_col is not None:
            col = getattr(node, "col_offset", None)
            return col is not None and col >= int(self.u_end_col)
        return False

    def _is_node_inside_unit(self, node: ast.AST) -> bool:
        return _is_ast_node_within_unit_bounds(
            node,
            self.u_start,
            self.u_end,
            u_end_col=self.u_end_col,
            u_start_col=self.u_start_col,
        )


_block_terminates = _block_unconditionally_terminates


class _UnitLiveInVisitor(_BaseScopeVisitor):
    """Extracts live-in variable names (loaded before being stored) within a unit's bounds."""

    def __init__(
        self,
        u_start: int,
        u_end: int,
        u_end_col: Optional[int] = None,
        candidates: Optional[Set[str]] = None,
        u_start_col: Optional[int] = None,
        scope_node: Optional[ast.AST] = None,
        *,
        include_annotations: bool = True,
        shadowed_builtins: AbstractSet[str] = frozenset(),
    ) -> None:
        super().__init__()
        self.u_start = u_start
        self.u_end = u_end
        self.u_end_col = u_end_col
        self.u_start_col = u_start_col
        self.candidates = candidates
        self.scope_node = scope_node
        self.include_annotations = include_annotations
        self._unshadowed_builtins: FrozenSet[str] = frozenset(_BUILTIN_NAMES) - frozenset(
            shadowed_builtins
        )
        self.live_ins: Set[str] = set()
        self.stored: Set[str] = set()
        self._branch_depth: int = 0
        self._deferred_live_ins: Dict[str, Set[str]] = {}
        self._fn_callers: Dict[str, Set[str]] = {}
        self._directly_loaded_names: Set[str] = set()

    def _is_inside(self, node: ast.AST) -> bool:
        return _is_ast_node_within_unit_bounds(
            node,
            self.u_start,
            self.u_end,
            u_end_col=self.u_end_col,
            u_start_col=self.u_start_col,
        )

    def _expand_deferred_callers(self, fn_name: str) -> Set[str]:
        return _collect_reachable_names(fn_name, self._fn_callers)

    def _commit_unconditional_store(self, name: str) -> None:
        self.stored.add(name)
        if self._branch_depth == 0 and self._in_comp_body == 0:
            self._directly_loaded_names.discard(name)
            if name in self._deferred_live_ins:
                self._deferred_live_ins.pop(name, None)
                self.live_ins.discard(name)

    def _record_live_in(
        self, name: str, *, deferred_fn: Optional[str] = None
    ) -> None:
        """Records a variable name as a live-in if not stored, in comp, or builtin."""
        callers: Set[str] = set()
        materialized = False
        if deferred_fn is None:
            if not self._is_in_comp(name):
                self._directly_loaded_names.add(name)
            for var_name, fn_names in list(self._deferred_live_ins.items()):
                if name in fn_names and var_name not in self.stored:
                    self._deferred_live_ins.pop(var_name, None)
        else:
            self._fn_callers.setdefault(name, set()).add(deferred_fn)
            callers = self._expand_deferred_callers(deferred_fn)
            materialized = bool(callers & self._directly_loaded_names)
            for var_name, fn_names in list(self._deferred_live_ins.items()):
                if name in fn_names:
                    fn_names.update(callers)
                    if fn_names & self._directly_loaded_names and var_name not in self.stored:
                        self._deferred_live_ins.pop(var_name, None)
        if (
            name not in self.stored
            and not self._is_in_comp(name)
            and (self.candidates is None or name in self.candidates)
            and name not in self._unshadowed_builtins
        ):
            if deferred_fn is not None and not materialized:
                if name not in self.live_ins:
                    self.live_ins.add(name)
                    self._deferred_live_ins[name] = set(callers)
                elif name in self._deferred_live_ins:
                    self._deferred_live_ins[name].update(callers)
            else:
                self.live_ins.add(name)
                self._deferred_live_ins.pop(name, None)

    def _record_nested_free_reads(
        self,
        node: Union[
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.Lambda,
            ast.ClassDef,
        ],
        *,
        include_header: bool = True,
        include_body: bool = True,
        deferred_fn: Optional[str] = None,
    ) -> None:
        for free in _extract_nested_scope_free_reads(
            node,
            include_header=include_header,
            include_body=include_body,
            include_annotations=self.include_annotations,
        ):
            self._record_live_in(free, deferred_fn=deferred_fn)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        if self._is_inside(node):
            self._record_nested_free_reads(node)
        else:
            self.generic_visit(node)

    def _visit_named_scope_def(
        self,
        node: Union[ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef],
    ) -> None:
        if self.scope_node is not None and node is self.scope_node:
            self.generic_visit(node)
            return
        if self._is_inside(node):
            self._record_nested_free_reads(node, include_body=False)
            if isinstance(node, ast.ClassDef):
                eager_free, deferred_free, _ = _extract_class_body_split_free_reads(node)
                for free in eager_free:
                    self._record_live_in(free)
                has_cls_hooks = bool(
                    node.decorator_list or node.bases or node.keywords
                )
                if has_cls_hooks:
                    for free in deferred_free:
                        self._record_live_in(free)
                self._commit_unconditional_store(node.name)
                if not has_cls_hooks:
                    for free in deferred_free:
                        self._record_live_in(free)
                return
            if node.decorator_list:
                self._record_nested_free_reads(
                    node, include_header=False, deferred_fn=None
                )
                self._commit_unconditional_store(node.name)
                return
            self._commit_unconditional_store(node.name)
            deferred_fn = (
                node.name
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and self._branch_depth == 0
                and self._in_comp_body == 0
                else None
            )
            self._record_nested_free_reads(
                node, include_header=False, deferred_fn=deferred_fn
            )
        else:
            self.generic_visit(node)

    def visit_FunctionDef(
        self, node: Union[ast.FunctionDef, ast.AsyncFunctionDef]
    ) -> None:
        self._visit_named_scope_def(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_named_scope_def(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_named_scope_def(node)

    def _visit_import_node(self, node: Union[ast.Import, ast.ImportFrom]) -> None:
        if self._is_inside(node):
            before = set(self.stored)
            self._record_import_names(node, self.stored)
            for name in self.stored - before:
                self._commit_unconditional_store(name)
        else:
            self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        self._visit_import_node(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._visit_import_node(node)

    def visit_Name(self, node: ast.Name) -> None:
        if self._is_inside(node):
            if isinstance(node.ctx, ast.Load):
                self._record_live_in(node.id)
            elif isinstance(node.ctx, ast.Store):
                if not self._is_in_comp(node.id):
                    self._commit_unconditional_store(node.id)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self._is_inside(node):
            if isinstance(node.target, ast.Name):
                self._record_live_in(node.target.id)
            else:
                self.visit(node.target)
            self.visit(node.value)
            if isinstance(node.target, ast.Name):
                self._commit_unconditional_store(node.target.id)
        else:
            self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for t in node.targets:
            self.visit(t)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if self.include_annotations:
            before_ann = set(self.stored)
            self._branch_depth += 1
            try:
                self.visit(node.annotation)
            finally:
                self._branch_depth -= 1
            self.stored = before_ann
        if node.value is not None:
            self.visit(node.value)
            self.visit(node.target)
        elif not isinstance(node.target, ast.Name):
            before_t = set(self.stored)
            self._branch_depth += 1
            try:
                self.visit(node.target)
            finally:
                self._branch_depth -= 1
            self.stored = before_t

    def visit_Assert(self, node: ast.Assert) -> None:
        before = set(self.stored)
        self._branch_depth += 1
        try:
            self.visit(node.test)
            if node.msg is not None:
                self.visit(node.msg)
        finally:
            self._branch_depth -= 1
        self.stored = before

    def _visit_delete_target(self, target: ast.AST) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._visit_delete_target(elt)
        elif isinstance(target, ast.Name) and isinstance(target.ctx, ast.Del):
            if self._is_inside(target):
                self._record_live_in(target.id)
                self.stored.discard(target.id)
        else:
            self.visit(target)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            self._visit_delete_target(target)

    def visit_TypeAlias(self, node: ast.AST) -> None:
        if not self._is_inside(node):
            self.generic_visit(node)
            return
        before = set(self.stored)
        self._visit_type_alias_node(
            node, self.stored, self._record_live_in
        )
        for name in self.stored - before:
            self._commit_unconditional_store(name)

    def _visit_short_circuit_tail(self, tail_exprs: Sequence[ast.expr]) -> None:
        stored_after_first = set(self.stored)
        self._branch_depth += 1
        try:
            for expr in tail_exprs:
                self.visit(expr)
        finally:
            self._branch_depth -= 1
        self.stored = stored_after_first

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if not node.values:
            return
        self.visit(node.values[0])
        self._visit_short_circuit_tail(node.values[1:])

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.visit(node.test)
        stored_before = set(self.stored)
        self._branch_depth += 1
        try:
            self.visit(node.body)
            stored_body = set(self.stored)
            self.stored = set(stored_before)
            self.visit(node.orelse)
            stored_else = set(self.stored)
        finally:
            self._branch_depth -= 1
        self.stored = stored_body & stored_else
        for name in list(self.stored - stored_before):
            self._commit_unconditional_store(name)

    def visit_Compare(self, node: ast.Compare) -> None:
        self.visit(node.left)
        if not node.comparators:
            return
        self.visit(node.comparators[0])
        if len(node.comparators) > 1:
            self._visit_short_circuit_tail(node.comparators[1:])

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        if self._is_inside(node.target) and isinstance(node.target, ast.Name):
            self._commit_unconditional_store(node.target.id)

    def _collect_branch_stored(
        self, stmts: Sequence[ast.stmt], initial: Set[str]
    ) -> Set[str]:
        self.stored = set(initial)
        self._branch_depth += 1
        try:
            for s in stmts:
                self.visit(s)
        finally:
            self._branch_depth -= 1
        return set(self.stored)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        stored_before = set(self.stored)
        stored_then = self._collect_branch_stored(node.body, stored_before)
        stored_else = self._collect_branch_stored(node.orelse, stored_before)

        if node.orelse:
            then_term = _block_terminates(node.body)
            else_term = _block_terminates(node.orelse)
            if then_term and not else_term:
                self.stored = stored_else
            elif else_term and not then_term:
                self.stored = stored_then
            elif then_term and else_term:
                self.stored = stored_before
            else:
                self.stored = stored_then & stored_else
        else:
            self.stored = stored_before
        for name in list(self.stored - stored_before):
            self._commit_unconditional_store(name)

    def _visit_loop_body(
        self,
        test_or_iter: ast.AST,
        body: Sequence[ast.stmt],
        orelse: Sequence[ast.stmt],
        target: Optional[ast.AST] = None,
    ) -> None:
        self.visit(test_or_iter)
        stored_before = set(self.stored)
        self._branch_depth += 1
        try:
            if target is not None:
                self.visit(target)
            for s in body:
                self.visit(s)
            self.stored = set(stored_before)
            for s in orelse:
                self.visit(s)
        finally:
            self._branch_depth -= 1
        self.stored = set(stored_before)

    def visit_For(self, node: Union[ast.For, ast.AsyncFor]) -> None:
        self._visit_loop_body(node.iter, node.body, node.orelse, target=node.target)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)

    def visit_While(self, node: ast.While) -> None:
        self._visit_loop_body(node.test, node.body, node.orelse)

    def visit_Try(self, node: Union[ast.Try, ast.AST]) -> None:
        stored_before = set(self.stored)
        self._branch_depth += 1
        try:
            for s in getattr(node, "body", []):
                self.visit(s)
            stored_after_body = set(self.stored)
            for h in getattr(node, "handlers", []):
                self.stored = set(stored_before)
                h_type = getattr(h, "type", None)
                if h_type is not None:
                    self.visit(h_type)
                name_val = getattr(h, "name", None)
                if isinstance(name_val, str) and self._is_inside(h):
                    self.stored.add(name_val)
                for s in getattr(h, "body", []):
                    self.visit(s)
            self.stored = set(stored_after_body)
            for s in getattr(node, "orelse", []):
                self.visit(s)
            self.stored = set(stored_before)
            for s in getattr(node, "finalbody", []):
                self.visit(s)
        finally:
            self._branch_depth -= 1
        self.stored = set(stored_before)

    def visit_TryStar(self, node: ast.AST) -> None:
        self.visit_Try(node)

    def visit_With(self, node: Union[ast.With, ast.AsyncWith]) -> None:
        stored_before = set(self.stored)
        self._branch_depth += 1
        try:
            for item in getattr(node, "items", []):
                self.visit(item.context_expr)
                if getattr(item, "optional_vars", None) is not None:
                    self.visit(item.optional_vars)
            for s in getattr(node, "body", []):
                self.visit(s)
        finally:
            self._branch_depth -= 1
        self.stored = set(stored_before)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_With(node)

    def visit_Match(self, node: ast.AST) -> None:
        def _commit_live_in_pattern(clause: _CompoundClause) -> None:
            for bound, cap_node in self._collect_pattern_capture_nodes(clause.pattern):
                if self._is_inside(cap_node) and not self._is_in_comp(bound):
                    self.stored.add(bound)

        self._branch_depth += 1
        try:
            self._traverse_isolated_cases(
                node,
                lambda: self.stored,
                lambda s: setattr(self, "stored", s),
                commit_pattern_binds=_commit_live_in_pattern,
            )
        finally:
            self._branch_depth -= 1

    def visit_MatchAs(self, node: ast.AST) -> None:
        self.generic_visit(node)


def _extract_unit_live_in_names(
    scope_node: ast.AST,
    u_start: int,
    u_end: int,
    u_end_col: Optional[int] = None,
    candidates: Optional[Set[str]] = None,
    u_start_col: Optional[int] = None,
) -> Set[str]:
    """Extracts variables read within unit bounds before any store, within the scope."""
    visitor = _UnitLiveInVisitor(
        u_start,
        u_end,
        u_end_col=u_end_col,
        candidates=candidates,
        u_start_col=u_start_col,
        scope_node=scope_node,
    )
    stmts = _extract_scope_stmts(scope_node)
    if stmts:
        for stmt in stmts:
            visitor.visit(stmt)
    else:
        visitor.visit(scope_node)
    return visitor.live_ins
