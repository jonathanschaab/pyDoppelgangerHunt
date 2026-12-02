"""AST parsing, canonicalization, token normalization, and unit harvesting."""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
import os
import tokenize
from collections import deque
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from pydoppelgangerhunt._ast_compat import (
    AST_MATCH_CASE_TYPES,
    AST_MATCH_TYPES,
    AST_TRYSTAR_TYPES,
    AST_TRY_OR_TRYSTAR_TYPES,
    is_match_node,
)
from pydoppelgangerhunt.source_lines import (
    coerce_unit_file_str,
    extract_notebook_code_cell_text,
    safe_parse_ast,
    split_source_lines,
)

BUILTIN_NAMES: Set[str] = set(dir(builtins))

COMPOUND_BLOCK_TYPES: Tuple[type, ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    *AST_TRYSTAR_TYPES,
    ast.With,
    ast.AsyncWith,
    *AST_MATCH_TYPES,
)

BRANCH_NODE_TYPES: Tuple[type, ...] = (
    ast.If,
    ast.IfExp,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    *AST_TRYSTAR_TYPES,
    ast.ExceptHandler,
    *AST_MATCH_CASE_TYPES,
    ast.With,
    ast.AsyncWith,
)

TRY_NODE_TYPES: Tuple[type, ...] = AST_TRY_OR_TRYSTAR_TYPES


def is_boilerplate_node(node: ast.AST) -> bool:
    """Checks if an AST statement node is logging, print, or assertion boilerplate."""
    if isinstance(node, ast.Assert):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        call = node.value
        if isinstance(call.func, ast.Name) and call.func.id in ("print", "log"):
            return True
        if isinstance(call.func, ast.Attribute):
            if call.func.attr in (
                "debug",
                "info",
                "warning",
                "warn",
                "error",
                "critical",
                "exception",
                "fatal",
                "trace",
                "log",
                "_log",
            ):
                return True
            if isinstance(call.func.value, ast.Name) and call.func.value.id in ("logger", "logging"):
                return True
    return False


class _CommutativeCanonicalizer(ast.NodeTransformer):
    """Canonicalizes commutative and symmetric AST nodes to ensure permutation invariance (NiCad-style)."""

    def _sort_key(self, node: ast.AST) -> str:
        """Generates a stable string key for sorting commutative AST operands."""
        try:
            return ast.dump(node)
        except (TypeError, ValueError, RecursionError):
            return type(node).__name__

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.BoolOp:
        """Canonicalizes boolean operations (and, or) by sorting operands."""
        self.generic_visit(node)
        node.values = sorted(node.values, key=self._sort_key)
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.BinOp:
        """Canonicalizes commutative binary operations (+, *, &, |, ^) by sorting operands."""
        self.generic_visit(node)
        if isinstance(node.op, (ast.Add, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)):
            k_left = self._sort_key(node.left)
            k_right = self._sort_key(node.right)
            if k_left > k_right:
                node.left, node.right = node.right, node.left
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.Compare:
        """Canonicalizes symmetric comparisons (==, !=, is, is not) by sorting operands."""
        self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
            k_left = self._sort_key(node.left)
            k_right = self._sort_key(node.comparators[0])
            if k_left > k_right:
                node.left, node.comparators[0] = node.comparators[0], node.left
        return node

    def visit_MatchOr(self, node: ast.AST) -> ast.AST:  # pragma: no cover (py310+)
        """Canonicalizes pattern matching alternatives (case A | B) by sorting patterns."""
        self.generic_visit(node)
        patterns = getattr(node, "patterns", None)
        if isinstance(patterns, list):
            setattr(node, "patterns", sorted(patterns, key=self._sort_key))
        return node


class _IdiomCanonicalizer(ast.NodeTransformer):
    """Canonicalizes Python idioms (loops to comprehensions, search loops to any/all) (PyChase-style)."""

    def _build_comp_assign(
        self,
        node: Union[ast.For, ast.AsyncFor],
        call_or_assign: Union[ast.Call, ast.Assign],
        ifs: Sequence[ast.expr],
    ) -> Optional[ast.Assign]:
        """Constructs an accumulator ListComp, SetComp, or DictComp assignment node."""
        is_async = 1 if isinstance(node, ast.AsyncFor) else 0
        gens = [
            ast.comprehension(
                target=node.target,
                iter=node.iter,
                ifs=list(ifs),
                is_async=is_async,
            )
        ]
        if isinstance(call_or_assign, ast.Call):
            call = call_or_assign
            if (
                isinstance(call.func, ast.Attribute)
                and len(call.args) == 1
                and not call.keywords
                and call.func.attr in ("append", "add")
            ):
                target_expr: Optional[ast.expr] = None
                if isinstance(call.func.value, ast.Name):
                    target_expr = ast.Name(id=call.func.value.id, ctx=ast.Store())
                elif isinstance(call.func.value, ast.Attribute):
                    target_expr = ast.Attribute(
                        value=call.func.value.value,
                        attr=call.func.value.attr,
                        ctx=ast.Store(),
                    )
                if target_expr is not None:
                    comp_val: ast.expr = (
                        ast.ListComp(elt=call.args[0], generators=gens)
                        if call.func.attr == "append"
                        else ast.SetComp(elt=call.args[0], generators=gens)
                    )
                    return ast.Assign(targets=[target_expr], value=comp_val)
        elif isinstance(call_or_assign, ast.Assign):
            assign = call_or_assign
            if len(assign.targets) == 1 and isinstance(assign.targets[0], ast.Subscript):
                sub = assign.targets[0]
                target_expr = None
                if isinstance(sub.value, ast.Name):
                    target_expr = ast.Name(id=sub.value.id, ctx=ast.Store())
                elif isinstance(sub.value, ast.Attribute):
                    target_expr = ast.Attribute(
                        value=sub.value.value,
                        attr=sub.value.attr,
                        ctx=ast.Store(),
                    )
                if target_expr is not None:
                    dict_comp = ast.DictComp(key=sub.slice, value=assign.value, generators=gens)
                    return ast.Assign(targets=[target_expr], value=dict_comp)
        return None

    def _build_listcomp_assign(
        self, node: ast.For, call: ast.Call, ifs: Sequence[ast.expr]
    ) -> Optional[ast.Assign]:
        """Backward-compatible wrapper for listcomp assignment."""
        return self._build_comp_assign(node, call, ifs)

    @staticmethod
    def _get_single_stmt(node: Union[ast.For, ast.AsyncFor]) -> Optional[ast.stmt]:
        if len(node.body) == 1 and not node.orelse:
            return node.body[0]
        return None

    @staticmethod
    def _get_single_if_child(stmt: ast.stmt) -> Optional[Tuple[ast.expr, ast.stmt]]:
        if isinstance(stmt, ast.If) and len(stmt.body) == 1 and not stmt.orelse:
            return stmt.test, stmt.body[0]
        return None

    def _transform_accumulator_loop(
        self, node: Union[ast.For, ast.AsyncFor]
    ) -> Optional[ast.Assign]:
        """Transforms a single-statement accumulator for-loop into an equivalent comprehension assignment."""
        stmt = self._get_single_stmt(node)
        if stmt is None:
            return None

        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            return self._build_comp_assign(node, stmt.value, [])
        if isinstance(stmt, ast.Assign):
            return self._build_comp_assign(node, stmt, [])

        if_info = self._get_single_if_child(stmt)
        if if_info is not None:
            test, inner = if_info
            if isinstance(inner, ast.Expr) and isinstance(inner.value, ast.Call):
                return self._build_comp_assign(node, inner.value, [test])
            if isinstance(inner, ast.Assign):
                return self._build_comp_assign(node, inner, [test])
        return None

    def _build_reduction_return(
        self, func_name: str, test_expr: ast.expr, node: ast.For
    ) -> ast.Return:
        """Constructs a functional reduction (any/all) generator return statement."""
        return ast.Return(
            value=ast.Call(
                func=ast.Name(id=func_name, ctx=ast.Load()),
                args=[
                    ast.GeneratorExp(
                        elt=test_expr,
                        generators=[
                            ast.comprehension(
                                target=node.target,
                                iter=node.iter,
                                ifs=[],
                                is_async=0,
                            )
                        ],
                    )
                ],
                keywords=[],
            )
        )

    def _transform_reduction_loop(self, node: ast.For) -> Optional[ast.Return]:
        """Transforms search loops into equivalent functional any() or all() generator calls."""
        stmt = self._get_single_stmt(node)
        if stmt is None:
            return None
        if_info = self._get_single_if_child(stmt)
        if if_info is None:
            return None
        test, inner = if_info
        if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Constant):
            ret_val = inner.value.value
            if ret_val is True:
                return self._build_reduction_return("any", test, node)
            if ret_val is False and isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                return self._build_reduction_return("all", test.operand, node)
        return None

    def _canonicalize_for_loop(
        self, node: Union[ast.For, ast.AsyncFor], *, allow_reduction: bool
    ) -> ast.AST:
        self.generic_visit(node)
        acc_assign = self._transform_accumulator_loop(node)
        if acc_assign is not None:
            return ast.fix_missing_locations(ast.copy_location(acc_assign, node))
        if allow_reduction and isinstance(node, ast.For):
            red_ret = self._transform_reduction_loop(node)
            if red_ret is not None:
                return ast.fix_missing_locations(ast.copy_location(red_ret, node))
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        """Visits and canonicalizes accumulator and reduction for-loops."""
        return self._canonicalize_for_loop(node, allow_reduction=True)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AST:
        """Visits and canonicalizes async accumulator for-loops."""
        return self._canonicalize_for_loop(node, allow_reduction=False)


class _AbstractCondSentinel(ast.AST):
    """Private AST sentinel marking an abstracted branch, loop, or match-guard condition."""

    _fields = ()


class _AbstractExprSentinel(ast.AST):
    """Private AST sentinel marking an abstracted assignment expression."""

    _fields = ()


_ABSTRACT_COND_SENTINEL = _AbstractCondSentinel()
_ABSTRACT_EXPR_SENTINEL = _AbstractExprSentinel()


def _walk_ast_nodes(
    root: ast.AST,
    strip_annotations: bool = False,
    filter_boilerplate: bool = False,
    abstract_expressions: bool = False,
) -> List[ast.AST]:
    """Traverses AST nodes in BFS order, optionally omitting annotations, boilerplate, or abstracting expressions."""
    nodes: List[ast.AST] = []
    todo: deque[ast.AST] = deque([root])
    while todo:
        node = todo.popleft()
        if filter_boilerplate and is_boilerplate_node(node):
            continue
        nodes.append(node)
        for name, value in ast.iter_fields(node):
            if strip_annotations and name in ("annotation", "returns", "type_comment", "type_params"):
                continue
            if abstract_expressions and name == "test" and isinstance(node, (ast.If, ast.While, ast.IfExp)):
                if isinstance(value, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
                    nodes.append(_ABSTRACT_COND_SENTINEL)
                    continue
            if (
                abstract_expressions
                and name == "guard"
                and isinstance(node, AST_MATCH_CASE_TYPES)  # pragma: no cover (py310+)
            ):
                if isinstance(value, (ast.Compare, ast.BoolOp, ast.UnaryOp)):
                    nodes.append(_ABSTRACT_COND_SENTINEL)
                    continue
            if abstract_expressions and name == "value" and isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if isinstance(value, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.IfExp)):
                    nodes.append(_ABSTRACT_EXPR_SENTINEL)
                    continue
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        todo.append(item)
            elif isinstance(value, ast.AST):
                todo.append(value)
    return nodes


def _resolve_consistent_token(
    name: str,
    arg_map: Dict[str, int],
    lvar_map: Optional[Dict[str, int]] = None,
) -> str:
    """Resolves identifier token preserving builtins, parameter bindings, and local assignments."""
    if name in BUILTIN_NAMES:
        return f"BUILTIN_{name}"
    if name in arg_map:
        return f"ARG_{arg_map[name]}"
    if lvar_map is not None:
        return f"LVAR_{lvar_map.setdefault(name, len(lvar_map))}"
    return f"ARG_{arg_map.setdefault(name, len(arg_map))}"


def _resolve_named_token(
    name: str,
    kind: str,
    consistent_renaming: bool,
    blind_indexing: bool,
    primary_map: Dict[str, int],
    secondary_map: Optional[Dict[str, int]] = None,
) -> str:
    """Formats an AST identifier token according to renaming and indexing configurations."""
    if consistent_renaming:
        return _resolve_consistent_token(name, primary_map, secondary_map)
    if blind_indexing:
        target = secondary_map if secondary_map is not None else primary_map
        return f"{kind}_{target.setdefault(name, len(target))}"
    return kind


def _get_docstring_node(root_node: ast.AST) -> Optional[ast.AST]:
    """Retrieves the docstring expression node from a statement container."""
    if hasattr(root_node, "body") and root_node.body:
        first_stmt = root_node.body[0]
        if isinstance(first_stmt, ast.Expr) and isinstance(first_stmt.value, ast.Constant) and isinstance(first_stmt.value.value, str):
            return first_stmt
    return None


def get_ast_tokens(
    node_or_nodes: Any,
    blind_indexing: bool = False,
    strip_annotations: bool = True,
    blind_literals: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    abstract_expressions: bool = False,
    strip_docstrings: bool = True,
) -> List[str]:
    """Normalizes an AST node or list of statements into a structural token sequence."""
    nodes = node_or_nodes if isinstance(node_or_nodes, (list, tuple)) else [node_or_nodes]
    tokens: List[str] = []
    var_map: Dict[str, int] = {}
    attr_map: Dict[str, int] = {}
    arg_map: Dict[str, int] = {}
    lvar_map: Dict[str, int] = {}

    for root_node in nodes:
        doc_nodes: Set[int] = set()
        if strip_docstrings or blind_literals:
            sub_roots = [root_node] if isinstance(root_node, ast.AST) else [x for x in root_node if isinstance(x, ast.AST)]
            for r in sub_roots:
                for container in ast.walk(r):
                    if isinstance(container, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                        dn = _get_docstring_node(container)
                        if dn is not None:
                            doc_nodes.add(id(dn))
                            if hasattr(dn, "value"):
                                doc_nodes.add(id(dn.value))

        if consistent_renaming and isinstance(root_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for a in (
                root_node.args.posonlyargs
                + root_node.args.args
                + root_node.args.kwonlyargs
            ):
                if a.arg not in BUILTIN_NAMES:
                    arg_map.setdefault(a.arg, len(arg_map))
            if root_node.args.vararg and root_node.args.vararg.arg not in BUILTIN_NAMES:
                arg_map.setdefault(root_node.args.vararg.arg, len(arg_map))
            if root_node.args.kwarg and root_node.args.kwarg.arg not in BUILTIN_NAMES:
                arg_map.setdefault(root_node.args.kwarg.arg, len(arg_map))

        for child in _walk_ast_nodes(
            root_node,
            strip_annotations=strip_annotations,
            filter_boilerplate=filter_boilerplate,
            abstract_expressions=abstract_expressions,
        ):
            if id(child) in doc_nodes:
                continue
            node_type = type(child).__name__
            if isinstance(child, ast.Constant):
                if blind_literals:
                    tokens.append("LITERAL")
                else:
                    tokens.append(f"CONST_{type(child.value).__name__}")
            elif isinstance(child, _AbstractExprSentinel):
                tokens.append("EXPR")
            elif isinstance(child, _AbstractCondSentinel):
                tokens.append("COND")
            elif isinstance(child, ast.Name):
                tokens.append(
                    _resolve_named_token(
                        child.id,
                        "VAR",
                        consistent_renaming,
                        blind_indexing,
                        arg_map,
                        lvar_map if consistent_renaming else var_map,
                    )
                )
            elif isinstance(child, ast.Attribute):
                if consistent_renaming or blind_indexing:
                    tokens.append(f"ATTR_{attr_map.setdefault(child.attr, len(attr_map))}")
                else:
                    tokens.append("ATTR")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                tokens.append("FUNC")
            elif isinstance(child, ast.ClassDef):
                tokens.append("CLASS")
            elif isinstance(child, ast.arg):
                tokens.append(
                    _resolve_named_token(
                        child.arg,
                        "ARG",
                        consistent_renaming,
                        blind_indexing,
                        arg_map,
                    )
                )
            elif strip_annotations and isinstance(child, ast.AnnAssign):
                tokens.append("Assign")
            else:
                tokens.append(node_type)

    return tokens


def _tokens_to_shingles(
    tokens: Sequence[str], k: int = 3
) -> Tuple[Set[Tuple[str, ...]], int]:
    """Builds overlapping k-shingles from a structural AST token sequence."""
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set(), len(tokens)
    shingles: Set[Tuple[str, ...]] = set()
    for i in range(len(tokens) - k + 1):
        shingles.add(tuple(tokens[i : i + k]))
    return shingles, len(tokens)


def _tokens_to_characteristic_vector(tokens: Sequence[str]) -> Dict[str, int]:
    """Builds a Deckard-style multiset frequency vector from a structural AST token sequence."""
    counts: Dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    return counts


def get_ast_shingles(
    node_or_nodes: Any,
    k: int = 3,
    blind_indexing: bool = False,
    strip_annotations: bool = True,
    blind_literals: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    abstract_expressions: bool = False,
    strip_docstrings: bool = True,
) -> Tuple[Set[Tuple[str, ...]], int]:
    """Normalizes an AST node or list of statements into structural tokens and produces overlapping k-shingles."""
    return _tokens_to_shingles(
        get_ast_tokens(node_or_nodes, blind_indexing, strip_annotations, blind_literals, filter_boilerplate, consistent_renaming, abstract_expressions, strip_docstrings),
        k=k,
    )


def get_ast_characteristic_vector(
    node_or_nodes: Any,
    blind_indexing: bool = False,
    strip_annotations: bool = True,
    blind_literals: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    abstract_expressions: bool = False,
    strip_docstrings: bool = True,
) -> Dict[str, int]:
    """Computes a Deckard-style multiset frequency vector of AST tokens for permutation-invariant comparison."""
    return _tokens_to_characteristic_vector(
        get_ast_tokens(node_or_nodes, blind_indexing, strip_annotations, blind_literals, filter_boilerplate, consistent_renaming, abstract_expressions, strip_docstrings)
    )


class _CallSequenceExtractor(ast.NodeVisitor):
    """Extracts the ordered sequence of call target names from an AST node."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def visit_Call(self, node: ast.Call) -> None:
        """Visits function/method call nodes and extracts their function name or attribute."""
        if isinstance(node.func, ast.Name):
            self.calls.append(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            self.calls.append(node.func.attr)
        self.generic_visit(node)


def extract_call_sequence(node_or_nodes: Any) -> List[str]:
    """Extracts ordered list of function and method calls from AST node(s)."""
    extractor = _CallSequenceExtractor()
    targets = node_or_nodes if isinstance(node_or_nodes, (list, tuple)) else [node_or_nodes]
    for item in targets:
        if isinstance(item, ast.AST):
            extractor.visit(item)
    return extractor.calls


def _compute_expression_complexity(node: ast.AST) -> int:
    """Computes structural operator complexity of an AST expression."""
    count = 0
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.BinOp,
                ast.BoolOp,
                ast.UnaryOp,
                ast.Compare,
                ast.Call,
                ast.Subscript,
                ast.IfExp,
                ast.ListComp,
                ast.DictComp,
                ast.SetComp,
                ast.GeneratorExp,
            ),
        ):
            count += 1
    return count


def _harvest_complex_expressions(
    root: ast.AST, min_complexity: int = 4
) -> List[Tuple[ast.AST, int, int]]:
    """Harvests outermost expression subtrees with operator complexity >= min_complexity."""
    results: List[Tuple[ast.AST, int, int]] = []
    expr_classes = (
        ast.BinOp,
        ast.BoolOp,
        ast.UnaryOp,
        ast.Compare,
        ast.Call,
        ast.IfExp,
        ast.ListComp,
        ast.DictComp,
        ast.SetComp,
        ast.GeneratorExp,
    )

    def _walk_outer(node: ast.AST) -> None:
        if isinstance(node, expr_classes):
            if _compute_expression_complexity(node) >= min_complexity:
                start = getattr(node, "lineno", 0)
                end = getattr(node, "end_lineno", None) or start
                results.append((node, start, end))
                return
        for child in ast.iter_child_nodes(node):
            _walk_outer(child)

    try:
        _walk_outer(root)
    except RecursionError:
        pass
    return results


class _ScopeHierarchyVisitor(ast.NodeVisitor):
    """Tracks lexical parent scopes for nested functions, closures, and enclosing classes."""

    def __init__(
        self,
        closure_parents: Optional[Dict[int, str]] = None,
        enclosing_classes: Optional[Dict[int, str]] = None,
        enclosing_class_starts: Optional[Dict[int, int]] = None,
        func_owners: Optional[Dict[int, str]] = None,
        harvest_closures: bool = True,
        func_is_async: Optional[Dict[int, bool]] = None,
    ) -> None:
        self.closure_parents: Dict[int, str] = closure_parents if closure_parents is not None else {}
        self.enclosing_classes: Dict[int, str] = enclosing_classes if enclosing_classes is not None else {}
        self.enclosing_class_starts: Dict[int, int] = (
            enclosing_class_starts if enclosing_class_starts is not None else {}
        )
        self.func_owners: Dict[int, str] = func_owners if func_owners is not None else {}
        self.func_is_async: Dict[int, bool] = (
            func_is_async if func_is_async is not None else {}
        )
        self.harvest_closures: bool = harvest_closures
        self.func_stack: List[str] = []
        self.async_stack: List[bool] = []
        self.class_stack: List[Tuple[str, int]] = []

    def generic_visit(self, node: ast.AST) -> None:
        if self.async_stack:
            self.func_is_async[id(node)] = self.async_stack[-1]
        self._record_class_enclosure(node)
        super().generic_visit(node)

    def _record_class_enclosure(self, node: ast.AST) -> None:
        if self.class_stack:
            self.enclosing_classes[id(node)] = self.class_stack[-1][0]
            self.enclosing_class_starts[id(node)] = self.class_stack[-1][1]

    def _visit_arg_defaults(self, args: ast.arguments) -> None:
        for default in args.defaults:
            self.visit(default)
        for kw_default in args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self.async_stack:
            self.func_is_async[id(node)] = self.async_stack[-1]
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword)
        for tp in getattr(node, "type_params", ()):
            self.visit(tp)

        self._record_class_enclosure(node)
        c_start = int(getattr(node, "lineno", 0))
        self.class_stack.append((node.name, c_start))
        saved_func_stack = self.func_stack
        self.func_stack = []
        self.async_stack.append(False)
        for stmt in node.body:
            self.visit(stmt)
        self.async_stack.pop()
        self.func_stack = saved_func_stack
        self.class_stack.pop()

    def _scope_function(self, fn: Union[ast.FunctionDef, ast.AsyncFunctionDef]) -> None:
        if self.async_stack:
            self.func_is_async[id(fn)] = self.async_stack[-1]
        for dec in fn.decorator_list:
            self.visit(dec)
        self._visit_arg_defaults(fn.args)
        all_args = (
            list(getattr(fn.args, "posonlyargs", []))
            + list(fn.args.args)
            + list(fn.args.kwonlyargs)
        )
        if fn.args.vararg is not None:
            all_args.append(fn.args.vararg)
        if fn.args.kwarg is not None:
            all_args.append(fn.args.kwarg)
        for arg in all_args:
            if arg.annotation is not None:
                self.visit(arg.annotation)
        if fn.returns is not None:
            self.visit(fn.returns)
        for tp in getattr(fn, "type_params", ()):
            self.visit(tp)

        self._record_class_enclosure(fn)
        if self.func_stack:
            self.closure_parents[id(fn)] = ":".join(self.func_stack)
        self.func_stack.append(fn.name)
        self.async_stack.append(isinstance(fn, ast.AsyncFunctionDef))
        for stmt in fn.body:
            self.visit(stmt)
        self.async_stack.pop()
        self.func_stack.pop()

    def visit_FunctionDef(self, fn: ast.FunctionDef) -> None:
        self._scope_function(fn)

    def visit_AsyncFunctionDef(self, fn: ast.AsyncFunctionDef) -> None:
        self._scope_function(fn)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        if self.async_stack:
            self.func_is_async[id(node)] = self.async_stack[-1]
        self._visit_arg_defaults(node.args)
        self.async_stack.append(False)
        self.visit(node.body)
        self.async_stack.pop()

    def _scope_comprehension(self, comp: ast.AST) -> None:
        if self.async_stack:
            self.func_is_async[id(comp)] = self.async_stack[-1]
        self._record_class_enclosure(comp)
        if self.func_stack:
            if self.harvest_closures or len(self.func_stack) == 1:
                self.func_owners[id(comp)] = ":".join(self.func_stack)
            else:
                self.func_owners[id(comp)] = self.func_stack[-1]
        self.generic_visit(comp)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._scope_comprehension(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._scope_comprehension(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._scope_comprehension(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._scope_comprehension(node)


_ClosureScoper = _ScopeHierarchyVisitor


class _DataTableVisitor(ast.NodeVisitor):
    """Harvests top-level module data tables (dict, list, set, tuple assignments)."""

    def __init__(self) -> None:
        self.tables: List[Tuple[str, ast.AST, int, int]] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, (ast.Dict, ast.List, ast.Set, ast.Tuple)):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                start = getattr(node, "lineno", 0)
                end = getattr(node, "end_lineno", None) or start
                self.tables.append((name, node.value, start, end))


def check_inline_suppression(file_lines: List[str], start: int, end: Optional[int]) -> bool:
    """Checks whether the AST unit's source range contains an inline suppression pragma."""
    eff_end = start if end is None else end
    check_start = max(1, start - 1)
    check_end = min(len(file_lines), eff_end)
    for line_num in range(check_start, check_end + 1):
        line = file_lines[line_num - 1]
        if "#" in line:
            comment = line.split("#", 1)[1].lower()
            if "pydoppelgangerhunt: ignore" in comment or "pydoppelgangerhunt:ignore" in comment:
                return True
            if "noqa: clone" in comment or "noqa:clone" in comment or "noqa: duplicate" in comment:
                return True
    return False


def is_decorator_named(d: ast.AST, name: str) -> bool:
    """Checks if an AST decorator node matches a given name, supporting call expressions."""
    target = d.func if isinstance(d, ast.Call) else d
    if isinstance(target, ast.Name):
        return bool(target.id == name)
    if isinstance(target, ast.Attribute):
        return bool(target.attr == name)
    return False


def compute_cyclomatic_complexity(target: Any) -> int:
    """Calculates McCabe Cyclomatic Complexity for an AST node or statement sequence."""
    if not target:
        return 1
    nodes: Sequence[ast.AST]
    if isinstance(target, ast.AST):
        nodes = [target]
    elif isinstance(target, (list, tuple)):
        nodes = [n for n in target if isinstance(n, ast.AST)]
    else:
        return 1

    complexity = 1
    for root in nodes:
        for node in ast.walk(root):
            if isinstance(node, BRANCH_NODE_TYPES):
                complexity += 1
            elif isinstance(node, ast.BoolOp):
                complexity += max(0, len(node.values) - 1)
            elif isinstance(node, ast.comprehension):
                complexity += len(node.ifs)
    return complexity


def _record_unit(
    units: List[Dict[str, Any]],
    name: str,
    rel_file: str,
    start: int,
    end: int,
    ast_target: Any,
    min_lines: int,
    min_tokens: int,
    kind: str,
    file_lines: Optional[List[str]] = None,
    blind_indexing: bool = False,
    strip_annotations: bool = True,
    blind_literals: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    abstract_expressions: bool = False,
    strip_docstrings: bool = True,
    start_col: Optional[int] = None,
    end_col: Optional[int] = None,
    enclosing_class: Optional[str] = None,
    enclosing_class_start: Optional[int] = None,
    receiver_kind: Optional[str] = None,
    is_static: bool = False,
    is_async: bool = False,
) -> None:
    """Records an AST unit if it satisfies thresholds and is not suppressed by inline comments."""
    if file_lines and check_inline_suppression(file_lines, start, end):
        return

    if start_col is None:
        if isinstance(ast_target, ast.AST):
            start_col = getattr(ast_target, "col_offset", 0)
        elif isinstance(ast_target, (list, tuple)) and ast_target:
            start_col = getattr(ast_target[0], "col_offset", 0)
        else:
            start_col = 0
    if end_col is None:
        if isinstance(ast_target, ast.AST):
            end_col = getattr(ast_target, "end_col_offset", None)
        elif isinstance(ast_target, (list, tuple)) and ast_target:
            end_col = getattr(ast_target[-1], "end_col_offset", None)
        else:
            end_col = None

    lines = end - start + 1
    if kind == "complex_expr":
        effective_min_lines = 1
        effective_min_tokens = max(8, min_tokens // 2)
    elif kind == "data_table":
        effective_min_lines = 1
        effective_min_tokens = max(10, min_tokens // 2)
    elif kind == "clause_branch":
        effective_min_lines = max(3, min_lines // 2)
        effective_min_tokens = max(10, min_tokens // 2)
    elif kind == "class":
        effective_min_lines = max(3, min_lines // 2)
        effective_min_tokens = min_tokens
    elif kind == "closure":
        effective_min_lines = max(4, min_lines // 2)
        effective_min_tokens = max(10, min_tokens // 2)
    elif kind == "comprehension":
        effective_min_lines = 1
        effective_min_tokens = max(8, min_tokens // 2)
    else:
        effective_min_lines = min_lines
        effective_min_tokens = min_tokens

    if lines >= effective_min_lines:
        try:
            tokens = get_ast_tokens(
                ast_target,
                blind_indexing=blind_indexing,
                strip_annotations=strip_annotations,
                blind_literals=blind_literals,
                filter_boilerplate=filter_boilerplate,
                consistent_renaming=consistent_renaming,
                abstract_expressions=abstract_expressions,
                strip_docstrings=strip_docstrings,
            )
            token_count = len(tokens)
            if token_count >= effective_min_tokens:
                shingles, _ = _tokens_to_shingles(tokens)
                char_vector = _tokens_to_characteristic_vector(tokens)
                calls = extract_call_sequence(ast_target)
                complexity = compute_cyclomatic_complexity(ast_target)
        except RecursionError:
            return
        if token_count >= effective_min_tokens:
            # 16 hex chars = 64 bits of entropy (2^64 keyspace). Collision probability for N=100k
            # units is P ≈ N^2 / (2 * 2^64) ≈ 2.7e-10 (< 1 in 3.7B), rendering collisions negligible.
            structural_hash = hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()[:16]
            units.append({
                "name": name,
                "file": rel_file,
                "start": start,
                "end": end,
                "start_col": start_col,
                "end_col": end_col,
                "lines": lines,
                "tokens": tokens,
                "shingles": shingles,
                "token_count": token_count,
                "vector": char_vector,
                "kind": kind,
                "calls": calls,
                "complexity": complexity,
                "structural_hash": structural_hash,
                "enclosing_class": enclosing_class,
                "enclosing_class_start": enclosing_class_start,
                "receiver_kind": receiver_kind,
                "is_static": is_static,
                "is_async": is_async,
            })


def _record_clause_branch(
    units: List[Dict[str, Any]],
    func_name: str,
    clause_label: str,
    rel_file: str,
    body: List[ast.stmt],
    default_line: int,
    min_lines: int,
    min_tokens: int,
    file_lines: Optional[List[str]] = None,
    blind_indexing: bool = False,
    strip_annotations: bool = True,
    blind_literals: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    abstract_expressions: bool = False,
    strip_docstrings: bool = True,
    enclosing_class: Optional[str] = None,
    enclosing_class_start: Optional[int] = None,
    receiver_kind: Optional[str] = None,
    is_static: bool = False,
    is_async: bool = False,
) -> None:
    """Records an if-branch or except-handler clause if it contains at least 3 statements."""
    if len(body) < 3:
        return
    c_start = getattr(body[0], "lineno", default_line)
    c_end = getattr(body[-1], "end_lineno", None) or c_start
    _record_unit(
        units,
        f"{func_name}:{clause_label}",
        rel_file,
        c_start,
        c_end,
        body,
        min_lines,
        min_tokens,
        "clause_branch",
        file_lines=file_lines,
        blind_indexing=blind_indexing,
        strip_annotations=strip_annotations,
        blind_literals=blind_literals,
        filter_boilerplate=filter_boilerplate,
        consistent_renaming=consistent_renaming,
        abstract_expressions=abstract_expressions,
        strip_docstrings=strip_docstrings,
        enclosing_class=enclosing_class,
        enclosing_class_start=enclosing_class_start,
        receiver_kind=receiver_kind,
        is_static=is_static,
        is_async=is_async,
    )


def iter_func_def_annotation_nodes(node: ast.AST) -> List[ast.AST]:
    """Returns parameter and return annotation expressions for a FunctionDef or AsyncFunctionDef node."""
    annotations: List[ast.AST] = []
    node_args = getattr(node, "args", None)
    if isinstance(node_args, ast.arguments):
        for arg in (
            list(getattr(node_args, "posonlyargs", ()))
            + list(node_args.args)
            + ([node_args.vararg] if node_args.vararg is not None else [])
            + list(node_args.kwonlyargs)
            + ([node_args.kwarg] if node_args.kwarg is not None else [])
        ):
            if arg.annotation is not None:
                annotations.append(arg.annotation)
    returns = getattr(node, "returns", None)
    if isinstance(returns, ast.AST):
        annotations.append(returns)
    return annotations


def iter_nested_scope_header_nodes(
    node: ast.AST, *, include_annotations: bool = True
) -> List[ast.AST]:
    """Returns outer-evaluated header expressions (decorators, defaults, annotations, bases, keywords) for a nested scope node."""
    header_nodes: List[ast.AST] = list(getattr(node, "decorator_list", ()))
    node_args = getattr(node, "args", None)
    if isinstance(node_args, ast.arguments):
        header_nodes.extend(node_args.defaults)
        header_nodes.extend(d for d in node_args.kw_defaults if d is not None)
    if include_annotations:
        header_nodes.extend(iter_func_def_annotation_nodes(node))
    header_nodes.extend(getattr(node, "bases", ()))
    header_nodes.extend(getattr(node, "keywords", ()))
    return header_nodes


def iter_shallow_scope_nodes(
    roots: Iterable[ast.AST],
    *,
    skip_node: Optional[ast.AST] = None,
) -> Iterator[ast.AST]:
    """Yields AST nodes reachable from roots without descending into nested def/class/lambda bodies."""
    stack: List[ast.AST] = list(roots)
    while stack:
        curr = stack.pop()
        if skip_node is not None and curr is skip_node:
            continue
        if isinstance(
            curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            stack.extend(iter_nested_scope_header_nodes(curr))
            continue
        yield curr
        stack.extend(ast.iter_child_nodes(curr))


def _node_is_effectively_async(
    node: Union[ast.AST, Sequence[ast.AST]], enclosing_is_async: bool
) -> bool:
    """Checks whether an AST node or stmt sequence has async syntax or acts as an async generator."""
    nodes = list(node) if isinstance(node, (list, tuple)) else [node]
    for n in nodes:
        if not isinstance(n, ast.AST):
            continue
        queue: deque[ast.AST] = deque([n])
        while queue:
            curr = queue.popleft()
            if isinstance(
                curr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ):
                queue.extend(iter_nested_scope_header_nodes(curr))
                continue
            if isinstance(curr, ast.GeneratorExp):
                if curr.generators:
                    queue.append(curr.generators[0].iter)
                continue
            if isinstance(curr, (ast.Await, ast.AsyncFor, ast.AsyncWith)):
                return True
            if isinstance(curr, ast.comprehension) and bool(curr.is_async):
                return True
            if enclosing_is_async and isinstance(curr, (ast.Yield, ast.YieldFrom)):
                return True
            queue.extend(ast.iter_child_nodes(curr))
    return False


def _record_node_unit(
    units: List[Dict[str, Any]],
    name: str,
    rel_file: str,
    node: ast.AST,
    min_lines: int,
    min_tokens: int,
    kind: str,
    file_lines: Optional[List[str]] = None,
    blind_indexing: bool = False,
    strip_annotations: bool = True,
    blind_literals: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    abstract_expressions: bool = False,
    strip_docstrings: bool = True,
    enclosing_class: Optional[str] = None,
    enclosing_class_start: Optional[int] = None,
    receiver_kind: Optional[str] = None,
    is_static: bool = False,
    is_async: bool = False,
) -> None:
    """Records an AST node unit by extracting its start and end line bounds."""
    start = getattr(node, "lineno", 0)
    end = getattr(node, "end_lineno", None) or start
    _record_unit(
        units,
        name,
        rel_file,
        start,
        end,
        node,
        min_lines,
        min_tokens,
        kind,
        file_lines=file_lines,
        blind_indexing=blind_indexing,
        strip_annotations=strip_annotations,
        blind_literals=blind_literals,
        filter_boilerplate=filter_boilerplate,
        consistent_renaming=consistent_renaming,
        abstract_expressions=abstract_expressions,
        strip_docstrings=strip_docstrings,
        enclosing_class=enclosing_class,
        enclosing_class_start=enclosing_class_start,
        receiver_kind=receiver_kind,
        is_static=is_static,
        is_async=is_async,
    )


def harvest_notebook_units(
    file_path: str,
    repo_root: str,
    min_lines: int = 8,
    min_tokens: int = 15,
    blind_indexing: bool = False,
    strip_annotations: bool = True,
    blind_literals: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    commutative: bool = False,
    idioms: bool = False,
    abstract_expressions: bool = False,
    strip_docstrings: bool = True,
    *,
    functions_only: bool = False,
    sliding_window: bool = False,
    window_size: int = 5,
    complex_expressions: bool = False,
    min_expr_complexity: int = 4,
    clause_level: bool = False,
    data_tables: bool = False,
    class_level: bool = False,
    harvest_closures: bool = False,
    comprehensions: bool = False,
) -> List[Dict[str, Any]]:
    """Extracts code cells from Jupyter Notebook (.ipynb) files and harvests AST units."""
    units: List[Dict[str, Any]] = []
    p = Path(file_path)
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except (
        json.JSONDecodeError,
        OSError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        RecursionError,
    ):
        return units

    cells = data.get("cells", []) if isinstance(data, dict) else None
    if not isinstance(cells, list):
        return units

    try:
        rel_file = str(p.resolve().relative_to(Path(repo_root).resolve())).replace("\\", "/")
    except (ValueError, OSError, RuntimeError):
        rel_file = str(p).replace("\\", "/")

    for idx, cell in enumerate(cells):
        cell_code = extract_notebook_code_cell_text(cell)
        if cell_code is None or not cell_code.strip():
            continue

        cell_label = f"{rel_file}#cell_{idx + 1}"
        parsed_tree = safe_parse_ast(cell_code, filename=cell_label)
        if parsed_tree is None:
            continue
        tree: ast.AST = parsed_tree
        try:
            if idioms:
                tree = _IdiomCanonicalizer().visit(tree)
                ast.fix_missing_locations(tree)
            if commutative:
                tree = _CommutativeCanonicalizer().visit(tree)
                ast.fix_missing_locations(tree)
        except RecursionError:
            continue

        file_lines = [
            ln.rstrip("\r\n")
            for ln in split_source_lines(cell_code)
        ]

        body = getattr(tree, "body", None) or []
        if body and not functions_only:
            cell_start = getattr(body[0], "lineno", None) or 1
            cell_end = max(
                cell_start,
                getattr(body[-1], "end_lineno", None) or len(file_lines) or cell_start,
            )
            if not (file_lines and check_inline_suppression(file_lines, cell_start, cell_end)):
                _record_unit(
                    units,
                    f"cell_{idx + 1}",
                    cell_label,
                    cell_start,
                    cell_end,
                    tree,
                    min_lines,
                    min_tokens,
                    "notebook_cell",
                    file_lines=file_lines,
                    blind_indexing=blind_indexing,
                    strip_annotations=strip_annotations,
                    blind_literals=blind_literals,
                    filter_boilerplate=filter_boilerplate,
                    consistent_renaming=consistent_renaming,
                    abstract_expressions=abstract_expressions,
                    strip_docstrings=strip_docstrings,
                )

        ctx = _HarvestFileContext(
            rel_file=cell_label,
            min_lines=min_lines,
            min_tokens=min_tokens,
            file_lines=file_lines,
            blind_indexing=blind_indexing,
            strip_annotations=strip_annotations,
            blind_literals=blind_literals,
            filter_boilerplate=filter_boilerplate,
            consistent_renaming=consistent_renaming,
            abstract_expressions=abstract_expressions,
            strip_docstrings=strip_docstrings,
        )
        _harvest_parsed_tree_units(
            tree,
            units,
            ctx,
            functions_only=functions_only,
            sliding_window=sliding_window,
            window_size=window_size,
            complex_expressions=complex_expressions,
            min_expr_complexity=min_expr_complexity,
            clause_level=clause_level,
            data_tables=data_tables,
            class_level=class_level,
            harvest_closures=harvest_closures,
            comprehensions=comprehensions,
        )

    return units


def _iter_local_nodes(root: ast.AST) -> Iterator[ast.AST]:
    """Iterates through descendant AST nodes without crossing nested function or class definitions."""
    todo = deque(ast.iter_child_nodes(root))
    while todo:
        current = todo.popleft()
        yield current
        if not isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(current))


class _HarvestFileContext(NamedTuple):
    """Shared file-level harvesting parameters passed to per-kind unit collectors."""

    rel_file: str
    min_lines: int
    min_tokens: int
    file_lines: List[str]
    blind_indexing: bool
    strip_annotations: bool
    blind_literals: bool
    filter_boilerplate: bool
    consistent_renaming: bool
    abstract_expressions: bool
    strip_docstrings: bool

    def record_kwargs(self) -> Dict[str, Any]:
        """Returns common keyword options forwarded to _record_unit / _record_node_unit."""
        return {
            "file_lines": self.file_lines,
            "blind_indexing": self.blind_indexing,
            "strip_annotations": self.strip_annotations,
            "blind_literals": self.blind_literals,
            "filter_boilerplate": self.filter_boilerplate,
            "consistent_renaming": self.consistent_renaming,
            "abstract_expressions": self.abstract_expressions,
            "strip_docstrings": self.strip_docstrings,
        }


def _resolve_function_unit_metadata(
    node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
    *,
    closure_parents: Dict[int, str],
    enclosing_classes: Dict[int, str],
    enclosing_class_starts: Dict[int, int],
    harvest_closures: bool,
) -> Tuple[str, str, Optional[str], Optional[int], Optional[str], bool, bool, bool]:
    """Resolves unit kind, name, enclosing class, receiver kind, and static/async/closure flags."""
    enc_class = enclosing_classes.get(id(node))
    enc_class_start = enclosing_class_starts.get(id(node))
    decs = getattr(node, "decorator_list", [])
    fn_is_static = any(is_decorator_named(d, "staticmethod") for d in decs)
    fn_is_class_method = any(is_decorator_named(d, "classmethod") for d in decs)
    fn_is_async = isinstance(node, ast.AsyncFunctionDef)
    is_nested = id(node) in closure_parents
    is_closure = harvest_closures and is_nested
    if is_nested:
        fn_receiver_kind: Optional[str] = None
        fn_is_static = False
    elif fn_is_static:
        fn_receiver_kind = "static"
    elif fn_is_class_method:
        fn_receiver_kind = "class"
    elif enc_class:
        fn_receiver_kind = "instance"
    else:
        fn_receiver_kind = None
    if is_closure:
        unit_kind = "closure"
        unit_name = f"{closure_parents[id(node)]}:{node.name}"
    else:
        unit_kind = "function"
        unit_name = node.name
    return (
        unit_kind,
        unit_name,
        enc_class,
        enc_class_start,
        fn_receiver_kind,
        fn_is_static,
        fn_is_async,
        is_closure,
    )


def _harvest_function_clause_branches(
    node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
    units: List[Dict[str, Any]],
    ctx: _HarvestFileContext,
    *,
    unit_name: str,
    enc_class: Optional[str],
    enc_class_start: Optional[int],
    fn_receiver_kind: Optional[str],
    fn_is_static: bool,
    fn_is_async: bool,
) -> None:
    """Harvests if/else, try/except/else/finally, and match/case clause branches inside node."""
    common_kw = ctx.record_kwargs()

    def _record_branch(label: str, body: List[ast.stmt], default_line: int) -> None:
        _record_clause_branch(
            units,
            unit_name,
            label,
            ctx.rel_file,
            body,
            default_line,
            ctx.min_lines,
            ctx.min_tokens,
            **common_kw,
            enclosing_class=enc_class,
            enclosing_class_start=enc_class_start,
            receiver_kind=fn_receiver_kind,
            is_static=fn_is_static,
            is_async=_node_is_effectively_async(body, fn_is_async),
        )

    for stmt in _iter_local_nodes(node):
        if isinstance(stmt, ast.If):
            s_line = getattr(stmt, "lineno", 0)
            _record_branch("if_branch", stmt.body, s_line)
            if stmt.orelse:
                _record_branch("else_branch", stmt.orelse, s_line)
        elif isinstance(stmt, TRY_NODE_TYPES):
            t_line = getattr(stmt, "lineno", 0)
            for h_idx, handler in enumerate(getattr(stmt, "handlers", [])):
                h_name = (
                    handler.type.id
                    if isinstance(handler.type, ast.Name)
                    else f"handler_{h_idx}"
                )
                _record_branch(f"except_{h_name}", handler.body, t_line)
            try_else = getattr(stmt, "orelse", None)
            if try_else:
                _record_branch("try_else", try_else, t_line)
            try_finally = getattr(stmt, "finalbody", None)
            if try_finally:
                _record_branch("try_finally", try_finally, t_line)
        elif is_match_node(stmt):  # pragma: no cover (py310+)
            m_line = getattr(stmt, "lineno", 0)
            for c_idx, case in enumerate(getattr(stmt, "cases", [])):
                _record_branch(f"case_{c_idx + 1}", getattr(case, "body", []), m_line)


def _harvest_function_units(
    node: Union[ast.FunctionDef, ast.AsyncFunctionDef],
    units: List[Dict[str, Any]],
    ctx: _HarvestFileContext,
    *,
    closure_parents: Dict[int, str],
    enclosing_classes: Dict[int, str],
    enclosing_class_starts: Dict[int, int],
    harvest_closures: bool,
    functions_only: bool,
    sliding_window: bool,
    window_size: int,
    clause_level: bool,
) -> None:
    """Harvests whole-function, compound-block, sliding-window, and clause-level units for node."""
    fn_start = getattr(node, "lineno", 0)
    fn_end = getattr(node, "end_lineno", None) or fn_start
    fn_len = fn_end - fn_start + 1
    if ctx.file_lines and check_inline_suppression(ctx.file_lines, fn_start, fn_end):
        return

    (
        unit_kind,
        unit_name,
        enc_class,
        enc_class_start,
        fn_receiver_kind,
        fn_is_static,
        fn_is_async,
        is_closure,
    ) = _resolve_function_unit_metadata(
        node,
        closure_parents=closure_parents,
        enclosing_classes=enclosing_classes,
        enclosing_class_starts=enclosing_class_starts,
        harvest_closures=harvest_closures,
    )
    common_kw = ctx.record_kwargs()
    meta_kw: Dict[str, Any] = {
        "enclosing_class": enc_class,
        "enclosing_class_start": enc_class_start,
        "receiver_kind": fn_receiver_kind,
        "is_static": fn_is_static,
    }

    # 1. Whole function / closure unit: omit thin 1-statement simple delegate wrappers
    doc_offset = 1 if _get_docstring_node(node) is not None else 0
    effective_body = node.body[doc_offset:]
    is_single_compound = (
        len(effective_body) == 1
        and isinstance(effective_body[0], COMPOUND_BLOCK_TYPES)
    )
    if len(effective_body) > 1 or is_closure or is_single_compound:
        _record_node_unit(
            units,
            unit_name,
            ctx.rel_file,
            node,
            ctx.min_lines,
            ctx.min_tokens,
            unit_kind,
            **common_kw,
            **meta_kw,
            is_async=fn_is_async,
        )

    if not functions_only:
        for item in _iter_local_nodes(node):
            if item is not node and isinstance(item, COMPOUND_BLOCK_TYPES):
                item_start = getattr(item, "lineno", 0)
                item_end = getattr(item, "end_lineno", item_start) or item_start
                if (item_end - item_start + 1) < fn_len:
                    _record_unit(
                        units,
                        f"{unit_name}:{type(item).__name__}",
                        ctx.rel_file,
                        item_start,
                        item_end,
                        item,
                        ctx.min_lines,
                        ctx.min_tokens,
                        "compound_block",
                        **common_kw,
                        **meta_kw,
                        is_async=_node_is_effectively_async(item, fn_is_async),
                    )

    if sliding_window and window_size > 0 and hasattr(node, "body"):
        body_stmts = [s for s in node.body if isinstance(s, ast.stmt)]
        if len(body_stmts) >= window_size:
            for w_idx in range(len(body_stmts) - window_size + 1):
                window_slice = body_stmts[w_idx : w_idx + window_size]
                w_start = getattr(window_slice[0], "lineno", 0)
                w_end = getattr(window_slice[-1], "end_lineno", w_start) or w_start
                _record_unit(
                    units,
                    f"{unit_name}:stmts_{w_idx+1}-{w_idx+window_size}",
                    ctx.rel_file,
                    w_start,
                    w_end,
                    window_slice,
                    min_lines=ctx.min_lines,
                    min_tokens=ctx.min_tokens,
                    kind="sliding_window",
                    **common_kw,
                    **meta_kw,
                    is_async=_node_is_effectively_async(window_slice, fn_is_async),
                )

    if clause_level and hasattr(node, "body"):
        _harvest_function_clause_branches(
            node,
            units,
            ctx,
            unit_name=unit_name,
            enc_class=enc_class,
            enc_class_start=enc_class_start,
            fn_receiver_kind=fn_receiver_kind,
            fn_is_static=fn_is_static,
            fn_is_async=fn_is_async,
        )


def _harvest_auxiliary_units(
    tree: ast.AST,
    units: List[Dict[str, Any]],
    ctx: _HarvestFileContext,
    *,
    complex_expressions: bool,
    min_expr_complexity: int,
    data_tables: bool,
    comprehensions: bool,
    enclosing_classes: Dict[int, str],
    enclosing_class_starts: Dict[int, int],
    func_owners: Dict[int, str],
    func_is_async: Dict[int, bool],
) -> None:
    """Harvests optional complex-expression, data-table, and comprehension units from tree."""
    common_kw = ctx.record_kwargs()
    if complex_expressions:  # pydoppelgangerhunt: ignore
        for expr_node, expr_start, expr_end in _harvest_complex_expressions(
            tree, min_complexity=min_expr_complexity
        ):
            _record_unit(
                units,
                f"expr:{expr_start}",
                ctx.rel_file,
                expr_start,
                expr_end,
                expr_node,
                min_lines=1,
                min_tokens=ctx.min_tokens,
                kind="complex_expr",
                **common_kw,
                enclosing_class=enclosing_classes.get(id(expr_node)),
                enclosing_class_start=enclosing_class_starts.get(id(expr_node)),
                is_async=_node_is_effectively_async(
                    expr_node, func_is_async.get(id(expr_node), False)
                ),
            )

    if data_tables:  # pydoppelgangerhunt: ignore
        dt_visitor = _DataTableVisitor()
        try:
            dt_visitor.visit(tree)
        except RecursionError:
            dt_visitor.tables.clear()
        for tbl_name, tbl_node, tbl_start, tbl_end in dt_visitor.tables:
            _record_unit(
                units,
                f"data_table:{tbl_name}",
                ctx.rel_file,
                tbl_start,
                tbl_end,
                tbl_node,
                min_lines=1,
                min_tokens=ctx.min_tokens,
                kind="data_table",
                **common_kw,
            )

    if comprehensions:
        for comp in ast.walk(tree):
            if isinstance(
                comp,
                (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp),
            ):
                comp_name = type(comp).__name__.lower()
                enc_cls = enclosing_classes.get(id(comp))
                owner = func_owners.get(id(comp)) or enc_cls or "module"
                start_l = getattr(comp, "lineno", 0)
                _record_node_unit(
                    units,
                    f"{owner}:{comp_name}_L{start_l}",
                    ctx.rel_file,
                    comp,
                    min_lines=1,
                    min_tokens=ctx.min_tokens,
                    kind="comprehension",
                    **common_kw,
                    enclosing_class=enc_cls,
                    enclosing_class_start=enclosing_class_starts.get(id(comp)),
                    is_async=_node_is_effectively_async(
                        comp, func_is_async.get(id(comp), False)
                    ),
                )


def _harvest_parsed_tree_units(
    tree: ast.AST,
    units: List[Dict[str, Any]],
    ctx: _HarvestFileContext,
    *,
    functions_only: bool,
    sliding_window: bool,
    window_size: int,
    complex_expressions: bool,
    min_expr_complexity: int,
    clause_level: bool,
    data_tables: bool,
    class_level: bool,
    harvest_closures: bool,
    comprehensions: bool,
) -> None:
    """Walks a parsed AST and harvests function, class, and auxiliary units with scope metadata."""
    closure_parents: Dict[int, str] = {}
    enclosing_classes: Dict[int, str] = {}
    enclosing_class_starts: Dict[int, int] = {}
    func_owners: Dict[int, str] = {}
    func_is_async: Dict[int, bool] = {}
    try:
        _ScopeHierarchyVisitor(
            closure_parents,
            enclosing_classes,
            enclosing_class_starts,
            func_owners=func_owners,
            harvest_closures=harvest_closures,
            func_is_async=func_is_async,
        ).visit(tree)
    except RecursionError:
        return

    common_kw = ctx.record_kwargs()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _harvest_function_units(
                node,
                units,
                ctx,
                closure_parents=closure_parents,
                enclosing_classes=enclosing_classes,
                enclosing_class_starts=enclosing_class_starts,
                harvest_closures=harvest_closures,
                functions_only=functions_only,
                sliding_window=sliding_window,
                window_size=window_size,
                clause_level=clause_level,
            )
        elif class_level and isinstance(node, ast.ClassDef):
            _record_node_unit(
                units,
                f"class:{node.name}",
                ctx.rel_file,
                node,
                ctx.min_lines,
                ctx.min_tokens,
                "class",
                **common_kw,
                enclosing_class=enclosing_classes.get(id(node)),
                enclosing_class_start=enclosing_class_starts.get(id(node)),
            )

    _harvest_auxiliary_units(
        tree,
        units,
        ctx,
        complex_expressions=complex_expressions,
        min_expr_complexity=min_expr_complexity,
        data_tables=data_tables,
        comprehensions=comprehensions,
        enclosing_classes=enclosing_classes,
        enclosing_class_starts=enclosing_class_starts,
        func_owners=func_owners,
        func_is_async=func_is_async,
    )


def harvest_file_units(
    file_path: Union[str, os.PathLike[str]],
    repo_root: Union[str, os.PathLike[str]],
    min_lines: int = 8,
    min_tokens: int = 15,
    functions_only: bool = False,
    sliding_window: bool = False,
    window_size: int = 5,
    blind_indexing: bool = False,
    complex_expressions: bool = False,
    min_expr_complexity: int = 4,
    clause_level: bool = False,
    data_tables: bool = False,
    strip_annotations: bool = True,
    class_level: bool = False,
    blind_literals: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    harvest_closures: bool = False,
    commutative: bool = False,
    comprehensions: bool = False,
    idioms: bool = False,
    abstract_expressions: bool = False,
    strip_docstrings: bool = True,
) -> List[Dict[str, Any]]:
    """Harvests AST code units from a single Python source file. Picklable for multi-core worker pools."""
    file_path_str = coerce_unit_file_str(file_path)
    repo_root_str = coerce_unit_file_str(repo_root)
    if file_path_str.lower().endswith(".ipynb"):
        return harvest_notebook_units(
            file_path_str,
            repo_root_str,
            min_lines=min_lines,
            min_tokens=min_tokens,
            blind_indexing=blind_indexing,
            strip_annotations=strip_annotations,
            blind_literals=blind_literals,
            filter_boilerplate=filter_boilerplate,
            consistent_renaming=consistent_renaming,
            commutative=commutative,
            idioms=idioms,
            abstract_expressions=abstract_expressions,
            strip_docstrings=strip_docstrings,
            functions_only=functions_only,
            sliding_window=sliding_window,
            window_size=window_size,
            complex_expressions=complex_expressions,
            min_expr_complexity=min_expr_complexity,
            clause_level=clause_level,
            data_tables=data_tables,
            class_level=class_level,
            harvest_closures=harvest_closures,
            comprehensions=comprehensions,
        )

    units: List[Dict[str, Any]] = []
    p = Path(file_path_str)
    repo_root = repo_root_str
    try:
        with tokenize.open(p) as fh:
            source = fh.read()
    except (SyntaxError, LookupError, ValueError, UnicodeDecodeError, OSError):
        return units
    file_lines = [ln.rstrip("\r\n") for ln in split_source_lines(source)]
    parsed_tree = safe_parse_ast(source, filename=str(p))
    if parsed_tree is None:
        return units
    tree: ast.AST = parsed_tree
    try:
        if idioms:
            tree = _IdiomCanonicalizer().visit(tree)
            ast.fix_missing_locations(tree)
        if commutative:
            tree = _CommutativeCanonicalizer().visit(tree)
            ast.fix_missing_locations(tree)
    except RecursionError:
        return units

    try:
        rel_file = str(p.resolve().relative_to(Path(repo_root).resolve())).replace("\\", "/")
    except (ValueError, OSError, RuntimeError):
        rel_file = str(p).replace("\\", "/")

    ctx = _HarvestFileContext(
        rel_file=rel_file,
        min_lines=min_lines,
        min_tokens=min_tokens,
        file_lines=file_lines,
        blind_indexing=blind_indexing,
        strip_annotations=strip_annotations,
        blind_literals=blind_literals,
        filter_boilerplate=filter_boilerplate,
        consistent_renaming=consistent_renaming,
        abstract_expressions=abstract_expressions,
        strip_docstrings=strip_docstrings,
    )
    _harvest_parsed_tree_units(
        tree,
        units,
        ctx,
        functions_only=functions_only,
        sliding_window=sliding_window,
        window_size=window_size,
        complex_expressions=complex_expressions,
        min_expr_complexity=min_expr_complexity,
        clause_level=clause_level,
        data_tables=data_tables,
        class_level=class_level,
        harvest_closures=harvest_closures,
        comprehensions=comprehensions,
    )
    return units
