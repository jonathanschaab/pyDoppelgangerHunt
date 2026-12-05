"""Module-level import dependency graph analysis, cycle detection, and package path resolution."""

from __future__ import annotations

import ast
import keyword
import os
from collections import deque
from pathlib import Path
from typing import (
    AbstractSet,
    Any,
    Dict,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from pydoppelgangerhunt._ast_compat import safe_parse_ast
from pydoppelgangerhunt.fixer._df_cfg import (
    _collect_scope_direct_bindings,
    _collect_shallow_named_expr_targets,
    _default_iter_header_nodes,
    _extract_compound_header_nodes,
    _extract_target_bound_names,
    _lower_compound_clauses,
)
from pydoppelgangerhunt.source_lines import read_python_source_text

EXCLUDED_GRAPH_DIRS: Set[str] = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "build",
    "dist",
    ".mypy_cache",
    ".pytest_cache",
    ".hypothesis",
    ".gemini",
    "scratch",
}


def _is_within_root(path: Path, root: Path) -> bool:
    """Checks whether a resolved path is contained within the given root."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError, RuntimeError):
        return False


def _resolve_root_path(repo_root: Union[Path, str]) -> Path:
    """Safely resolves a repository or root path, falling back on filesystem error."""
    try:
        return Path(repo_root).resolve()
    except (OSError, RuntimeError, ValueError):
        return Path(repo_root)


def _rejected_outside_root_path(root: Path) -> Path:
    """Returns a non-colliding sentinel path for rejected candidates outside the root."""
    resolved = _resolve_root_path(root)
    return resolved / ".git" / ".pydoppelgangerhunt-invalid-path" / "__outside_root__"


def _has_symlink_component(path: Path, root: Optional[Path] = None) -> bool:
    """Checks whether a path or any component below root is a symbolic link."""
    try:
        if path.is_symlink():
            return True
        if root is not None:
            resolved_root = _resolve_root_path(root)
            rel_part: Optional[Path] = None
            if not path.is_absolute():
                rel_part = path
            else:
                for base in (resolved_root, root):
                    try:
                        rel_part = path.relative_to(base)
                        break
                    except ValueError:
                        continue
            if rel_part is not None:
                cur = resolved_root
                for part in rel_part.parts:
                    cur = cur / part
                    if cur.is_symlink():
                        return True
                return False
            for parent in path.parents:
                if parent in (resolved_root, root):
                    break
                if parent.is_symlink():
                    return True
        return False
    except (OSError, RuntimeError, ValueError):
        return True


def _is_safe_repo_python_path(
    path: Union[Path, str], root: Path
) -> Tuple[Optional[Path], bool]:
    """Validates whether a path is safely contained within root and free of symlinks.

    Returns:
        (resolved_path, is_rejected):
        - (resolved_path, False) if safe, non-symlinked, and exists as a regular file.
        - (None, False) if safe and non-symlinked within root, but does not exist on disk.
        - (None, True) if the path violates security boundaries (outside root, symlink,
          non-Python, or unresolvable).
    """
    try:
        p = Path(path)
        if p.suffix != ".py":
            return None, True
        if _has_symlink_component(p, root):
            return None, True
        resolved_root = root.resolve()
        if not p.is_absolute() and _has_symlink_component(resolved_root / p, resolved_root):
            return None, True
        cand = _resolve_repo_relative_path(p, resolved_root)
        sentinel = _rejected_outside_root_path(resolved_root)
        if cand == sentinel or _has_symlink_component(cand, resolved_root):
            return None, True
        resolved = cand.resolve()
        if (
            _has_symlink_component(resolved, resolved_root)
            or not _is_within_root(resolved, resolved_root)
            or resolved == sentinel
        ):
            return None, True
        if resolved.is_file():
            return resolved, False
        if not resolved.exists():
            return None, False
        return None, True
    except (OSError, RuntimeError, ValueError):
        return None, True


def _is_safe_repo_python_file(path: Union[Path, str], root: Path) -> Optional[Path]:
    """Validates that a path is a regular, non-symlinked Python file strictly within root.

    Returns the canonical resolved Path if safe, or None if the path is a symlink,
    resolves outside the root boundary, or is invalid.
    """
    resolved, is_rejected = _is_safe_repo_python_path(path, root)
    return resolved if not is_rejected else None


def _resolve_repo_relative_path(
    file_path: Union[Path, str], p_root: Path
) -> Path:
    """Normalizes path separators and resolves relative paths against the repository root."""
    try:
        norm = str(file_path).replace("\\", "/")
        p = Path(norm)
        resolved_root = p_root.resolve()
        sentinel = _rejected_outside_root_path(resolved_root)
        if _has_symlink_component(p, resolved_root):
            return sentinel
        pkg_root = _find_enclosing_package_root(resolved_root)
        if not p.is_absolute():
            unresolved = resolved_root / p
            if _has_symlink_component(unresolved, resolved_root):
                return sentinel
            cand = unresolved.resolve()
            if _has_symlink_component(cand, resolved_root):
                return sentinel
            if _is_within_root(cand, resolved_root) and (cand.is_file() or cand.is_dir()):
                return cand
            if pkg_root != resolved_root:
                unresolved_pkg = pkg_root / p
                if _has_symlink_component(unresolved_pkg, resolved_root):
                    return sentinel
                cand_pkg = unresolved_pkg.resolve()
                if _has_symlink_component(cand_pkg, resolved_root):
                    return sentinel
                if _is_within_root(cand_pkg, resolved_root) and (
                    cand_pkg.is_file() or cand_pkg.is_dir()
                ):
                    return cand_pkg
            if p.is_file() or p.is_dir():
                cwd_p = Path.cwd() / p
                if _has_symlink_component(cwd_p, resolved_root):
                    return sentinel
                cand_cwd = cwd_p.resolve()
                if _has_symlink_component(cand_cwd, resolved_root):
                    return sentinel
                if _is_within_root(cand_cwd, resolved_root):
                    return cand_cwd
            if not _is_within_root(cand, resolved_root):
                return sentinel
            return cand
        resolved_path = p.resolve()
        if _has_symlink_component(resolved_path, resolved_root):
            return sentinel
        if _is_within_root(resolved_path, resolved_root):
            return resolved_path
        return sentinel
    except (OSError, RuntimeError, ValueError):
        return _rejected_outside_root_path(p_root)


def _safe_parent_dir(path: Path) -> Path:
    """Safely returns the parent directory if path is a file, or path itself."""
    curr = _resolve_root_path(path)
    try:
        return curr.parent if curr.is_file() else curr
    except (OSError, RuntimeError, ValueError):
        return curr


def _find_enclosing_package_root(path: Path) -> Path:
    """Finds the enclosing non-package directory (import root) for a module or directory.

    Walks ancestor directories to find the outermost ancestor containing an '__init__.py'.
    Returns that outermost package's parent directory. If no ancestor contains '__init__.py',
    checks if the path or any parent is named 'src', or contains a 'src' directory,
    falling back to the directory itself.
    """
    curr = _safe_parent_dir(path)

    # 1. Find highest ancestor that is still a Python package (contains __init__.py)
    highest_pkg: Optional[Path] = None
    node: Optional[Path] = curr
    while node is not None and node.parent != node:
        try:
            if (node / "__init__.py").is_file():
                highest_pkg = node
        except (OSError, RuntimeError, ValueError):
            break
        node = node.parent

    if highest_pkg is not None:
        return highest_pkg.parent

    # 2. If no ancestor contains __init__.py, check if curr is inside a 'src' container
    for parent in (curr, *curr.parents):
        if parent.name == "src" and parent.parent != parent:
            return parent

    # 3. If curr contains a 'src' directory, the import root is 'src'
    try:
        if (curr / "src").is_dir():
            return curr / "src"
    except (OSError, RuntimeError, ValueError):
        pass

    return curr


def _find_project_filesystem_root(path: Path) -> Path:
    """Finds the project or repository filesystem root enclosing the given path.

    Walks ancestor directories checking for VCS metadata (.git, .hg, .svn)
    or build configurations (pyproject.toml, setup.py, setup.cfg).
    If nested inside a 'src' layout, returns the directory enclosing 'src'.
    Falls back to enclosing package root or the path itself.
    """
    curr = _safe_parent_dir(path)

    # 1. Search upwards for VCS metadata or build configurations
    scan_dir = curr
    while True:
        try:
            if (
                (scan_dir / ".git").exists()
                or (scan_dir / ".hg").is_dir()
                or (scan_dir / ".svn").is_dir()
                or (scan_dir / "pyproject.toml").is_file()
                or (scan_dir / "setup.py").is_file()
                or (scan_dir / "setup.cfg").is_file()
                or (scan_dir / "tox.ini").is_file()
            ):
                return scan_dir
        except (OSError, RuntimeError, ValueError):
            break
        parent = scan_dir.parent
        if parent == scan_dir:
            break
        scan_dir = parent

    # 2. Check for standard 'src' container layout
    enclosing_pkg = _find_enclosing_package_root(curr)
    if enclosing_pkg.name == "src" and enclosing_pkg.parent != enclosing_pkg:
        return enclosing_pkg.parent

    # 3. Fallback to enclosing package root (or curr if no package context)
    return enclosing_pkg


def derive_module_import_path(
    file_path: Union[Path, str], repo_root: Union[Path, str]
) -> str:
    """Derives the importable Python module dot-path for a file relative to repository root.

    Handles flat layouts (foo.py -> foo), package layouts (pkg/mod.py -> pkg.mod),
    PEP 517/518 src layouts (src/pkg/mod.py -> pkg.mod), and __init__.py files
    (pkg/__init__.py -> pkg).

    Args:
        file_path: Absolute or relative path to the Python source file.
        repo_root: Root directory of the repository or project.

    Returns:
        Dot-separated module import path, or an empty string if unresolvable.
    """
    p_root = _resolve_root_path(repo_root)
    p_file = _resolve_repo_relative_path(file_path, p_root)
    if p_file == _rejected_outside_root_path(p_root):
        rel = Path(Path(str(file_path)).name)
    else:
        try:
            rel = p_file.relative_to(p_root)
        except ValueError:
            rel = Path(p_file.name)
    parts = list(rel.parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if not parts:
        return ""
    if parts[-1].endswith(".py"):
        parts[-1] = parts[-1][:-3]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _parent_dir_of_path(path: Path) -> Path:
    """Returns the enclosing directory for a file path or directory."""
    if path.suffix == ".py":
        return path.parent
    return _safe_parent_dir(path)


def _resolve_candidate_pair(
    p_root: Path, file1: Union[Path, str], file2: Union[Path, str]
) -> Tuple[Path, Path, bool]:
    """Resolves a pair of candidate paths against root, returning paths and rejection status."""
    sentinel = _rejected_outside_root_path(p_root)
    p1 = _resolve_repo_relative_path(file1, p_root)
    p2 = _resolve_repo_relative_path(file2, p_root)
    return p1, p2, sentinel in (p1, p2)


def find_nearest_common_package(
    file1: Union[Path, str], file2: Union[Path, str], repo_root: Union[Path, str]
) -> Path:
    """Finds the lowest common directory containing both files within the repository.

    If the files reside in subpackages of a common package (or src/pkg), that package
    directory is returned. If they only share the repo root, repo_root is returned.

    Args:
        file1: Path to the first file.
        file2: Path to the second file.
        repo_root: Root directory of the repository.

    Returns:
        Path to the nearest common directory.
    """
    p_root = _resolve_root_path(repo_root)
    p_file1, p_file2, has_rejected = _resolve_candidate_pair(p_root, file1, file2)
    if has_rejected:
        return p_root

    dirs = (_parent_dir_of_path(p_file1), _parent_dir_of_path(p_file2))
    try:
        rel_dirs = [d.relative_to(p_root) for d in dirs]
    except ValueError:
        return p_root

    common_parts: List[str] = []
    for part1, part2 in zip(rel_dirs[0].parts, rel_dirs[1].parts):
        if part1 != part2:
            break
        common_parts.append(part1)

    return p_root.joinpath(*common_parts) if common_parts else p_root


def resolve_shared_module_file(
    file1: Union[Path, str],
    file2: Union[Path, str],
    repo_root: Union[Path, str],
    shared_module_name: str = "_common.py",
) -> Path:
    """Resolves the target file path for a synthesized shared utility module.

    Args:
        file1: Path to first duplicate file.
        file2: Path to second duplicate file.
        repo_root: Project repository root.
        shared_module_name: Desired file name for the shared helper module (default: '_common.py').

    Returns:
        Path to the shared module file within the nearest common directory.
    """
    common_dir = find_nearest_common_package(file1, file2, repo_root)
    # Sanitize shared_module_name to a safe, valid Python module filename
    raw_name = Path(str(shared_module_name)).name.strip()
    stem = raw_name[:-3] if raw_name.endswith(".py") else raw_name
    if not stem or not stem.isidentifier() or keyword.iskeyword(stem):
        clean_name = "_common.py"
    else:
        clean_name = f"{stem}.py"
    try:
        resolved_common = common_dir.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Common package directory resolution failed for {common_dir}: {exc}"
        ) from exc
    target = common_dir / clean_name
    try:
        if target.is_symlink():
            raise ValueError(
                f"Shared module target path is an existing symlink: {target}"
            )
        if target.is_dir():
            if clean_name == "_common.py":
                raise ValueError(
                    f"shared module path {clean_name} is an existing directory"
                )
        else:
            try:
                target.resolve().relative_to(resolved_common)
                return target
            except (ValueError, OSError, RuntimeError):
                pass
    except (OSError, RuntimeError) as exc:
        if clean_name == "_common.py":
            raise ValueError(
                f"Shared module target path error: {exc}"
            ) from exc

    fallback = common_dir / "_common.py"
    try:
        if fallback.is_symlink():
            raise ValueError(
                f"Shared module fallback path is an existing symlink: {fallback}"
            )
        if fallback.is_dir():
            raise ValueError(
                "shared module path _common.py is an existing directory"
            )
    except (OSError, RuntimeError) as exc:
        raise ValueError(
            f"Shared module fallback path error: {exc}"
        ) from exc
    try:
        fallback.resolve().relative_to(resolved_common)
        return fallback
    except (ValueError, OSError, RuntimeError) as exc:
        raise ValueError(
            f"Shared module path resolves outside common package directory {common_dir}"
        ) from exc


def derive_shared_module_import(
    source_file: Union[Path, str],
    shared_file: Union[Path, str],
    repo_root: Union[Path, str],
    prefer_relative: bool = False,
) -> str:
    """Derives the module import string for importing from shared_file into source_file.

    Args:
        source_file: Calling source file that will contain the import statement.
        shared_file: Shared utility file containing the extracted helper.
        repo_root: Repository root path.
        prefer_relative: Whether to generate relative dot imports where feasible.

    Returns:
        Module path suitable for 'from <module> import <helper>'.
    """
    p_root = _resolve_root_path(repo_root)
    effective_root = _find_enclosing_package_root(p_root)
    p_src, p_shared, has_rejected = _resolve_candidate_pair(
        p_root, source_file, shared_file
    )

    if has_rejected or not (
        _is_within_root(p_src, effective_root)
        and _is_within_root(p_shared, effective_root)
    ):
        return derive_module_import_path(shared_file, effective_root)

    if not prefer_relative:
        return derive_module_import_path(p_shared, effective_root)

    src_dir = _parent_dir_of_path(p_src)
    shared_dir = _parent_dir_of_path(p_shared)
    shared_stem = p_shared.stem if p_shared.stem != "__init__" else ""

    # Top-level source modules (at repo root or src/ root) have no enclosing package context;
    # relative imports with leading dots raise ImportError, so fall back to absolute module paths.
    if src_dir in (effective_root, effective_root / "src"):
        return derive_module_import_path(p_shared, effective_root)

    # When shared file is at repo root (or src/ root), any relative import from a subpackage
    # would climb above top-level package and raise ImportError; fall back to absolute path.
    if shared_dir in (effective_root, effective_root / "src"):
        return derive_module_import_path(p_shared, effective_root)

    try:
        rel_dir = os.path.relpath(str(shared_dir), str(src_dir))
    except ValueError:
        return derive_module_import_path(p_shared, effective_root)

    if rel_dir == ".":
        return f".{shared_stem}" if shared_stem else "."

    rel_parts = Path(rel_dir).parts
    up_count = sum(1 for part in rel_parts if part == "..")
    down_parts = [part for part in rel_parts if part != ".."]

    # Check if up_count climbs above the top-level package enclosing src_dir
    src_base = effective_root / "src"
    try:
        pkg_depth = len(src_dir.relative_to(src_base).parts)
    except ValueError:
        try:
            pkg_depth = len(src_dir.relative_to(effective_root).parts)
        except ValueError:
            pkg_depth = 0
    if up_count >= pkg_depth:
        return derive_module_import_path(p_shared, effective_root)

    dots = "." * (up_count + 1)
    if down_parts:
        mod_prefix = ".".join(down_parts)
        return f"{dots}{mod_prefix}.{shared_stem}" if shared_stem else f"{dots}{mod_prefix}"
    return f"{dots}{shared_stem}" if shared_stem else dots


def _resolve_relative_import_path(
    current_mod: str, level: int, module_name: Optional[str], is_package: bool = False
) -> str:
    """Resolves a relative import (level > 0) to a canonical module dot-path."""
    parts = current_mod.split(".") if current_mod else []
    if not parts:
        return module_name or ""
    pkg_parts = parts if is_package else parts[:-1]
    if (level - 1) >= len(pkg_parts):
        return module_name or ""
    target_base = pkg_parts[: len(pkg_parts) - (level - 1)]
    base_str = ".".join(target_base)
    if base_str and module_name:
        return f"{base_str}.{module_name}"
    return base_str or module_name or ""


def _is_type_checking_guard(test_node: ast.expr) -> bool:
    """Detects whether an AST expression represents a static type-checking guard."""
    if isinstance(test_node, ast.Name) and test_node.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test_node, ast.Attribute)
        and test_node.attr == "TYPE_CHECKING"
        and isinstance(test_node.value, ast.Name)
        and test_node.value.id in ("typing", "typing_extensions")
    ):
        return True
    if isinstance(test_node, ast.Constant) and test_node.value in (False, 0):
        return True
    cmp_info = _extract_guarded_compare_target(test_node)
    if cmp_info is not None:
        target, expected = cmp_info
        return expected and _is_type_checking_guard(target)
    return False


def _extract_guarded_compare_target(
    test_node: ast.expr,
) -> Optional[Tuple[ast.expr, bool]]:
    """Extracts comparison target and resolved boolean truth value for single-comparison guards."""
    if (
        isinstance(test_node, ast.Compare)
        and len(test_node.ops) == 1
        and len(test_node.comparators) == 1
    ):
        left = test_node.left
        right = test_node.comparators[0]
        op = test_node.ops[0]
        for const_side, target_side in ((right, left), (left, right)):
            if isinstance(const_side, ast.Constant) and isinstance(const_side.value, bool):
                val = bool(const_side.value)
                if isinstance(op, (ast.Is, ast.Eq)):
                    return target_side, val
                if isinstance(op, (ast.IsNot, ast.NotEq)):
                    return target_side, not val
    return None


def _is_inverted_type_checking_guard(test_node: ast.expr) -> bool:
    """Detects whether an AST expression inverts a static type-checking guard."""
    if isinstance(test_node, ast.UnaryOp) and isinstance(test_node.op, ast.Not):
        return _is_type_checking_guard(test_node.operand)
    cmp_info = _extract_guarded_compare_target(test_node)
    if cmp_info is not None:
        target, expected = cmp_info
        return (not expected) and _is_type_checking_guard(target)
    return False


def _collect_top_level_import_nodes(
    stmts: Sequence[ast.AST],
    include_classes: bool = True,
) -> List[Union[ast.Import, ast.ImportFrom]]:
    """Recursively collects module-level runtime import nodes, skipping type-checking and functions."""
    result: List[Union[ast.Import, ast.ImportFrom]] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            result.append(stmt)
        elif isinstance(stmt, ast.If):
            if _is_type_checking_guard(stmt.test):
                result.extend(
                    _collect_top_level_import_nodes(
                        stmt.orelse, include_classes=include_classes
                    )
                )
            elif _is_inverted_type_checking_guard(stmt.test):
                result.extend(
                    _collect_top_level_import_nodes(
                        stmt.body, include_classes=include_classes
                    )
                )
            else:
                result.extend(
                    _collect_top_level_import_nodes(
                        stmt.body, include_classes=include_classes
                    )
                )
                result.extend(
                    _collect_top_level_import_nodes(
                        stmt.orelse, include_classes=include_classes
                    )
                )
        elif isinstance(stmt, ast.ClassDef) and not include_classes:
            continue
        else:
            for clause in _lower_compound_clauses(stmt):
                result.extend(
                    _collect_top_level_import_nodes(
                        clause.body, include_classes=include_classes
                    )
                )
    return result


_DYNAMIC_EXPORT_CALL_NAMES = frozenset(
    {"globals", "locals", "vars", "setattr", "exec"}
)


class _PackageExports(NamedTuple):
    """Runtime top-level attribute names bound in a package __init__.py."""

    bound_attrs: Set[str]
    has_dynamic_exports: bool


class _ParsedSourceImports(NamedTuple):
    """Runtime module dot-paths and explicit `(base_mod, attr)` pairs."""

    raw_imports: Set[str]
    from_attr_pairs: Set[Tuple[str, str]]


class _ResolvedSourceImports(NamedTuple):
    """Sorted canonical dependency targets and unpromoted internal `(base_canon, attr)` pairs."""

    targets: List[str]
    pending_pairs: Tuple[Tuple[str, str], ...]


def _expr_has_dynamic_namespace_call(root: ast.AST) -> bool:
    """Returns True when root eagerly invokes a dynamic namespace mutation/access builtin."""
    stack: List[ast.AST] = [root]
    while stack:
        node = stack.pop()
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            stack.extend(_default_iter_header_nodes(node))
            continue
        if isinstance(node, ast.Call):
            fn_name: Optional[str] = None
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ("builtins", "__builtins__")
            ):
                fn_name = node.func.attr
            if fn_name in _DYNAMIC_EXPORT_CALL_NAMES:
                return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _scan_pkg_header_expr(expr: Optional[ast.AST], bound_attrs: Set[str]) -> bool:
    """Records walrus bindings in expr and returns True if it invokes a dynamic export builtin."""
    if expr is None:
        return False
    _collect_shallow_named_expr_targets(expr, bound_attrs)
    return _expr_has_dynamic_namespace_call(expr)


def _collect_package_non_import_exports(
    stmts: Sequence[ast.AST],
) -> _PackageExports:
    """Collects non-import runtime top-level bindings and dynamic export flags for __init__.py."""
    bound_attrs: Set[str] = set()
    has_dynamic = False
    stack: List[ast.AST] = list(stmts)
    while stack:
        stmt = stack.pop()
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(stmt, ast.If):
            if _is_type_checking_guard(stmt.test):
                stack.extend(stmt.orelse)
            elif _is_inverted_type_checking_guard(stmt.test):
                stack.extend(stmt.body)
            else:
                has_dynamic = _scan_pkg_header_expr(stmt.test, bound_attrs) or has_dynamic
                stack.extend(stmt.body)
                stack.extend(stmt.orelse)
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound_attrs.add(stmt.name)
            for hdr in _default_iter_header_nodes(stmt):
                has_dynamic = _scan_pkg_header_expr(hdr, bound_attrs) or has_dynamic
            continue
        clauses = _lower_compound_clauses(stmt)
        if clauses:
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                bound_attrs.update(_extract_target_bound_names(stmt.target))
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    bound_attrs.update(_extract_target_bound_names(item.optional_vars))
            for hdr in _extract_compound_header_nodes(stmt):
                has_dynamic = _scan_pkg_header_expr(hdr, bound_attrs) or has_dynamic
            for clause in clauses:
                bound_attrs.update(clause.bound_names)
                if clause.kind != "handler":
                    has_dynamic = (
                        _scan_pkg_header_expr(clause.guard_or_header, bound_attrs)
                        or has_dynamic
                    )
                stack.extend(clause.body)
            continue
        bound_attrs.update(
            _collect_scope_direct_bindings(
                [stmt],
                include_imports=False,
                include_bare_annassign=False,
                exclude_declared_globals=False,
            ).locals
        )
        if _expr_has_dynamic_namespace_call(stmt):
            has_dynamic = True
    if "__getattr__" in bound_attrs:
        has_dynamic = True
    return _PackageExports(bound_attrs, has_dynamic)


def _collect_package_exported_attrs_from_tree(
    tree: Optional[ast.Module], pkg_names: AbstractSet[str]
) -> _PackageExports:
    """Collects top-level runtime attributes bound in a parsed package initializer AST."""
    if tree is None:
        return _PackageExports(set(), True)
    try:
        non_import = _collect_package_non_import_exports(tree.body)
        import_nodes = _collect_top_level_import_nodes(tree.body, include_classes=False)
    except RecursionError:
        return _PackageExports(set(), True)
    bound_attrs = non_import.bound_attrs
    has_dynamic = non_import.has_dynamic_exports
    for imp_node in import_nodes:
        if isinstance(imp_node, ast.Import):
            for alias in imp_node.names:
                if alias.asname:
                    if alias.name not in {f"{pn}.{alias.asname}" for pn in pkg_names}:
                        bound_attrs.add(alias.asname)
                else:
                    bound_attrs.add(alias.name.split(".", 1)[0])
        else:
            level = getattr(imp_node, "level", 0) or 0
            raw_mod = getattr(imp_node, "module", None)
            resolved_bases = {
                _resolve_relative_import_path(pn, level, raw_mod, is_package=True)
                if level > 0
                else raw_mod
                for pn in pkg_names
            }
            is_self_pkg = bool(resolved_bases & pkg_names)
            for alias in imp_node.names:
                if alias.name == "*":
                    has_dynamic = True
                elif not (is_self_pkg and alias.asname in (None, alias.name)):
                    bound_attrs.add(alias.asname or alias.name)
    if "__getattr__" in bound_attrs:
        has_dynamic = True
    return _PackageExports(bound_attrs, has_dynamic)


def _parse_source_imports_detail_from_tree(
    tree: Optional[ast.Module], current_mod: str, is_package: bool = False
) -> _ParsedSourceImports:
    """Extracts runtime imported module dot-paths and `(base_mod, attr)` pairs from a parsed AST."""
    imports: Set[str] = set()
    from_attr_pairs: Set[Tuple[str, str]] = set()
    if tree is None:
        return _ParsedSourceImports(imports, from_attr_pairs)
    try:
        import_nodes = _collect_top_level_import_nodes(tree.body)
    except RecursionError:
        return _ParsedSourceImports(imports, from_attr_pairs)

    for node in import_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
                if alias.asname and "." in alias.name:
                    parts = alias.name.split(".")
                    for i in range(1, len(parts)):
                        from_attr_pairs.add((".".join(parts[:i]), parts[i]))
        elif isinstance(node, ast.ImportFrom):
            level = getattr(node, "level", 0) or 0
            raw_mod = getattr(node, "module", None)
            base_mod = (
                _resolve_relative_import_path(
                    current_mod, level, raw_mod, is_package=is_package
                )
                if level > 0
                else raw_mod
            )
            if base_mod:
                if not node.names or any(alias.name == "*" for alias in node.names):
                    imports.add(base_mod)
                for alias in node.names:
                    if alias.name != "*":
                        imports.add(f"{base_mod}.{alias.name}")
                        from_attr_pairs.add((base_mod, alias.name))
    return _ParsedSourceImports(imports, from_attr_pairs)


def _parse_source_imports(
    source_text: str, current_mod: str, is_package: bool = False
) -> Set[str]:
    """Extracts module-level imported module dot-paths executed at runtime."""
    return _parse_source_imports_detail_from_tree(
        safe_parse_ast(source_text), current_mod, is_package=is_package
    ).raw_imports


class ModuleDependencyGraph:
    """Project-wide module import dependency graph for reachability and cycle detection."""

    def __init__(
        self,
        repo_root: Union[Path, str],
        *,
        adjacency: Optional[Dict[str, Set[str]]] = None,
        mod_to_file: Optional[Dict[str, Path]] = None,
        file_to_mod: Optional[Dict[str, str]] = None,
        pending_descendants: Optional[Dict[str, Set[str]]] = None,
        ancestor_edges: Optional[Set[Tuple[str, str]]] = None,
        aliases: Optional[Dict[str, str]] = None,
        package_exported_attrs: Optional[Mapping[str, AbstractSet[str]]] = None,
        dynamic_export_packages: Optional[AbstractSet[str]] = None,
        pending_from_attr_edges: Optional[
            Mapping[str, Mapping[str, AbstractSet[str]]]
        ] = None,
    ) -> None:
        """Initializes a module dependency graph scoped to a repository root."""
        self.repo_root = _resolve_root_path(repo_root)
        self.adjacency: Dict[str, Set[str]] = (
            {k: v.copy() for k, v in adjacency.items()} if adjacency else {}
        )
        self.mod_to_file: Dict[str, Path] = mod_to_file.copy() if mod_to_file else {}
        self.file_to_mod: Dict[str, str] = file_to_mod.copy() if file_to_mod else {}
        self.aliases: Dict[str, str] = aliases.copy() if aliases else {}
        self._sorted_adjacency: Dict[str, List[str]] = {}
        self._pending_descendants: Dict[str, Set[str]] = (
            {k: v.copy() for k, v in pending_descendants.items()}
            if pending_descendants
            else {}
        )
        self._ancestor_edges: Set[Tuple[str, str]] = (
            ancestor_edges.copy() if ancestor_edges else set()
        )
        self._package_exported_attrs: Dict[str, Set[str]] = (
            {k: set(v) for k, v in package_exported_attrs.items()}
            if package_exported_attrs
            else {}
        )
        self._dynamic_export_packages: Set[str] = (
            set(dynamic_export_packages) if dynamic_export_packages else set()
        )
        self._pending_from_attr_edges: Dict[str, Dict[str, Set[str]]] = (
            {
                pkg: {attr: set(srcs) for attr, srcs in attr_map.items()}
                for pkg, attr_map in pending_from_attr_edges.items()
            }
            if pending_from_attr_edges
            else {}
        )

    def canonicalize_module_name(self, mod_name: str) -> str:
        """Returns the canonical module name resolving any registered module aliases."""
        return self.aliases.get(mod_name, mod_name)

    def _aliases_for_canonical(self, canon: str) -> Set[str]:
        """Returns all registered alias names mapping to canonical module name canon."""
        return {alias for alias, target in self.aliases.items() if target == canon}

    def add_alias(self, alias_name: str, canonical_name: str) -> None:
        """Registers an alias name mapping to an existing canonical module name."""
        if not alias_name or not canonical_name or alias_name == canonical_name:
            return
        canon = self.canonicalize_module_name(canonical_name)
        if alias_name == canon:
            return
        self.aliases[alias_name] = canon
        if canon in self.mod_to_file:
            self.mod_to_file[alias_name] = self.mod_to_file[canon]
        moved_attrs = self._package_exported_attrs.pop(alias_name, None)
        if moved_attrs:
            self._package_exported_attrs.setdefault(canon, set()).update(moved_attrs)
        if alias_name in self._dynamic_export_packages:
            self._dynamic_export_packages.discard(alias_name)
            self._dynamic_export_packages.add(canon)
        moved_pending = self._pending_from_attr_edges.pop(alias_name, None)
        if moved_pending:
            dest = self._pending_from_attr_edges.setdefault(canon, {})
            for attr, srcs in moved_pending.items():
                dest.setdefault(attr, set()).update(srcs)
        self._promote_registered_package_edges(canon)

    def add_module(self, mod_name: str, file_path: Path) -> None:
        """Registers a module and its backing file path in the graph."""
        if not mod_name:
            return
        canon = self.canonicalize_module_name(mod_name)
        if canon not in self.adjacency:
            self.adjacency[canon] = set()
        try:
            resolved = file_path.resolve()
        except (OSError, RuntimeError, ValueError):
            resolved = file_path
        self.mod_to_file[canon] = resolved
        self.mod_to_file[mod_name] = resolved
        self.file_to_mod[os.path.normcase(str(resolved)).replace("\\", "/")] = canon

        # In Python, importing a submodule first executes its ancestor package initializers
        parts = canon.split(".")
        for i in range(1, len(parts)):
            parent_pkg = ".".join(parts[:i])
            parent_canon = self.canonicalize_module_name(parent_pkg)
            if parent_canon in self.mod_to_file:
                if parent_canon not in self.adjacency.get(canon, ()):
                    self.add_dependency(canon, parent_canon)
                    self._ancestor_edges.add((canon, parent_canon))
            else:
                self._pending_descendants.setdefault(parent_canon, set()).add(canon)

        if canon in self._pending_descendants:
            for desc_mod in self._pending_descendants.pop(canon):
                if canon not in self.adjacency.get(desc_mod, ()):
                    self.add_dependency(desc_mod, canon)
                    self._ancestor_edges.add((desc_mod, canon))
        self._promote_registered_package_edges(canon)

    def add_dependency(self, from_mod: str, to_mod: str) -> None:
        """Adds a directed import edge from from_mod to to_mod."""
        from_canon = self.canonicalize_module_name(from_mod)
        to_canon = self.canonicalize_module_name(to_mod)
        if not from_canon or not to_canon or from_canon == to_canon:
            return
        if from_canon not in self.adjacency:
            self.adjacency[from_canon] = set()
        if to_canon not in self.adjacency[from_canon]:
            self.adjacency[from_canon].add(to_canon)
            self._sorted_adjacency.pop(from_canon, None)
        self._ancestor_edges.discard((from_canon, to_canon))

    def _get_sorted_neighbors(self, mod_name: str) -> List[str]:
        """Returns deterministic sorted neighbors of mod_name, using a cached list."""
        cached = self._sorted_adjacency.get(mod_name)
        if cached is None:
            neighbors = self.adjacency.get(mod_name)
            cached = sorted(neighbors) if neighbors else []
            self._sorted_adjacency[mod_name] = cached
        return cached

    def copy(self) -> "ModuleDependencyGraph":
        """Returns an isolated shallow copy of the dependency graph with copied adjacency collections."""
        return ModuleDependencyGraph(
            self.repo_root,
            adjacency=self.adjacency,
            mod_to_file=self.mod_to_file,
            file_to_mod=self.file_to_mod,
            pending_descendants=self._pending_descendants,
            ancestor_edges=self._ancestor_edges,
            aliases=self.aliases,
            package_exported_attrs=self._package_exported_attrs,
            dynamic_export_packages=self._dynamic_export_packages,
            pending_from_attr_edges=self._pending_from_attr_edges,
        )

    def _promote_pending_from_attr_edges(
        self, pkg_canon: str, attrs: Optional[AbstractSet[str]] = None
    ) -> Set[str]:
        """Promotes queued internal `(src, pkg_canon)` edges matching attrs (or all when attrs is None)."""
        if pkg_canon not in self.mod_to_file:
            return set()
        attr_map = self._pending_from_attr_edges.get(pkg_canon)
        if not attr_map:
            return set()
        candidates: Set[str] = set()
        if attrs is None:
            for srcs in self._pending_from_attr_edges.pop(pkg_canon).values():
                candidates.update(srcs)
        else:
            for attr in attrs:
                popped_srcs = attr_map.pop(attr, None)
                if popped_srcs:
                    candidates.update(popped_srcs)
            if not attr_map:
                self._pending_from_attr_edges.pop(pkg_canon, None)
        promoted: Set[str] = set()
        for src in candidates:
            src_canon = self.canonicalize_module_name(src)
            if src_canon and src_canon != pkg_canon:
                self.add_dependency(src_canon, pkg_canon)
                promoted.add(src_canon)
        return promoted

    def _promote_registered_package_edges(self, pkg_canon: str) -> Set[str]:
        """Promotes any pending attribute-import edges matching already-registered exports for pkg_canon."""
        if pkg_canon in self._dynamic_export_packages:
            return self._promote_pending_from_attr_edges(pkg_canon)
        attrs = self._package_exported_attrs.get(pkg_canon)
        if attrs:
            return self._promote_pending_from_attr_edges(pkg_canon, attrs)
        return set()

    def mark_package_dynamic_exports(self, mod_name: str) -> None:
        """Conservatively marks a package initializer as potentially exporting any attribute."""
        canon = self.canonicalize_module_name(mod_name)
        if canon:
            self._dynamic_export_packages.add(canon)
            self._promote_pending_from_attr_edges(canon)

    def _register_package_exports_and_promote(
        self, mod_name: str, *, tree: Optional[ast.Module]
    ) -> Set[str]:
        """Records runtime exports from a parsed __init__.py AST and returns newly promoted source modules."""
        canon = self.canonicalize_module_name(mod_name)
        if not canon:
            return set()
        pkg_names = {n for n in (canon, mod_name) if n} | self._aliases_for_canonical(
            canon
        )
        exports = _collect_package_exported_attrs_from_tree(tree, pkg_names)
        if exports.bound_attrs:
            self._package_exported_attrs.setdefault(canon, set()).update(
                exports.bound_attrs
            )
        if exports.has_dynamic_exports:
            self._dynamic_export_packages.add(canon)
            return self._promote_pending_from_attr_edges(canon)
        if exports.bound_attrs:
            return self._promote_pending_from_attr_edges(canon, exports.bound_attrs)
        return set()

    def register_package_exports(self, mod_name: str, source_text: str) -> None:
        """Additively records runtime attributes bound in a package __init__.py that may shadow submodules.

        Repeated calls accumulate exports into the canonical package entry and promote any
        previously wired internal attribute-import edges targeting those exports. Unparseable
        inputs or recursion-limit overflows fail closed by marking the package as having
        dynamic exports.
        """
        self._register_package_exports_and_promote(
            mod_name, tree=safe_parse_ast(source_text)
        )

    def package_exports_attribute(self, pkg_mod: str, attr_name: str) -> bool:
        """Returns True if pkg_mod's __init__.py binds attr_name or has dynamic exports."""
        if not attr_name:
            return False
        canon = self.canonicalize_module_name(pkg_mod)
        return canon in self._dynamic_export_packages or (
            attr_name in self._package_exported_attrs.get(canon, ())
        )

    def _resolve_source_import_targets(
        self,
        from_mod: str,
        tree: Optional[ast.Module],
        *,
        is_package: bool = False,
        known_modules: Optional[Set[str]] = None,
    ) -> _ResolvedSourceImports:
        """Resolves runtime source imports across canonical and aliased module names."""
        if not from_mod or tree is None:
            return _ResolvedSourceImports([], ())
        from_canon = self.canonicalize_module_name(from_mod)
        known = known_modules if known_modules is not None else set(self.mod_to_file.keys())
        from_names = sorted(
            {n for n in (from_canon, from_mod) if n}
            | self._aliases_for_canonical(from_canon)
        )
        targets: Set[str] = set()
        pending_pairs: Set[Tuple[str, str]] = set()
        for active_name in from_names:
            parsed = _parse_source_imports_detail_from_tree(
                tree, active_name, is_package=is_package
            )
            for raw_imp in parsed.raw_imports:
                target = self.resolve_import_target(raw_imp, known_modules=known)
                if target:
                    targets.add(self.canonicalize_module_name(target))
            for base_mod, attr_name in parsed.from_attr_pairs:
                base_canon = self.canonicalize_module_name(base_mod)
                if not base_canon or base_canon == from_canon:
                    continue
                base_is_known = base_canon in known or base_mod in known
                if base_is_known and self.package_exports_attribute(base_canon, attr_name):
                    targets.add(base_canon)
                elif (
                    base_is_known
                    or f"{base_mod}.{attr_name}" in known
                    or f"{base_canon}.{attr_name}" in known
                ):
                    pending_pairs.add((base_canon, attr_name))
        return _ResolvedSourceImports(sorted(targets), tuple(sorted(pending_pairs)))

    def _add_source_imports_from_tree(
        self,
        from_mod: str,
        tree: Optional[ast.Module],
        *,
        is_package: bool = False,
        known_modules: Optional[Set[str]] = None,
    ) -> None:
        """Wires runtime import edges from a parsed AST and queues unpromoted internal attribute imports."""
        from_canon = self.canonicalize_module_name(from_mod)
        if not from_canon:
            return
        resolved = self._resolve_source_import_targets(
            from_mod, tree, is_package=is_package, known_modules=known_modules
        )
        for target_canon in resolved.targets:
            self.add_dependency(from_canon, target_canon)
        for base_canon, attr_name in resolved.pending_pairs:
            if (
                base_canon not in self.adjacency.get(from_canon, ())
                or (from_canon, base_canon) in self._ancestor_edges
            ):
                self._pending_from_attr_edges.setdefault(base_canon, {}).setdefault(
                    attr_name, set()
                ).add(from_canon)

    def add_source_imports(
        self,
        from_mod: str,
        source_text: str,
        *,
        is_package: bool = False,
        known_modules: Optional[Set[str]] = None,
    ) -> None:
        """Parses and wires all runtime import edges for from_mod, including shadowed package attributes."""
        self._add_source_imports_from_tree(
            from_mod,
            safe_parse_ast(source_text),
            is_package=is_package,
            known_modules=known_modules,
        )

    def resolve_import_target(
        self,
        raw_import: str,
        known_modules: Optional[Set[str]] = None,
    ) -> Optional[str]:
        """Resolves a raw import string to the matching known internal module or package name."""
        if not raw_import:
            return None
        if known_modules is None:
            known_modules = set(self.mod_to_file.keys())
        if raw_import in known_modules:
            return self.canonicalize_module_name(raw_import)
        parts = raw_import.split(".")
        for i in range(len(parts), 0, -1):
            prefix = ".".join(parts[:i])
            if prefix in known_modules:
                return self.canonicalize_module_name(prefix)
        return None

    def add_import_dependency(
        self,
        from_mod: str,
        raw_import: str,
        known_modules: Optional[Set[str]] = None,
    ) -> None:
        """Adds a dependency edge from from_mod to raw_import, matching package prefixes."""
        if not from_mod or not raw_import:
            return
        target = self.resolve_import_target(raw_import, known_modules=known_modules)
        if target:
            self.add_dependency(from_mod, target)
            self._ancestor_edges.discard((from_mod, target))

    def get_dependencies(self, mod_name: str) -> Set[str]:
        """Returns direct dependency module names for a given module."""
        canon = self.canonicalize_module_name(mod_name)
        return self.adjacency.get(canon, set()).copy()

    def has_transitive_path(
        self,
        from_mod: str,
        to_mod: str,
        ignored_edges: Optional[Set[Tuple[str, str]]] = None,
    ) -> bool:
        """Determines reachability from from_mod to to_mod via BFS search in O(V + E) time."""
        from_canon = self.canonicalize_module_name(from_mod)
        to_canon = self.canonicalize_module_name(to_mod)
        if not from_canon or not to_canon:
            return False
        if from_canon == to_canon:
            return True
        visited: Set[str] = {from_canon}
        queue: deque[str] = deque([from_canon])

        while queue:
            curr = queue.popleft()
            for neighbor in self._get_sorted_neighbors(curr):
                if ignored_edges and (curr, neighbor) in ignored_edges:
                    continue
                # If neighbor is the target module
                if neighbor == to_canon:
                    return True
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return False

    def find_cycle_path(
        self,
        from_mod: str,
        to_mod: str,
        ignored_edges: Optional[Set[Tuple[str, str]]] = None,
    ) -> Optional[List[str]]:
        """Finds a directed path from from_mod to to_mod if one exists, returning module names."""
        from_canon = self.canonicalize_module_name(from_mod)
        to_canon = self.canonicalize_module_name(to_mod)
        if not from_canon or not to_canon:
            return None
        if from_canon == to_canon:
            return [from_canon]

        parent: Dict[str, str] = {}
        visited: Set[str] = {from_canon}
        queue: deque[str] = deque([from_canon])
        found = False

        while queue:
            curr = queue.popleft()
            if curr == to_canon:
                found = True
                break
            for neighbor in self._get_sorted_neighbors(curr):
                if ignored_edges and (curr, neighbor) in ignored_edges:
                    continue
                if neighbor not in visited:
                    visited.add(neighbor)
                    parent[neighbor] = curr
                    queue.append(neighbor)

        if not found and to_canon not in parent:
            return None
        return self._reconstruct_bfs_path(to_canon, from_canon, parent)

    @staticmethod
    def _reconstruct_bfs_path(
        end_state: Any,
        start_state: Any,
        parent: Mapping[Any, Any],
    ) -> List[str]:
        """Reconstructs a module path from BFS parent links for str or (str, int) states."""
        path: List[str] = [end_state[0] if isinstance(end_state, tuple) else end_state]
        curr = end_state
        while curr in parent:
            curr = parent[curr]
            path.append(curr[0] if isinstance(curr, tuple) else curr)
            if curr == start_state:
                break
        path.reverse()
        return path

    def _find_cycle_path_with_ancestor_depth(
        self, start_canon: str, target_canon: str
    ) -> Optional[List[str]]:
        """Finds a directed path from start_canon to target_canon, skipping implicit ancestor edges whose package was never exited."""
        if not start_canon or not target_canon:
            return None
        if start_canon == target_canon:
            return [start_canon]

        target_parts = target_canon.split(".")
        target_ancestors: Dict[str, int] = {
            ".".join(target_parts[:i]): i for i in range(1, len(target_parts) + 1)
        }

        def _shared_depth(mod_name: str) -> int:
            depth = 0
            for a_part, b_part in zip(mod_name.split("."), target_parts):
                if a_part != b_part:
                    break
                depth += 1
            return depth

        start_state: Tuple[str, int] = (start_canon, _shared_depth(start_canon))
        parent: Dict[Tuple[str, int], Tuple[str, int]] = {}
        visited: Set[Tuple[str, int]] = {start_state}
        queue: deque[Tuple[str, int]] = deque([start_state])
        found_state: Optional[Tuple[str, int]] = None

        while queue:
            curr, min_depth = queue.popleft()
            if curr == target_canon:
                found_state = (curr, min_depth)
                break
            for neighbor in self._get_sorted_neighbors(curr):
                if (curr, neighbor) in self._ancestor_edges:
                    anc_depth = target_ancestors.get(neighbor)
                    if anc_depth is not None and min_depth >= anc_depth:
                        continue
                next_state = (neighbor, min(min_depth, _shared_depth(neighbor)))
                if next_state not in visited:
                    visited.add(next_state)
                    parent[next_state] = (curr, min_depth)
                    queue.append(next_state)

        if found_state is None:
            return None
        return self._reconstruct_bfs_path(found_state, start_state, parent)

    def check_cycle_if_added(
        self, from_mod: str, to_mod: str
    ) -> Optional[List[str]]:
        """Checks whether introducing an edge from from_mod -> to_mod would close a cycle.

        Returns:
            The cycle path (e.g. ['mod_a', 'mod_b', 'mod_a']) if a cycle would form;
            None if the edge is safe and acyclic.
        """
        from_canon = self.canonicalize_module_name(from_mod)
        to_canon = self.canonicalize_module_name(to_mod)
        if from_canon == to_canon:
            return [from_mod, to_mod]

        existing_path = self._find_cycle_path_with_ancestor_depth(
            to_canon, from_canon
        )
        if existing_path is not None:
            return [from_mod] + existing_path

        # Submodule import executes ancestor package initializers:
        # e.g., importing `pkg.worker` first executes `pkg/__init__.py`.
        # If `pkg` already depends on `from_canon`, caller -> pkg.worker -> pkg -> caller forms a cycle.
        target_names = [to_canon]
        if to_mod != to_canon:
            target_names.append(to_mod)
        for target in target_names:
            parts = target.split(".")
            for i in range(1, len(parts)):
                prefix = ".".join(parts[:i])
                prefix_canon = self.canonicalize_module_name(prefix)
                if prefix_canon != from_canon and not from_canon.startswith(f"{prefix_canon}."):
                    prefix_path = self._find_cycle_path_with_ancestor_depth(
                        prefix_canon, from_canon
                    )
                    if prefix_path is not None:
                        return [from_mod, to_mod] + prefix_path
        return None

    def check_cycle_if_imports_added(
        self,
        from_mod: str,
        import_stmts: Sequence[str],
        file_path: Optional[Path] = None,
        is_package: bool = False,
    ) -> Optional[List[str]]:
        """Checks whether introducing a set of imports to from_mod would create any cycle in the graph."""
        if not from_mod or not import_stmts:
            return None

        from_canon = self.canonicalize_module_name(from_mod)
        tentative = self.copy()
        if file_path is not None:
            tentative.add_module(from_canon, file_path)
        elif from_canon not in tentative.adjacency:
            tentative.adjacency[from_canon] = set()

        known = set(tentative.mod_to_file.keys())
        tree = safe_parse_ast("\n".join(import_stmts))
        promoted_sources = (
            tentative._register_package_exports_and_promote(  # pylint: disable=protected-access
                from_mod, tree=tree
            )
            if is_package
            else set()
        )
        resolved = tentative._resolve_source_import_targets(  # pylint: disable=protected-access
            from_mod,
            tree,
            is_package=is_package,
            known_modules=known,
        )
        for target_canon in resolved.targets:
            if target_canon == from_canon:
                return [from_mod, target_canon]
            cycle = tentative.check_cycle_if_added(from_canon, target_canon)
            if cycle is not None:
                return cycle
            tentative.add_dependency(from_canon, target_canon)
        for src_canon in sorted(promoted_sources):
            existing_path = tentative._find_cycle_path_with_ancestor_depth(  # pylint: disable=protected-access
                from_canon, src_canon
            )
            if existing_path is not None:
                return existing_path + [from_canon]
        return None

    @classmethod
    def build_from_repository(
        cls,
        repo_root: Union[Path, str],
        file_paths: Optional[Sequence[Path]] = None,
        import_root: Optional[Union[Path, str]] = None,
    ) -> ModuleDependencyGraph:
        """Builds a populated dependency graph across the repository's Python source files.

        Args:
            repo_root: Project scan boundary where Python source files are discovered.
            file_paths: Optional explicit sequence of source file paths to include.
            import_root: Optional module import namespace root for deriving module dot-paths.
                Defaults to enclosing package root of repo_root if not specified.

        Returns:
            Populated ModuleDependencyGraph containing discovered modules and dependency edges.
        """
        root = _resolve_root_path(repo_root)
        effective_root = (
            _resolve_root_path(import_root)
            if import_root is not None
            else _find_enclosing_package_root(root)
        )
        graph = cls(effective_root)

        python_files: List[Path] = []
        seen_files: Set[Path] = set()

        if file_paths is not None:
            for p in file_paths:
                safe_file = _is_safe_repo_python_file(p, root)
                if safe_file is not None and safe_file not in seen_files:
                    seen_files.add(safe_file)
                    python_files.append(safe_file)
        else:
            for dirpath, dirnames, filenames in os.walk(root):
                dir_p = Path(dirpath)
                dirnames[:] = [
                    d
                    for d in dirnames
                    if d not in EXCLUDED_GRAPH_DIRS
                    and not (dir_p / d).is_symlink()
                ]
                dirnames.sort()
                for filename in sorted(filenames):
                    file_p = dir_p / filename
                    safe_file = _is_safe_repo_python_file(file_p, root)
                    if safe_file is not None and safe_file not in seen_files:
                        seen_files.add(safe_file)
                        python_files.append(safe_file)

        # First pass: map all modules and register aliases
        file_to_names: List[Tuple[Path, str]] = []
        for p_file in python_files:
            if _is_within_root(p_file, effective_root):
                mod_name = derive_module_import_path(p_file, effective_root)
                alias_name = (
                    derive_module_import_path(p_file, root)
                    if effective_root != root and _is_within_root(p_file, root)
                    else ""
                )
            else:
                mod_name = derive_module_import_path(p_file, root)
                alias_name = ""

            if not mod_name and alias_name:
                mod_name = alias_name
                alias_name = ""
            if mod_name:
                graph.add_module(mod_name, p_file)
                if alias_name and alias_name != mod_name:
                    graph.add_alias(alias_name, mod_name)
                file_to_names.append((p_file, mod_name))

        known_modules = set(graph.mod_to_file.keys())
        ordered_entries = [
            entry for entry in file_to_names if entry[0].name == "__init__.py"
        ] + [entry for entry in file_to_names if entry[0].name != "__init__.py"]

        # Second pass: stream one file at a time (__init__.py first), parsing each AST once
        for p_file, mod_name in ordered_entries:
            is_pkg = p_file.name == "__init__.py"
            try:
                content = read_python_source_text(p_file, strict=True)
            except (OSError, SyntaxError, LookupError, UnicodeError, ValueError):
                if is_pkg:
                    graph.mark_package_dynamic_exports(mod_name)
                continue
            tree = safe_parse_ast(content)
            if tree is None:
                if is_pkg:
                    graph.mark_package_dynamic_exports(mod_name)
                continue
            if is_pkg:
                graph._register_package_exports_and_promote(  # pylint: disable=protected-access
                    mod_name, tree=tree
                )
            graph._add_source_imports_from_tree(  # pylint: disable=protected-access
                mod_name,
                tree,
                is_package=is_pkg,
                known_modules=known_modules,
            )
        return graph


def build_module_graph(
    repo_root: Union[Path, str],
    file_paths: Optional[Sequence[Path]] = None,
    import_root: Optional[Union[Path, str]] = None,
) -> ModuleDependencyGraph:
    """Convenience helper to construct a ModuleDependencyGraph for a repository.

    Args:
        repo_root: Project scan boundary where Python source files are discovered.
        file_paths: Optional explicit sequence of source file paths to include.
        import_root: Optional module import namespace root for deriving module dot-paths.

    Returns:
        Populated ModuleDependencyGraph containing discovered modules and dependency edges.
    """
    return ModuleDependencyGraph.build_from_repository(
        repo_root, file_paths=file_paths, import_root=import_root
    )
