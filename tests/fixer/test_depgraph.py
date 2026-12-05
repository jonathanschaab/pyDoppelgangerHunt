"""Tests for module dependency graph construction, import resolution, and cycle detection."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
import pytest

from pydoppelgangerhunt.fixer.depgraph import (
    ModuleDependencyGraph,
    build_module_graph,
    derive_module_import_path,
    derive_shared_module_import,
    find_nearest_common_package,
    resolve_shared_module_file,
)


def test_derive_module_import_path_layouts(tmp_path: Path) -> None:
    """Verifies module dot-path derivation across flat, package, src, and init layouts."""
    root = tmp_path / "repo"
    root.mkdir()

    # Flat layout: root/module.py -> module
    flat_file = root / "simple_mod.py"
    flat_file.write_text("x = 1\n", encoding="utf-8")
    assert derive_module_import_path(flat_file, root) == "simple_mod"

    # Package layout: root/pkg/sub/worker.py -> pkg.sub.worker
    pkg_sub = root / "pkg" / "sub"
    pkg_sub.mkdir(parents=True)
    worker_file = pkg_sub / "worker.py"
    worker_file.write_text("x = 2\n", encoding="utf-8")
    assert derive_module_import_path(worker_file, root) == "pkg.sub.worker"

    # Init file: root/pkg/sub/__init__.py -> pkg.sub
    init_file = pkg_sub / "__init__.py"
    init_file.write_text("", encoding="utf-8")
    assert derive_module_import_path(init_file, root) == "pkg.sub"

    # Src layout: root/src/mypkg/core.py -> mypkg.core
    src_core = root / "src" / "mypkg" / "core.py"
    src_core.parent.mkdir(parents=True)
    src_core.write_text("x = 3\n", encoding="utf-8")
    assert derive_module_import_path(src_core, root) == "mypkg.core"

    # Outside root or unresolvable
    other = tmp_path / "outside.py"
    assert derive_module_import_path(other, root) == "outside"

    # Relative path inputs resolved against repo root (regardless of process CWD)
    assert derive_module_import_path("pkg/sub/worker.py", root) == "pkg.sub.worker"
    assert derive_module_import_path("pkg\\sub\\worker.py", root) == "pkg.sub.worker"


def test_find_nearest_common_package(tmp_path: Path) -> None:
    """Verifies nearest common package directory resolution between files."""
    root = tmp_path / "project"
    root.mkdir()

    f1 = root / "pkg" / "mod_a.py"
    f2 = root / "pkg" / "mod_b.py"
    f1.parent.mkdir(parents=True)
    f1.write_text("", encoding="utf-8")
    f2.write_text("", encoding="utf-8")

    common = find_nearest_common_package(f1, f2, root)
    assert common == root / "pkg"

    # Sibling packages
    f_sub1 = root / "pkg" / "sub1" / "a.py"
    f_sub2 = root / "pkg" / "sub2" / "b.py"
    f_sub1.parent.mkdir(parents=True)
    f_sub2.parent.mkdir(parents=True)
    f_sub1.write_text("", encoding="utf-8")
    f_sub2.write_text("", encoding="utf-8")

    common_subs = find_nearest_common_package(f_sub1, f_sub2, root)
    assert common_subs == root / "pkg"

    # Divergent packages at repo root
    f_root1 = root / "alpha" / "a.py"
    f_root2 = root / "beta" / "b.py"
    f_root1.parent.mkdir(parents=True)
    f_root2.parent.mkdir(parents=True)
    common_root = find_nearest_common_package(f_root1, f_root2, root)
    assert common_root == root

    # Relative path inputs resolved against repo root (regardless of process CWD)
    assert find_nearest_common_package("pkg/mod_a.py", "pkg/mod_b.py", root) == root / "pkg"
    assert find_nearest_common_package("pkg\\mod_a.py", "pkg\\mod_b.py", root) == root / "pkg"
    assert resolve_shared_module_file("pkg/mod_a.py", "pkg/mod_b.py", root) == root / "pkg" / "_common.py"


def test_resolve_shared_module_file(tmp_path: Path) -> None:
    """Verifies target shared utility module file path resolution."""
    root = tmp_path / "app"
    root.mkdir()

    f1 = root / "services" / "srv1.py"
    f2 = root / "services" / "srv2.py"
    f1.parent.mkdir(parents=True)

    shared_path = resolve_shared_module_file(f1, f2, root)
    assert shared_path == root / "services" / "_common.py"

    custom_shared = resolve_shared_module_file(f1, f2, root, shared_module_name="utils")
    assert custom_shared == root / "services" / "utils.py"


def test_derive_shared_module_import_modes(tmp_path: Path) -> None:
    """Verifies canonical absolute and relative import derivation for shared modules."""
    root = tmp_path / "repo"
    root.mkdir()

    src_file = root / "pkg" / "services" / "worker.py"
    src_file.parent.mkdir(parents=True)
    shared_file = root / "pkg" / "_common.py"

    # Default absolute module path
    abs_imp = derive_shared_module_import(src_file, shared_file, root, prefer_relative=False)
    assert abs_imp == "pkg._common"

    # Relative import from subpackage to parent package
    rel_imp = derive_shared_module_import(src_file, shared_file, root, prefer_relative=True)
    assert rel_imp == ".._common"

    # Relative import within same directory
    sibling_file = root / "pkg" / "helper.py"
    sibling_rel = derive_shared_module_import(sibling_file, shared_file, root, prefer_relative=True)
    assert sibling_rel == "._common"

    # Relative string path inputs resolved against repo root (regardless of process CWD)
    assert derive_shared_module_import("pkg/services/worker.py", "pkg/_common.py", root) == "pkg._common"
    assert derive_shared_module_import("pkg\\services\\worker.py", "pkg\\_common.py", root) == "pkg._common"
    assert derive_shared_module_import("pkg/services/worker.py", "pkg/_common.py", root, prefer_relative=True) == ".._common"
    assert derive_shared_module_import("pkg\\services\\worker.py", "pkg\\_common.py", root, prefer_relative=True) == ".._common"


def test_resolve_shared_module_file_safe_sanitization(tmp_path: Path) -> None:
    """Verifies that malicious or tricky shared_module_name inputs cannot escape the common directory."""
    root = tmp_path / "app"
    root.mkdir()
    f1 = root / "services" / "srv1.py"
    f2 = root / "services" / "srv2.py"
    f1.parent.mkdir(parents=True)

    # Absolute path input does not escape common directory
    res_abs = resolve_shared_module_file(f1, f2, root, shared_module_name="/tmp/secret.py")
    assert res_abs == root / "services" / "secret.py"

    # Directory traversal input does not escape common directory
    res_trav = resolve_shared_module_file(f1, f2, root, shared_module_name="../../evil.py")
    assert res_trav == root / "services" / "evil.py"

    # Empty string, dots, and bare extension fall back safely to _common.py
    assert resolve_shared_module_file(f1, f2, root, shared_module_name="") == root / "services" / "_common.py"
    assert resolve_shared_module_file(f1, f2, root, shared_module_name="..") == root / "services" / "_common.py"
    assert resolve_shared_module_file(f1, f2, root, shared_module_name=".") == root / "services" / "_common.py"
    assert resolve_shared_module_file(f1, f2, root, shared_module_name=".py") == root / "services" / "_common.py"

    # Invalid Python identifiers and reserved keywords fall back safely to _common.py
    assert resolve_shared_module_file(f1, f2, root, shared_module_name="shared-module.py") == root / "services" / "_common.py"
    assert resolve_shared_module_file(f1, f2, root, shared_module_name="helpers.py.py") == root / "services" / "_common.py"
    assert resolve_shared_module_file(f1, f2, root, shared_module_name="123helper.py") == root / "services" / "_common.py"
    assert resolve_shared_module_file(f1, f2, root, shared_module_name="class.py") == root / "services" / "_common.py"
    assert resolve_shared_module_file(f1, f2, root, shared_module_name="def") == root / "services" / "_common.py"


def test_derive_shared_module_import_top_level_fallback(tmp_path: Path) -> None:
    """Verifies that top-level modules without package context fall back to absolute imports."""
    root = tmp_path / "repo"
    root.mkdir()
    top_file = root / "main.py"
    shared_file = root / "pkg" / "sub" / "_common.py"
    shared_file.parent.mkdir(parents=True)

    # Even with prefer_relative=True, a top-level file at repo root must not use leading dots
    rel_imp = derive_shared_module_import(top_file, shared_file, root, prefer_relative=True)
    assert rel_imp == "pkg.sub._common"

    # Top-level file under src/ root also falls back to absolute import
    src_top = root / "src" / "cli.py"
    src_top.parent.mkdir(parents=True)
    src_shared = root / "src" / "app" / "_common.py"
    src_shared.parent.mkdir(parents=True)
    src_rel_imp = derive_shared_module_import(src_top, src_shared, root, prefer_relative=True)
    assert src_rel_imp == "app._common"


def test_module_dependency_graph_reachability_and_cycles(tmp_path: Path) -> None:
    """Verifies BFS reachability, cycle path extraction, and safety checks on directed graph."""
    graph = ModuleDependencyGraph(tmp_path)

    # Empty graph queries
    assert not graph.has_transitive_path("a", "b")
    assert graph.find_cycle_path("a", "b") is None
    assert graph.check_cycle_if_added("a", "a") == ["a", "a"]

    # Build chain: A -> B -> C -> D
    graph.add_module("mod_a", tmp_path / "mod_a.py")
    graph.add_module("mod_b", tmp_path / "mod_b.py")
    graph.add_module("mod_c", tmp_path / "mod_c.py")
    graph.add_module("mod_d", tmp_path / "mod_d.py")

    graph.add_dependency("mod_a", "mod_b")
    graph.add_dependency("mod_b", "mod_c")
    graph.add_dependency("mod_c", "mod_d")

    # Direct and transitive reachability
    assert graph.has_transitive_path("mod_a", "mod_b")
    assert graph.has_transitive_path("mod_a", "mod_d")
    assert not graph.has_transitive_path("mod_d", "mod_a")

    # Path reconstruction
    path_ad = graph.find_cycle_path("mod_a", "mod_d")
    assert path_ad == ["mod_a", "mod_b", "mod_c", "mod_d"]

    # Safe edge addition: D -> E (acyclic)
    assert graph.check_cycle_if_added("mod_d", "mod_e") is None

    # Dangerous edge addition: D -> A (would close cycle A -> B -> C -> D -> A)
    cycle = graph.check_cycle_if_added("mod_d", "mod_a")
    assert cycle == ["mod_d", "mod_a", "mod_b", "mod_c", "mod_d"]


def test_build_module_graph_from_repository_ast(tmp_path: Path) -> None:
    """Verifies AST-based repository parsing across absolute and relative imports."""
    root = tmp_path / "full_repo"
    pkg = root / "my_pkg"
    pkg.mkdir(parents=True)

    (pkg / "__init__.py").write_text("", encoding="utf-8")

    src_util = (
        "def helper() -> int:\n"
        "    return 42\n"
    )
    src_alpha = (
        "from .util import helper\n"
        "import my_pkg.beta\n"
        "\n"
        "def run_alpha() -> int:\n"
        "    return helper()\n"
    )
    src_beta = (
        "import os\n"
        "from my_pkg.util import helper\n"
        "\n"
        "def run_beta() -> int:\n"
        "    return helper() * 2\n"
    )
    (pkg / "util.py").write_text(src_util, encoding="utf-8")
    (pkg / "alpha.py").write_text(src_alpha, encoding="utf-8")
    (pkg / "beta.py").write_text(src_beta, encoding="utf-8")

    graph = build_module_graph(root)

    # Verify registered modules
    assert "my_pkg.util" in graph.mod_to_file
    assert "my_pkg.alpha" in graph.mod_to_file
    assert "my_pkg.beta" in graph.mod_to_file

    # Verify dependencies
    alpha_deps = graph.get_dependencies("my_pkg.alpha")
    assert "my_pkg.util" in alpha_deps
    assert "my_pkg.beta" in alpha_deps

    beta_deps = graph.get_dependencies("my_pkg.beta")
    assert "my_pkg.util" in beta_deps

    # Verify transitive paths
    assert graph.has_transitive_path("my_pkg.alpha", "my_pkg.util")
    assert graph.has_transitive_path("my_pkg.alpha", "my_pkg.beta")
    assert not graph.has_transitive_path("my_pkg.beta", "my_pkg.alpha")


def test_build_module_graph_ignores_type_checking_import_cycles(tmp_path: Path) -> None:
    """Verifies that TYPE_CHECKING-only imports do not create runtime dependency edges."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "a.py").write_text(
        "from typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n"
        "    import pkg.b\n",
        encoding="utf-8",
    )
    (pkg / "b.py").write_text("VALUE = 1\n", encoding="utf-8")

    graph = build_module_graph(root)

    assert "pkg.b" not in graph.get_dependencies("pkg.a")
    assert graph.check_cycle_if_added("pkg.b", "pkg.a") is None


def test_build_module_graph_package_root_preserves_package_prefix(tmp_path: Path) -> None:
    """Verifies graphs built from a package directory keep fully qualified module names."""
    project_root = tmp_path / "project"
    project_root.mkdir()
    pkg = project_root / "mypkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "caller.py").write_text("def compute_c(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    (pkg / "mid.py").write_text(
        "import mypkg.caller\n\n"
        "def compute_m(x: int) -> int:\n"
        "    return mypkg.caller.compute_c(x)\n",
        encoding="utf-8",
    )
    (pkg / "host.py").write_text(
        "import mypkg.mid\n\n"
        "def compute_h(x: int) -> int:\n"
        "    return x + 1\n",
        encoding="utf-8",
    )

    graph = build_module_graph(pkg)

    assert "mypkg.host" in graph.mod_to_file
    assert "mypkg.mid" in graph.get_dependencies("mypkg.host")
    assert (
        graph.check_cycle_if_added("mypkg.caller", "mypkg.host")
        == ["mypkg.caller", "mypkg.host", "mypkg.mid", "mypkg.caller"]
    )


def test_depgraph_edge_cases(tmp_path: Path) -> None:
    """Verifies edge cases in depgraph for branch coverage."""
    # pylint: disable=protected-access
    from pydoppelgangerhunt.fixer.depgraph import (
        _parse_source_imports,
        _resolve_relative_import_path,
    )

    root = tmp_path / "edge_repo"
    root.mkdir()

    # 1. Directory inputs to find_nearest_common_package
    d1 = root / "dir1"
    d2 = root / "dir2"
    d1.mkdir()
    d2.mkdir()
    assert find_nearest_common_package(d1, d2, root) == root

    # 2. Path outside root for find_nearest_common_package
    outside = tmp_path.parent / "outside" / "path.py"
    assert find_nearest_common_package(outside, d1, root) == root

    # 3. derive_shared_module_import with down_parts and error fallback
    src_parent = root / "a.py"
    shared_child = root / "sub" / "pkg" / "_common.py"
    rel_down = derive_shared_module_import(src_parent, shared_child, root, prefer_relative=True)
    assert "sub.pkg._common" in rel_down

    assert derive_shared_module_import(src_parent, outside, root, prefer_relative=True) == "path"

    # 4. _resolve_relative_import_path
    assert _resolve_relative_import_path("", 1, "foo") == "foo"
    assert _resolve_relative_import_path("pkg.mod", 5, "foo") == "foo"
    assert _resolve_relative_import_path("pkg.sub.mod", 1, "util") == "pkg.sub.util"

    # 5. _parse_source_imports with syntax error and relative imports with no module name
    assert not _parse_source_imports("def broken(:\n", "mod")
    assert "pkg.helper" in _parse_source_imports("from . import helper\n", "pkg.mod")
    assert "pkg.sub.helper" in _parse_source_imports("from .sub import helper\n", "pkg.mod")

    # 6. derive_module_import_path for top-level or src __init__.py
    root_init = root / "__init__.py"
    root_init.write_text("", encoding="utf-8")
    assert derive_module_import_path(root_init, root) == ""

    src_init = root / "src" / "__init__.py"
    src_init.parent.mkdir(parents=True, exist_ok=True)
    src_init.write_text("", encoding="utf-8")
    assert derive_module_import_path(src_init, root) == ""

    # 7. _resolve_relative_import_path empty base/module
    assert _resolve_relative_import_path("pkg.mod", 1, "") == "pkg"
    assert _resolve_relative_import_path("", 1, "") == ""

    # 8. ModuleDependencyGraph edge cases
    graph = ModuleDependencyGraph(root)
    graph.add_module("", root / "empty.py")
    assert "" not in graph.adjacency

    graph.add_dependency("", "b")
    graph.add_dependency("a", "")
    graph.add_dependency("a", "a")
    assert "a" not in graph.adjacency

    assert not graph.has_transitive_path("", "b")
    assert not graph.has_transitive_path("a", "")
    assert not graph.has_transitive_path("a", "nonexistent")
    assert graph.has_transitive_path("same", "same")

    assert graph.find_cycle_path("", "b") is None
    assert graph.find_cycle_path("a", "") is None
    assert graph.find_cycle_path("a", "nonexistent") is None
    assert graph.find_cycle_path("same", "same") == ["same"]

    # Multi-path BFS exploration where neighbor is visited before target
    graph.add_module("x1", root / "x1.py")
    graph.add_module("x2", root / "x2.py")
    graph.add_module("x3", root / "x3.py")
    graph.add_dependency("x1", "x2")
    graph.add_dependency("x1", "x3")
    graph.add_dependency("x2", "x3")
    assert graph.find_cycle_path("x1", "x3") == ["x1", "x3"]

    # 9. build_from_repository with explicit file_paths and unreadable file
    f_ok = root / "ok.py"
    f_ok.write_text("x = 1\n", encoding="utf-8")
    f_not_py = root / "data.txt"
    f_not_py.write_text("hello", encoding="utf-8")
    g_explicit = build_module_graph(root, file_paths=[f_ok, f_not_py, root_init])
    assert "edge_repo.ok" in g_explicit.mod_to_file


def test_derive_shared_module_import_climbs_above_package(tmp_path: Path) -> None:
    """Verifies that relative imports climbing above top-level package fall back to absolute path."""
    root = tmp_path / "repo"
    root.mkdir()
    shared_at_root = root / "_common.py"
    pkg_sub = root / "pkg" / "sub"
    pkg_sub.mkdir(parents=True)
    src_mod = pkg_sub / "worker.py"
    src_mod.write_text("x = 1\n", encoding="utf-8")

    # Shared module at repo root
    assert (
        derive_shared_module_import(src_mod, shared_at_root, root, prefer_relative=True)
        == "_common"
    )

    # Source in top-level package and shared module in another top-level package
    other_pkg = root / "other"
    other_pkg.mkdir()
    shared_in_other = other_pkg / "_common.py"
    assert (
        derive_shared_module_import(src_mod, shared_in_other, root, prefer_relative=True)
        == "other._common"
    )

    # Relative file_paths in build_from_repository resolved against repo root
    g_rel = build_module_graph(root, file_paths=[Path("pkg/sub/worker.py")])
    assert "pkg.sub.worker" in g_rel.mod_to_file


def test_resolve_shared_module_file_unsafe_fallback_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that if fallback _common.py resolves outside common_dir, ValueError is raised."""
    root = tmp_path / "app"
    root.mkdir()
    f1 = root / "services" / "srv1.py"
    f2 = root / "services" / "srv2.py"
    f1.parent.mkdir(parents=True)

    outside = tmp_path / "outside.py"
    outside.write_text("", encoding="utf-8")

    orig_resolve = Path.resolve

    def mock_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "_common.py":
            return outside
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", mock_resolve)
    with pytest.raises(
        ValueError, match="Shared module path resolves outside common package directory"
    ):
        resolve_shared_module_file(f1, f2, root, shared_module_name="_common.py")


def test_package_ancestor_initializer_cycle_detected(tmp_path: Path) -> None:
    """Verifies that submodule imports account for package initializer execution cycles."""
    root = tmp_path / "pkg_cycle_repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)

    # pkg/__init__.py imports caller module
    (pkg / "__init__.py").write_text("import caller\n", encoding="utf-8")
    (pkg / "worker.py").write_text("def do_work(): pass\n", encoding="utf-8")
    (root / "caller.py").write_text("def run(): pass\n", encoding="utf-8")

    graph = build_module_graph(root)

    # Submodule should model dependency on its parent package initializer
    assert "pkg" in graph.get_dependencies("pkg.worker")

    # caller -> pkg.worker would execute pkg/__init__.py, which imports caller -> CYCLE!
    cycle = graph.check_cycle_if_added("caller", "pkg.worker")
    assert cycle is not None
    assert cycle[0] == "caller"
    assert "pkg.worker" in cycle
    assert "pkg" in cycle
    assert cycle[-1] == "caller"


def test_depgraph_bfs_neighbor_caching_deterministic(tmp_path: Path) -> None:
    """Verifies that _get_sorted_neighbors caches sorted neighbors and invalidates on mutation."""
    # pylint: disable=protected-access
    graph = ModuleDependencyGraph(tmp_path)
    graph.add_module("a", tmp_path / "a.py")
    graph.add_module("b", tmp_path / "b.py")
    graph.add_module("c", tmp_path / "c.py")

    graph.add_dependency("a", "c")
    graph.add_dependency("a", "b")

    # First call caches sorted neighbors
    neighbors = graph._get_sorted_neighbors("a")
    assert neighbors == ["b", "c"]
    assert "a" in graph._sorted_adjacency

    # Adding a redundant edge does not invalidate cache
    graph.add_dependency("a", "b")
    assert "a" in graph._sorted_adjacency

    # Adding a new edge invalidates cache
    graph.add_dependency("a", "a0")
    assert "a" not in graph._sorted_adjacency
    assert graph._get_sorted_neighbors("a") == ["a0", "b", "c"]


def test_resolve_shared_module_file_rejects_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that if target or fallback is an existing symlink, ValueError is raised."""
    root = tmp_path / "sym_repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    f1 = pkg / "f1.py"
    f2 = pkg / "f2.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("x = 2\n", encoding="utf-8")

    # Mock Path.is_symlink to simulate existing symlink
    orig_is_symlink = Path.is_symlink

    def mock_is_symlink(self: Path) -> bool:
        if self.name in ("_common.py", "custom.py"):
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_is_symlink)

    with pytest.raises(ValueError, match="existing symlink"):
        resolve_shared_module_file(f1, f2, root, shared_module_name="custom.py")

    with pytest.raises(ValueError, match="existing symlink"):
        resolve_shared_module_file(f1, f2, root, shared_module_name="_common.py")


def test_depgraph_pending_descendants_wiring(tmp_path: Path) -> None:
    """Verifies that pending package descendants are wired without quadratic scans."""
    # pylint: disable=protected-access
    repo = tmp_path / "repo"
    repo.mkdir()

    # Case 1: Submodule registered BEFORE ancestor packages
    g1 = ModuleDependencyGraph(repo)
    g1.add_module("pkg.sub.worker", repo / "pkg" / "sub" / "worker.py")
    assert "pkg" in g1._pending_descendants
    assert "pkg.sub" in g1._pending_descendants
    assert g1._pending_descendants["pkg"] == {"pkg.sub.worker"}
    assert g1._pending_descendants["pkg.sub"] == {"pkg.sub.worker"}

    g1.add_module("pkg.sub", repo / "pkg" / "sub" / "__init__.py")
    assert "pkg.sub" not in g1._pending_descendants
    assert "pkg.sub" in g1.adjacency["pkg.sub.worker"]

    g1.add_module("pkg", repo / "pkg" / "__init__.py")
    assert "pkg" not in g1._pending_descendants
    assert "pkg" in g1.adjacency["pkg.sub.worker"]
    assert "pkg" in g1.adjacency["pkg.sub"]
    assert not g1._pending_descendants

    # Case 2: Ancestor packages registered BEFORE submodule
    g2 = ModuleDependencyGraph(repo)
    g2.add_module("pkg", repo / "pkg" / "__init__.py")
    g2.add_module("pkg.sub", repo / "pkg" / "sub" / "__init__.py")
    g2.add_module("pkg.sub.worker", repo / "pkg" / "sub" / "worker.py")
    assert "pkg" in g2.adjacency["pkg.sub"]
    assert "pkg.sub" in g2.adjacency["pkg.sub.worker"]
    assert "pkg" in g2.adjacency["pkg.sub.worker"]
    assert not g2._pending_descendants


def test_derive_shared_module_import_preserves_package_prefix_for_package_root(tmp_path: Path) -> None:
    """Verifies derive_shared_module_import retains top-level package prefix when repo_root is a package."""
    proj = tmp_path / "project"
    pkg = proj / "mypkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    mod = sub / "worker.py"
    mod.write_text("x = 1\n", encoding="utf-8")
    shared_sub = sub / "_common.py"
    shared_pkg = pkg / "_common.py"

    imp1 = derive_shared_module_import(mod, shared_sub, repo_root=pkg, prefer_relative=False)
    assert imp1 == "mypkg.sub._common"

    imp2 = derive_shared_module_import(mod, shared_pkg, repo_root=pkg, prefer_relative=False)
    assert imp2 == "mypkg._common"


def test_resolve_shared_module_file_symlink_fallback_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that existing symlinks at target or fallback shared module path raise ValueError."""
    repo = tmp_path / "repo"
    repo.mkdir()
    f1 = repo / "pkg" / "mod1.py"
    f2 = repo / "pkg" / "mod2.py"
    f1.parent.mkdir()
    f1.write_text("", encoding="utf-8")
    f2.write_text("", encoding="utf-8")

    orig_is_symlink = Path.is_symlink

    # 1. Target itself is a symlink
    def mock_target_symlink(self: Path) -> bool:
        if self.name == "custom.py":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_target_symlink)
    with pytest.raises(ValueError, match="Shared module target path is an existing symlink"):
        resolve_shared_module_file(f1, f2, repo, shared_module_name="custom.py")

    # 2. Target fails containment and fallback _common.py is a symlink
    orig_resolve = Path.resolve

    def mock_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "outside.py":
            return tmp_path / "other_dir" / "outside.py"
        return orig_resolve(self, strict=strict)

    def mock_fallback_symlink(self: Path) -> bool:
        if self.name == "_common.py":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "resolve", mock_resolve)
    monkeypatch.setattr(Path, "is_symlink", mock_fallback_symlink)
    with pytest.raises(ValueError, match="Shared module fallback path is an existing symlink"):
        resolve_shared_module_file(f1, f2, repo, shared_module_name="outside.py")

    # 3. Target fails containment and fallback also resolves outside common package directory
    def mock_resolve_all_outside(self: Path, strict: bool = False) -> Path:
        return tmp_path / "other_dir" / self.name

    monkeypatch.setattr(Path, "resolve", mock_resolve_all_outside)
    monkeypatch.setattr(Path, "is_symlink", lambda self: False)
    with pytest.raises(ValueError, match="Shared module path resolves outside common package directory"):
        resolve_shared_module_file(f1, f2, repo, shared_module_name="outside.py")


def test_resolve_shared_module_file_resolution_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that symlink loops or filesystem errors in resolve_shared_module_file raise ValueError."""
    repo = tmp_path / "repo_err"
    repo.mkdir()
    f1 = repo / "pkg" / "mod1.py"
    f2 = repo / "pkg" / "mod2.py"
    f1.parent.mkdir()
    f1.write_text("", encoding="utf-8")
    f2.write_text("", encoding="utf-8")

    orig_resolve = Path.resolve

    def mock_common_loop(self: Path, strict: bool = False) -> Path:
        if self.name == "pkg":
            raise RuntimeError("Symlink loop detected")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", mock_common_loop)
    with pytest.raises(ValueError, match="Common package directory resolution failed"):
        resolve_shared_module_file(f1, f2, repo)

    def mock_fallback_err(self: Path, strict: bool = False) -> Path:
        if self.name == "_common.py":
            raise OSError("Permission denied")
        if self.name == "custom.py":
            raise OSError("I/O error")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", mock_fallback_err)
    with pytest.raises(ValueError, match="Shared module path resolves outside common package directory"):
        resolve_shared_module_file(f1, f2, repo, shared_module_name="custom.py")


def test_derive_shared_module_import_relative_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies prefer_relative behavior within subpackages and graceful fallback."""
    root = tmp_path / "repo"
    pkg = root / "mypkg"
    sub1 = pkg / "sub1"
    sub2 = pkg / "sub2"
    sub1.mkdir(parents=True)
    sub2.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub1 / "__init__.py").write_text("", encoding="utf-8")
    (sub2 / "__init__.py").write_text("", encoding="utf-8")

    f1 = sub1 / "caller.py"
    shared_same = sub1 / "_common.py"
    shared_sibling = sub2 / "_common.py"
    shared_parent = pkg / "_common.py"
    f1.write_text("", encoding="utf-8")
    shared_same.write_text("", encoding="utf-8")
    shared_sibling.write_text("", encoding="utf-8")
    shared_parent.write_text("", encoding="utf-8")

    # Same directory relative import
    imp_same = derive_shared_module_import(f1, shared_same, root, prefer_relative=True)
    assert imp_same == "._common"

    # Parent directory relative import
    imp_parent = derive_shared_module_import(f1, shared_parent, root, prefer_relative=True)
    assert imp_parent == ".._common"

    # Sibling directory relative import
    imp_sibling = derive_shared_module_import(f1, shared_sibling, root, prefer_relative=True)
    assert imp_sibling == "..sub2._common"

    # Cross-drive / relpath ValueError fallback to absolute
    import os  # pylint: disable=import-outside-toplevel
    def mock_relpath(path: str, start: str = ".") -> str:
        raise ValueError("Cannot compute relative path across drives")

    monkeypatch.setattr(os.path, "relpath", mock_relpath)
    imp_fallback = derive_shared_module_import(f1, shared_same, root, prefer_relative=True)
    assert imp_fallback == "mypkg.sub1._common"


def test_depgraph_detects_cycle_from_try_guarded_import(tmp_path: Path) -> None:
    """Verifies that imports inside top-level try blocks are captured and detect cycles."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "host.py").write_text(
        "try:\n"
        "    import pkg.caller\n"
        "except ImportError:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (pkg / "caller.py").write_text("VALUE = 1\n", encoding="utf-8")

    graph = build_module_graph(root)

    assert "pkg.caller" in graph.get_dependencies("pkg.host")
    cycle = graph.check_cycle_if_added("pkg.caller", "pkg.host")
    assert cycle == ["pkg.caller", "pkg.host", "pkg.caller"]


def test_depgraph_detects_cycle_from_class_body_import(tmp_path: Path) -> None:
    """Verifies that imports inside top-level class bodies are captured as runtime edges."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "host.py").write_text(
        "class Registry:\n"
        "    import pkg.caller\n",
        encoding="utf-8",
    )
    (pkg / "caller.py").write_text("VALUE = 1\n", encoding="utf-8")

    graph = build_module_graph(root)

    assert "pkg.caller" in graph.get_dependencies("pkg.host")
    cycle = graph.check_cycle_if_added("pkg.caller", "pkg.host")
    assert cycle == ["pkg.caller", "pkg.host", "pkg.caller"]


def test_depgraph_conditional_and_type_checking_matrix() -> None:
    """Verifies that _parse_source_imports correctly handles TYPE_CHECKING and runtime conditionals."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _parse_source_imports,
    )

    # 1. TYPE_CHECKING body skipped, orelse included
    src_tc = (
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import type_only\n"
        "else:\n"
        "    import runtime_fallback\n"
    )
    imports_tc = _parse_source_imports(src_tc, "pkg.mod")
    assert "type_only" not in imports_tc
    assert "runtime_fallback" in imports_tc

    # 2. not TYPE_CHECKING body included, orelse skipped
    src_not_tc = (
        "import typing\n"
        "if not typing.TYPE_CHECKING:\n"
        "    import runtime_active\n"
        "else:\n"
        "    import type_ignored\n"
    )
    imports_not_tc = _parse_source_imports(src_not_tc, "pkg.mod")
    assert "runtime_active" in imports_not_tc
    assert "type_ignored" not in imports_not_tc

    # 3. Runtime conditional: both branches conservatively included
    src_cond = (
        "import sys\n"
        "if sys.platform == 'win32':\n"
        "    import win32_backend\n"
        "else:\n"
        "    import unix_backend\n"
    )
    imports_cond = _parse_source_imports(src_cond, "pkg.mod")
    assert "win32_backend" in imports_cond
    assert "unix_backend" in imports_cond

    # 4. Context manager with block
    src_with = (
        "import contextlib\n"
        "with contextlib.suppress(ImportError):\n"
        "    import optional_dep\n"
    )
    imports_with = _parse_source_imports(src_with, "pkg.mod")
    assert "optional_dep" in imports_with


def test_check_cycle_if_imports_added_transactional_isolation(tmp_path: Path) -> None:
    """Verifies that check_cycle_if_imports_added does not mutate the graph."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "a.py").write_text("import pkg.b\n", encoding="utf-8")
    (pkg / "b.py").write_text("x = 1\n", encoding="utf-8")

    graph = build_module_graph(root)
    assert graph.get_dependencies("pkg.b") == {"pkg"}

    # Propose adding import of pkg.a to pkg.b (would create cycle: b -> a -> b)
    cycle = graph.check_cycle_if_imports_added("pkg.b", ["import pkg.a"])
    assert cycle == ["pkg.b", "pkg.a", "pkg.b"]

    # Verify graph is NOT mutated by the check
    assert graph.get_dependencies("pkg.b") == {"pkg"}
    assert graph.check_cycle_if_added("pkg.b", "pkg.a") == ["pkg.b", "pkg.a", "pkg.b"]


def test_check_cycle_if_imports_added_reports_self_import_cycle(tmp_path: Path) -> None:
    """Verifies that transactional import checks reject synthesized self-imports."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    host_file = pkg / "host.py"
    host_file.write_text("class LocalDep:\n    pass\n", encoding="utf-8")

    graph = build_module_graph(root)

    cycle = graph.check_cycle_if_imports_added(
        "pkg.host",
        ["from pkg.host import LocalDep"],
        file_path=host_file,
    )
    assert cycle == ["pkg.host", "pkg.host"]


def test_check_cycle_if_imports_added_detects_self_import(tmp_path: Path) -> None:
    """Verifies that check_cycle_if_imports_added identifies self-imports as cycles."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "service.py").write_text("def run() -> None: pass\n", encoding="utf-8")

    graph = build_module_graph(root)

    # Propose self-import: pkg.service importing pkg.service
    self_cycle = graph.check_cycle_if_imports_added(
        "pkg.service", ["from pkg.service import run"]
    )
    assert self_cycle == ["pkg.service", "pkg.service"]


def test_depgraph_collect_top_level_import_nodes_in_class_def(tmp_path: Path) -> None:
    """Verifies that top-level class body imports are collected, while methods are skipped."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    (pkg / "caller.py").write_text("x = 10\n", encoding="utf-8")
    (pkg / "host.py").write_text(
        "class Registry:\n"
        "    from pkg.caller import x\n"
        "    def method(self) -> None:\n"
        "        import pkg.lazy_ignored\n",
        encoding="utf-8",
    )

    graph = build_module_graph(root)
    assert "pkg.caller" in graph.get_dependencies("pkg.host")
    assert "pkg.lazy_ignored" not in graph.get_dependencies("pkg.host")

    # Propose caller -> host: should detect cycle host -> caller -> host
    cycle = graph.check_cycle_if_added("pkg.caller", "pkg.host")
    assert cycle == ["pkg.caller", "pkg.host", "pkg.caller"]


def test_depgraph_conditional_comparisons_and_loops() -> None:
    """Verifies ast comparison expressions for TYPE_CHECKING and loop traversal."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _parse_source_imports,
    )

    src = (
        "import typing\n"
        "if typing.TYPE_CHECKING is True:\n"
        "    import tc_cmp_skipped\n"
        "else:\n"
        "    import tc_cmp_active\n"
        "if typing.TYPE_CHECKING is False:\n"
        "    import tc_false_active\n"
        "for _ in range(2):\n"
        "    import loop_dep\n"
    )
    imports = _parse_source_imports(src, "pkg.mod")
    assert "tc_cmp_skipped" not in imports
    assert "tc_cmp_active" in imports
    assert "tc_false_active" in imports
    assert "loop_dep" in imports

    # Null bytes do not raise ValueError and return empty set
    assert _parse_source_imports("x = 1\x00\nimport bad", "pkg.mod") == set()


def test_find_project_filesystem_root(tmp_path: Path) -> None:
    """Verifies that _find_project_filesystem_root accurately discovers project boundaries."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _find_project_filesystem_root,
    )

    # 1. Project with .git directory
    git_repo = tmp_path / "git_project"
    git_repo.mkdir()
    (git_repo / ".git").mkdir()
    sub_dir = git_repo / "sub" / "deep"
    sub_dir.mkdir(parents=True)
    assert _find_project_filesystem_root(sub_dir) == git_repo

    # 2. Project with pyproject.toml
    pyproject_repo = tmp_path / "pyproject_project"
    pyproject_repo.mkdir()
    (pyproject_repo / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    pkg_dir = pyproject_repo / "src" / "pkg"
    pkg_dir.mkdir(parents=True)
    assert _find_project_filesystem_root(pkg_dir) == pyproject_repo

    # 3. src layout without markers
    src_repo = tmp_path / "src_layout_project"
    src_repo.mkdir()
    src_pkg = src_repo / "src" / "pkg"
    src_pkg.mkdir(parents=True)
    assert _find_project_filesystem_root(src_pkg) == src_repo

    # 4. Nested package directory without __init__.py inside an ancestor package
    pkg_repo = tmp_path / "pkg_repo"
    pkg_repo.mkdir()
    top_pkg = pkg_repo / "my_pkg"
    top_pkg.mkdir()
    (top_pkg / "__init__.py").write_text("", encoding="utf-8")
    nested_dir = top_pkg / "tools" / "utils"
    nested_dir.mkdir(parents=True)
    assert _find_project_filesystem_root(nested_dir) == pkg_repo

    # 5. Standalone directory without VCS or package context falls back to itself
    plain_dir = tmp_path / "plain_dir"
    plain_dir.mkdir()
    assert _find_project_filesystem_root(plain_dir) == plain_dir


def test_resolve_repo_relative_path_prioritizes_repo_root_over_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that _resolve_repo_relative_path prioritizes repo_root over process CWD."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _resolve_repo_relative_path,
    )

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    (cwd_dir / "target.py").write_text("# cwd version\n", encoding="utf-8")

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo_target = repo_dir / "target.py"
    repo_target.write_text("# repo version\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    resolved = _resolve_repo_relative_path("target.py", repo_dir)
    assert resolved == repo_target
    assert resolved.read_text(encoding="utf-8") == "# repo version\n"


def test_resolve_repo_relative_path_rejects_parent_escape(tmp_path: Path) -> None:
    """Verifies that parent-relative paths cannot escape the provided repo root."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _resolve_repo_relative_path,
    )

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    safe_target = repo_dir / "safe.py"
    safe_target.write_text("# safe\n", encoding="utf-8")

    outside = tmp_path / "outside.py"
    outside.write_text("# outside\n", encoding="utf-8")

    resolved_safe = _resolve_repo_relative_path("pkg/../safe.py", repo_dir)
    assert resolved_safe == safe_target

    missing = _resolve_repo_relative_path("missing.py", repo_dir)
    assert missing == repo_dir / "missing.py"
    assert not missing.exists()

    escaped = _resolve_repo_relative_path("../outside.py", repo_dir)
    assert escaped != outside
    assert not escaped.exists()
    assert escaped.is_absolute()
    assert escaped.is_relative_to(repo_dir)

    escaped_abs = _resolve_repo_relative_path(outside, repo_dir)
    assert escaped_abs != outside
    assert not escaped_abs.exists()
    assert escaped_abs.is_absolute()
    assert escaped_abs.is_relative_to(repo_dir)


def test_find_enclosing_package_root_nested_subdirectory_without_init(tmp_path: Path) -> None:
    """Verifies that nested package directories without __init__.py discover the enclosing import root."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _find_enclosing_package_root,
        derive_module_import_path,
    )

    repo_root = tmp_path / "project"
    pkg = repo_root / "my_pkg"
    tools = pkg / "tools"
    tools.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_file = tools / "runner.py"
    mod_file.write_text("x = 1\n", encoding="utf-8")

    # tools has no __init__.py, but enclosing package is my_pkg with import root repo_root
    import_root = _find_enclosing_package_root(tools)
    assert import_root == repo_root
    assert derive_module_import_path(mod_file, import_root) == "my_pkg.tools.runner"


def test_find_enclosing_package_root_non_src_container(tmp_path: Path) -> None:
    """Verifies that custom non-src containers like lib/ derive the correct import root."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _find_enclosing_package_root,
        derive_module_import_path,
    )

    project_root = tmp_path / "project"
    lib_dir = project_root / "lib"
    pkg = lib_dir / "custom_lib"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_file = pkg / "core.py"
    mod_file.write_text("y = 2\n", encoding="utf-8")

    import_root = _find_enclosing_package_root(pkg)
    assert import_root == lib_dir
    assert derive_module_import_path(mod_file, import_root) == "custom_lib.core"


def test_build_from_repository_rejects_symlinked_files(tmp_path: Path) -> None:
    """Verifies that build_from_repository skips symlinks pointing inside or outside the root."""
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    internal_file = repo / "internal.py"
    internal_file.write_text("import sys\n", encoding="utf-8")

    outside_file = outside / "external.py"
    outside_file.write_text("import os\n", encoding="utf-8")

    link_to_outside = repo / "sym_outside.py"
    link_to_inside = repo / "sym_inside.py"
    dir_link = repo / "sym_dir"

    try:
        link_to_outside.symlink_to(outside_file)
        link_to_inside.symlink_to(internal_file)
        dir_link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Filesystem symlinks not supported in this environment")

    # 1. Walk-based graph construction
    graph_walk = build_module_graph(repo)
    assert "internal" in graph_walk.mod_to_file
    assert "sym_outside" not in graph_walk.mod_to_file
    assert "sym_inside" not in graph_walk.mod_to_file
    assert "sym_dir.external" not in graph_walk.mod_to_file
    assert "external" not in graph_walk.mod_to_file

    # 2. Explicit file_paths graph construction
    graph_explicit = build_module_graph(
        repo,
        file_paths=[internal_file, link_to_outside, link_to_inside, outside_file],
    )
    assert "internal" in graph_explicit.mod_to_file
    assert "sym_outside" not in graph_explicit.mod_to_file
    assert "sym_inside" not in graph_explicit.mod_to_file
    assert "external" not in graph_explicit.mod_to_file


def test_build_from_repository_rejects_symlinked_files_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies symlink rejection in build_from_repository via mocked is_symlink."""
    repo = tmp_path / "mock_repo"
    repo.mkdir()

    internal = repo / "worker.py"
    internal.write_text("import math\n", encoding="utf-8")

    fake_symlink = repo / "fake_symlink.py"
    fake_symlink.write_text("import evil\n", encoding="utf-8")

    orig_is_symlink = Path.is_symlink

    def mock_is_symlink(self: Path) -> bool:
        if self.name == "fake_symlink.py":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_is_symlink)

    # 1. Walk rejects fake_symlink.py
    g_walk = build_module_graph(repo)
    assert "worker" in g_walk.mod_to_file
    assert "fake_symlink" not in g_walk.mod_to_file

    # 2. Explicit list rejects fake_symlink.py
    g_exp = build_module_graph(repo, file_paths=[internal, fake_symlink])
    assert "worker" in g_exp.mod_to_file
    assert "fake_symlink" not in g_exp.mod_to_file


def test_resolve_shared_module_file_directory_collision(tmp_path: Path) -> None:
    """Verifies handling when shared module targets or fallbacks collide with directories."""
    root = tmp_path / "dir_repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    f1 = pkg / "f1.py"
    f2 = pkg / "f2.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("x = 2\n", encoding="utf-8")

    # 1. Target directory custom.py exists, fallback _common.py does not -> falls back to _common.py
    custom_dir = pkg / "custom.py"
    custom_dir.mkdir()
    res = resolve_shared_module_file(f1, f2, root, shared_module_name="custom.py")
    assert res == pkg / "_common.py"

    # 2. Both target custom.py and fallback _common.py exist as directories -> raises ValueError
    common_dir = pkg / "_common.py"
    common_dir.mkdir()
    with pytest.raises(ValueError, match="existing directory"):
        resolve_shared_module_file(f1, f2, root, shared_module_name="custom.py")

    # 3. Target _common.py requested directly when it is a directory -> raises ValueError
    with pytest.raises(ValueError, match="existing directory"):
        resolve_shared_module_file(f1, f2, root, shared_module_name="_common.py")


def test_resolve_repo_relative_path_catches_resolution_errors_and_symlink_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that symlink loops and resolution errors return the rejected sentinel."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _rejected_outside_root_path,
        _resolve_repo_relative_path,
    )

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    sentinel = _rejected_outside_root_path(repo_dir)

    # 1. Mock Path.resolve to raise RuntimeError ("Symlink loop")
    orig_resolve = Path.resolve

    def mock_resolve_loop(self: Path, *args: Any, **kwargs: Any) -> Path:
        if "loop" in self.name:
            raise RuntimeError("Symlink loop detected")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", mock_resolve_loop)
    res_loop = _resolve_repo_relative_path("loop.py", repo_dir)
    assert res_loop == sentinel

    # 2. Mock Path.resolve to raise OSError (Filesystem error)
    def mock_resolve_oserror(self: Path, *args: Any, **kwargs: Any) -> Path:
        if "bad_fs" in self.name:
            raise OSError("Filesystem I/O error")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", mock_resolve_oserror)
    res_err = _resolve_repo_relative_path("bad_fs.py", repo_dir)
    assert res_err == sentinel

    # 3. Direct symlink in candidate path returns sentinel
    orig_is_symlink = Path.is_symlink

    def mock_is_symlink(self: Path) -> bool:
        if self.name == "link.py":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_is_symlink)
    res_sym = _resolve_repo_relative_path("link.py", repo_dir)
    assert res_sym == sentinel


def test_has_symlink_component_relative_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that _has_symlink_component detects symlinks in relative directory components."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _has_symlink_component,
    )

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()

    orig_is_symlink = Path.is_symlink

    def mock_is_symlink(self: Path) -> bool:
        if self.name == "sym_dir":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_is_symlink)
    rel_path = Path("sym_dir") / "worker.py"
    assert _has_symlink_component(rel_path, repo_dir) is True


def test_is_within_root_catches_resolution_exceptions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies that _is_within_root catches OSError and RuntimeError without raising."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _is_within_root,
    )

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    f = repo_dir / "test.py"

    orig_resolve = Path.resolve

    def mock_resolve_runtime(self: Path, *args: Any, **kwargs: Any) -> Path:
        if self.name == "test.py":
            raise RuntimeError("Symlink loop detected")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", mock_resolve_runtime)
    assert _is_within_root(f, repo_dir) is False

    def mock_resolve_oserror(self: Path, *args: Any, **kwargs: Any) -> Path:
        if self.name == "test.py":
            raise OSError("Permission denied")
        return orig_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", mock_resolve_oserror)
    assert _is_within_root(f, repo_dir) is False


def test_find_nearest_common_package_sentinel_fallback(tmp_path: Path) -> None:
    """Verifies that find_nearest_common_package returns repo_root when candidates resolve to sentinel."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    res = find_nearest_common_package("../outside1.py", "../outside2.py", repo_dir)
    assert res == repo_dir.resolve()


def test_resolve_relative_import_path_boundary() -> None:
    """Verifies that _resolve_relative_import_path falls back safely when climbing beyond package root."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _resolve_relative_import_path,
    )

    # In pkg.mod (pkg_parts = ['pkg'], length 1), level 2 (from .. import foo) falls back to module_name
    assert _resolve_relative_import_path("pkg.mod", 2, "foo", is_package=False) == "foo"
    # When module_name is None, returns empty string
    assert _resolve_relative_import_path("pkg.mod", 2, None, is_package=False) == ""

    # In pkg.sub.mod (pkg_parts = ['pkg', 'sub'], length 2):
    # level 2 climbs to pkg -> 'pkg.foo'
    assert _resolve_relative_import_path("pkg.sub.mod", 2, "foo", is_package=False) == "pkg.foo"
    # level 3 climbs beyond pkg -> falls back to module_name
    assert _resolve_relative_import_path("pkg.sub.mod", 3, "foo", is_package=False) == "foo"


def test_extract_guarded_compare_target_yoda_comparison() -> None:
    """Verifies that _is_type_checking_guard detects Yoda boolean comparisons."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _is_type_checking_guard,
    )

    expr1 = ast.parse("True is TYPE_CHECKING").body[0].value  # type: ignore[attr-defined]
    assert _is_type_checking_guard(expr1) is True

    expr2 = ast.parse("False == TYPE_CHECKING").body[0].value  # type: ignore[attr-defined]
    assert _is_type_checking_guard(expr2) is False

    expr3 = ast.parse("False != TYPE_CHECKING").body[0].value  # type: ignore[attr-defined]
    assert _is_type_checking_guard(expr3) is True


def test_ancestor_package_importing_submodule_not_flagged_as_cycle(tmp_path: Path) -> None:
    """Verifies that an ancestor package importing its submodule is not flagged as a cycle due to implicit ancestor edge."""
    root = tmp_path / "repo"
    pkg = root / "mypkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "worker.py").write_text("", encoding="utf-8")
    (pkg / "_common.py").write_text("", encoding="utf-8")

    graph = build_module_graph(root)
    # Check that mypkg importing mypkg._common or mypkg.worker is permitted
    assert graph.check_cycle_if_added("mypkg", "mypkg._common") is None
    assert graph.check_cycle_if_added("mypkg", "mypkg.worker") is None


def test_ancestor_package_importing_submodule_with_explicit_import_flagged_as_cycle(tmp_path: Path) -> None:
    """Verifies that if a submodule explicitly imports its ancestor package, adding an ancestor import creates a cycle."""
    root = tmp_path / "repo"
    pkg = root / "mypkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "worker.py").write_text("import mypkg\n", encoding="utf-8")

    graph = build_module_graph(root)
    # worker explicitly imports mypkg
    cycle = graph.check_cycle_if_added("mypkg", "mypkg.worker")
    assert cycle == ["mypkg", "mypkg.worker", "mypkg"]


def test_ancestor_package_importing_nested_submodule_not_flagged_as_cycle(tmp_path: Path) -> None:
    """Verifies that an ancestor package importing a nested submodule is not flagged as a cycle."""
    root = tmp_path / "repo"
    pkg = root / "mypkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("", encoding="utf-8")
    (sub / "worker.py").write_text("", encoding="utf-8")

    graph = build_module_graph(root)
    assert graph.check_cycle_if_added("mypkg", "mypkg.sub.worker") is None


def test_ancestor_package_importing_nested_submodule_with_explicit_import_flagged_as_cycle(tmp_path: Path) -> None:
    """Verifies that if an intermediate subpackage explicitly imports the ancestor package, a cycle is detected."""
    root = tmp_path / "repo"
    pkg = root / "mypkg"
    sub = pkg / "sub"
    sub.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (sub / "__init__.py").write_text("import mypkg\n", encoding="utf-8")
    (sub / "worker.py").write_text("", encoding="utf-8")

    graph = build_module_graph(root)
    cycle = graph.check_cycle_if_added("mypkg", "mypkg.sub.worker")
    assert cycle == ["mypkg", "mypkg.sub.worker", "mypkg.sub", "mypkg"]


def test_explicit_dependency_before_parent_module_not_reclassified_as_ancestor(
    tmp_path: Path,
) -> None:
    """Verifies that an explicit edge added before the submodule or parent module is not reclassified."""
    # pylint: disable=protected-access
    root = tmp_path / "repo"
    root.mkdir()

    # Case 1: Parent registered, explicit dependency added, then submodule registered
    g1 = ModuleDependencyGraph(root)
    g1.add_module("core_pkg", root / "core_pkg" / "__init__.py")
    g1.add_dependency("core_pkg.helper", "core_pkg")
    assert ("core_pkg.helper", "core_pkg") not in g1._ancestor_edges

    g1.add_module("core_pkg.helper", root / "core_pkg" / "helper.py")
    assert ("core_pkg.helper", "core_pkg") not in g1._ancestor_edges
    cycle1 = g1.check_cycle_if_added("core_pkg", "core_pkg.helper")
    assert cycle1 == ["core_pkg", "core_pkg.helper", "core_pkg"]

    # Case 2: Submodule registered first (pending descendant), explicit dependency added, then parent registered
    g2 = ModuleDependencyGraph(root)
    g2.add_module("core_pkg.helper", root / "core_pkg" / "helper.py")
    assert "core_pkg" in g2._pending_descendants
    g2.add_dependency("core_pkg.helper", "core_pkg")
    assert ("core_pkg.helper", "core_pkg") not in g2._ancestor_edges

    g2.add_module("core_pkg", root / "core_pkg" / "__init__.py")
    assert ("core_pkg.helper", "core_pkg") not in g2._ancestor_edges
    cycle2 = g2.check_cycle_if_added("core_pkg", "core_pkg.helper")
    assert cycle2 == ["core_pkg", "core_pkg.helper", "core_pkg"]


def test_build_module_graph_subdirectory_and_project_boundary(tmp_path: Path) -> None:
    """Verifies graph builds from project boundary while preserving separate import namespace and aliases."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = workspace / "outside.py"
    outside.write_text("import sys\n", encoding="utf-8")

    project = workspace / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = 'test'\n", encoding="utf-8")

    tools = project / "tools"
    tools.mkdir()
    script = tools / "script.py"
    script.write_text("import pkg.service\n", encoding="utf-8")

    pkg = project / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    service = pkg / "service.py"
    service.write_text("import tools.script\n", encoding="utf-8")

    # Build graph with repo_root=project (project boundary) and import_root=tools (subdirectory namespace)
    graph = build_module_graph(project, import_root=tools)

    # 1. External workspace file is NOT included
    assert "outside" not in graph.mod_to_file

    # 2. Both tools.script (alias) and script (local namespace) resolve to script.py
    assert graph.canonicalize_module_name("tools.script") == "script"
    assert "script" in graph.mod_to_file
    assert "tools.script" in graph.mod_to_file
    assert graph.mod_to_file["script"] == script.resolve()

    # 3. Project-level package is discovered and included
    assert "pkg.service" in graph.mod_to_file
    assert graph.mod_to_file["pkg.service"] == service.resolve()

    # 4. Dependency edges are established across the project boundary
    assert "pkg.service" in graph.get_dependencies("script")
    assert "script" in graph.get_dependencies("pkg.service")

    # 5. Cycle between script and pkg.service is detected in both directions
    cycle_forward = graph.check_cycle_if_added("script", "pkg.service")
    assert cycle_forward == ["script", "pkg.service", "script"]

    cycle_backward = graph.check_cycle_if_added("pkg.service", "script")
    assert cycle_backward == ["pkg.service", "script", "pkg.service"]


def test_has_symlink_component_rejects_symlink_root_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies that an absolute path whose parent is a symlink alias to root is rejected."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _has_symlink_component,
        _is_safe_repo_python_path,
    )

    repo = tmp_path / "target_repo"
    repo.mkdir()
    real_file = repo / "mod.py"
    real_file.write_text("x = 1\n", encoding="utf-8")

    alias = tmp_path / "repo_alias"
    file_via_alias = alias / "mod.py"

    orig_is_symlink = Path.is_symlink

    def mock_alias_symlink(self: Path) -> bool:
        if self == alias or self.resolve() == alias.resolve():
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_alias_symlink)

    # _has_symlink_component must detect that alias is a symlink
    assert _has_symlink_component(file_via_alias, root=repo)

    # _is_safe_repo_python_path must reject the path
    res_path, is_rejected = _is_safe_repo_python_path(file_via_alias, root=repo)
    assert is_rejected
    assert res_path is None


def test_check_cycle_if_added_detects_sibling_submodule_cycle_through_package(tmp_path: Path) -> None:
    """Verifies sibling submodule ancestor edges are not ignored when checking pkg -> pkg._common."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "sub.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "_common.py").write_text("import other\n", encoding="utf-8")
    (root / "other.py").write_text("import pkg.sub\n", encoding="utf-8")

    graph = build_module_graph(root)
    cycle = graph.check_cycle_if_added("pkg", "pkg._common")
    assert cycle is not None
    assert "pkg._common" in cycle
    assert "other" in cycle
    assert "pkg.sub" in cycle


def test_has_symlink_component_ignores_symlink_ancestors_above_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies symlinked directories above repo_root (such as /var -> /private/var) are permitted."""
    from pydoppelgangerhunt.fixer.depgraph import (  # pylint: disable=import-outside-toplevel
        _has_symlink_component,
    )

    repo = tmp_path / "repo"
    sub = repo / "pkg"
    sub.mkdir(parents=True)
    mod = sub / "worker.py"
    mod.write_text("x = 1\n", encoding="utf-8")

    orig_is_symlink = Path.is_symlink

    def mock_above_root_symlink(self: Path) -> bool:
        if self == tmp_path or self == tmp_path.resolve():
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", mock_above_root_symlink)
    assert _has_symlink_component(mod, root=repo) is False


def test_build_module_graph_retains_import_root_init_and_preserves_normcase_keys(
    tmp_path: Path,
) -> None:
    """Verifies build_module_graph registers import_root/__init__.py via alias_name and uses os.path.normcase."""
    import os

    root = tmp_path / "repo"
    imp_root = root / "pkgroot"
    imp_root.mkdir(parents=True)
    init_file = imp_root / "__init__.py"
    init_file.write_text("from . import sub\n", encoding="utf-8")
    sub_file = imp_root / "SubMod.py"
    sub_file.write_text("x = 1\n", encoding="utf-8")

    graph = build_module_graph(root, import_root=imp_root)
    assert "pkgroot" in graph.mod_to_file
    expected_key = os.path.normcase(str(sub_file.resolve())).replace("\\", "/")
    assert expected_key in graph.file_to_mod


def test_sibling_common_extraction_and_relative_submodule_import_avoid_false_cycles(
    tmp_path: Path,
) -> None:
    """Verifies sibling _common extraction and `from . import sub` avoid false cycles while keeping real cycles."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .mod_a import compute_a\n", encoding="utf-8")
    (pkg / "mod_a.py").write_text("from . import sub\ndef compute_a(x): return x + 1\n", encoding="utf-8")
    (pkg / "sub.py").write_text("X = 1\n", encoding="utf-8")
    (root / "outside.py").write_text("VAL = 1\n", encoding="utf-8")

    graph = build_module_graph(root)
    graph.add_module("pkg._common", pkg / "_common.py")
    assert graph.check_cycle_if_added("pkg.mod_a", "pkg._common") is None
    assert (
        graph.check_cycle_if_imports_added(
            "pkg", ["from . import sub"], file_path=pkg / "__init__.py", is_package=True
        )
        is None
    )
    assert (
        graph.check_cycle_if_imports_added(
            "pkg", ["from . import *"], file_path=pkg / "__init__.py", is_package=True
        )
        is not None
    )
    assert graph.check_cycle_if_added("pkg", "pkg.sub") is None

    # Negative control: explicit import of pkg inside pkg._common IS a real cycle
    graph.add_dependency("pkg._common", "pkg")
    assert graph.check_cycle_if_added("pkg.mod_a", "pkg._common") is not None


def test_sibling_common_importing_sibling_submodule_avoids_false_cycle(
    tmp_path: Path,
) -> None:
    """Verifies pkg.mod_a -> pkg._common -> pkg.sub does not false-cycle while external detours still do."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .mod_a import compute_a\n", encoding="utf-8")
    (pkg / "mod_a.py").write_text("def compute_a(x): return x + 1\n", encoding="utf-8")
    (pkg / "sub.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "_common.py").write_text(
        "from . import sub\ndef shared(x): return x + sub.X\n",
        encoding="utf-8",
    )

    graph = build_module_graph(root)
    assert graph.check_cycle_if_added("pkg.mod_a", "pkg._common") is None

    (pkg / "__init__.py").write_text("", encoding="utf-8")
    graph_init = build_module_graph(root)
    assert graph_init.check_cycle_if_added("pkg", "pkg._common") is None

    # Negative control: detouring outside pkg before re-entering pkg.sub IS a real cycle
    (pkg / "_common.py").write_text("import ext\n", encoding="utf-8")
    (root / "ext.py").write_text("import pkg.sub\n", encoding="utf-8")
    graph_cycle = build_module_graph(root)
    assert graph_cycle.check_cycle_if_added("pkg", "pkg._common") is not None


@pytest.mark.parametrize(
    ("init_export_stmt", "expect_cycle"),
    [
        ("from .sub import sub\n", True),
        ("def sub(x):\n    return x * 10\n", True),
        ("sub = lambda x: x * 10\n", True),
        ("sub: int = 1\n", True),
        ("from . import other as sub\n", True),
        ("import pkg.other as sub\n", True),
        ("import sub\n", True),
        ("from .other import *\n", True),
        ("def __getattr__(name):\n    return name\n", True),
        ("__getattr__ = lambda name: name\n", True),
        ("__getattr__, __dir__ = (lambda name: name), (lambda: [])\n", True),
        ("from .other import VAL as __getattr__\n", True),
        ("if (__getattr__ := (lambda name: name)):\n    pass\n", True),
        ("globals()['sub'] = 1\n", True),
        ("locals()['sub'] = 1\n", True),
        ("vars()['sub'] = 1\n", True),
        ("setattr(object(), 'sub', 1)\n", True),
        ("exec('sub = 1')\n", True),
        ("import builtins\nbuiltins.globals()['sub'] = 1\n", True),
        ("for globals()['sub'] in [1]:\n    pass\n", True),
        ("d = {}\nfor d[(sub := 'k')] in [1]:\n    pass\n", True),
        ("with cm() as globals()['sub']:\n    pass\n", True),
        ("d = {}\nwith cm() as d[(sub := 'k')]:\n    pass\n", True),
        ("from . import sub\n", False),
        ("from . import sub as sub\n", False),
        ("from pkg import sub\n", False),
        ("import pkg.sub\n", False),
        ("import pkg.sub as sub\n", False),
        ("sub: int\n", False),
        ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from .sub import sub\n", False),
        ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    sub = 1\n", False),
        (
            "from typing import TYPE_CHECKING\nif not TYPE_CHECKING:\n    pass\nelse:\n    def __getattr__(name):\n        return name\n",
            False,
        ),
    ],
)
def test_package_initializer_exported_attribute_shadowing_submodule_cycle_detection(
    tmp_path: Path, init_export_stmt: str, expect_cycle: bool
) -> None:
    """Retains explicit pkg initializer edges when __init__.py binds/re-exports a submodule name."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        f"from .a import run_a\n{init_export_stmt}",
        encoding="utf-8",
    )
    (pkg / "sub.py").write_text("def sub(x):\n    return x * 10\n", encoding="utf-8")
    (pkg / "other.py").write_text("VAL = 1\n", encoding="utf-8")
    (pkg / "a.py").write_text("def run_a(x):\n    return x + 1\n", encoding="utf-8")
    # Capitalized filename sorts before __init__.py to verify pass ordering independence.
    (pkg / "Alpha.py").write_text("from pkg import sub\n", encoding="utf-8")
    (pkg / "rel.py").write_text("from . import sub\n", encoding="utf-8")
    (pkg / "aliased.py").write_text("import pkg.sub as s\n", encoding="utf-8")
    (pkg / "direct.py").write_text("from pkg.sub import sub\n", encoding="utf-8")

    graph = build_module_graph(root)
    assert (graph.check_cycle_if_added("pkg.a", "pkg.Alpha") is not None) is expect_cycle
    assert (graph.check_cycle_if_added("pkg.a", "pkg.rel") is not None) is expect_cycle
    assert (graph.check_cycle_if_added("pkg.a", "pkg.aliased") is not None) is expect_cycle
    assert graph.check_cycle_if_added("pkg.a", "pkg.direct") is None
    assert graph.check_cycle_if_imports_added(
        "pkg", ["from . import sub"], file_path=pkg / "__init__.py", is_package=True
    ) is None

    graph.add_module("pkg._common", pkg / "_common.py")
    graph.add_dependency("pkg.a", "pkg._common")
    common_cycle = graph.check_cycle_if_imports_added(
        "pkg._common", ["from pkg import sub"], file_path=pkg / "_common.py"
    )
    assert (common_cycle is not None) is expect_cycle


def test_incremental_package_export_registration_promotes_pending_sibling_edges(
    tmp_path: Path,
) -> None:
    """Retroactively promotes wired sibling attribute imports and flags tentative __init__.py shadowing cycles."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .a import run_a\n", encoding="utf-8")
    (pkg / "sub.py").write_text("def sub(x):\n    return x * 10\n", encoding="utf-8")
    (pkg / "a.py").write_text("def run_a(x):\n    return x + 1\n", encoding="utf-8")
    (pkg / "b.py").write_text("from pkg import sub\n", encoding="utf-8")

    graph = build_module_graph(root)
    assert graph.check_cycle_if_added("pkg.a", "pkg.b") is None

    # Copy isolation: mutating a copy does not promote edges in the original graph.
    copied = graph.copy()
    copied.register_package_exports("pkg", "from pkg.sub import sub\n")
    assert copied.check_cycle_if_added("pkg.a", "pkg.b") is not None
    assert graph.check_cycle_if_added("pkg.a", "pkg.b") is None

    # Dynamic marking also promotes previously wired pending edges.
    dyn_copy = graph.copy()
    dyn_copy.mark_package_dynamic_exports("pkg")
    assert dyn_copy.check_cycle_if_added("pkg.a", "pkg.b") is not None

    # Tentative check_cycle_if_imports_added on __init__.py detects newly shadowed cycles
    # without rejecting plain submodule re-exports.
    graph.add_dependency("pkg.a", "pkg.b")
    assert (
        graph.check_cycle_if_imports_added(
            "pkg", ["from . import sub"], file_path=pkg / "__init__.py", is_package=True
        )
        is None
    )
    tentative_cycle = graph.check_cycle_if_imports_added(
        "pkg", ["from pkg.sub import sub"], file_path=pkg / "__init__.py", is_package=True
    )
    assert tentative_cycle == ["pkg", "pkg.a", "pkg.b", "pkg"]


@pytest.mark.parametrize(
    ("init_stmt", "expect_pkg_cycle"),
    [
        ("import pkg.sub\n", True),
        ("import pkg\n", True),
        ("import pkg.pkg as pkg\n", False),
    ],
)
def test_unaliased_import_shadows_same_name_submodule_without_flagging_other_submodules(
    tmp_path: Path, init_stmt: str, expect_pkg_cycle: bool
) -> None:
    """Unaliased import binds the top-level package name, shadowing pkg/pkg.py but not pkg/sub.py."""
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(f"from .a import run_a\n{init_stmt}", encoding="utf-8")
    (pkg / "pkg.py").write_text("VAL = 1\n", encoding="utf-8")
    (pkg / "sub.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "a.py").write_text("def run_a():\n    return 1\n", encoding="utf-8")
    (pkg / "uses_pkg.py").write_text("from pkg import pkg as p\n", encoding="utf-8")
    (pkg / "uses_sub.py").write_text("from pkg import sub\n", encoding="utf-8")

    graph = build_module_graph(root)
    assert (graph.check_cycle_if_added("pkg.a", "pkg.uses_pkg") is not None) is expect_pkg_cycle
    assert graph.check_cycle_if_added("pkg.a", "pkg.uses_sub") is None


def test_package_export_alias_resolution_known_modules_and_empty_attr(
    tmp_path: Path,
) -> None:
    """Honors reverse aliases, alias migration, known_modules filtering, and empty attr names."""
    root = tmp_path / "repo"
    pkg = root / "tools" / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("from .a import run_a\n", encoding="utf-8")
    (pkg / "sub.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / "a.py").write_text("def run_a():\n    return 1\n", encoding="utf-8")

    graph = build_module_graph(root, import_root=root / "tools")
    graph.register_package_exports("pkg", "from tools.pkg import sub\n")
    assert graph.package_exports_attribute("pkg", "sub") is False

    # Alias context enables relative import resolution in check_cycle_if_imports_added.
    imp_root = tmp_path / "alt" / "pkgroot"
    imp_root.mkdir(parents=True)
    (imp_root / "__init__.py").write_text(
        "from .a import run_a\nfrom .sub import sub\n", encoding="utf-8"
    )
    (imp_root / "sub.py").write_text("def sub(x):\n    return x\n", encoding="utf-8")
    (imp_root / "a.py").write_text("from . import b\ndef run_a():\n    return 1\n", encoding="utf-8")
    (imp_root / "b.py").write_text("Y = 1\n", encoding="utf-8")
    alias_graph = build_module_graph(tmp_path / "alt", import_root=imp_root)
    assert (
        alias_graph.check_cycle_if_imports_added(
            "pkgroot.b", ["from . import sub"], file_path=imp_root / "b.py"
        )
        is not None
    )

    # add_alias migrates pre-registered exports; known_modules and empty attr are honored.
    manual = ModuleDependencyGraph(tmp_path)
    manual.add_module("pkg", tmp_path / "pkg" / "__init__.py")
    manual.add_module("ext", tmp_path / "ext.py")
    manual.register_package_exports("outer.pkg", "def sub():\n    pass\n")
    manual.add_alias("outer.pkg", "pkg")
    assert manual.package_exports_attribute("pkg", "sub") is True
    manual.add_source_imports("ext", "from pkg import sub\n", known_modules={"pkg.other"})
    assert "pkg" not in manual.get_dependencies("ext")
    manual.mark_package_dynamic_exports("pkg")
    assert manual.package_exports_attribute("pkg", "") is False


@pytest.mark.parametrize(
    ("init_export_stmt", "expect_skip"),
    [
        ("from .sub import sub\n", True),
        ("from . import sub\n", False),
    ],
)
def test_host_module_patch_guards_shadowed_init_attribute_cycle(
    tmp_path: Path, init_export_stmt: str, expect_skip: bool
) -> None:
    """Skips host_module extraction on shadowed __init__.py cycles while permitting plain submodule imports."""
    from pydoppelgangerhunt.fixer import generate_refactoring_patch  # pylint: disable=import-outside-toplevel

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        f"from .a import run_a\n{init_export_stmt}", encoding="utf-8"
    )
    (pkg / "sub.py").write_text("def sub(x):\n    return x * 10\n", encoding="utf-8")
    (pkg / "a.py").write_text(
        "def run_a(x):\n    a = x + 1\n    b = a * 2\n    return b\n",
        encoding="utf-8",
    )
    (pkg / "b.py").write_text(
        "from pkg import sub\n"
        "def run_b(x):\n    a = x + 1\n    b = a * 2\n    return b\n"
        "def call_sub(x):\n    return sub(x)\n",
        encoding="utf-8",
    )
    u_b = {"file": "pkg/b.py", "name": "run_b", "kind": "function", "start": 2, "end": 5}
    u_a = {"file": "pkg/a.py", "name": "run_a", "kind": "function", "start": 1, "end": 4}
    patch = generate_refactoring_patch(
        [(1.0, u_b, u_a)],
        repo_root=str(tmp_path),
        cross_file_strategy="host_module",
        replace_clones=True,
    )
    if expect_skip:
        assert "from pkg.b import" not in patch
        assert "Circular import" in patch
    else:
        assert "from pkg.b import" in patch
        assert "Circular import" not in patch


@pytest.mark.parametrize(
    "raw_init_bytes",
    [
        b"def broken(:\n",
        b"\xff\xfe\x80\x81",
        b"# -*- coding: unknown-nonexistent-codec -*-\nX = 1\n",
    ],
)
def test_unreadable_or_unparseable_package_init_fails_closed_as_dynamic_exports(
    tmp_path: Path, raw_init_bytes: bytes
) -> None:
    """Marks package __init__.py as dynamic when decoding or AST parsing fails."""
    root = tmp_path / "broken_repo"
    bpkg = root / "bpkg"
    bpkg.mkdir(parents=True)
    (bpkg / "__init__.py").write_bytes(raw_init_bytes)
    (bpkg / "sub.py").write_text("X = 1\n", encoding="utf-8")
    bgraph = build_module_graph(root)
    assert bgraph.package_exports_attribute("bpkg", "sub") is True
