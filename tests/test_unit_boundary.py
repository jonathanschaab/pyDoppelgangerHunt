"""Unit tests for single-boundary UnitSchema normalization."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, Dict

import pytest

from pydoppelgangerhunt import (
    NormalizedCoordinates,
    NormalizedSourceBuffer,
    NormalizedUnit,
    SourceLinesOrigin,
    normalize_unit_boundary,
    resolve_unit_source_buffer,
)


class _CustomPathLike:
    """Minimal os.PathLike implementation whose __str__ differs from __fspath__."""

    def __init__(self, target: str) -> None:
        self._target = target

    def __fspath__(self) -> str:
        return self._target

    def __str__(self) -> str:
        return "<opaque-path-repr>"


@pytest.mark.parametrize(
    ("unit_payload", "caller_strictness", "default_strictness", "expected_mode"),
    [
        pytest.param({}, None, "strict", "strict", id="unset_defaults_to_strict"),
        pytest.param({}, None, "pedantic", "pedantic", id="unset_defaults_to_pedantic"),
        pytest.param(
            {"closure_strictness": "lenient"},
            None,
            "pedantic",
            "lenient",
            id="unit_strictness_overrides_default",
        ),
        pytest.param(
            {"closure_strictness": "lenient"},
            "pedantic",
            "strict",
            "pedantic",
            id="caller_strictness_overrides_unit",
        ),
    ],
)
def test_normalize_unit_boundary_resolves_coords_pathlike_anchor_and_policy(
    unit_payload: Dict[str, Any],
    caller_strictness: str | None,
    default_strictness: str,
    expected_mode: str,
) -> None:
    """Verifies normalize_unit_boundary normalizes PathLike, aliases, anchors, and policy once."""
    unit: Dict[str, Any] = {
        "file": _CustomPathLike("notebooks/demo.ipynb#cell_3"),
        "name": "cell_fn",
        "type": "compound_block",
        "lineno": 10,
        "end_lineno": 20,
        "col_offset": 4,
        "end_col_offset": 18,
        "source_lines_is_sliced": True,
        "source_lines_is_col_sliced": False,
        "allow_snippet_only": True,
        **unit_payload,
    }
    norm = normalize_unit_boundary(
        unit,
        closure_strictness=caller_strictness,
        default_strictness=default_strictness,
    )
    assert isinstance(norm, NormalizedUnit)
    assert norm.file_path == "notebooks/demo.ipynb#cell_3"
    assert norm.notebook_anchor == ("notebooks/demo.ipynb", 2)
    assert norm.name == "cell_fn"
    assert norm.kind == "compound_block"
    assert norm.coords == NormalizedCoordinates(start=10, end=20, start_col=4, end_col=18)
    assert norm.policy.mode == expected_mode
    assert norm.source_lines_is_sliced is True
    assert norm.source_lines_is_col_sliced is False
    assert norm.allow_snippet_only is True
    with pytest.raises(FrozenInstanceError):
        norm.name = "mutated"  # type: ignore[misc]


def test_normalize_unit_boundary_handles_non_numeric_coords_and_non_bool_slice_flags() -> None:
    """Verifies non-numeric coordinates and non-bool slice flags degrade safely to None."""
    norm = normalize_unit_boundary(
        {
            "file": "plain.py",
            "start": "not_an_int",
            "end": None,
            "source_lines_is_sliced": "yes",
            "source_lines_is_col_sliced": 1,
        }
    )
    assert norm.coords == NormalizedCoordinates(
        start=None, end=None, start_col=None, end_col=None
    )
    assert norm.has_malformed_coords is True
    assert norm.notebook_anchor is None
    assert norm.source_lines_is_sliced is None
    assert norm.source_lines_is_col_sliced is None


def test_resolve_unit_source_buffer_respects_allow_disk_read_and_include_lines(
    tmp_path: Path,
) -> None:
    """Verifies allow_disk_read=False produces placeholder lines and include_lines=False skips line slicing."""
    mod_file = tmp_path / "sample.py"
    mod_file.write_text("x = 1\ny = 2\n", encoding="utf-8")

    no_disk = resolve_unit_source_buffer(
        {"file": str(mod_file), "name": "block", "start": 1, "end": 2},
        repo_root=str(tmp_path),
        allow_disk_read=False,
    )
    assert no_disk.origin is SourceLinesOrigin.PLACEHOLDER
    assert no_disk.lines == ["# Source for block lines 1-2\n"]

    full_only = resolve_unit_source_buffer(
        {"file": str(mod_file), "start": 1, "end": 2, "source_text": "a = 1\nb = 2\n"},
        include_lines=False,
    )
    assert full_only.lines == []
    assert full_only.full_text == "a = 1\nb = 2\n"
    assert full_only.is_invalid_notebook is False


def test_resolve_unit_source_buffer_reads_disk_and_inline_with_canonical_origin(
    tmp_path: Path,
) -> None:
    """Verifies resolve_unit_source_buffer resolves disk files and inline buffers identically."""
    mod_file = tmp_path / "sample.py"
    src = "def f(x):\n    y = x + 1\n    return y\n"
    mod_file.write_text(src, encoding="utf-8")

    disk_buf = resolve_unit_source_buffer(
        {"file": _CustomPathLike(str(mod_file)), "start": 2, "end": 3},
        repo_root=str(tmp_path),
    )
    assert isinstance(disk_buf, NormalizedSourceBuffer)
    assert disk_buf.origin is SourceLinesOrigin.DISK
    assert disk_buf.lines == ["    y = x + 1\n", "    return y\n"]
    assert disk_buf.full_text is None
    assert disk_buf.is_invalid_notebook is False
    assert disk_buf.file_path == str(mod_file)

    inline_buf = resolve_unit_source_buffer(
        {
            "file": "analysis.ipynb#cell_1",
            "start": 1,
            "end": 1,
            "source_text": "val = 42\n",
        }
    )
    assert inline_buf.origin is SourceLinesOrigin.FULL_BUFFER
    assert inline_buf.lines == ["val = 42\n"]
    assert inline_buf.full_text == "val = 42\n"
    assert inline_buf.notebook_anchor == ("analysis.ipynb", 0)
    assert inline_buf.is_invalid_notebook is False


def test_boundary_and_path_hardening_invariants(tmp_path: Path) -> None:
    """Verifies lineno aliases, notebook fail-closed guards, canonical_path normalization, and lambda nesting."""
    from pydoppelgangerhunt.canonical_path import (  # pylint: disable=import-outside-toplevel
        CanonicalPathResolver,
        lexical_relative_to,
        normalize_lexical_posix,
    )
    from pydoppelgangerhunt.source_lines import (  # pylint: disable=import-outside-toplevel
        _source_has_pathological_parser_nesting,
        extract_unit_source_lines_with_state,
        is_sliced_unit_source_lines,
        resolve_unit_line_bounds,
    )

    # 1. lineno / end_lineno aliases honored across source_lines & boundary resolution
    src = "a = 1\nb = 2\nc = 3\ndef f(z):\n    return z + 42\n"
    u_alias = {"file": "m.py", "name": "f", "lineno": 4, "end_lineno": 5, "source_text": src}
    assert resolve_unit_line_bounds(u_alias) == (4, 5)
    assert resolve_unit_line_bounds(u_alias, strict=True) == (4, 5)
    assert extract_unit_source_lines_with_state(u_alias)[0] == ["def f(z):\n", "    return z + 42\n"]
    assert resolve_unit_source_buffer(u_alias).lines == ["def f(z):\n", "    return z + 42\n"]
    assert is_sliced_unit_source_lines({"lineno": 4, "end_lineno": 5, "source_lines": ["def f(z):\n", "    return z + 42\n"]}) is True

    # 2. Fail-closed unanchored nbformat JSON, NUL-byte disk guard, malformed source_lines, strict bool flags
    nb_json = '{"cells": [{"cell_type": "code", "source": ["x = 1\\n"]}], "nbformat": 4}'
    b_unanchored_nb = resolve_unit_source_buffer(
        {"file": "nb.ipynb", "buffer_format": "nbformat", "file_source": nb_json, "start": 1, "end": 1}
    )
    assert b_unanchored_nb.is_invalid_notebook is True
    assert b_unanchored_nb.full_text is None

    (tmp_path / "nb.ipynb").write_text(nb_json, encoding="utf-8")
    (tmp_path / "mod.py").write_text("secret = 1\n", encoding="utf-8")
    b_nul_py = resolve_unit_source_buffer({"file": "mod.py\x00", "start": 1, "end": 5}, repo_root=str(tmp_path))
    assert b_nul_py.origin is SourceLinesOrigin.PLACEHOLDER
    assert "secret" not in "".join(b_nul_py.lines)
    b_nul_nb = resolve_unit_source_buffer({"file": "nb.ipynb#cell_1\x00", "start": 1, "end": 5}, repo_root=str(tmp_path))
    assert b_nul_nb.origin is SourceLinesOrigin.PLACEHOLDER
    assert b_nul_nb.lines == []
    b_nul_mid = resolve_unit_source_buffer({"file": "nb.ipynb\x00#cell_1", "start": 1, "end": 5}, repo_root=str(tmp_path))
    assert b_nul_mid.origin is SourceLinesOrigin.PLACEHOLDER
    assert b_nul_mid.lines == []
    b_nul_root = resolve_unit_source_buffer({"file": "mod.py", "start": 1, "end": 5}, repo_root="bad\x00root")
    assert b_nul_root.origin is SourceLinesOrigin.PLACEHOLDER
    assert "secret" not in "".join(b_nul_root.lines)

    b_bad_lines = resolve_unit_source_buffer(
        {"file": "m.py", "source_lines": [123], "source_text": "x = 1\n", "start": 1, "end": 1}
    )
    assert b_bad_lines.origin is SourceLinesOrigin.PLACEHOLDER
    assert b_bad_lines.full_text is None
    assert b_bad_lines.blocked_by_lines is True

    b_str_lines = resolve_unit_source_buffer(
        {"file": "m.py", "source_lines": "not-a-seq", "start": 1, "end": 1}, allow_disk_read=False
    )
    assert b_str_lines.blocked_by_lines is True

    nu_strict_bool = normalize_unit_boundary({"file": "m.py", "allow_snippet_only": "false", "is_subroutine": "yes"})
    assert nu_strict_bool.allow_snippet_only is False
    assert nu_strict_bool.is_subroutine_flag is None

    # 3. Pathological lambda nesting detected despite ':' delimiter
    assert _source_has_pathological_parser_nesting("lambda: " * 250 + "1") is True
    assert _source_has_pathological_parser_nesting("[" + ", ".join("lambda x: x" for _ in range(250)) + "]") is False

    # 4. CanonicalPath normalization, lexical_relative_to edge cases, and diff-set mutation safety
    assert normalize_lexical_posix(".//pkg/mod.py") == "pkg/mod.py"
    assert normalize_lexical_posix(".\\\\pkg\\mod.py") == "pkg/mod.py"
    assert lexical_relative_to("sub/a.py", "/") is None
    assert lexical_relative_to("../secret.py", "") is None
    assert lexical_relative_to("/repo//sub/a.py", "/repo") == "sub/a.py"
    assert lexical_relative_to("/\u0130/a.py", "/\u0130", case_fold=True) == "a.py"

    resolver = CanonicalPathResolver(str(tmp_path))
    diff_set = {"target:a.py", "repo:a.py"}
    resolver.set_diff_keys(diff_set)
    diff_set.clear()
    diff_set.update({"target:b.py", "repo:b.py"})
    assert resolver.matches_diff("a.py", diff_set) is False
    assert resolver.matches_diff("b.py", diff_set) is True
    assert resolver.resolve(_CustomPathLike("pkg/mod.py")).target_relative == "pkg/mod.py"


def test_canonical_path_unc_slash_bases_drive_relative_and_hash_invalidation(
    tmp_path: Path,
) -> None:
    """Verifies UNC vs 3-slash POSIX bases, Windows drive-relative paths, and hash-dir cache invalidation."""
    from pydoppelgangerhunt.canonical_path import (  # pylint: disable=import-outside-toplevel
        CanonicalPathResolver,
        lexical_relative_to,
    )

    assert lexical_relative_to("sub/file.py", "//") is None
    assert lexical_relative_to("sub/file.py", "///") is None
    assert lexical_relative_to("///server/share/file.py", "//server/share") is None
    assert lexical_relative_to("///a/file.py", "/a") == "file.py"
    assert lexical_relative_to("///a/file.py", "///") == "a/file.py"

    win_resolver = CanonicalPathResolver("C:/repo/pkg", repo_root="C:/repo", is_windows=True)
    drive_rel = win_resolver.resolve("D:foo.py")
    assert drive_rel.repo_relative is None
    assert drive_rel.target_relative is None
    assert drive_rel.absolute_lexical == "D:foo.py"

    hash_resolver = CanonicalPathResolver(str(tmp_path))
    hash_resolver.resolve("C#/nb.ipynb#cell_1")
    hash_resolver.invalidate_path("C#/nb.ipynb")
    assert not any("nb.ipynb#cell_1" in str(k[0]) for k in hash_resolver._cache)  # pylint: disable=protected-access


def test_unanchored_ipynb_and_strict_coordinate_validation(tmp_path: Path) -> None:
    """Verifies unanchored .ipynb disk/in-memory JSON fail closed and strict coord/schema guards agree."""
    from decimal import Decimal  # pylint: disable=import-outside-toplevel
    import os  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.fixer._unit_schema import (  # pylint: disable=import-outside-toplevel
        is_valid_unit_coordinates,
        validate_unit_schema,
    )
    from pydoppelgangerhunt.source_lines import (  # pylint: disable=import-outside-toplevel
        _has_malformed_notebook_anchor,
        extract_unit_source_lines_with_state,
        resolve_unit_line_bounds,
    )

    nb_json = '{"cells": [{"cell_type": "code", "source": ["x = 1\\n"]}], "nbformat": 4}\n'
    (tmp_path / "analysis.ipynb").write_text(nb_json, encoding="utf-8")

    disk_lines, disk_origin = extract_unit_source_lines_with_state(
        {"file": "analysis.ipynb", "start": 1, "end": 1}, repo_root=str(tmp_path)
    )
    assert disk_lines == []
    assert disk_origin is SourceLinesOrigin.PLACEHOLDER

    mem_buf = resolve_unit_source_buffer(
        {"file": "analysis.ipynb", "file_source": nb_json, "start": 1, "end": 1}
    )
    assert mem_buf.is_invalid_notebook is True
    assert mem_buf.lines == []
    assert mem_buf.full_text is None

    assert _has_malformed_notebook_anchor("dir.ipynb#1/data.txt") is False

    assert is_valid_unit_coordinates({"start": True, "end": True}, strict=False) is False
    assert is_valid_unit_coordinates({"start": Decimal("1.9"), "end": Decimal("2.7")}, strict=True) is False
    assert is_valid_unit_coordinates(
        {"start": 1, "end": 1, "start_col": 2, "col_offset": 10, "end_col": 5}, strict=True
    ) is False
    with pytest.raises(ValueError):
        resolve_unit_line_bounds({"start": 1, "lineno": 99, "end": 5}, strict=True)
    with pytest.raises(ValueError):
        resolve_unit_line_bounds({"start": Decimal("1.9"), "end": Decimal("2.7")}, strict=True)

    class _BadFspath(os.PathLike):  # type: ignore[type-arg]
        def __fspath__(self) -> object:
            return 123

    with pytest.raises(ValueError):
        validate_unit_schema({"file": _BadFspath(), "start": 1, "end": 1})


def test_boundary_alias_disagreement_buffer_consistency_and_path_edges(tmp_path: Path) -> None:
    """Verifies coordinate alias conflict detection, buffer_format tracking, sliced-fn forwarding, and path edges."""
    import os  # pylint: disable=import-outside-toplevel
    from pydoppelgangerhunt.canonical_path import (  # pylint: disable=import-outside-toplevel
        CanonicalPathResolver,
        DiffPathKeySet,
        lexical_relative_to,
        normalize_lexical_posix,
    )
    from pydoppelgangerhunt.fixer.source import _is_sliced_excerpt_for_file  # pylint: disable=import-outside-toplevel

    # Disagreeing, malformed, and blank coordinate aliases flag has_malformed_coords
    assert normalize_unit_boundary({"file": "a.py", "start": 10, "lineno": 99, "end": 20}).has_malformed_coords is True
    assert normalize_unit_boundary({"file": "a.py", "start": 10, "lineno": 10, "end": 20}).has_malformed_coords is False
    assert normalize_unit_boundary({"file": "a.py", "start": "", "end": 5}).has_malformed_coords is True
    assert normalize_unit_boundary({"file": "a.py", "start": 10, "lineno": True, "end": 20}).has_malformed_coords is True

    # Non-string or unrecognized buffer_format is flagged on NormalizedUnit
    bad_fmt = normalize_unit_boundary({"file": "nb.ipynb#cell_1", "buffer_format": 123})
    assert bad_fmt.buffer_format is None
    assert bad_fmt.has_invalid_buffer_format is True
    valid_fmt = normalize_unit_boundary({"file": "nb.ipynb#cell_1", "buffer_format": "nbformat"})
    assert valid_fmt.buffer_format == "nbformat"
    assert valid_fmt.has_invalid_buffer_format is False

    # resolve_unit_source_buffer forwards is_sliced_lines_fn consistently and returns [] on missing notebook
    u_corrupt_fs = {
        "file": "nb.ipynb#cell_1",
        "start": 2,
        "end": 5,
        "source_lines": ["x = 1\n", "y = 2\n", "z = 3\n"],
        "file_source": "{corrupt json",
    }
    buf_corrupt = resolve_unit_source_buffer(u_corrupt_fs, is_sliced_lines_fn=_is_sliced_excerpt_for_file)
    assert buf_corrupt.is_invalid_notebook is True
    assert buf_corrupt.origin is SourceLinesOrigin.PLACEHOLDER
    assert buf_corrupt.lines == []

    u_missing_nb = {"file": "missing.ipynb#cell_1", "start": 1, "end": 1, "source_code": "x = 1\n"}
    assert resolve_unit_source_buffer(u_missing_nb, allow_disk_read=False).lines == []
    assert resolve_unit_source_buffer(u_missing_nb, allow_disk_read=True, repo_root=str(tmp_path)).lines == []

    # CanonicalPath coordinate basis preservation on strip_anchor=True and relative '..' normalization
    r = CanonicalPathResolver(target_root="/repo/src", repo_root="/repo")
    cp_repo = r.resolve("nb.ipynb#cell_1", basis="repo")
    assert r.repo_key(cp_repo, strip_anchor=True) == "nb.ipynb"
    assert r.target_key(cp_repo, strip_anchor=True) is None
    assert r.resolve("../other.py", basis="target").target_relative is None
    assert r.resolve("../other.py", basis="target").repo_relative == "other.py"
    assert r.resolve("pkg/../mod.py", basis="target").target_relative == "mod.py"
    assert lexical_relative_to("/:weird/mod.py", "/") == ":weird/mod.py"
    assert normalize_lexical_posix("ß:foo") == "ß:foo"

    class _PathLikeWithRawAttr(os.PathLike):  # type: ignore[type-arg]
        def __init__(self, path_str: str) -> None:
            self.raw = "wrong_raw_attr.py"
            self._path_str = path_str

        def __fspath__(self) -> str:
            return self._path_str

    assert normalize_lexical_posix(_PathLikeWithRawAttr("pkg/real.py")) == "pkg/real.py"

    # DiffPathKeySet in-place operators reject non-set operands
    dp = DiffPathKeySet({"target:a.py"})
    with pytest.raises(TypeError):
        dp |= ["target:b.py"]  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dp &= ["target:a.py"]  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dp -= ["target:a.py"]  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dp ^= ["target:b.py"]  # type: ignore[arg-type]
