"""Codebase metrics, Source Lines of Code (SLOC), and DRY scorecard computation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from pydoppelgangerhunt.clustering import cluster_clone_families
from pydoppelgangerhunt.config import canonical_path_key, find_python_files
from pydoppelgangerhunt.source_lines import (
    coerce_unit_file_str,
    extract_notebook_code_cell_text,
    parse_notebook_cell_anchor,
    read_python_source_text,
    resolve_unit_line_bounds,
    split_source_lines,
    unit_file_str,
)


def compute_repository_dry_stats(
    target_dir: Union[str, os.PathLike[str]],
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    excludes: Optional[List[str]] = None,
    include_notebooks: bool = False,
    audit_tests: bool = False,
) -> Dict[str, Any]:
    """Calculates repository-wide DRY metrics: SLOC, DLOC, Duplication %, and DRY Grade.

    Honors ``excludes``, ``include_notebooks``, and ``audit_tests`` when counting SLOC so
    metrics match the active scan scope.
    """
    total_sloc = 0
    package_sloc: Dict[str, int] = {}
    target_raw = Path(coerce_unit_file_str(target_dir))
    try:
        target_path = target_raw.resolve()
    except (OSError, RuntimeError, ValueError):
        target_path = target_raw
    try:
        base_dir = target_path if target_path.is_dir() else target_path.parent
    except OSError:
        base_dir = target_path.parent
    raw_base_dir = target_raw if target_raw.is_dir() else target_raw.parent
    file_list = find_python_files(
        target_raw,
        excludes=excludes,
        include_notebooks=include_notebooks,
        audit_tests=audit_tests,
    )

    for p in file_list:
        try:
            if p.suffix.lower() == ".ipynb":
                try:
                    nb_data = json.loads(p.read_text(encoding="utf-8-sig", errors="replace"))
                    count = 0
                    cells = nb_data.get("cells", []) if isinstance(nb_data, dict) else None
                    if isinstance(cells, list):
                        for cell in cells:
                            cell_code = extract_notebook_code_cell_text(cell)
                            if cell_code is not None:
                                count += sum(
                                    1
                                    for line in split_source_lines(cell_code)
                                    if line.strip() and not line.strip().startswith("#")
                                )
                except (
                    json.JSONDecodeError,
                    OSError,
                    UnicodeDecodeError,
                    ValueError,
                    TypeError,
                    RecursionError,
                ):
                    count = 0
            else:
                count = sum(
                    1
                    for line in split_source_lines(read_python_source_text(p))
                    if line.strip() and not line.strip().startswith("#")
                )
            total_sloc += count
            try:
                rel = p.resolve().relative_to(base_dir)
                top_pkg = rel.parts[0] if len(rel.parts) > 1 else rel.name
            except (ValueError, OSError, RuntimeError):
                try:
                    lex_rel = p.relative_to(raw_base_dir)
                    top_pkg = lex_rel.parts[0] if len(lex_rel.parts) > 1 else lex_rel.name
                except ValueError:
                    top_pkg = p.parent.name or p.name
            package_sloc[top_pkg] = package_sloc.get(top_pkg, 0) + count
        except OSError:
            continue

    duplicated_lines_by_file: Dict[str, Set[int]] = {}
    for _sim, u1, u2 in clones:
        for u in (u1, u2):
            raw_u_file = unit_file_str(u)
            parsed_nb = parse_notebook_cell_anchor(raw_u_file)
            if parsed_nb is not None:
                nb_base, nb_idx = parsed_nb
                f_norm = f"{canonical_path_key(nb_base, strip_anchor=True)}#cell_{nb_idx + 1}"
            else:
                f_norm = canonical_path_key(raw_u_file, strip_anchor=False)
            s, e = resolve_unit_line_bounds(u)
            duplicated_lines_by_file.setdefault(f_norm, set()).update(
                range(s, e + 1)
            )

    total_dloc = sum(len(line_set) for line_set in duplicated_lines_by_file.values())
    dup_pct = min(100.0, (total_dloc / total_sloc * 100.0)) if total_sloc > 0 else 0.0
    dry_score = max(0.0, 100.0 - dup_pct)

    if dry_score >= 98.0:
        grade = "A+"
    elif dry_score >= 95.0:
        grade = "A"
    elif dry_score >= 90.0:
        grade = "B"
    elif dry_score >= 80.0:
        grade = "C"
    else:
        grade = "F"

    families = cluster_clone_families(clones)

    return {
        "sloc": total_sloc,
        "dloc": total_dloc,
        "duplication_pct": dup_pct,
        "dry_score": dry_score,
        "grade": grade,
        "clone_pairs": len(clones),
        "clone_families": len(families),
        "package_sloc": package_sloc,
    }
