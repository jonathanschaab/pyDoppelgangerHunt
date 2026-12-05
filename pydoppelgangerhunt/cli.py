"""Command Line Interface (CLI) entrypoint for pyDoppelgangerHunt."""

from __future__ import annotations

import argparse
import ast
from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple
import warnings

from pydoppelgangerhunt._baseline_calibration import (
    _safe_bool,
    _safe_index_frequency,
    _safe_int,
)
from pydoppelgangerhunt.baseline import (
    BaselineFingerprints,
    _derive_target_offsets,
    compute_calibration_config_hash,
    filter_clones_by_baseline,
    load_baseline,
    prune_baseline,
    record_baseline,
)
from pydoppelgangerhunt.clustering import cluster_clone_families, unit_key
from pydoppelgangerhunt.config import (
    DEFAULT_EXCLUDES,
    heuristic_ctx_manager_session,
    init_tool_configuration,
    is_recognized_closure_strictness,
    load_tool_config,
    normalize_non_suppressing_ctx_managers,
    normalize_path_string,
    resolve_closure_strictness_mode,
)
from pydoppelgangerhunt.canonical_path import CanonicalPathResolver
from pydoppelgangerhunt.coverage import check_asymmetric_coverage, read_coverage_data
from pydoppelgangerhunt.fixer import (
    analysis_session,
    generate_refactoring_patch,
)
from pydoppelgangerhunt.git_diff import (
    DiffRangeMap,
    check_temporal_divergence,
    filter_clones_by_git_diff,
    get_git_head_commit,
    get_git_modified_files,
    get_git_modified_line_ranges,
    get_git_repo_root,
)
from pydoppelgangerhunt.matcher import (
    _find_calibration_mode_mismatch,
    compute_priority_score,
    scan_target,
)
from pydoppelgangerhunt.metrics import compute_repository_dry_stats
from pydoppelgangerhunt.reporters import (
    COLOR_BOLD,
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_MAGENTA,
    COLOR_RED,
    COLOR_YELLOW,
    colorize,
    emit_structured_report,
    format_github_annotations,
    format_json_report,
    format_markdown_summary,
    format_sarif_report,
    generate_clone_diff,
    generate_html_report,
    resolve_cached_unit_source_and_tree,
    supports_color,
    synthesize_refactoring_suggestion,
)
from pydoppelgangerhunt.source_lines import (
    coerce_unit_file_str,
    resolve_unit_line_bounds,
    unit_file_str,
    with_unit_source_text,
)

logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:  # pydoppelgangerhunt: ignore
    """Builds the comprehensive CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="pydoppelgangerhunt",
        description="pyDoppelgangerHunt: AST Structural Code Clone & Redundancy Gate",
    )
    parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Directory or package to scan (default: configured target or current directory)",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Minimum similarity threshold (0.0 - 1.0)")
    parser.add_argument("--min-lines", type=int, default=None, help="Minimum lines of code per function/block")
    parser.add_argument("--min-tokens", type=int, default=None, help="Minimum normalized AST tokens")
    parser.add_argument("--exclude", action="append", default=[], help="Patterns to exclude")
    parser.add_argument("--window-size", type=int, default=None, help="Statement window size for sliding window scanner (default: 5)")
    parser.add_argument("--min-expr-complexity", type=int, default=None, help="Minimum operator complexity for complex expression detection (default: 4)")
    parser.add_argument("--config", type=str, default=None, help="Path to TOML configuration file (defaults to pyproject.toml)")
    parser.add_argument("--format", choices=["text", "json", "sarif"], default=None, help="Output report format (default: text)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose diagnostic output")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output file path to save report")
    parser.add_argument("--html", type=str, default=None, help="Path to write standalone interactive HTML report")
    parser.add_argument("--patch", type=str, default=None, help="Path to write git-apply compatible refactoring patch file")
    parser.add_argument("--replace-clones", action="store_true", help="Replace clone bodies with calls to the synthesized helper in generated patches")
    parser.add_argument(
        "--type-merge-strategy",
        type=str,
        choices=["fallback_any", "union"],
        default=None,
        help="Type annotation merging strategy for shared helper parameter synthesis ('fallback_any' or 'union'; default: 'fallback_any')",
    )
    parser.add_argument("--sort-by", choices=["similarity", "priority", "sloc"], default=None, help="Sort clones by similarity, priority, or sloc (default: similarity)")
    parser.add_argument("--priority", action="store_true", help="Shortcut to sort clones by Priority score (Similarity * SLOC * Complexity)")
    parser.add_argument("--top", type=int, default=None, help="Truncate report to top N clone pairs")
    parser.add_argument("--blame", action="store_true", help="Audit git commit history and warn on temporally divergent clones (>90 days)")
    parser.add_argument("--coverage", type=str, default=None, help="Path to .coverage (SQLite) or coverage.xml to detect asymmetric test coverage")
    parser.add_argument(
        "--notebooks",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include Jupyter Notebook (.ipynb) code cells in clone scan",
    )
    parser.add_argument("--github-annotations", action="store_true", help="Emit GitHub Actions workflow commands (::warning) for PR annotations")

    parser.add_argument("--suggest", action="store_true", help="Synthesize refactoring recommendations and helper function signatures")
    parser.add_argument("--diff", action="store_true", help="Display unified diff between cloned code blocks")
    parser.add_argument(
        "--cluster",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Group pairwise clones into connected component Clone Families using Union-Find",
    )
    parser.add_argument(
        "--linkage",
        type=str,
        choices=["single", "complete", "quasi_complete", "average", "medoid", "centroid"],
        default=None,
        help="Clustering linkage strategy for clone families ('single', 'complete', 'quasi_complete', 'average', 'medoid', or 'centroid' alias; default: 'single')",
    )
    parser.add_argument(
        "--min-cluster-similarity",
        type=float,
        default=None,
        help="Minimum intra-cluster similarity floor for cluster admission/merging (default: match threshold)",
    )
    parser.add_argument(
        "--linkage-tolerance",
        type=float,
        default=None,
        help="Permissible similarity fluctuation margin below floor for complete/quasi-complete linkage (default: 0.0, or 0.05 for quasi_complete)",
    )
    parser.add_argument("--diff-only", action="store_true", help="Only audit lines modified in git (PR diff gating)")
    parser.add_argument("--since", type=str, default=None, help="Git reference / commit / branch to compare against for --diff-only (default: HEAD)")
    parser.add_argument(
        "--partial-hunk-policy",
        type=str,
        choices=["any", "major", "new"],
        default=None,
        help="Diff overlap policy for PR gating ('any': >=1 line, 'major': >=50%% lines, 'new': >=80%% lines; default: 'any')",
    )
    parser.add_argument(
        "--min-diff-overlap",
        type=float,
        default=None,
        help="Minimum fractional line overlap [0.0 - 1.0] for a clone block to be considered modified in git diff",
    )
    parser.add_argument("--stats", action="store_true", help="Compute repository DRY score, DLOC, and duplication metrics")
    parser.add_argument("--summary", type=str, default=None, help="Path to write GitHub Step Summary Markdown report")
    parser.add_argument("--init", action="store_true", help="Initialize pyDoppelgangerHunt configuration file")
    parser.add_argument("--baseline", type=str, default=None, help="Path to grandfathered clone baseline JSON file")
    parser.add_argument("--record-baseline", type=str, default=None, help="Path to record detected clones into baseline JSON file")
    parser.add_argument("--prune-baseline", action="store_true", help="Prune orphaned fingerprints from baseline JSON file")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes for parallel AST harvesting (default: 1)")
    parser.add_argument("--max-index-frequency", type=float, default=None, help="Inverted index frequency threshold to prune ubiquitous shingles (default: 0.25)")
    parser.add_argument("--min-corpus-units", type=int, default=None, help="Minimum corpus unit count before activating dynamic frequency stop-shingle pruning (default: 4)")
    parser.add_argument(
        "--min-calibration-frequency",
        type=int,
        default=None,
        help="Minimum corpus document frequency threshold to retain shingle in baseline calibration (default: 1; recommend >= 2 for monorepos > 100k units to prune singleton shingles and compress baseline JSON)",
    )
    parser.add_argument(
        "--novel-pair-budget",
        type=int,
        default=None,
        help="Maximum candidate pairs to generate from novel shingles during differential scan (default: 10000)",
    )
    parser.add_argument(
        "--method-binding",
        type=str,
        choices=["auto", "method", "module"],
        default=None,
        help="Target method binding strategy for patch refactoring ('auto', 'method', or 'module'; default: 'auto')",
    )
    parser.add_argument(
        "--cross-file-strategy",
        type=str,
        choices=["auto", "shared_module", "host_module", "skip"],
        default=None,
        help="Strategy for cross-module clone refactoring ('auto', 'shared_module', 'host_module', or 'skip'; default: 'auto')",
    )
    parser.add_argument(
        "--shared-module-name",
        type=str,
        default=None,
        help="Module filename for shared utility extractions (default: '_common.py')",
    )
    parser.add_argument(
        "--closure-strictness",
        type=str,
        default=None,
        choices=[
            "strict",
            "lenient",
            "pedantic",
        ],
        help=(
            "Closure strictness ('strict' [heuristic with-suppression, default; '--patch' "
            "defaults to 'pedantic' when unset], 'pedantic' [all unproven with-managers treated "
            "as potentially suppressing], or 'lenient' [relax unreferenced sibling closure checks])"
        ),
    )
    parser.add_argument(
        "--non-suppressing-ctx-managers",
        action="append",
        default=[],
        help=(
            "Context manager names, '.Name' relative imports (any relative import "
            "ending in Name), dotted paths, or '<module>.*.attr' / '*.attr' suffix "
            "wildcards proven not to suppress exceptions (comma-separated or repeatable)"
        ),
    )

    color_group = parser.add_mutually_exclusive_group()
    color_group.add_argument("--color", dest="color", action="store_true", default=None, help="Force colorized terminal output")
    color_group.add_argument("--no-color", dest="color", action="store_false", help="Disable colorized terminal output")

    bool_flags = [
        ("--functions-only", "Scan only whole functions (disables compound block detection)"),
        ("--sliding-window", "Enable sliding statement window scanner (Architecture B)"),
        ("--blind-indexing", "Enable sequential parameter/attribute indexing (NiCad/pyChase-style)"),
        ("--merge-subtrees", "Merge adjacent and overlapping window/subtree clone hits (Deckard-style)"),
        ("--complex-expressions", "Audit inline complex expressions with high operator density"),
        ("--clause-level", "Audit branch- and handler-level logic (if/else bodies and try/except handlers)"),
        ("--data-tables", "Audit module-level dictionary, list, set, and tuple configuration tables"),
        ("--strip-annotations", "Strip PEP 484/526 type annotations during AST shingling (deprecated: enabled by default)"),
        ("--strip-docstrings", "Strip docstrings during AST token extraction (default: True)"),
        ("--nms", "Apply Non-Maximum Suppression to eliminate redundant sub-clones"),
        ("--class-level", "Audit classes (ast.ClassDef) for structural duplicates (PyChase-style)"),
        ("--blind-literals", "Normalize constants to LITERAL and strip docstrings (PyChase/NiCad-style)"),
        ("--bag-of-tokens", "Use multiset characteristic vectors for permutation invariance (Deckard-style)"),
        ("--filter-boilerplate", "Filter out logging, print, and assert telemetry before comparison (NiCad-style)"),
        ("--consistent-renaming", "Enable scoped def-use consistent alpha-renaming preserving builtins (NiCad-style)"),
        ("--tfidf", "Enable TF-IDF token/shingle weighting across corpus (SourcererCC/Alain-style)"),
        ("--harvest-closures", "Harvest nested closures and inner functions with parent qualnames (PyChase-style)"),
        ("--commutative", "Canonicalize commutative operands in boolean, arithmetic, and equality expressions (NiCad-style)"),
        ("--comprehensions", "Audit list, dict, set comprehensions and generator pipelines (PyChase-style)"),
        ("--idioms", "Canonicalize Python idioms (loops to comprehensions, search loops to any/all) (PyChase-style)"),
        ("--abstract-expressions", "Abstract arithmetic expressions and condition tests to generic tokens (NiCad Type-3-2)"),
        ("--gapped-tolerance", "Compute CCAligner-style Longest Common Subsequence alignment for gapped clone tolerance"),
        ("--call-sequences", "Audit function and method call traces for procedural pipeline duplicates"),
        ("--audit-tests", "Audit test suites for clone patterns and @pytest.mark.parametrize opportunities"),
        ("--stop-shingles", "Filter canonical boilerplate shingles (logging, main guards) to reduce spurious candidate pairs"),
    ]
    for flag_name, help_text in bool_flags:
        parser.add_argument(flag_name, action=argparse.BooleanOptionalAction, default=None, help=help_text)

    parser.add_argument("--preserve-annotations", action="store_true", default=None, help="Preserve PEP 484/526 type annotations during AST shingling")
    parser.add_argument("--preserve-docstrings", action="store_true", default=None, help="Preserve docstrings during AST token extraction (docstrings stripped by default)")
    parser.add_argument("--strict-type4", action="store_true", default=False, help="Fail with non-zero exit code if Type-4 semantic issues are found")
    parser.add_argument("--type4", "--semantic", action="store_true", help="Also run Type-4 semantic clone & consistency audit")

    return parser


def _write_artifact_file(dest_path: str, content: str, label: str, verbose: bool = True) -> None:
    """Writes report content to disk and emits console confirmation."""
    out_p = Path(dest_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fh:
        fh.write(content)
    if verbose:
        print(f"[{label}] Saved to {dest_path}")


def _audit_clone_risk_warnings(
    u1: Dict[str, Any],
    u2: Dict[str, Any],
    *,
    audit_blame: bool = False,
    cov_data: Optional[Dict[str, Set[int]]] = None,
    use_color: bool = False,
    indent: str = "    ",
    repo_root: Optional[str] = None,
) -> List[str]:
    """Audits temporal divergence and asymmetric test coverage risks for a clone pair."""
    lines: List[str] = []
    if audit_blame:
        div = check_temporal_divergence(u1, u2, repo_root=repo_root)
        if div:
            msg = f"{indent}[WARN] Divergent clone risk: {div['divergence_days']} days difference between edits!"
            print(colorize(msg, COLOR_YELLOW, use_color))
            lines.append(msg)
    if cov_data:
        asym = check_asymmetric_coverage(u1, u2, cov_data)
        if asym:
            c1, c2 = asym
            f1 = normalize_path_string(unit_file_str(u1), strip_anchor=False)
            f2 = normalize_path_string(unit_file_str(u2), strip_anchor=False)
            msg = f"{indent}[WARN] Asymmetric test coverage: {f1} ({c1:.0%}) vs {f2} ({c2:.0%})"
            print(colorize(msg, COLOR_YELLOW, use_color))
            lines.append(msg)
    return lines


def _run_type4_semantic_audit(
    target: str,
    excludes: List[str],
    strict_type4: bool,
    use_color: bool,
    *,
    stream: Any = None,
) -> bool:
    """Runs optional Type-4 semantic clone checks, returning True if strict check failed."""
    out = stream if stream is not None else sys.stdout
    try:
        import importlib
        mod = importlib.import_module("check_semantic_clones")
        find_semantic_clones = getattr(mod, "find_semantic_clones")
        report_semantic_results = getattr(mod, "report_semantic_results")
        print(
            f"Scanning '{target}' for Type-4 Semantic Clones & Consistency Violations...",
            file=out,
        )
        results = find_semantic_clones(target, excludes=excludes)
        if out is sys.stdout:
            has_violations = report_semantic_results(results)
        else:
            with contextlib.redirect_stdout(out):
                has_violations = report_semantic_results(results)
        if has_violations and strict_type4:
            print(
                colorize(
                    "[FAIL] Type-4 semantic clone violations detected!",
                    COLOR_BOLD + COLOR_RED,
                    use_color,
                ),
                file=out,
            )
            return True
    except (ImportError, AttributeError):
        print(
            "[INFO] check_semantic_clones not found; skipping Type-4 scan.",
            file=out,
        )
    return False


def _format_scan_mode_description(
    args: Optional[argparse.Namespace] = None,
    *,
    eff_cfg: Optional[EffectiveScanConfig] = None,
    strip_annotations: bool,
    strip_docstrings: bool,
    idioms_enabled: bool,
    call_seq_enabled: bool,
    audit_tests_enabled: bool,
    stop_shingles_enabled: bool,
) -> str:
    """Builds human-readable description string of active AST scanning modes."""
    def _flag(name: str) -> bool:
        if eff_cfg is not None and hasattr(eff_cfg, name):
            return bool(getattr(eff_cfg, name))
        if args is not None and hasattr(args, name):
            return bool(getattr(args, name))
        return False

    modes: List[str] = ["functions"]
    if not _flag("functions_only"):
        modes.append("compound blocks")
    flag_modes = [
        (_flag("sliding_window"), "sliding windows"),
        (_flag("complex_expressions"), "complex expressions"),
        (_flag("clause_level"), "clause branches"),
        (_flag("data_tables"), "data tables"),
        (_flag("class_level"), "classes"),
        (_flag("merge_subtrees"), "merged subtrees"),
        (_flag("blind_indexing"), "blind indexed"),
        (strip_annotations, "untyped"),
        (strip_docstrings, "docstrings stripped"),
        (_flag("blind_literals"), "blind literals"),
        (_flag("bag_of_tokens"), "bag of tokens"),
        (_flag("filter_boilerplate"), "filtered boilerplate"),
        (_flag("consistent_renaming"), "consistent renaming"),
        (_flag("tfidf"), "tfidf weighted"),
        (_flag("harvest_closures"), "closure harvesting"),
        (_flag("commutative"), "commutative"),
        (_flag("comprehensions"), "comprehensions"),
        (idioms_enabled, "idioms canonicalized"),
        (_flag("abstract_expressions"), "abstract expressions"),
        (_flag("gapped_tolerance"), "gapped tolerance"),
        (call_seq_enabled, "call sequences"),
        (audit_tests_enabled, "audit tests"),
        (stop_shingles_enabled, "stop-shingles filtered"),
        (_flag("nms"), "nms suppressed"),
    ]
    for is_enabled, label in flag_modes:
        if is_enabled:
            modes.append(label)
    return " + ".join(modes)


def _render_dry_scorecard(stats: Dict[str, Any], use_color: bool) -> None:
    """Emits ASCII scorecard and duplication summary to console."""
    print("\n" + "=" * 55)
    grade = str(stats.get("grade", "A+"))
    grade_color = COLOR_GREEN if grade in ("A+", "A") else (COLOR_YELLOW if grade in ("B", "C") else COLOR_RED)
    score_str = colorize(f"{float(stats.get('dry_score', 100.0)):.1f}% (Grade: {grade})", COLOR_BOLD + grade_color, use_color)
    print(f"pyDoppelgangerHunt DRY Scorecard: {score_str}")
    print(f"SLOC: {int(stats.get('sloc', 0)):,} | DLOC: {int(stats.get('dloc', 0)):,} | Duplication: {float(stats.get('duplication_pct', 0.0)):.2f}%")
    print(f"Clone Pairs: {int(stats.get('clone_pairs', 0))} | Clone Families: {int(stats.get('clone_families', 0))}")
    print("=" * 55)


def _emit_indented_suggestion(
    lines: List[str], sug: str, *, indent: str, use_color: bool
) -> None:
    """Prints and records an indented suggestion block with optional ANSI styling."""
    sug_colored = colorize(sug, COLOR_YELLOW, use_color)
    print(indent + sug_colored.replace("\n", "\n" + indent))
    lines.append(indent + sug.replace("\n", "\n" + indent))


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def _emit_indented_diff(lines: List[str], diff_out: str, *, indent: str) -> None:
    """Prints and records an indented unified diff block, keeping plain text in report lines."""
    if not diff_out:
        return
    print(f"{indent}--- Diff ---")
    print(indent + diff_out.replace("\n", "\n" + indent))
    plain_diff = _ANSI_ESCAPE_RE.sub("", diff_out)
    lines.append(f"{indent}--- Diff ---\n{indent}" + plain_diff.replace("\n", "\n" + indent))


def _append_preload_failure_lines(
    lines: List[str],
    exc: Exception,
    args: argparse.Namespace,
    *,
    use_color: bool,
    indent: str,
) -> None:
    """Emits diagnostic fallback lines for enabled render options when pair preload fails."""
    if args.suggest:
        sug = (
            f"[REFACTOR SUGGESTION] Diagnostic: suggestion skipped due to "
            f"{type(exc).__name__}: {exc}"
        )
        _emit_indented_suggestion(lines, sug, indent=indent, use_color=use_color)
    if args.diff:
        diff_out = f"# Diagnostic: diff skipped due to {type(exc).__name__}: {exc}"
        _emit_indented_diff(lines, diff_out, indent=indent)


def _run_pair_render_step(
    render_fn: Callable[[], str],
    *,
    action_desc: str,
    fallback_prefix: str,
    u1: Dict[str, Any],
    u2: Dict[str, Any],
    on_diagnostic_error: Optional[Callable[[], None]],
) -> str:
    """Executes a pair rendering step, isolating unexpected errors except MemoryError."""
    try:
        return render_fn()
    except MemoryError:
        raise
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if on_diagnostic_error is not None:
            on_diagnostic_error()
        logger.warning(
            "Failed to %s for clone pair (%r, %r)",
            action_desc,
            u1.get("name") if isinstance(u1, dict) else u1,
            u2.get("name") if isinstance(u2, dict) else u2,
            exc_info=True,
        )
        return f"{fallback_prefix}{type(exc).__name__}: {exc}"


def _render_pair_diff_and_suggestions(
    u1: Dict[str, Any],
    u2: Dict[str, Any],
    *,
    args: argparse.Namespace,
    target_repo_root: str = ".",
    repo_root: Optional[str] = None,
    use_color: bool,
    indent: str = "    ",
    closure_strictness: Optional[str] = None,
    non_suppressing_ctx_managers: Optional[Sequence[str]] = None,
    file_cache: Optional[
        OrderedDict[Any, Tuple[Optional[str], Optional[ast.AST]]]
    ] = None,
    on_diagnostic_error: Optional[Callable[[], None]] = None,
) -> List[str]:
    """Renders optional refactoring suggestion and unified diff for a pair of clone units."""
    effective_root = repo_root or target_repo_root
    lines: List[str] = []
    preloaded_sources = False
    src1: Optional[str] = None
    src2: Optional[str] = None
    tree1: Optional[ast.AST] = None
    tree2: Optional[ast.AST] = None
    if (args.suggest or args.diff) and file_cache is not None:
        try:
            src1, tree1 = resolve_cached_unit_source_and_tree(
                u1, repo_root=effective_root, file_cache=file_cache
            )
            src2, tree2 = resolve_cached_unit_source_and_tree(
                u2, repo_root=effective_root, file_cache=file_cache
            )
            preloaded_sources = True
        except MemoryError:
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if on_diagnostic_error is not None:
                on_diagnostic_error()
            logger.warning(
                "Failed to preload cached source/AST for clone pair (%r, %r)",
                u1.get("name") if isinstance(u1, dict) else u1,
                u2.get("name") if isinstance(u2, dict) else u2,
                exc_info=True,
            )
            _append_preload_failure_lines(
                lines, exc, args, use_color=use_color, indent=indent
            )
            return lines
    if args.suggest:
        sug_kwargs: Dict[str, Any] = {"repo_root": effective_root}
        if preloaded_sources:
            sug_kwargs["source_text1"] = src1
            sug_kwargs["tree1"] = tree1
            sug_kwargs["source_text2"] = src2
            sug_kwargs["tree2"] = tree2
        if closure_strictness is not None:
            sug_kwargs["closure_strictness"] = closure_strictness
        if non_suppressing_ctx_managers is not None:
            sug_kwargs["non_suppressing_ctx_managers"] = non_suppressing_ctx_managers
        sug = _run_pair_render_step(
            lambda: synthesize_refactoring_suggestion(u1, u2, **sug_kwargs),
            action_desc="synthesize refactoring suggestion",
            fallback_prefix="[REFACTOR SUGGESTION] Diagnostic: suggestion skipped due to ",
            u1=u1,
            u2=u2,
            on_diagnostic_error=on_diagnostic_error,
        )
        _emit_indented_suggestion(lines, sug, indent=indent, use_color=use_color)
    if args.diff:
        diff_kwargs: Dict[str, Any] = {
            "repo_root": effective_root,
            "color": use_color,
        }
        if preloaded_sources:
            diff_kwargs["source_text1"] = src1
            diff_kwargs["source_text2"] = src2
        diff_out = _run_pair_render_step(
            lambda: generate_clone_diff(
                with_unit_source_text(u1, src1, buffer_format="python"),
                with_unit_source_text(u2, src2, buffer_format="python"),
                **diff_kwargs,
            ),
            action_desc="render unified diff",
            fallback_prefix="# Diagnostic: diff skipped due to ",
            u1=u1,
            u2=u2,
            on_diagnostic_error=on_diagnostic_error,
        )
        _emit_indented_diff(lines, diff_out, indent=indent)
    return lines


def _safe_call_git_diff_helper(
    fn: Any,
    since_ref: Optional[str],
    repo_root: Optional[str],
) -> Any:
    """Invokes git diff helper function supporting optional repo_root parameter."""
    try:
        return fn(since_ref=since_ref, repo_root=repo_root)
    except TypeError as exc:
        if "repo_root" in str(exc) or "unexpected keyword" in str(exc):
            return fn(since_ref=since_ref)
        raise


def _normalize_git_paths_for_target(
    raw_paths: Sequence[str],
    git_root: str,
    target_repo_root: str,
) -> List[str]:
    """Filters and retains worktree-relative Git paths located within the target subdirectory."""
    try:
        res_git = Path(git_root).resolve()
        res_target = Path(target_repo_root).resolve()
    except (ValueError, OSError, RuntimeError):
        return list(raw_paths)
    if res_git == res_target:
        return [p for p in raw_paths if p]

    resolver = CanonicalPathResolver(target_root=res_target, repo_root=res_git)
    normalized: List[str] = []
    seen: Set[str] = set()
    for p_str in raw_paths:
        if not p_str or p_str in seen:
            continue
        cp = resolver.resolve(p_str, basis="repo")
        rel = cp.target_relative
        if rel and rel != ".":
            seen.add(p_str)
            normalized.append(p_str)
    return normalized


def _normalize_modified_ranges_for_target(
    modified_ranges: Dict[str, List[Tuple[int, int]]],
    git_root: str,
    target_repo_root: str,
) -> DiffRangeMap:
    """Partitions modified ranges into isolated target-relative and repo-relative coordinate mappings.

    Excludes files outside the target subdirectory and guarantees that target-relative
    and repository-relative coordinate spaces do not collide in a single flat namespace.
    """
    try:
        res_git = Path(git_root).resolve()
        res_target = Path(target_repo_root).resolve()
    except (ValueError, OSError, RuntimeError):
        return DiffRangeMap(
            modified_ranges,
            repo_ranges=modified_ranges,
            target_ranges=modified_ranges,
        )
    if res_git == res_target:
        return DiffRangeMap(
            modified_ranges,
            repo_ranges=modified_ranges,
            target_ranges=modified_ranges,
        )

    resolver = CanonicalPathResolver(target_root=res_target, repo_root=res_git)
    repo_ranges: Dict[str, List[Tuple[int, int]]] = {}
    target_ranges: Dict[str, List[Tuple[int, int]]] = {}
    for p_str, ranges in modified_ranges.items():
        if not p_str:
            continue
        cp = resolver.resolve(p_str, basis="repo")
        rel = cp.target_relative
        if rel and rel != ".":
            r_key = cp.repo_relative or p_str
            repo_ranges[r_key] = ranges
            target_ranges[rel] = ranges

    flat_tagged: Dict[str, List[Tuple[int, int]]] = {}
    for p, r in repo_ranges.items():
        flat_tagged[f"repo:{p}"] = r
        flat_tagged[p] = r
    for p, r in target_ranges.items():
        flat_tagged[f"target:{p}"] = r

    return DiffRangeMap(
        flat_tagged,
        target_ranges=target_ranges,
        repo_ranges=repo_ranges,
    )


def _apply_baseline_and_diff_filters(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    args: argparse.Namespace,
    tool_cfg: Dict[str, Any],
    target_repo_root: str = ".",
    preloaded_baseline: Optional[BaselineFingerprints] = None,
    target: Optional[str] = None,
    repo_root: Optional[str] = None,
    min_diff_overlap: Optional[float] = None,
) -> Tuple[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], Optional[int]]:
    """Applies baseline pruning, baseline suppression, and git diff line filtering.

    Returns:
        Tuple of (filtered_clones, early_exit_code). If early_exit_code is not None, execution should terminate.
    """
    baseline_path = args.baseline or tool_cfg.get("baseline")

    target_val = target or getattr(args, "target", None) or target_repo_root
    git_root = _safe_call_git_diff_helper(get_git_repo_root, None, target_repo_root)
    git_worktree_root = repo_root or (git_root if git_root and os.path.exists(git_root) else target_repo_root)

    if args.prune_baseline:
        if not baseline_path:
            print(
                "[ERROR] --prune-baseline requires a baseline path (specify via --baseline or config)",
                file=sys.stderr,
            )
            return clones, 1
        if not os.path.exists(baseline_path):
            print(f"[ERROR] Baseline file '{baseline_path}' not found", file=sys.stderr)
            return clones, 1
        prune_res = prune_baseline(
            baseline_path,
            clones,
            repo_root=git_worktree_root,
            target=target_val,
        )
        pruned_count = prune_res[0]
        retained_count = prune_res[1]
        skipped_dirty = getattr(prune_res, "skipped_dirty_count", 0)
        if args.format == "text":
            if skipped_dirty > 0:
                print(
                    f"[BASELINE] Pruned {pruned_count} orphaned fingerprint(s) from {baseline_path} "
                    f"({skipped_dirty} skipped due to unstaged git changes, {retained_count} retained)."
                )
            else:
                print(
                    f"[BASELINE] Pruned {pruned_count} orphaned fingerprint(s) from {baseline_path} "
                    f"({retained_count} retained)."
                )

    if baseline_path:
        if preloaded_baseline is not None and not args.prune_baseline:
            base_fps = preloaded_baseline
        else:
            base_fps = load_baseline(baseline_path)
        clones, suppressed_count = filter_clones_by_baseline(
            clones,
            base_fps,
            repo_root=git_worktree_root,
            target=target_val,
        )
        if args.format == "text":
            print(f"[BASELINE] Suppressed {suppressed_count} grandfathered clone(s). {len(clones)} un-grandfathered clone(s) remaining.")

    if args.diff_only:
        diff_policy = args.partial_hunk_policy or str(tool_cfg.get("partial_hunk_policy", "any"))
        min_overlap = (
            min_diff_overlap
            if min_diff_overlap is not None
            else (
                args.min_diff_overlap
                if args.min_diff_overlap is not None
                else float(tool_cfg.get("min_diff_overlap", 0.0))
            )
        )
        git_diff_root = git_worktree_root
        modified_ranges = _safe_call_git_diff_helper(
            get_git_modified_line_ranges, args.since, git_diff_root
        )
        if modified_ranges and git_diff_root != target_repo_root:
            modified_ranges = _normalize_modified_ranges_for_target(
                modified_ranges, git_diff_root, target_repo_root
            )
        chosen_basis = "repo"
        if (
            clones
            and isinstance(modified_ranges, DiffRangeMap)
            and modified_ranges.target_ranges
            and modified_ranges.repo_ranges
        ):
            is_win = os.name == "nt"
            target_keys = (
                {k.lower() for k in modified_ranges.target_ranges}
                if is_win
                else modified_ranges.target_ranges
            )
            repo_keys = (
                {k.lower() for k in modified_ranges.repo_ranges}
                if is_win
                else modified_ranges.repo_ranges
            )
            target_only_hits = 0
            repo_only_hits = 0
            for item in clones:
                if isinstance(item, (tuple, list)) and len(item) >= 3:
                    u1, u2 = item[1], item[2]
                elif isinstance(item, dict):
                    u1 = item.get("u1") or item.get("unit_a") or item
                    u2 = item.get("u2") or item.get("unit_b") or item
                else:
                    continue
                t_hit = False
                r_hit = False
                for u in (u1, u2):
                    if isinstance(u, dict):
                        f_raw = coerce_unit_file_str(
                            u.get("file") or u.get("file_a") or u.get("file_b")
                        )
                        f_norm = normalize_path_string(f_raw, strip_anchor=True)
                        f_cmp = f_norm.lower() if is_win else f_norm
                        if f_cmp in target_keys:
                            t_hit = True
                        if f_cmp in repo_keys:
                            r_hit = True
                if t_hit and not r_hit:
                    target_only_hits += 1
                elif r_hit and not t_hit:
                    repo_only_hits += 1
            if target_only_hits > repo_only_hits:
                logger.debug(
                    "Detected target-relative clone endpoints at filter callsite; using unit_basis='target'",
                )
                chosen_basis = "target"

        effective_diff_root = target_repo_root if chosen_basis == "target" else git_diff_root
        clones = filter_clones_by_git_diff(
            clones,
            modified_ranges,
            policy=diff_policy,
            min_overlap_ratio=min_overlap,
            unit_basis=chosen_basis,
            repo_root=effective_diff_root,
        )
        if args.format == "text":
            print(f"[INFO] Filtered by git diff (policy={diff_policy}): {len(clones)} clone pair(s) touch modified lines.")

    return clones, None


def _render_text_violations(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    threshold: float,
    sort_by: str,
    *,
    args: argparse.Namespace,
    families: Optional[List[Dict[str, Any]]] = None,
    cov_data: Optional[Dict[str, Set[int]]] = None,
    use_color: bool = False,
    target_repo_root: str = ".",
    repo_root: Optional[str] = None,
    audit_tests_enabled: bool = False,
    closure_strictness: Optional[str] = None,
    non_suppressing_ctx_managers: Optional[Sequence[str]] = None,
    on_diagnostic_error: Optional[Callable[[], None]] = None,
) -> List[str]:
    """Renders human-readable text output for clone violations (either clustered families or pairwise)."""
    effective_root = repo_root or target_repo_root
    report_lines: List[str] = []
    active_cov = cov_data or {}
    file_cache: Optional[
        OrderedDict[Any, Tuple[Optional[str], Optional[ast.AST]]]
    ] = OrderedDict() if (args.suggest or args.diff) else None
    if args.cluster and families is not None:
        title = f"\n[VIOLATION] Clustered into {len(families)} Clone Family/Families (from {len(clones)} pairwise hits) >= {threshold:.0%}:\n"
        print(colorize(title, COLOR_BOLD + COLOR_RED, use_color))
        report_lines.append(title)
        for fam in families:
            raw_fam_badge = f"[{fam['family_id']}]"
            fam_badge = colorize(raw_fam_badge, COLOR_BOLD + COLOR_MAGENTA, use_color)
            coherence_str = f", {fam['coherence']:.1%} coherence" if "coherence" in fam else ""
            f_tail = (
                f" {fam['member_count']} members "
                f"(avg sim {fam['avg_similarity']:.1%}{coherence_str}, max {fam['max_similarity']:.1%}, "
                f"{fam['total_lines']} lines across {len(fam['unique_files'])} file(s)):"
            )
            print(f"  * {fam_badge}{f_tail}")
            report_lines.append(f"  * {raw_fam_badge}{f_tail}")
            medoid_key = (
                unit_key(fam["medoid"])
                if isinstance(fam.get("medoid"), dict)
                else None
            )
            for m in fam.get("members", []):
                m_file = normalize_path_string(unit_file_str(m), strip_anchor=False)
                m_start, m_end = resolve_unit_line_bounds(m)
                m_name = str(m.get("name") or "member")
                m_tag = (
                    " [medoid]"
                    if medoid_key is not None and unit_key(m) == medoid_key
                    else ""
                )
                m_line = f"      - {m_file}:{m_start}-{m_end} ({m_name}){m_tag}"
                print(m_line)
                report_lines.append(m_line)
            if len(fam["members"]) >= 2:
                report_lines.extend(
                    _audit_clone_risk_warnings(
                        fam["members"][0],
                        fam["members"][1],
                        audit_blame=args.blame,
                        cov_data=active_cov,
                        use_color=use_color,
                        indent="      ",
                        repo_root=effective_root,
                    )
                )
                report_lines.extend(
                    _render_pair_diff_and_suggestions(
                        fam["members"][0],
                        fam["members"][1],
                        args=args,
                        target_repo_root=effective_root,
                        use_color=use_color,
                        indent="      ",
                        closure_strictness=closure_strictness,
                        non_suppressing_ctx_managers=non_suppressing_ctx_managers,
                        file_cache=file_cache,
                        on_diagnostic_error=on_diagnostic_error,
                    )
                )
    else:
        title = f"\n[VIOLATION] Found {len(clones)} AST structural clone pair(s) >= {threshold:.0%}:\n"
        print(colorize(title, COLOR_BOLD + COLOR_RED, use_color))
        report_lines.append(title)
        for sim, u1, u2 in clones:
            raw_sim_badge = f"[{sim:.1%}]"
            sim_badge = colorize(raw_sim_badge, COLOR_BOLD + COLOR_CYAN, use_color)
            prefix = f"  * {sim_badge}"
            plain_prefix = f"  * {raw_sim_badge}"
            if sort_by == "priority":
                p_val = compute_priority_score(sim, u1, u2)
                raw_p_badge = f"[Priority {p_val:.1f}]"
                p_badge = colorize(raw_p_badge, COLOR_BOLD + COLOR_MAGENTA, use_color)
                prefix = f"  * {sim_badge} {p_badge}"
                plain_prefix = f"  * {raw_sim_badge} {raw_p_badge}"
            f1 = normalize_path_string(unit_file_str(u1), strip_anchor=False)
            f2 = normalize_path_string(unit_file_str(u2), strip_anchor=False)
            s1, e1 = resolve_unit_line_bounds(u1)
            s2, e2 = resolve_unit_line_bounds(u2)
            n1 = str(u1.get("name") or "unit1")
            n2 = str(u2.get("name") or "unit2")
            tail = f" {f1}:{s1}-{e1} ({n1}) <===> {f2}:{s2}-{e2} ({n2})"
            print(f"{prefix}{tail}")
            report_lines.append(f"{plain_prefix}{tail}")
            report_lines.extend(
                _audit_clone_risk_warnings(
                    u1,
                    u2,
                    audit_blame=args.blame,
                    cov_data=active_cov,
                    use_color=use_color,
                    indent="    ",
                    repo_root=effective_root,
                )
            )
            if audit_tests_enabled and n1.startswith("test_") and n2.startswith("test_"):
                tip = colorize("    [TIP] Consider refactoring with @pytest.mark.parametrize", COLOR_YELLOW, use_color)
                print(tip)
                report_lines.append("    [TIP] Consider refactoring with @pytest.mark.parametrize")
            report_lines.extend(
                _render_pair_diff_and_suggestions(
                    u1,
                    u2,
                    args=args,
                    target_repo_root=effective_root,
                    use_color=use_color,
                    indent="    ",
                    closure_strictness=closure_strictness,
                    non_suppressing_ctx_managers=non_suppressing_ctx_managers,
                    file_cache=file_cache,
                    on_diagnostic_error=on_diagnostic_error,
                )
            )

    footer = "\nPlease refactor structural duplicates into shared helpers, base models, or declarative specifications."
    print(footer)
    report_lines.append(footer)
    return report_lines


def _lookup_config_value(
    tool_cfg: Dict[str, Any],
    *keys: str,
) -> Tuple[bool, Any]:
    """Looks up the first present key from a sequence of alias names in configuration.

    Returns:
        (has_entry, value) where has_entry indicates if any alias was found in tool_cfg.
    """
    for key in keys:
        if key in tool_cfg:
            return True, tool_cfg[key]
    return False, None


def _resolve_strip_option(
    args: argparse.Namespace,
    tool_cfg: Dict[str, Any],
    active_calib: Dict[str, Any],
    has_explicit_cfg: bool,
    strip_name: str,
    preserve_name: str,
) -> bool:
    """Resolves strip/preserve boolean flags with precedence: CLI preserve -> CLI strip -> config -> calibration -> default."""
    cli_preserve = getattr(args, preserve_name, None)
    cli_strip = getattr(args, strip_name, None)
    if cli_preserve and cli_strip:
        flag_strip = "--" + strip_name.replace("_", "-")
        flag_preserve = "--" + preserve_name.replace("_", "-")
        logger.warning(
            "Conflicting flags %s and %s specified; precedence given to %s",
            flag_strip,
            flag_preserve,
            flag_preserve,
        )
        print(
            f"Warning: Conflicting flags {flag_strip} and {flag_preserve} specified; precedence given to {flag_preserve}.",
            file=sys.stderr,
        )
    if cli_preserve:
        return False
    if cli_strip is not None:
        return bool(cli_strip)
    if has_explicit_cfg and strip_name in tool_cfg and preserve_name in tool_cfg:
        logger.warning(
            "Conflicting configuration keys '%s' and '%s' specified in pyproject.toml; precedence given to '%s'",
            strip_name,
            preserve_name,
            strip_name,
        )
        print(
            f"Warning: Conflicting configuration keys '{strip_name}' and '{preserve_name}' specified in pyproject.toml; precedence given to '{strip_name}'.",
            file=sys.stderr,
        )
    if has_explicit_cfg and strip_name in tool_cfg:
        return bool(tool_cfg[strip_name])
    if has_explicit_cfg and preserve_name in tool_cfg:
        return not bool(tool_cfg[preserve_name])
    if strip_name in active_calib:
        return _safe_bool(active_calib[strip_name])
    return bool(tool_cfg.get(strip_name, not tool_cfg.get(preserve_name, False)))


def _resolve_frequency_option(
    cli_arg: Optional[float],
    tool_cfg: Dict[str, Any],
    active_calib: Dict[str, Any],
    has_explicit_cfg: bool,
) -> Optional[float]:
    """Resolves index frequency with precedence: CLI -> explicit config -> calibration -> implicit config -> default (0.25)."""
    if cli_arg is not None:
        return None if cli_arg == 0.0 else cli_arg
    if has_explicit_cfg and "max_index_frequency" in tool_cfg:
        cfg_val = tool_cfg["max_index_frequency"]
        return _safe_index_frequency(cfg_val) if cfg_val is not None else None
    if "max_index_frequency" in active_calib:
        calib_val = active_calib["max_index_frequency"]
        if calib_val is None or (
            isinstance(calib_val, (int, float))
            and not isinstance(calib_val, bool)
            and calib_val == 0
        ):
            return None
        parsed_val = _safe_index_frequency(calib_val)
        return parsed_val if parsed_val is not None else 0.25
    if "max_index_frequency" in tool_cfg:
        implicit_cfg = tool_cfg["max_index_frequency"]
        return _safe_index_frequency(implicit_cfg) if implicit_cfg is not None else None
    return 0.25


@dataclass(frozen=True)
class EffectiveScanConfig:
    """Resolved scan configuration attributes after evaluating precedence hierarchies."""

    min_lines: int
    min_tokens: int
    min_corpus_size: Optional[int]
    window_size: int
    min_expr_complexity: int
    min_frequency: int
    max_index_frequency: Optional[float]
    excludes: List[str]
    strip_annotations: bool
    strip_docstrings: bool
    call_sequences: bool
    audit_tests: bool
    idioms: bool
    stop_shingles: bool
    bag_of_tokens: bool
    tfidf: bool
    novel_pair_budget: Optional[int] = None
    include_notebooks: bool = False
    functions_only: bool = False
    sliding_window: bool = False
    blind_indexing: bool = False
    merge_subtrees: bool = False
    complex_expressions: bool = False
    clause_level: bool = False
    data_tables: bool = False
    nms: bool = False
    class_level: bool = False
    blind_literals: bool = False
    filter_boilerplate: bool = False
    consistent_renaming: bool = False
    harvest_closures: bool = False
    commutative: bool = False
    comprehensions: bool = False
    abstract_expressions: bool = False
    gapped_tolerance: bool = False

    def to_calibration_config(self, args: Optional[argparse.Namespace] = None, scope: Optional[str] = None) -> Dict[str, Any]:
        """Builds active configuration dictionary for calibration hashing and comparison."""
        inc_notebooks = self.include_notebooks if self.include_notebooks else (bool(getattr(args, "notebooks", False)) if args else False)
        return {
            "bag_of_tokens": self.bag_of_tokens,
            "call_sequences": self.call_sequences,
            "filter_stop_shingles": self.stop_shingles,
            "audit_tests": self.audit_tests,
            "include_notebooks": inc_notebooks,
            "max_index_frequency": self.max_index_frequency,
            "min_corpus_size": self.min_corpus_size,
            "min_lines": self.min_lines,
            "min_tokens": self.min_tokens,
            "functions_only": self.functions_only,
            "sliding_window": self.sliding_window,
            "window_size": self.window_size,
            "blind_indexing": self.blind_indexing,
            "merge_subtrees": self.merge_subtrees,
            "complex_expressions": self.complex_expressions,
            "min_expr_complexity": self.min_expr_complexity,
            "clause_level": self.clause_level,
            "data_tables": self.data_tables,
            "strip_annotations": self.strip_annotations,
            "nms": self.nms,
            "class_level": self.class_level,
            "blind_literals": self.blind_literals,
            "filter_boilerplate": self.filter_boilerplate,
            "consistent_renaming": self.consistent_renaming,
            "harvest_closures": self.harvest_closures,
            "commutative": self.commutative,
            "comprehensions": self.comprehensions,
            "idioms": self.idioms,
            "abstract_expressions": self.abstract_expressions,
            "strip_docstrings": self.strip_docstrings,
            "min_frequency": self.min_frequency,
            "excludes": self.excludes,
            "scope": scope,
        }


def _resolve_effective_config(
    args: argparse.Namespace,
    tool_cfg: Dict[str, Any],
    calib_dict: Optional[Dict[str, Any]],
) -> EffectiveScanConfig:
    """Resolves effective scan options following CLI -> explicit config -> calibration -> implicit config -> default precedence."""
    active_calib: Dict[str, Any] = dict(calib_dict) if (calib_dict and isinstance(calib_dict, dict)) else {}
    has_explicit_cfg = bool(args.config)

    max_index_frequency = _resolve_frequency_option(
        args.max_index_frequency, tool_cfg, active_calib, has_explicit_cfg
    )

    int_specs: Sequence[Tuple[str, Tuple[str, ...], Optional[int], int, Optional[int]]] = (
        ("min_lines", ("min_lines",), args.min_lines, 1, 8),
        ("min_tokens", ("min_tokens",), args.min_tokens, 1, 15),
        ("min_corpus_size", ("min_corpus_units", "min_corpus_size"), args.min_corpus_units, 0, None),
        ("window_size", ("window_size",), args.window_size, 1, 5),
        ("min_expr_complexity", ("min_expr_complexity",), args.min_expr_complexity, 1, 4),
        ("min_frequency", ("min_calibration_frequency", "min_frequency"), args.min_calibration_frequency, 1, 1),
        ("novel_pair_budget", ("novel_pair_budget", "max_novel_shingle_pair_budget", "novel_shingle_pair_budget"), args.novel_pair_budget, 0, None),
    )
    resolved_ints: Dict[str, Optional[int]] = {}
    for calib_key, cfg_aliases, cli_arg, min_bound, default_val in int_specs:
        has_cfg_entry, cfg_val = _lookup_config_value(tool_cfg, *cfg_aliases)
        if cli_arg is not None:
            parsed_cli = _safe_int(cli_arg, min_val=min_bound)
            resolved_ints[calib_key] = parsed_cli if parsed_cli is not None else default_val
        elif has_explicit_cfg and has_cfg_entry:
            resolved_ints[calib_key] = _safe_int(cfg_val, min_val=min_bound)
        elif calib_key in active_calib:
            resolved_ints[calib_key] = _safe_int(active_calib[calib_key], min_val=min_bound)
        else:
            parsed_cfg = _safe_int(cfg_val, min_val=min_bound) if cfg_val is not None else None
            resolved_ints[calib_key] = parsed_cfg if parsed_cfg is not None else default_val

    min_lines = resolved_ints.get("min_lines", 8) or 8
    min_tokens = resolved_ints.get("min_tokens", 15) or 15
    min_corpus_size = resolved_ints.get("min_corpus_size")
    window_size = resolved_ints.get("window_size", 5) or 5
    min_expr_complexity = resolved_ints.get("min_expr_complexity", 4) or 4
    min_frequency = resolved_ints.get("min_frequency", 1) or 1
    novel_pair_budget = resolved_ints.get("novel_pair_budget")

    cfg_excludes_raw = tool_cfg.get("exclude")
    cfg_excludes = (
        list(cfg_excludes_raw)
        if isinstance(cfg_excludes_raw, Sequence)
        and not isinstance(cfg_excludes_raw, (str, bytes, bytearray))
        else list(DEFAULT_EXCLUDES)
    )
    if not args.exclude and (not has_explicit_cfg or "exclude" not in tool_cfg) and "excludes" in active_calib:
        raw_ex = active_calib.get("excludes")
        if isinstance(raw_ex, (list, tuple, set)):
            excludes = [str(x) for x in raw_ex]
        else:
            excludes = cfg_excludes
    else:
        excludes = cfg_excludes + args.exclude

    strip_specs = (
        ("strip_annotations", "preserve_annotations"),
        ("strip_docstrings", "preserve_docstrings"),
    )
    for s_name, p_name in strip_specs:
        s_val = _resolve_strip_option(args, tool_cfg, active_calib, has_explicit_cfg, s_name, p_name)
        setattr(args, s_name, s_val)
    strip_annotations = bool(args.strip_annotations)
    strip_docstrings = bool(args.strip_docstrings)

    bool_specs: Sequence[Tuple[str, str, str, bool]] = (
        ("bag_of_tokens", "bag_of_tokens", "bag_of_tokens", False),
        ("call_sequences", "call_sequences", "call_sequences", False),
        ("filter_stop_shingles", "stop_shingles", "stop_shingles", False),
        ("audit_tests", "audit_tests", "audit_tests", False),
        ("include_notebooks", "notebooks", "notebooks", False),
        ("blind_literals", "blind_literals", "blind_literals", False),
        ("idioms", "idioms", "idioms", False),
        ("commutative", "commutative", "commutative", False),
        ("filter_boilerplate", "filter_boilerplate", "filter_boilerplate", False),
        ("consistent_renaming", "consistent_renaming", "consistent_renaming", False),
        ("abstract_expressions", "abstract_expressions", "abstract_expressions", False),
        ("blind_indexing", "blind_indexing", "blind_indexing", False),
        ("functions_only", "functions_only", "functions_only", False),
        ("class_level", "class_level", "class_level", False),
        ("sliding_window", "sliding_window", "sliding_window", False),
        ("clause_level", "clause_level", "clause_level", False),
        ("data_tables", "data_tables", "data_tables", False),
        ("harvest_closures", "harvest_closures", "harvest_closures", False),
        ("comprehensions", "comprehensions", "comprehensions", False),
        ("complex_expressions", "complex_expressions", "complex_expressions", False),
    )
    resolved_bools: Dict[str, bool] = {}
    for calib_key, cli_attr, cfg_key, default_val in bool_specs:
        has_cfg, cfg_val = _lookup_config_value(tool_cfg, cfg_key, calib_key)
        cli_val = getattr(args, cli_attr, None)
        if cli_val is not None:
            resolved_bool = bool(cli_val)
        elif has_explicit_cfg and has_cfg:
            resolved_bool = bool(cfg_val)
        elif calib_key in active_calib:
            resolved_bool = _safe_bool(active_calib[calib_key])
        else:
            resolved_bool = bool(cfg_val if has_cfg else default_val)
        if calib_key == "filter_stop_shingles" and getattr(args, "diff_only", False) and cli_val is None:
            # Diff-only runs mandate stop-shingle filtering for throughput regardless of config unless overridden by CLI
            resolved_bool = True
        setattr(args, cli_attr, resolved_bool)
        resolved_bools[cli_attr] = resolved_bool

    for extra_flag in ("nms", "merge_subtrees", "tfidf", "gapped_tolerance"):
        extra_val = getattr(args, extra_flag, None)
        resolved_extra = bool(tool_cfg.get(extra_flag, False)) if extra_val is None else bool(extra_val)
        setattr(args, extra_flag, resolved_extra)
        resolved_bools[extra_flag] = resolved_extra

    return EffectiveScanConfig(
        min_lines=min_lines,
        min_tokens=min_tokens,
        min_corpus_size=min_corpus_size,
        window_size=window_size,
        min_expr_complexity=min_expr_complexity,
        min_frequency=min_frequency,
        max_index_frequency=max_index_frequency,
        excludes=excludes,
        strip_annotations=strip_annotations,
        strip_docstrings=strip_docstrings,
        call_sequences=resolved_bools["call_sequences"],
        audit_tests=resolved_bools["audit_tests"],
        idioms=resolved_bools["idioms"],
        stop_shingles=resolved_bools["stop_shingles"],
        bag_of_tokens=resolved_bools["bag_of_tokens"],
        tfidf=resolved_bools["tfidf"],
        novel_pair_budget=novel_pair_budget,
        include_notebooks=resolved_bools["notebooks"],
        functions_only=resolved_bools["functions_only"],
        sliding_window=resolved_bools["sliding_window"],
        blind_indexing=resolved_bools["blind_indexing"],
        merge_subtrees=resolved_bools["merge_subtrees"],
        complex_expressions=resolved_bools["complex_expressions"],
        clause_level=resolved_bools["clause_level"],
        data_tables=resolved_bools["data_tables"],
        nms=resolved_bools["nms"],
        class_level=resolved_bools["class_level"],
        blind_literals=resolved_bools["blind_literals"],
        filter_boilerplate=resolved_bools["filter_boilerplate"],
        consistent_renaming=resolved_bools["consistent_renaming"],
        harvest_closures=resolved_bools["harvest_closures"],
        commutative=resolved_bools["commutative"],
        comprehensions=resolved_bools["comprehensions"],
        abstract_expressions=resolved_bools["abstract_expressions"],
        gapped_tolerance=resolved_bools["gapped_tolerance"],
    )


def _resolve_cli_closure_policy(
    args: argparse.Namespace, tool_cfg: Dict[str, Any]
) -> Tuple[Optional[str], bool]:
    """Resolves single-knob closure_strictness across CLI flag and loaded tool config."""
    cfg_strictness = tool_cfg.get("closure_strictness")
    has_cfg_closure = is_recognized_closure_strictness(cfg_strictness)
    cfg_resolved = (
        resolve_closure_strictness_mode(cfg_strictness)
        if cfg_strictness is not None
        else None
    )
    if args.closure_strictness is not None:
        cli_strictness_str = str(args.closure_strictness)
        resolved = resolve_closure_strictness_mode(cli_strictness_str)
        if has_cfg_closure and cfg_resolved != resolved:
            logger.warning(
                "Conflicting configuration: CLI flag --closure-strictness '%s' overrides "
                "configured closure_strictness='%s'",
                cli_strictness_str,
                cfg_strictness,
            )
        return resolved, True
    if has_cfg_closure:
        return cfg_resolved, True
    return None, False


def _determine_cli_exit_code(*, has_clones: bool, diagnostic_errors: int) -> int:
    """Computes CLI exit code separating usage errors (2) from diagnostic failures (3, 4)."""
    if diagnostic_errors > 0:
        return 4 if has_clones else 3
    return 1 if has_clones else 0


# INVARIANT (NO PROCESS-GLOBAL WARNING MUTATION IN LIBRARY CALLS):
# CPython's ``warnings.filters`` list is process-global and unsafe to mutate inside
# reusable library entrypoints (including programmatic ``main()`` calls from worker
# threads). Warning suppression for noisy target-repo syntax escapes is restricted
# exclusively to the standalone process entrypoint ``console_main()``.
def console_main(argv: Optional[Sequence[str]] = None) -> int:
    """Standalone console-script entrypoint that silences target-repo syntax escape warnings."""
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    warnings.filterwarnings(
        "ignore",
        message=r".*invalid escape sequence.*",
        category=DeprecationWarning,
    )
    return main(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Main CLI execution entrypoint (does not mutate process-global warnings.filters)."""
    return _main_impl(argv)


def _load_and_validate_cli_config(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Loads pyproject/tool configuration for the CLI target and validates --top overrides."""
    tool_cfg: Dict[str, Any] = {}
    target_arg = args.target
    try:
        if args.config:
            tool_cfg = load_tool_config(args.config)
        else:
            if target_arg:
                t_dir = (
                    target_arg
                    if os.path.isdir(target_arg)
                    else (os.path.dirname(target_arg) or ".")
                )
                if t_dir != ".":
                    tool_cfg = load_tool_config(repo_root=t_dir)
            if not tool_cfg:
                tool_cfg = load_tool_config()
    except ValueError as exc:
        parser.error(str(exc))

    if args.top is None and tool_cfg.get("top") is not None:
        raw_top = tool_cfg["top"]
        if isinstance(raw_top, (bool, float)):
            parser.error("--top must be a positive integer (> 0)")
        try:
            args.top = int(raw_top)
        except (ValueError, TypeError):
            parser.error("--top must be a positive integer (> 0)")
        if args.top <= 0:
            parser.error("--top must be a positive integer (> 0)")
    return tool_cfg


def _load_cli_baseline_calibration(
    args: argparse.Namespace,
    tool_cfg: Dict[str, Any],
    *,
    target: str,
    target_repo_root: str,
    git_worktree_root: str,
    use_color: bool,
) -> Tuple[Optional[BaselineFingerprints], Optional[Dict[str, Any]], Optional[str]]:
    """Preloads baseline fingerprints and checks whether stored corpus calibration aligns with target scope."""
    baseline_path = args.baseline or tool_cfg.get("baseline")
    if not (baseline_path and not args.record_baseline and os.path.exists(baseline_path)):
        return None, None, None
    preloaded_baseline = load_baseline(baseline_path)
    calib_dict = getattr(preloaded_baseline, "corpus_calibration", None)
    base_target = getattr(preloaded_baseline, "target", None)
    base_target_rel = getattr(preloaded_baseline, "target_repo_relative", None)
    target_val = target or getattr(args, "target", None) or target_repo_root
    base_offset, scan_offset = _derive_target_offsets(
        base_target, base_target_rel, git_worktree_root, target_val
    )
    if calib_dict and isinstance(calib_dict, dict) and (base_offset or "") != (scan_offset or ""):
        if args.format == "text":
            b_desc = base_offset if base_offset else "repository root"
            s_desc = scan_offset if scan_offset else "repository root"
            print(
                colorize(
                    f"Info: Active scan scope ({s_desc}) differs from baseline calibration scope ({b_desc}). "
                    f"Skipping baseline corpus calibration reuse to prevent shingle frequency skew.",
                    COLOR_YELLOW,
                    use_color,
                )
            )
        calib_dict = None
    return preloaded_baseline, calib_dict, scan_offset


def _emit_post_scan_calibration_diagnostics(
    args: argparse.Namespace,
    calib_dict: Optional[Dict[str, Any]],
    preloaded_baseline: Optional[BaselineFingerprints],
    *,
    git_worktree_root: str,
    use_color: bool,
) -> None:
    """Emits drift advisories in text mode and verbose calibration diagnostics (stderr in structured formats)."""
    if args.format == "text" and calib_dict and isinstance(calib_dict, dict):
        drift = calib_dict.get("unit_drift")
        if drift is not None and drift >= 0.20:
            curr_units = calib_dict.get("current_units")
            base_units = calib_dict.get("total_units")
            print(
                colorize(
                    f"Warning: Calibration drift detected: repository units drifted by {drift:.1%} from baseline calibration "
                    f"(current: {curr_units}, baseline: {base_units}). "
                    f"Consider re-running with --record-baseline to refresh calibration.",
                    COLOR_BOLD + COLOR_YELLOW,
                    use_color,
                )
            )
    if calib_dict is None and preloaded_baseline is None:
        return

    discarded_mismatch = (
        calib_dict.get("discarded_mismatch")
        if isinstance(calib_dict, dict)
        else (
            getattr(preloaded_baseline, "corpus_calibration", {}).get("discarded_mismatch")
            if preloaded_baseline
            and isinstance(getattr(preloaded_baseline, "corpus_calibration", None), dict)
            else None
        )
    )
    if discarded_mismatch and getattr(args, "verbose", False):
        print(
            colorize(
                f"Info: Corpus calibration was discarded due to configuration mismatch "
                f"({discarded_mismatch}); falling back to full corpus scan.",
                COLOR_YELLOW,
                use_color,
            ),
            file=sys.stderr,
        )

    base_commit_raw = (
        (calib_dict.get("recorded_commit") if isinstance(calib_dict, dict) else None)
        or getattr(preloaded_baseline, "recorded_commit", None)
    )
    if base_commit_raw and getattr(args, "verbose", False):
        base_commit = str(base_commit_raw)
        curr_commit = get_git_head_commit(repo_root=git_worktree_root)
        if curr_commit and base_commit.lower() != curr_commit.lower():
            print(
                colorize(
                    f"Info: Repository HEAD commit {curr_commit[:8]} differs from baseline recorded commit {base_commit[:8]}.",
                    COLOR_YELLOW,
                    use_color,
                ),
                file=sys.stderr if args.format != "text" else sys.stdout,
            )

    skipped_novel = (
        calib_dict.get("skipped_novel_shingles") if isinstance(calib_dict, dict) else None
    )
    if skipped_novel and getattr(args, "verbose", False):
        print(
            colorize(
                f"Info: {skipped_novel} high-density novel shingle(s) exceeded candidate pair budget during differential scan.",
                COLOR_YELLOW,
                use_color,
            ),
            file=sys.stderr if args.format != "text" else sys.stdout,
        )


def _handle_record_baseline_command(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    args: argparse.Namespace,
    *,
    target: str,
    threshold: float,
    recorded_calib: Optional[Dict[str, Any]],
    git_worktree_root: str,
    eff_cfg: EffectiveScanConfig,
) -> int:
    """Writes a new clone baseline file and prints size and calibration pruning metrics."""
    bp = record_baseline(
        clones,
        args.record_baseline,
        target,
        threshold,
        corpus_calibration=recorded_calib,
        repo_root=git_worktree_root,
    )
    file_size_info = ""
    try:
        bp_path = Path(bp)
        if bp_path.is_file():
            sz_kb = bp_path.stat().st_size / 1024.0
            sz_str = f"{sz_kb:.1f} KB" if sz_kb < 1024.0 else f"{sz_kb / 1024.0:.2f} MB"
            file_size_info = f" [{sz_str}]"
    except (OSError, ValueError):
        pass

    calib_info = ""
    if isinstance(recorded_calib, dict) and (
        recorded_calib.get("pruned_shingle_count", 0) > 0
        or recorded_calib.get("min_frequency", 1) > 1
    ):
        pruned = int(recorded_calib.get("pruned_shingle_count", 0))
        raw = int(recorded_calib.get("raw_shingle_count", pruned))
        ratio = recorded_calib.get("shingle_reduction_ratio")
        pct_val = (
            (ratio * 100.0)
            if ratio is not None
            else ((pruned / raw * 100.0) if raw > 0 else 0.0)
        )
        comp_ratio = recorded_calib.get("shingle_compression_ratio")
        comp_str = f", {comp_ratio:.2f}x compression" if comp_ratio is not None else ""
        mf = recorded_calib.get("min_frequency", eff_cfg.min_frequency)
        calib_info = (
            f" (Calibration: {pruned:,} of {raw:,} shingles pruned, "
            f"{pct_val:.1f}% reduction{comp_str} via min-frequency {mf})"
        )
    print(f"[OK] Recorded {len(clones)} clone baseline pair(s) to {bp}{file_size_info}{calib_info}")
    return 0


def _resolve_cli_diff_files(
    args: argparse.Namespace,
    *,
    git_worktree_root: str,
    target_repo_root: str,
) -> Optional[Sequence[str]]:
    """Collects and normalizes git-modified file paths when --diff-only is active."""
    if not args.diff_only:
        return None
    raw_diff_files = _safe_call_git_diff_helper(
        get_git_modified_files, args.since, git_worktree_root
    )
    if not raw_diff_files:
        mod_ranges = _safe_call_git_diff_helper(
            get_git_modified_line_ranges, args.since, git_worktree_root
        )
        if mod_ranges:
            raw_diff_files = list(mod_ranges.keys())
    if raw_diff_files:
        return _normalize_git_paths_for_target(
            raw_diff_files, git_worktree_root, target_repo_root
        )
    return []


class _CliRunOptions(NamedTuple):
    """Resolved target paths, thresholds, and refactoring policy flags for one CLI run."""

    target: str
    target_repo_root: str
    git_worktree_root: str
    threshold: float
    min_diff_overlap: float
    min_cluster_similarity: float
    linkage: str
    linkage_tolerance: float
    cfg_exemptions: Optional[List[Tuple[str, ...]]]
    method_binding: str
    replace_clones: bool
    type_merge_strategy: str
    cross_file_strategy: str
    shared_module_name: str
    closure_strictness: Optional[str]
    has_explicit_closure_cfg: bool
    non_suppressing_ctx_managers: Tuple[str, ...]


def _validate_cli_numeric_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Validates numeric and mutually incompatible CLI flags up front (exit code 2)."""
    if getattr(args, "diff_only", False) and (
        getattr(args, "prune_baseline", False) or getattr(args, "record_baseline", None)
    ):
        parser.error(
            "--diff-only cannot be combined with --prune-baseline or --record-baseline"
        )
    if args.top is not None and args.top <= 0:
        parser.error("--top must be a positive integer (> 0)")
    for flag_name, attr_name, min_bound in (
        ("--min-lines", "min_lines", 1),
        ("--min-tokens", "min_tokens", 1),
        ("--window-size", "window_size", 1),
        ("--min-expr-complexity", "min_expr_complexity", 1),
        ("--min-calibration-frequency", "min_calibration_frequency", 1),
        ("--workers", "workers", 1),
        ("--min-corpus-units", "min_corpus_units", 0),
        ("--novel-pair-budget", "novel_pair_budget", 0),
    ):
        val = getattr(args, attr_name, None)
        if val is not None and (isinstance(val, bool) or val < min_bound):
            parser.error(f"{flag_name} must be an integer >= {min_bound}")
    freq_val = getattr(args, "max_index_frequency", None)
    if freq_val is not None and (
        isinstance(freq_val, bool)
        or not isinstance(freq_val, (int, float))
        or not math.isfinite(freq_val)
        or freq_val < 0.0
        or freq_val > 1.0
    ):
        parser.error(
            f"--max-index-frequency must be a finite float in [0.0, 1.0], got {freq_val!r}"
        )


def _parse_float_option(
    parser: argparse.ArgumentParser,
    option_name: str,
    cli_value: Any,
    tool_cfg: Dict[str, Any],
    cfg_key: str,
    default: float,
) -> float:
    """Parses a finite float option from CLI or TOML config, failing cleanly on malformed inputs."""
    raw = cli_value if cli_value is not None else tool_cfg.get(cfg_key, default)
    if isinstance(raw, bool):
        parser.error(f"Invalid float value for '{option_name}': {raw!r}")
    try:
        parsed = float(raw)
    except (ValueError, TypeError):
        parser.error(f"Invalid float value for '{option_name}': {raw!r}")
    if not math.isfinite(parsed):
        parser.error(f"Non-finite float value for '{option_name}': {raw!r}")
    return parsed


def _resolve_cli_choice_options(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    tool_cfg: Dict[str, Any],
) -> str:
    """Resolves and validates format, sort_by, and linkage enum options from CLI/config."""
    choice_specs: Tuple[Tuple[str, str, str, Tuple[str, ...], str], ...] = (
        ("format", "output format", "text", ("text", "json", "sarif"), "'text', 'json', or 'sarif'"),
        (
            "sort_by",
            "sort_by strategy",
            "similarity",
            ("similarity", "priority", "sloc"),
            "'similarity', 'priority', or 'sloc'",
        ),
        (
            "linkage",
            "linkage strategy",
            "single",
            ("single", "complete", "quasi_complete", "average", "medoid", "centroid"),
            "'single', 'complete', 'quasi_complete', 'average', 'medoid', or 'centroid'",
        ),
    )
    resolved: Dict[str, str] = {}
    for key, label, default, valid_choices, expected_desc in choice_specs:
        cli_val = getattr(args, key, None)
        raw = cli_val if cli_val is not None else tool_cfg.get(key, default)
        if not isinstance(raw, str) or raw not in valid_choices:
            parser.error(f"Unsupported {label} {raw!r}. Expected {expected_desc}.")
        resolved[key] = raw
    args.format = resolved["format"]
    args.sort_by = resolved["sort_by"]
    return resolved["linkage"]


def _resolve_cli_run_options(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    tool_cfg: Dict[str, Any],
) -> _CliRunOptions:
    """Resolves scan paths, threshold, exemptions, and refactoring/closure policy options."""
    cfg_target = str(tool_cfg.get("target") or "")
    default_dir = (
        cfg_target
        if cfg_target and os.path.isdir(cfg_target)
        else (
            "pydoppelgangerhunt"
            if os.path.isdir("pydoppelgangerhunt")
            else ("src" if os.path.isdir("src") else ".")
        )
    )
    target = args.target or default_dir
    target_repo_root = (
        target if os.path.isdir(target) else (os.path.dirname(target) or ".")
    )
    git_root = _safe_call_git_diff_helper(get_git_repo_root, None, target_repo_root)
    git_worktree_root = (
        git_root if git_root and os.path.exists(git_root) else target_repo_root
    )
    threshold = _parse_float_option(
        parser, "threshold", args.threshold, tool_cfg, "threshold", 0.90
    )
    min_diff_overlap = _parse_float_option(
        parser,
        "min_diff_overlap",
        args.min_diff_overlap,
        tool_cfg,
        "min_diff_overlap",
        0.0,
    )
    min_cluster_similarity = _parse_float_option(
        parser,
        "min_cluster_similarity",
        args.min_cluster_similarity,
        tool_cfg,
        "min_cluster_similarity",
        threshold,
    )
    linkage = _resolve_cli_choice_options(parser, args, tool_cfg)
    linkage_tolerance = _parse_float_option(
        parser,
        "linkage_tolerance",
        args.linkage_tolerance,
        tool_cfg,
        "linkage_tolerance",
        0.0,
    )
    if linkage_tolerance < 0.0:
        parser.error(
            f"linkage_tolerance must be >= 0.0, got {linkage_tolerance!r}"
        )
    if (
        args.max_index_frequency is None
        and "max_index_frequency" in tool_cfg
        and tool_cfg["max_index_frequency"] is not None
    ):
        cfg_freq = _parse_float_option(
            parser,
            "max_index_frequency",
            None,
            tool_cfg,
            "max_index_frequency",
            0.25,
        )
        if cfg_freq < 0.0 or cfg_freq > 1.0:
            parser.error(
                f"max_index_frequency must be in [0.0, 1.0], got {cfg_freq!r}"
            )
    def _is_str_seq(val: Any, exact_len: Optional[int] = None) -> bool:
        return (
            not isinstance(val, (str, bytes, bytearray))
            and isinstance(val, Sequence)
            and (exact_len is None or len(val) == exact_len)
            and all(isinstance(el, str) for el in val)
        )

    if "exclude" in tool_cfg and tool_cfg["exclude"] is not None:
        raw_cfg_ex = tool_cfg["exclude"]
        if not _is_str_seq(raw_cfg_ex):
            parser.error(
                f"Invalid 'exclude' configuration value {raw_cfg_ex!r}; expected a list of strings"
            )
    cfg_exemptions: Optional[List[Tuple[str, ...]]] = None
    if "exemptions" in tool_cfg and tool_cfg["exemptions"] is not None:
        raw_ex_pairs = tool_cfg["exemptions"]
        if isinstance(raw_ex_pairs, (str, bytes, bytearray)) or not isinstance(
            raw_ex_pairs, Sequence
        ):
            parser.error(
                f"Invalid 'exemptions' configuration value {raw_ex_pairs!r}; expected a list of [a, b] string pairs"
            )
        parsed_pairs: List[Tuple[str, ...]] = []
        for pair in raw_ex_pairs:
            if not _is_str_seq(pair, exact_len=2):
                parser.error(
                    f"Invalid 'exemptions' entry {pair!r}; expected a 2-element list of strings"
                )
            parsed_pairs.append((pair[0], pair[1]))
        cfg_exemptions = parsed_pairs
    raw_binding = args.method_binding or str(tool_cfg.get("method_binding", "auto"))
    method_binding = raw_binding if raw_binding in ("auto", "method", "module") else "auto"
    replace_clones = args.replace_clones or bool(tool_cfg.get("replace_clones", False))
    raw_strategy = args.type_merge_strategy or str(
        tool_cfg.get("type_merge_strategy", "fallback_any")
    )
    type_merge_strategy = (
        raw_strategy if raw_strategy in ("fallback_any", "union") else "fallback_any"
    )
    raw_cross_file = args.cross_file_strategy or str(
        tool_cfg.get("cross_file_strategy", "auto")
    )
    if raw_cross_file == "none":
        raw_cross_file = "skip"
    cross_file_strategy = (
        raw_cross_file
        if raw_cross_file in ("auto", "shared_module", "host_module", "host", "shared", "skip")
        else "auto"
    )
    shared_module_name = str(
        args.shared_module_name or tool_cfg.get("shared_module_name", "_common.py")
    )
    closure_strictness, has_explicit_closure_cfg = _resolve_cli_closure_policy(
        args, tool_cfg
    )
    try:
        non_suppressing_ctx_managers = normalize_non_suppressing_ctx_managers(
            tool_cfg.get("non_suppressing_ctx_managers"),
            getattr(args, "non_suppressing_ctx_managers", ()),
        )
    except ValueError as exc:
        parser.error(str(exc))
    if closure_strictness == "lenient" and getattr(args, "patch", False):
        logger.info(
            "Lenient closure mode active; relaxing speculative unreferenced-sibling "
            "and pre-unit generator closure checks during refactoring while retaining "
            "captured-cell, intra-unit mutator, and referenced-sibling guards"
        )
    return _CliRunOptions(
        target=target,
        target_repo_root=target_repo_root,
        git_worktree_root=git_worktree_root,
        threshold=threshold,
        min_diff_overlap=min_diff_overlap,
        min_cluster_similarity=min_cluster_similarity,
        linkage=linkage,
        linkage_tolerance=linkage_tolerance,
        cfg_exemptions=cfg_exemptions,
        method_binding=method_binding,
        replace_clones=replace_clones,
        type_merge_strategy=type_merge_strategy,
        cross_file_strategy=cross_file_strategy,
        shared_module_name=shared_module_name,
        closure_strictness=closure_strictness,
        has_explicit_closure_cfg=has_explicit_closure_cfg,
        non_suppressing_ctx_managers=non_suppressing_ctx_managers,
    )


def _main_impl(argv: Optional[Sequence[str]] = None) -> int:
    """Executes CLI argument parsing, scanning, reporting, and patch emission."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _validate_cli_numeric_args(parser, args)

    target_arg = args.target
    if args.init:
        init_dir = target_arg if (target_arg and os.path.isdir(target_arg)) else "."
        cfg_target = init_tool_configuration(init_dir)
        print(f"[OK] Initialized pyDoppelgangerHunt configuration at {cfg_target}")
        return 0

    use_color = supports_color(args.color)
    tool_cfg = _load_and_validate_cli_config(parser, args)
    opts = _resolve_cli_run_options(parser, args, tool_cfg)

    preloaded_baseline, calib_dict, scan_offset = _load_cli_baseline_calibration(
        args,
        tool_cfg,
        target=opts.target,
        target_repo_root=opts.target_repo_root,
        git_worktree_root=opts.git_worktree_root,
        use_color=use_color,
    )
    eff_cfg = _resolve_effective_config(args, tool_cfg, calib_dict)

    if args.type4 and _run_type4_semantic_audit(
        opts.target,
        eff_cfg.excludes,
        args.strict_type4,
        use_color,
        stream=sys.stdout if args.format == "text" else sys.stderr,
    ):
        return 1

    mode_desc = _format_scan_mode_description(
        args,
        eff_cfg=eff_cfg,
        strip_annotations=eff_cfg.strip_annotations,
        strip_docstrings=eff_cfg.strip_docstrings,
        idioms_enabled=eff_cfg.idioms,
        call_seq_enabled=eff_cfg.call_sequences,
        audit_tests_enabled=eff_cfg.audit_tests,
        stop_shingles_enabled=eff_cfg.stop_shingles,
    )
    if args.format == "text":
        print(
            f"\nScanning '{opts.target}' for AST structural clones "
            f"(threshold >= {opts.threshold:.0%}, min_lines={eff_cfg.min_lines}, mode: {mode_desc})..."
        )
    sort_by = "priority" if args.priority else args.sort_by

    if calib_dict and isinstance(calib_dict, dict) and args.format == "text":
        active_calib_cfg = eff_cfg.to_calibration_config(args, scope=scan_offset)
        mismatch_reason = _find_calibration_mode_mismatch(
            calib_dict,
            target_scope=active_calib_cfg.get("scope"),
            **{k: v for k, v in active_calib_cfg.items() if k != "scope"},
        )
        if mismatch_reason is not None:
            calib_hash = str(
                calib_dict.get("config_hash")
                or getattr(preloaded_baseline, "config_hash", None)
                or ""
            )
            active_hash = compute_calibration_config_hash(active_calib_cfg)
            print(
                colorize(
                    f"Warning: Active scan configuration does not match baseline calibration config "
                    f"(baseline: {calib_hash[:8]}, active: {active_hash[:8]}). "
                    f"Calibration shingle frequencies may not align with active scan settings.",
                    COLOR_BOLD + COLOR_YELLOW,
                    use_color,
                )
            )

    diff_files = _resolve_cli_diff_files(
        args,
        git_worktree_root=opts.git_worktree_root,
        target_repo_root=opts.target_repo_root,
    )
    has_baseline_filter = bool(args.baseline or tool_cfg.get("baseline"))
    scan_top_n = (
        None
        if (has_baseline_filter or args.diff_only or args.record_baseline)
        else args.top
    )
    scan_res = scan_target(
        opts.target,
        repo_root=opts.git_worktree_root,
        diff_files=diff_files,
        min_lines=eff_cfg.min_lines,
        min_tokens=eff_cfg.min_tokens,
        threshold=opts.threshold,
        excludes=eff_cfg.excludes,
        functions_only=eff_cfg.functions_only,
        sliding_window=eff_cfg.sliding_window,
        window_size=eff_cfg.window_size,
        blind_indexing=eff_cfg.blind_indexing,
        merge_subtrees=eff_cfg.merge_subtrees,
        complex_expressions=eff_cfg.complex_expressions,
        min_expr_complexity=eff_cfg.min_expr_complexity,
        clause_level=eff_cfg.clause_level,
        data_tables=eff_cfg.data_tables,
        strip_annotations=eff_cfg.strip_annotations,
        nms=eff_cfg.nms,
        class_level=eff_cfg.class_level,
        blind_literals=eff_cfg.blind_literals,
        bag_of_tokens=eff_cfg.bag_of_tokens,
        filter_boilerplate=eff_cfg.filter_boilerplate,
        consistent_renaming=eff_cfg.consistent_renaming,
        tfidf=eff_cfg.tfidf,
        harvest_closures=eff_cfg.harvest_closures,
        commutative=eff_cfg.commutative,
        comprehensions=eff_cfg.comprehensions,
        idioms=eff_cfg.idioms,
        abstract_expressions=eff_cfg.abstract_expressions,
        gapped_tolerance=eff_cfg.gapped_tolerance,
        call_sequences=eff_cfg.call_sequences,
        audit_tests=eff_cfg.audit_tests,
        exemptions=opts.cfg_exemptions,
        workers=args.workers,
        sort_by=sort_by,
        top_n=scan_top_n,
        include_notebooks=eff_cfg.include_notebooks,
        strip_docstrings=eff_cfg.strip_docstrings,
        max_index_frequency=eff_cfg.max_index_frequency,
        filter_stop_shingles=eff_cfg.stop_shingles,
        min_corpus_size=eff_cfg.min_corpus_size,
        corpus_calibration=calib_dict,
        return_calibration=bool(args.record_baseline),
        min_frequency=eff_cfg.min_frequency,
        novel_pair_budget=eff_cfg.novel_pair_budget,
    )

    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]]
    recorded_calib: Optional[Dict[str, Any]] = None
    if isinstance(scan_res, tuple) and len(scan_res) == 2 and isinstance(scan_res[1], dict):
        clones, recorded_calib = scan_res
    elif isinstance(scan_res, list):
        clones = scan_res
    else:
        clones = []

    _emit_post_scan_calibration_diagnostics(
        args,
        calib_dict,
        preloaded_baseline,
        git_worktree_root=opts.git_worktree_root,
        use_color=use_color,
    )
    if args.record_baseline:
        return _handle_record_baseline_command(
            clones,
            args,
            target=opts.target,
            threshold=opts.threshold,
            recorded_calib=recorded_calib,
            git_worktree_root=opts.git_worktree_root,
            eff_cfg=eff_cfg,
        )

    clones, early_exit = _apply_baseline_and_diff_filters(
        clones,
        args,
        tool_cfg,
        target_repo_root=opts.target_repo_root,
        preloaded_baseline=preloaded_baseline,
        target=opts.target,
        repo_root=opts.git_worktree_root,
        min_diff_overlap=opts.min_diff_overlap,
    )
    if early_exit is not None:
        return early_exit
    if args.top is not None and 0 < args.top < len(clones):
        clones = clones[: args.top]

    cluster_enabled = (
        bool(args.cluster)
        if args.cluster is not None
        else bool(tool_cfg.get("cluster", False))
    )
    args.cluster = cluster_enabled
    families: Optional[List[Dict[str, Any]]] = None
    if cluster_enabled:
        families = cluster_clone_families(
            clones,
            linkage=opts.linkage,
            min_similarity_floor=opts.min_cluster_similarity,
            linkage_tolerance=opts.linkage_tolerance,
        )

    stats: Optional[Dict[str, Any]] = None
    if args.stats or args.summary or args.html:
        stats = compute_repository_dry_stats(
            opts.target,
            clones,
            excludes=eff_cfg.excludes,
            include_notebooks=eff_cfg.include_notebooks,
            audit_tests=eff_cfg.audit_tests,
        )
        if args.summary:
            _write_artifact_file(
                args.summary,
                format_markdown_summary(stats, opts.target),
                "SUMMARY",
                args.format == "text",
            )

    cov_data: Dict[str, Set[int]] = (
        read_coverage_data(args.coverage) if args.coverage else {}
    )
    with heuristic_ctx_manager_session(), analysis_session():
        return _emit_scan_artifacts_and_report(
            args=args,
            clones=clones,
            target=opts.target,
            threshold=opts.threshold,
            sort_by=sort_by,
            families=families,
            stats=stats,
            cov_data=cov_data,
            use_color=use_color,
            git_worktree_root=opts.git_worktree_root,
            audit_tests_enabled=eff_cfg.audit_tests,
            type_merge_strategy=opts.type_merge_strategy,
            replace_clones=opts.replace_clones,
            method_binding=opts.method_binding,
            cross_file_strategy=opts.cross_file_strategy,
            shared_module_name=opts.shared_module_name,
            closure_strictness=opts.closure_strictness,
            has_explicit_closure_cfg=opts.has_explicit_closure_cfg,
            non_suppressing_ctx_managers=opts.non_suppressing_ctx_managers,
        )


def _emit_scan_artifacts_and_report(
    *,
    args: argparse.Namespace,
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    target: str,
    threshold: float,
    sort_by: str,
    families: Optional[List[Dict[str, Any]]],
    stats: Optional[Dict[str, Any]],
    cov_data: Dict[str, Set[int]],
    use_color: bool,
    git_worktree_root: str,
    audit_tests_enabled: bool,
    type_merge_strategy: str,
    replace_clones: bool,
    method_binding: str,
    cross_file_strategy: str,
    shared_module_name: str,
    closure_strictness: Optional[str],
    non_suppressing_ctx_managers: Tuple[str, ...],
    has_explicit_closure_cfg: bool = False,
) -> int:
    """Emits HTML/patch/annotation artifacts and structured or text scan reports."""
    diagnostic_errors = 0

    def _record_diagnostic_error() -> None:
        nonlocal diagnostic_errors
        diagnostic_errors += 1

    if args.html:
        html_report = generate_html_report(
            clones,
            target,
            threshold,
            families=families,
            stats=stats,
            repo_root=git_worktree_root,
            closure_strictness=closure_strictness,
            non_suppressing_ctx_managers=non_suppressing_ctx_managers,
            on_diagnostic_error=_record_diagnostic_error,
        )
        _write_artifact_file(args.html, html_report, "HTML", args.format == "text")

    if args.patch:
        patch_closure_strictness = (
            None if not has_explicit_closure_cfg else closure_strictness
        )
        patch_text = (
            generate_refactoring_patch(
                clones,
                repo_root=git_worktree_root,
                type_merge_strategy=type_merge_strategy,
                replace_clones=replace_clones,
                method_binding=method_binding,
                cross_file_strategy=cross_file_strategy,
                shared_module_name=shared_module_name,
                closure_strictness=patch_closure_strictness,
                non_suppressing_ctx_managers=non_suppressing_ctx_managers,
                on_diagnostic_error=_record_diagnostic_error,
            )
            if clones
            else ""
        )
        _write_artifact_file(args.patch, patch_text, "PATCH", args.format == "text")
    elif args.replace_clones and args.format == "text":
        print(
            colorize(
                "Warning: --replace-clones specified without --patch; no patch will be generated.",
                COLOR_BOLD + COLOR_YELLOW,
                use_color,
            )
        )

    if args.github_annotations and clones:
        annotations = format_github_annotations(clones, repo_root=git_worktree_root)
        if annotations:
            ann_stream = (
                sys.stderr
                if (args.format != "text" and not args.output)
                else sys.stdout
            )
            print("\n".join(annotations), file=ann_stream)

    def _emit_diagnostic_error_summary() -> None:
        if diagnostic_errors > 0:
            print(
                f"Warning: {diagnostic_errors} internal diagnostic error(s) occurred while "
                f"rendering clone pair suggestions, diffs, HTML cards, or patches; see logs for details.",
                file=sys.stderr,
            )

    if args.format in ("sarif", "json"):
        report_data = (
            format_sarif_report(clones, target, threshold, repo_root=git_worktree_root)
            if args.format == "sarif"
            else format_json_report(clones, target, threshold, families=families, stats=stats)
        )
        emit_structured_report(
            report_data, "SARIF 2.1.0" if args.format == "sarif" else "JSON", args.output
        )
        _emit_diagnostic_error_summary()
        return _determine_cli_exit_code(
            has_clones=bool(clones),
            diagnostic_errors=diagnostic_errors,
        )

    if stats and args.stats:
        _render_dry_scorecard(stats, use_color)

    if not clones:
        ok_msg = colorize(
            f"[OK] No structural code clones found with similarity >= {threshold:.0%}. Codebase is DRY!",
            COLOR_BOLD + COLOR_GREEN,
            use_color,
        )
        print(ok_msg)
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as fh:
                fh.write(
                    f"[OK] No structural code clones found with similarity >= {threshold:.0%}. Codebase is DRY!\n"
                )
        _emit_diagnostic_error_summary()
        return _determine_cli_exit_code(
            has_clones=False,
            diagnostic_errors=diagnostic_errors,
        )

    report_lines = _render_text_violations(
        clones,
        threshold,
        sort_by,
        args=args,
        families=families,
        cov_data=cov_data,
        use_color=use_color,
        target_repo_root=git_worktree_root,
        audit_tests_enabled=audit_tests_enabled,
        closure_strictness=closure_strictness,
        non_suppressing_ctx_managers=non_suppressing_ctx_managers,
        on_diagnostic_error=_record_diagnostic_error,
    )

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as fh:
            fh.write("\n".join(report_lines) + "\n")

    _emit_diagnostic_error_summary()

    return _determine_cli_exit_code(
        has_clones=True,
        diagnostic_errors=diagnostic_errors,
    )


if __name__ == "__main__":
    sys.exit(console_main())
