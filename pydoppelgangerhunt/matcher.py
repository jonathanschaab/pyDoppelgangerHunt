"""Clone matching algorithms, SourcererCC bound pruning, and target scanner."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union, overload

from pydoppelgangerhunt.canonical_path import (
    CanonicalPathResolver,
    build_diff_path_keys,
    normalize_lexical_posix,
)
from pydoppelgangerhunt.config import (
    canonical_path_key,
    find_python_files,
)
from pydoppelgangerhunt.git_diff import get_git_repo_root
from pydoppelgangerhunt.source_lines import (
    coerce_unit_file_str,
    parse_unit_coord,
    resolve_unit_line_bounds,
    unit_file_str,
)
from pydoppelgangerhunt._baseline_calibration import (
    _safe_bool,
    _safe_index_frequency,
    _safe_int,
    _safe_min_corpus,
    _safe_total_units,
    normalize_calibration_max_index_frequency,
)
from pydoppelgangerhunt.baseline import (
    HARVEST_BOOLEAN_MODES,
    compute_calibration_config_hash,
)
from pydoppelgangerhunt.parser import harvest_file_units

logger = logging.getLogger(__name__)

MAX_NOVEL_SHINGLE_PAIR_BUDGET: int = 10_000

DEFAULT_STOP_SHINGLES: Set[Tuple[str, ...]] = {
    # Main guard boilerplate: if __name__ == "__main__":
    ("Module", "If", "Compare"),
    ("If", "Compare", "Pass"),
    ("If", "Compare", "Expr"),
    ("Compare", "Pass", "VAR"),
    ("Compare", "Expr", "VAR"),
    ("Pass", "VAR", "Eq"),
    ("VAR", "Eq", "CONST_str"),
    ("Eq", "CONST_str", "Load"),
    ("Eq", "CONST_str", "Call"),
    # Standard logger & logging calls:
    ("Module", "Expr", "Call"),
    ("Expr", "Call", "ATTR"),
    ("Call", "ATTR", "CONST_str"),
    ("Call", "ATTR", "VAR"),
    ("ATTR", "CONST_str", "VAR"),
    ("ATTR", "VAR", "VAR"),
    ("ATTR", "VAR", "Load"),
    ("Call", "Load", "ATTR"),
    ("Load", "Call", "ATTR"),
    ("Load", "ATTR", "VAR"),
    # Standard try/except error handling & logging / pass:
    ("Module", "Try", "Pass"),
    ("Module", "Try", "Expr"),
    ("Try", "Pass", "ExceptHandler"),
    ("Try", "Expr", "ExceptHandler"),
    ("Pass", "ExceptHandler", "VAR"),
    ("ExceptHandler", "VAR", "Pass"),
    ("ExceptHandler", "VAR", "Expr"),
    ("ExceptHandler", "Call", "VAR"),
    ("Expr", "ExceptHandler", "Call"),
    # Exception raising boilerplate:
    ("Module", "Raise", "Call"),
    ("Raise", "Call", "VAR"),
}


def get_boilerplate_stop_shingles() -> Set[Tuple[str, ...]]:
    """Returns a copy of the default set of boilerplate stop-shingles."""
    return set(DEFAULT_STOP_SHINGLES)


def _normalize_matcher_file(file_str: Any) -> str:
    """Normalizes unit file path string (or os.PathLike) for robust matching, preserving cell anchors."""
    return canonical_path_key(coerce_unit_file_str(file_str), strip_anchor=False)


def _split_exemption_endpoint(ep: str) -> Tuple[str, Optional[str]]:
    """Splits an exemption endpoint into (file_path, symbol_name), accounting for Windows drive letters, colon-containing directory names, and colon-containing unit names."""
    if ":" not in ep:
        return ep, None
    drive_start = 2 if (len(ep) >= 3 and ep[0].isalpha() and ep[1] == ":" and ep[2] in ("/", "\\")) else 0
    last_sep = max(ep.rfind("/"), ep.rfind("\\"))
    search_start = max(drive_start, last_sep + 1)
    colon_idx = ep.find(":", search_start)
    if colon_idx < 0:
        return ep, None
    f_part = ep[:colon_idx]
    sym_part = ep[colon_idx + 1 :]
    if not f_part or not sym_part or "/" in sym_part or "\\" in sym_part:
        return ep, None
    return f_part, sym_part


def _normalize_exemption_endpoint(
    ep: str, repo_root: Optional[Union[str, Path]] = None
) -> str:
    """Normalizes an exemption endpoint by normalizing the file portion relative to repo root."""
    f_part, sym_part = _split_exemption_endpoint(ep)
    if repo_root is not None:
        try:
            p = Path(f_part)
            if p.is_absolute():
                f_part = str(p.resolve().relative_to(Path(repo_root).resolve()))
        except (ValueError, OSError):
            pass
    norm_file = _normalize_matcher_file(f_part)
    if sym_part is not None:
        return f"{norm_file}:{sym_part}"
    return norm_file


def _sorted_pair(a: str, b: str) -> Tuple[str, str]:
    """Returns an order-invariant sorted 2-tuple of two string keys."""
    return (a, b) if a <= b else (b, a)


def _shingle_sort_key(k: Any) -> Tuple[int, Any]:
    """Fast, deterministic sort key for shingle indexing without JSON serialization overhead."""
    if isinstance(k, tuple):
        return (0, tuple((type(x).__name__, x if isinstance(x, (int, float, str)) else str(x)) for x in k))
    return (1, str(k))




_BOUND_EPS = 1e-12


def lcs_alignment_similarity(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    threshold: Optional[float] = None,
) -> float:
    """Computes CCAligner-style Longest Common Subsequence alignment similarity between two token sequences."""
    if not tokens_a or not tokens_b:
        return 0.0
    len_a = len(tokens_a)
    len_b = len(tokens_b)
    # SourcererCC theoretical upper-bound check: max possible similarity
    max_possible = (2.0 * min(len_a, len_b)) / (len_a + len_b)
    if threshold is not None and max_possible + _BOUND_EPS < threshold:
        return 0.0

    if len_a < len_b:
        tokens_a, tokens_b = tokens_b, tokens_a
        len_a, len_b = len_b, len_a
    m = len_b
    dp = [0] * (m + 1)
    for tok_a in tokens_a:
        prev = 0
        for j in range(1, m + 1):
            temp = dp[j]
            if tok_a == tokens_b[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = temp
    return (2.0 * dp[m]) / (len_a + len_b)


def call_sequence_similarity(seq1: Sequence[str], seq2: Sequence[str]) -> float:
    """Computes sequence alignment similarity between two function/method call traces."""
    if not seq1 or not seq2:
        return 0.0
    return lcs_alignment_similarity(seq1, seq2)


def jaccard_similarity(set_a: Set[Any], set_b: Set[Any]) -> float:
    """Computes Jaccard similarity score between two shingle sets."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return intersection / union if union > 0 else 0.0


def tfidf_multiset_jaccard_similarity(
    vec_a: Dict[Any, int], vec_b: Dict[Any, int], idf_weights: Dict[Any, float]
) -> float:
    """Computes TF-IDF weighted multiset Jaccard similarity between two token frequency vectors."""
    if not vec_a or not vec_b:
        return 0.0
    all_keys = set(vec_a.keys()).union(vec_b.keys())
    intersection_sum = sum(
        min(vec_a.get(k, 0), vec_b.get(k, 0)) * idf_weights.get(k, 1.0) for k in all_keys
    )
    union_sum = sum(
        max(vec_a.get(k, 0), vec_b.get(k, 0)) * idf_weights.get(k, 1.0) for k in all_keys
    )
    return intersection_sum / union_sum if union_sum > 0 else 0.0


def multiset_jaccard_similarity(vec_a: Dict[str, int], vec_b: Dict[str, int]) -> float:
    """Computes multiset Jaccard (Ruzicka) similarity between two token frequency vectors."""
    return tfidf_multiset_jaccard_similarity(vec_a, vec_b, idf_weights={})


def tfidf_jaccard_similarity(
    set_a: Set[Any], set_b: Set[Any], idf_weights: Dict[Any, float]
) -> float:
    """Computes TF-IDF weighted Jaccard similarity between two shingle sets."""
    if not idf_weights:
        return jaccard_similarity(set_a, set_b)
    return tfidf_multiset_jaccard_similarity(
        dict.fromkeys(set_a, 1), dict.fromkeys(set_b, 1), idf_weights
    )


def compute_pair_similarity(
    u1: Dict[str, Any],
    u2: Dict[str, Any],
    *,
    bag_of_tokens: bool = False,
    tfidf: bool = False,
    gapped_tolerance: bool = False,
    call_sequences: bool = False,
    idf_weights: Optional[Dict[Any, float]] = None,
    threshold: Optional[float] = None,
) -> float:
    """Computes similarity between two code units under configured metric."""
    if call_sequences:
        c1 = u1.get("calls", [])
        c2 = u2.get("calls", [])
        if len(c1) >= 3 and len(c2) >= 3:
            return call_sequence_similarity(c1, c2)
        return 0.0

    len1 = u1.get("token_count", len(u1.get("tokens", [])))
    len2 = u2.get("token_count", len(u2.get("tokens", [])))
    if threshold is not None and not tfidf:
        if (gapped_tolerance or bag_of_tokens) and len1 > 0 and len2 > 0:
            max_possible = (2.0 * min(len1, len2)) / (len1 + len2)
            if max_possible + _BOUND_EPS < threshold:
                return 0.0
        elif not gapped_tolerance and not bag_of_tokens:
            s1_len = len(u1.get("shingles") or ())
            s2_len = len(u2.get("shingles") or ())
            if s1_len > 0 and s2_len > 0:
                if (min(s1_len, s2_len) / max(s1_len, s2_len)) + _BOUND_EPS < threshold:
                    return 0.0

    if tfidf and idf_weights is not None:
        if bag_of_tokens:
            return tfidf_multiset_jaccard_similarity(
                u1.get("vector", {}), u2.get("vector", {}), idf_weights
            )
        return tfidf_jaccard_similarity(
            u1.get("shingles", set()), u2.get("shingles", set()), idf_weights
        )
    if gapped_tolerance:
        # SourcererCC Theorem: LCS similarity >= T requires Multiset Jaccard >= T / (2 - T)
        if threshold is not None and 0 < threshold < 2.0 and u1.get("vector") and u2.get("vector"):
            min_m_jaccard = threshold / (2.0 - threshold)
            m_jaccard = multiset_jaccard_similarity(u1.get("vector", {}), u2.get("vector", {}))
            if m_jaccard + _BOUND_EPS < min_m_jaccard:
                return 0.0
        return lcs_alignment_similarity(
            u1.get("tokens", []), u2.get("tokens", []), threshold=threshold
        )
    if bag_of_tokens:
        return multiset_jaccard_similarity(u1.get("vector", {}), u2.get("vector", {}))
    return jaccard_similarity(u1.get("shingles", set()), u2.get("shingles", set()))


def _update_merged_unit_columns(
    target_unit: Dict[str, Any],
    donor_unit: Dict[str, Any],
    target_start: int,
    target_end: int,
    donor_start: int,
    donor_end: int,
) -> None:
    """Propagates outer column boundaries when merging two adjacent or overlapping units."""
    for key, aliases, d_pos, t_pos, is_expanded, agg in (
        ("start_col", ("start_col_offset", "col_offset"), donor_start, target_start, donor_start < target_start, min),
        ("end_col", ("end_col_offset",), donor_end, target_end, donor_end > target_end, max),
    ):
        donor_val = parse_unit_coord(donor_unit, key, default=None)
        if is_expanded:
            target_unit[key] = donor_val
            for alias in aliases:
                target_unit.pop(alias, None)
        elif d_pos == t_pos:
            curr_val = parse_unit_coord(target_unit, key, default=None)
            if curr_val is not None and donor_val is not None:
                target_unit[key] = agg(curr_val, donor_val)
                for alias in aliases:
                    target_unit.pop(alias, None)
            elif curr_val is not None:
                # donor_val is None (unbounded): widen target boundary to unbounded
                target_unit[key] = None
                for alias in aliases:
                    target_unit.pop(alias, None)


def _check_column_bounds_relationship(
    p_start: int,
    p_end: int,
    c_start: int,
    c_end: int,
    p_unit: Dict[str, Any],
    c_unit: Dict[str, Any],
) -> Tuple[bool, bool]:
    """Evaluates whether child unit columns are enclosed within and/or strictly smaller than parent.

    Returns:
        A tuple of (is_enclosed, is_strictly_smaller).
    """
    p_sc = parse_unit_coord(p_unit, "start_col", default=None)
    c_sc = parse_unit_coord(c_unit, "start_col", default=None)
    p_ec = parse_unit_coord(p_unit, "end_col", default=None)
    c_ec = parse_unit_coord(c_unit, "end_col", default=None)

    if c_start == p_start and p_sc is not None:
        eff_c_sc = 0 if c_sc is None else c_sc
        if eff_c_sc < p_sc:
            return False, False

    if c_end == p_end and p_ec is not None:
        if c_ec is None or c_ec > p_ec:
            return False, False

    strictly_smaller = (
        (c_start == p_start and p_sc is not None and c_sc is not None and c_sc > p_sc)
        or (c_end == p_end and p_ec is not None and c_ec is not None and c_ec < p_ec)
    )
    return True, strictly_smaller


_NON_MERGEABLE_UNIT_KINDS = frozenset(
    {"complex_expr", "comprehension", "class", "data_table", "closure"}
)
_NON_MERGEABLE_NAME_PREFIXES = ("expr:", "comp:", "class:", "data_table:")


def _merge_owner_prefix(
    unit: Dict[str, Any],
) -> Optional[Tuple[Optional[str], Optional[int], str]]:
    """Returns the enclosing owner identity (class, class_start, fn_prefix), or None if non-mergeable."""
    kind = str(unit.get("kind") or unit.get("type") or "")
    name = str(unit.get("name") or "")
    if (
        not name
        or kind in _NON_MERGEABLE_UNIT_KINDS
        or name.startswith(_NON_MERGEABLE_NAME_PREFIXES)
    ):
        return None
    fn_owner = name.rsplit(":", 1)[0] if ":" in name else name
    enc_class_raw = unit.get("enclosing_class")
    enc_class = str(enc_class_raw) if enc_class_raw else None
    enc_class_start = parse_unit_coord(unit, "enclosing_class_start", default=None)
    return (enc_class, enc_class_start, fn_owner)


def _merge_overlapping_sequence(
    first_seq: List[Any], second_seq: List[Any]
) -> Tuple[List[Any], int]:
    """Concatenates two ordered sequences from overlapping spans without duplicating suffix-prefix overlap."""
    max_ov = min(len(first_seq), len(second_seq))
    for ov in range(max_ov, 0, -1):
        if first_seq[-ov:] == second_seq[:ov]:
            return first_seq + second_seq[ov:], ov
    return first_seq + second_seq, 0


def _merge_unit_into(
    target_unit: Dict[str, Any],
    donor_unit: Dict[str, Any],
    target_start: int,
    target_end: int,
    donor_start: int,
    donor_end: int,
    fn_prefix: str,
) -> None:
    """Merges donor unit boundaries, tokens, shingles, vectors, and hashes into target_unit in place."""
    t_sc = parse_unit_coord(target_unit, "start_col", default=None)
    t_ec = parse_unit_coord(target_unit, "end_col", default=None)
    d_sc = parse_unit_coord(donor_unit, "start_col", default=None)
    d_ec = parse_unit_coord(donor_unit, "end_col", default=None)
    t_order = (
        target_start,
        t_sc if t_sc is not None else -1,
        -target_end,
        (0, 0) if t_ec is None else (1, -t_ec),
    )
    d_order = (
        donor_start,
        d_sc if d_sc is not None else -1,
        -donor_end,
        (0, 0) if d_ec is None else (1, -d_ec),
    )
    if t_order <= d_order:
        first_u, first_s, first_e, first_sc, first_ec = (
            target_unit,
            target_start,
            target_end,
            t_sc,
            t_ec,
        )
        second_u, second_s, second_e, second_sc, second_ec = (
            donor_unit,
            donor_start,
            donor_end,
            d_sc,
            d_ec,
        )
    else:
        first_u, first_s, first_e, first_sc, first_ec = (
            donor_unit,
            donor_start,
            donor_end,
            d_sc,
            d_ec,
        )
        second_u, second_s, second_e, second_sc, second_ec = (
            target_unit,
            target_start,
            target_end,
            t_sc,
            t_ec,
        )

    first_tokens = list(first_u.get("tokens") or [])
    second_tokens = list(second_u.get("tokens") or [])
    first_calls = list(first_u.get("calls") or [])
    second_calls = list(second_u.get("calls") or [])
    v_a = first_u.get("vector") or {}
    v_b = second_u.get("vector") or {}

    spans_overlap = _spans_overlap_2d(
        first_s, first_e, first_u, second_s, second_e, second_u
    )
    col_enclosed = (
        _check_column_bounds_relationship(
            first_s, first_e, second_s, second_e, first_u, second_u
        )[0]
        if spans_overlap
        else False
    )
    unbounded_second_exceeds_first = (
        (first_s == second_s and first_sc is not None and second_sc is None)
        or (first_e == second_e and first_ec is not None and second_ec is None)
    )
    contains_second = (
        spans_overlap
        and first_s <= second_s
        and second_e <= first_e
        and col_enclosed
        and not unbounded_second_exceeds_first
    )

    if contains_second:
        merged_tokens = first_tokens if first_tokens else second_tokens
        merged_calls = first_calls if first_calls else second_calls
        merged_vec = dict(v_a) if v_a else dict(v_b)
    elif spans_overlap:
        merged_tokens, tok_ov = _merge_overlapping_sequence(first_tokens, second_tokens)
        merged_calls, _ = _merge_overlapping_sequence(first_calls, second_calls)
        if tok_ov > 0 and v_a and v_b:
            ov_counts: Dict[Any, int] = {}
            for tok in first_tokens[-tok_ov:]:
                ov_counts[tok] = ov_counts.get(tok, 0) + 1
            merged_vec = {}
            for k in set(v_a).union(v_b):
                val = v_a.get(k, 0) + v_b.get(k, 0) - ov_counts.get(k, 0)
                if val > 0:
                    merged_vec[k] = val
        elif v_a and v_b:
            merged_vec = {
                k: max(v_a.get(k, 0), v_b.get(k, 0)) for k in set(v_a).union(v_b)
            }
        else:
            merged_vec = dict(v_a) if v_a else dict(v_b)
    else:
        merged_tokens = first_tokens + second_tokens
        merged_calls = first_calls + second_calls
        merged_vec = {k: v_a.get(k, 0) + v_b.get(k, 0) for k in set(v_a).union(v_b)}

    _update_merged_unit_columns(
        target_unit, donor_unit, target_start, target_end, donor_start, donor_end
    )
    target_unit["start"] = min(target_start, donor_start)
    target_unit["end"] = max(target_end, donor_end)
    target_unit.pop("lineno", None)
    target_unit.pop("end_lineno", None)
    target_unit["lines"] = target_unit["end"] - target_unit["start"] + 1
    target_unit["shingles"] = set(target_unit.get("shingles") or set()).union(
        donor_unit.get("shingles") or set()
    )
    target_unit["tokens"] = merged_tokens
    target_unit["token_count"] = (
        len(merged_tokens)
        if merged_tokens
        else max(
            int(target_unit.get("token_count") or 0),
            int(donor_unit.get("token_count") or 0),
        )
    )
    if merged_tokens:
        target_unit["structural_hash"] = hashlib.sha256(
            " ".join(merged_tokens).encode("utf-8")
        ).hexdigest()[:16]
    else:
        target_unit.pop("structural_hash", None)
    if "calls" in target_unit or "calls" in donor_unit:
        target_unit["calls"] = merged_calls
    target_unit["name"] = f"{fn_prefix}:merged_{target_unit['start']}-{target_unit['end']}"
    target_unit["vector"] = merged_vec


def _spans_overlap_2d(
    u1_start: int,
    u1_end: int,
    u1: Dict[str, Any],
    u2_start: int,
    u2_end: int,
    u2: Dict[str, Any],
) -> bool:
    """Returns True when two unit spans overlap in (line, col) coordinates."""
    if u1_end < u2_start or u2_end < u1_start:
        return False
    u1_sc = parse_unit_coord(u1, "start_col", default=None)
    u1_ec = parse_unit_coord(u1, "end_col", default=None)
    u2_sc = parse_unit_coord(u2, "start_col", default=None)
    u2_ec = parse_unit_coord(u2, "end_col", default=None)
    if u1_end == u2_start and u1_ec is not None and u2_sc is not None and u1_ec <= u2_sc:
        return False
    if u2_end == u1_start and u2_ec is not None and u1_sc is not None and u2_ec <= u1_sc:
        return False
    return True


def merge_adjacent_clones(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    line_tolerance: int = 2,
    threshold: Optional[float] = None,
    bag_of_tokens: bool = False,
    tfidf: bool = False,
    idf_weights: Optional[Dict[Any, float]] = None,
    gapped_tolerance: bool = False,
    call_sequences: bool = False,
) -> List[Tuple[float, Dict[str, Any], Dict[str, Any]]]:
    """Merges adjacent and overlapping clone pairs into maximal continuous clone regions."""
    if not clones:
        return []

    canonical: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    for sim, u1, u2 in clones:
        f1 = _normalize_matcher_file(u1.get("file"))
        f2 = _normalize_matcher_file(u2.get("file"))
        k1 = (f1, resolve_unit_line_bounds(u1)[0], str(u1.get("name") or ""))
        k2 = (f2, resolve_unit_line_bounds(u2)[0], str(u2.get("name") or ""))
        if k1 <= k2:
            canonical.append((sim, dict(u1), dict(u2)))
        else:
            canonical.append((sim, dict(u2), dict(u1)))

    merged_clones = canonical
    changed = True

    while changed:
        changed = False
        new_clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
        skip: Set[int] = set()

        for i, (sim_a, u1_a, u2_a) in enumerate(merged_clones):
            if i in skip:
                continue

            current_u1 = dict(u1_a)
            current_u2 = dict(u2_a)
            merged_with_any = False

            for j in range(i + 1, len(merged_clones)):
                if j in skip:
                    continue
                _sim_b, u1_b, u2_b = merged_clones[j]

                f1_curr = _normalize_matcher_file(current_u1.get("file"))
                f1_b = _normalize_matcher_file(u1_b.get("file"))
                f2_curr = _normalize_matcher_file(current_u2.get("file"))
                f2_b = _normalize_matcher_file(u2_b.get("file"))
                if f1_curr != f1_b or f2_curr != f2_b:
                    continue

                fn1_a = _merge_owner_prefix(current_u1)
                fn1_b = _merge_owner_prefix(u1_b)
                fn2_a = _merge_owner_prefix(current_u2)
                fn2_b = _merge_owner_prefix(u2_b)
                if (
                    fn1_a is None
                    or fn2_a is None
                    or fn1_a != fn1_b
                    or fn2_a != fn2_b
                ):
                    continue

                u1_b_start, u1_b_end = resolve_unit_line_bounds(u1_b)
                curr_u1_start, curr_u1_end = resolve_unit_line_bounds(current_u1)

                u2_b_start, u2_b_end = resolve_unit_line_bounds(u2_b)
                curr_u2_start, curr_u2_end = resolve_unit_line_bounds(current_u2)

                adj1 = (u1_b_start <= curr_u1_end + line_tolerance) and (
                    u1_b_end >= curr_u1_start - line_tolerance
                )
                adj2 = (u2_b_start <= curr_u2_end + line_tolerance) and (
                    u2_b_end >= curr_u2_start - line_tolerance
                )

                if not (adj1 and adj2):
                    continue

                if f1_curr == f2_curr and not _spans_overlap_2d(
                    curr_u1_start,
                    curr_u1_end,
                    current_u1,
                    curr_u2_start,
                    curr_u2_end,
                    current_u2,
                ):
                    cand_u1 = dict(current_u1)
                    cand_u2 = dict(current_u2)
                    _update_merged_unit_columns(
                        cand_u1,
                        u1_b,
                        curr_u1_start,
                        curr_u1_end,
                        u1_b_start,
                        u1_b_end,
                    )
                    _update_merged_unit_columns(
                        cand_u2,
                        u2_b,
                        curr_u2_start,
                        curr_u2_end,
                        u2_b_start,
                        u2_b_end,
                    )
                    if _spans_overlap_2d(
                        min(curr_u1_start, u1_b_start),
                        max(curr_u1_end, u1_b_end),
                        cand_u1,
                        min(curr_u2_start, u2_b_start),
                        max(curr_u2_end, u2_b_end),
                        cand_u2,
                    ):
                        continue

                _merge_unit_into(
                    current_u1, u1_b, curr_u1_start, curr_u1_end, u1_b_start, u1_b_end, fn1_a[2]
                )
                _merge_unit_into(
                    current_u2, u2_b, curr_u2_start, curr_u2_end, u2_b_start, u2_b_end, fn2_a[2]
                )

                skip.add(j)
                changed = True
                merged_with_any = True

            if merged_with_any:
                combined_sim = compute_pair_similarity(
                    current_u1,
                    current_u2,
                    bag_of_tokens=bag_of_tokens,
                    tfidf=tfidf,
                    gapped_tolerance=gapped_tolerance,
                    call_sequences=call_sequences,
                    idf_weights=idf_weights,
                )
            else:
                combined_sim = sim_a
            new_clones.append((combined_sim, current_u1, current_u2))

        merged_clones = new_clones

    if threshold is not None:
        merged_clones = [c for c in merged_clones if c[0] >= threshold]

    merged_clones.sort(key=lambda x: x[0], reverse=True)
    return merged_clones


def suppress_subclones(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    sim_tolerance: float = 0.05,
) -> List[Tuple[float, Dict[str, Any], Dict[str, Any]]]:
    """Eliminates redundant sub-clones geometrically contained within an enclosing parent clone."""
    if len(clones) <= 1:
        return clones

    suppressed_indices: Set[int] = set()

    for i, (sim_parent, p1, p2) in enumerate(clones):
        if i in suppressed_indices:
            continue
        f1_p = _normalize_matcher_file(p1.get("file"))
        f2_p = _normalize_matcher_file(p2.get("file"))

        for j, (sim_child, c1, c2) in enumerate(clones):
            if i == j or j in suppressed_indices:
                continue
            f1_c = _normalize_matcher_file(c1.get("file"))
            f2_c = _normalize_matcher_file(c2.get("file"))

            direct_match = (f1_p == f1_c and f2_p == f2_c)
            reverse_match = (f1_p == f2_c and f2_p == f1_c)

            orientations: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
            if direct_match:
                orientations.append((c1, c2))
            if reverse_match:
                orientations.append((c2, c1))
            if not orientations:
                continue

            p1_start, p1_end = resolve_unit_line_bounds(p1)
            p2_start, p2_end = resolve_unit_line_bounds(p2)

            for c1_corr, c2_corr in orientations:
                c1_start, c1_end = resolve_unit_line_bounds(c1_corr)
                c2_start, c2_end = resolve_unit_line_bounds(c2_corr)

                c1_enclosed = p1_start <= c1_start and c1_end <= p1_end
                c2_enclosed = p2_start <= c2_start and c2_end <= p2_end

                if not (c1_enclosed and c2_enclosed):
                    continue

                enc1, small1 = _check_column_bounds_relationship(
                    p1_start, p1_end, c1_start, c1_end, p1, c1_corr
                )
                if not enc1:
                    continue

                enc2, small2 = _check_column_bounds_relationship(
                    p2_start, p2_end, c2_start, c2_end, p2, c2_corr
                )
                if not enc2:
                    continue

                is_strictly_smaller = (
                    (c1_start > p1_start or c1_end < p1_end or small1)
                    or (c2_start > p2_start or c2_end < p2_end or small2)
                )
                if not is_strictly_smaller:
                    continue

                if sim_parent + _BOUND_EPS >= sim_child - sim_tolerance:
                    suppressed_indices.add(j)
                    break

    return [c for idx, c in enumerate(clones) if idx not in suppressed_indices]




def _lookup_calib_freq(calib_freqs: Optional[Dict[Any, Any]], key: Any) -> Optional[Any]:
    """Looks up a shingle key in calibration frequencies supporting tuples, tagged keys, and legacy keys."""
    if not calib_freqs or not isinstance(calib_freqs, dict):
        return None
    if not isinstance(key, list):
        try:
            val = calib_freqs.get(key)
        except TypeError:
            val = None
        if val is not None:
            return val
    if isinstance(key, (tuple, list)):
        try:
            dumped = json.dumps(list(key))
            val = calib_freqs.get("t:" + dumped)
            if val is not None:
                return val
            val = calib_freqs.get(dumped)
            if val is not None:
                return val
        except (TypeError, ValueError):
            pass
    elif isinstance(key, str):
        val = calib_freqs.get("s:" + key)
        if val is not None:
            return val
    elif isinstance(key, bool):
        val = calib_freqs.get("b:" + ("1" if key else "0"))
        if val is not None:
            return val
    elif isinstance(key, int):
        val = calib_freqs.get("i:" + str(key))
        if val is not None:
            return val
    elif isinstance(key, float):
        val = calib_freqs.get("f:" + str(key))
        if val is not None:
            return val
    return None


def _compute_max_posting_len(
    total_units: int,
    freq: Optional[float],
    min_corpus: int,
    fallback: Optional[int] = None,
) -> Optional[int]:
    """Calculates max posting length for frequency-based pruning, handling overflow safely."""
    try:
        if freq is not None and int(total_units) >= int(min_corpus):
            posting_float = total_units * freq
            if math.isfinite(posting_float):
                return max(2, int(math.ceil(posting_float)))
    except (ValueError, TypeError, OverflowError):
        pass
    return fallback


def _resolve_git_root_path(target: Union[str, Path]) -> Optional[Path]:
    """Resolves Git worktree root as an absolute Path, or None if not in a git repository."""
    target_dir: Union[str, Path]
    try:
        t_p = Path(target)
        target_dir = t_p.parent if (t_p.is_file() or (not t_p.is_dir() and t_p.suffix.lower() in (".py", ".ipynb"))) else t_p
    except (ValueError, OSError, RuntimeError):
        target_dir = target
    raw_root = get_git_repo_root(repo_root=target_dir)
    if raw_root:
        try:
            p = Path(raw_root).resolve()
            if p.exists():
                return p
        except (ValueError, OSError, RuntimeError):
            pass
    return None


def _add_candidate_pairs(
    candidate_pairs: Set[Tuple[int, int]],
    indices: Sequence[int],
    diff_unit_indices: Optional[Set[int]] = None,
) -> None:
    """Populates candidate pairs from posting list, filtering by diff units if active."""
    if diff_unit_indices is None:
        for i, idx1 in enumerate(indices):
            for idx2 in indices[i + 1:]:
                candidate_pairs.add((idx1, idx2))
        return

    diff_in: List[int] = []
    diff_out: List[int] = []
    for idx in indices:
        if idx in diff_unit_indices:
            diff_in.append(idx)
        else:
            diff_out.append(idx)

    if not diff_in:
        return

    for i, idx1 in enumerate(diff_in):
        for idx2 in diff_in[i + 1:]:
            candidate_pairs.add((idx1, idx2))

    for idx1 in diff_in:
        for idx2 in diff_out:
            candidate_pairs.add((idx1, idx2) if idx1 < idx2 else (idx2, idx1))


def _extract_unit_shingle_keys(
    u: Dict[str, Any],
    *,
    call_sequences: bool = False,
    bag_of_tokens: bool = False,
) -> Set[Any]:
    """Extracts shingle keys for indexing, DF counting, or TF-IDF weighting."""
    if call_sequences:
        return set(u.get("calls") or ())
    if bag_of_tokens:
        return set(u.get("vector") or ())
    return set(u.get("shingles") or ())


def _build_calibration_metadata(
    units: Sequence[Dict[str, Any]],
    *,
    max_index_frequency: Optional[float],
    min_corpus_size: Optional[int],
    filter_stop_shingles: bool,
    stop_shingles: Optional[Set[Any]],
    bag_of_tokens: bool,
    call_sequences: bool,
    audit_tests: bool = False,
    include_notebooks: bool = False,
    excludes: Optional[Sequence[str]] = None,
    scope: Optional[str] = None,
    target_repo_relative: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Helper to compute baseline corpus calibration dictionary."""
    from pydoppelgangerhunt.baseline import compute_corpus_calibration
    return compute_corpus_calibration(
        units,
        max_index_frequency=max_index_frequency,
        min_corpus_size=min_corpus_size,
        filter_stop_shingles=filter_stop_shingles,
        stop_shingles=stop_shingles,
        bag_of_tokens=bag_of_tokens,
        call_sequences=call_sequences,
        audit_tests=audit_tests,
        include_notebooks=include_notebooks,
        excludes=excludes,
        scope=scope,
        target_repo_relative=target_repo_relative,
        **kwargs,
    )


def _find_calibration_mode_mismatch(
    calib: Any,
    *,
    bag_of_tokens: bool = False,
    call_sequences: bool = False,
    filter_stop_shingles: bool = False,
    audit_tests: bool = False,
    include_notebooks: bool = False,
    max_index_frequency: Optional[float] = 0.25,
    min_corpus_size: Optional[int] = None,
    min_frequency: int = 1,
    excludes: Optional[Sequence[str]] = None,
    target_scope: Optional[str] = None,
    **kwargs: Any,
) -> Optional[str]:
    """Validates that corpus calibration was generated with compatible representation, filtering, and AST shaping features.

    Returns:
        A human-readable description of the first mismatched setting, or None if compatible.
    """
    if not isinstance(calib, dict):
        return "calibration metadata is not a dictionary"
    calib_hash = calib.get("config_hash")
    clean_active_ex = sorted({
        str(x).replace("\\", "/").rstrip("\r\n").strip()
        for x in (excludes or [])
        if str(x).strip()
    })
    int_bounds = (
        (None, "min_lines", 8),
        (None, "min_tokens", 15),
        ("sliding_window", "window_size", 5),
        ("complex_expressions", "min_expr_complexity", 4),
    )

    def _find_int_bounds_mismatch() -> Optional[str]:
        for flag_active, int_key, default_int in int_bounds:
            if flag_active is None or kwargs.get(flag_active, False):
                c_raw = calib.get(int_key, default_int)
                s_raw = kwargs.get(int_key, default_int)
                if isinstance(c_raw, bool) or isinstance(s_raw, bool):
                    return f"{int_key} (malformed integer)"
                try:
                    if int(c_raw) != int(s_raw):
                        return f"{int_key} (calibrated: {c_raw}, scan: {s_raw})"
                except (ValueError, TypeError, OverflowError):
                    return f"{int_key} (malformed integer)"
        return None

    hash_tampered = False
    if calib_hash:
        persisted_calib_hash = compute_calibration_config_hash(calib)
        if calib_hash != persisted_calib_hash:
            hash_tampered = True
        else:
            effective_mcs = min_corpus_size if min_corpus_size is not None else calib.get("min_corpus_size")
            active_cfg = dict(kwargs)
            active_cfg.update({
                "bag_of_tokens": bag_of_tokens,
                "call_sequences": call_sequences,
                "filter_stop_shingles": filter_stop_shingles,
                "audit_tests": audit_tests,
                "include_notebooks": include_notebooks,
                "max_index_frequency": _safe_index_frequency(max_index_frequency),
                "min_corpus_size": effective_mcs,
                "min_frequency": min_frequency,
                "excludes": clean_active_ex,
                "scope": target_scope,
            })
            if (
                calib_hash == compute_calibration_config_hash(active_cfg)
                and _find_int_bounds_mismatch() is None
            ):
                return None
    if _safe_bool(calib.get("bag_of_tokens", False)) != bool(bag_of_tokens):
        return f"bag_of_tokens (calibrated: {calib.get('bag_of_tokens', False)}, scan: {bag_of_tokens})"
    if _safe_bool(calib.get("call_sequences", False)) != bool(call_sequences):
        return f"call_sequences (calibrated: {calib.get('call_sequences', False)}, scan: {call_sequences})"
    if _safe_bool(calib.get("filter_stop_shingles", False)) and not filter_stop_shingles:
        return "filter_stop_shingles (calibrated with stop-shingles, but disabled in scan)"
    if _safe_bool(calib.get("audit_tests", False)) != bool(audit_tests):
        return f"audit_tests (calibrated: {calib.get('audit_tests', False)}, scan: {audit_tests})"
    if _safe_bool(calib.get("include_notebooks", False)) != bool(include_notebooks):
        return f"include_notebooks (calibrated: {calib.get('include_notebooks', False)}, scan: {include_notebooks})"

    raw_calib_ex = calib.get("excludes")
    calib_ex = (
        sorted({
            str(x).replace("\\", "/").rstrip("\r\n").strip()
            for x in raw_calib_ex
            if str(x).strip()
        })
        if isinstance(raw_calib_ex, (list, tuple, set))
        else []
    )
    if calib_ex != clean_active_ex:
        return f"excludes (calibrated: {calib_ex}, scan: {clean_active_ex})"

    if min_corpus_size is not None:
        scan_mcs = _safe_min_corpus(min_corpus_size, filter_stop_shingles)
        calib_filter_stops = _safe_bool(calib.get("filter_stop_shingles", False))
        calib_mcs = _safe_min_corpus(calib.get("min_corpus_size"), calib_filter_stops)
        if scan_mcs != calib_mcs:
            return f"min_corpus_size (calibrated: {calib_mcs}, scan: {scan_mcs})"

    calib_freq = normalize_calibration_max_index_frequency(calib)
    active_freq = _safe_index_frequency(max_index_frequency)
    if (calib_freq is None) != (active_freq is None):
        return f"max_index_frequency (calibrated: {calib_freq}, scan: {active_freq})"
    if calib_freq is not None and active_freq is not None:
        if not math.isclose(calib_freq, active_freq, rel_tol=1e-9, abs_tol=1e-12):
            return f"max_index_frequency (calibrated: {calib_freq}, scan: {active_freq})"

    calib_min_frequency = (
        _safe_int(calib.get("min_frequency") or calib.get("min_calibration_frequency"), min_val=1)
        or 1
    )
    active_min_frequency = _safe_int(min_frequency, min_val=1) or 1
    if calib_min_frequency != active_min_frequency:
        return f"min_frequency (calibrated: {calib_min_frequency}, scan: {active_min_frequency})"

    for flag, default_val in HARVEST_BOOLEAN_MODES:
        scan_val = kwargs.get(flag, default_val)
        if _safe_bool(calib.get(flag, default_val)) != bool(scan_val):
            return f"{flag} (calibrated: {calib.get(flag, default_val)}, scan: {scan_val})"

    int_mismatch = _find_int_bounds_mismatch()
    if int_mismatch is not None:
        return int_mismatch

    calib_scope = calib.get("scope") or calib.get("target_repo_relative")
    norm_calib_scope = (
        normalize_lexical_posix(str(calib_scope)).strip("/")
        if calib_scope
        else None
    ) or None
    if norm_calib_scope == ".":
        norm_calib_scope = None

    norm_target_scope = (
        normalize_lexical_posix(str(target_scope)).strip("/")
        if target_scope
        else None
    ) or None
    if norm_target_scope == ".":
        norm_target_scope = None

    if norm_calib_scope != norm_target_scope:
        return f"scope (calibrated: '{norm_calib_scope}', scan: '{norm_target_scope}')"

    if hash_tampered:
        return f"config_hash mismatch (calibrated: {calib_hash})"

    return None


def _is_calibration_mode_compatible(
    calib: Any,
    *,
    bag_of_tokens: bool = False,
    call_sequences: bool = False,
    filter_stop_shingles: bool = False,
    audit_tests: bool = False,
    include_notebooks: bool = False,
    max_index_frequency: Optional[float] = 0.25,
    min_corpus_size: Optional[int] = None,
    min_frequency: int = 1,
    excludes: Optional[Sequence[str]] = None,
    target_scope: Optional[str] = None,
    **kwargs: Any,
) -> bool:
    """Validates that corpus calibration was generated with compatible representation, filtering, and AST shaping features."""
    mismatch = _find_calibration_mode_mismatch(
        calib,
        bag_of_tokens=bag_of_tokens,
        call_sequences=call_sequences,
        filter_stop_shingles=filter_stop_shingles,
        audit_tests=audit_tests,
        include_notebooks=include_notebooks,
        max_index_frequency=max_index_frequency,
        min_corpus_size=min_corpus_size,
        min_frequency=min_frequency,
        excludes=excludes,
        target_scope=target_scope,
        **kwargs,
    )
    if mismatch is not None:
        logger.debug("Corpus calibration is incompatible with active scan configuration: %s", mismatch)
        return False
    return True


def _worker_harvest_file(task_kwargs: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Worker task wrapper for process pool executor."""
    return harvest_file_units(**task_kwargs)


def _resolve_scan_roots(
    target_dir: Union[str, Path],
    repo_root: Optional[Union[str, Path]],
) -> Tuple[Path, Path, Optional[Path]]:
    """Resolves (target_root_dir, effective_repo_root, git_root_resolved) for a scan."""
    try:
        res_target_dir = Path(target_dir).resolve()
    except (ValueError, OSError, RuntimeError):
        res_target_dir = Path(target_dir)

    target_root_dir = (
        res_target_dir if res_target_dir.is_dir() else res_target_dir.parent
    )
    git_root_resolved = _resolve_git_root_path(target_root_dir)

    if repo_root is not None:
        try:
            effective_repo_root = Path(repo_root).resolve()
        except (ValueError, OSError, RuntimeError):
            effective_repo_root = Path(repo_root)
    elif git_root_resolved is not None:
        effective_repo_root = git_root_resolved
    else:
        try:
            cwd = Path.cwd().resolve()
            try:
                target_root_dir.relative_to(cwd)
                effective_repo_root = cwd
            except ValueError:
                effective_repo_root = target_root_dir
        except (ValueError, OSError):
            effective_repo_root = Path.cwd()
    return target_root_dir, effective_repo_root, git_root_resolved


def _harvest_target_units(
    file_list: Sequence[Path],
    effective_repo_root: Path,
    harvest_mode_opts: Dict[str, Any],
    *,
    workers: Optional[int],
) -> List[Dict[str, Any]]:
    """Harvests AST units across file_list, using a process pool when requested on larger repos."""
    units: List[Dict[str, Any]] = []
    effective_workers = workers if workers is not None else 1
    if effective_workers > 1 and len(file_list) >= 10:
        task_list = [
            {
                "file_path": str(p),
                "repo_root": str(effective_repo_root),
                **harvest_mode_opts,
            }
            for p in file_list
        ]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=effective_workers
        ) as executor:
            for file_units in executor.map(_worker_harvest_file, task_list):
                units.extend(file_units)
    else:
        for p in file_list:
            units.extend(
                harvest_file_units(
                    str(p),
                    str(effective_repo_root),
                    **harvest_mode_opts,
                )
            )
    return units


def _resolve_diff_unit_indices(
    units: Sequence[Dict[str, Any]],
    diff_files: Sequence[str],
    resolver: CanonicalPathResolver,
    *,
    is_target_relative_harvest: bool,
) -> Set[int]:
    """Returns indices of units belonging to files matched by diff_files."""
    diff_keys = build_diff_path_keys(diff_files, resolver)
    unit_file_strs = [unit_file_str(u) for u in units]
    unique_unit_files = {f for f in unit_file_strs if f}
    unit_basis = "target" if is_target_relative_harvest else "repo"
    has_tagged = any(k.startswith(("repo:", "target:")) for k in diff_keys)
    matching_files = {
        f
        for f in unique_unit_files
        if resolver.matches_diff(
            f,
            diff_keys,
            basis=unit_basis,
            has_tagged=has_tagged,
            diff_target_keys=resolver.diff_target_keys,
            diff_repo_keys=resolver.diff_repo_keys,
        )
    }
    return {idx for idx, f in enumerate(unit_file_strs) if f and f in matching_files}


def _prepare_scan_calibration_and_stops(
    units: Sequence[Dict[str, Any]],
    corpus_calibration: Optional[Dict[str, Any]],
    *,
    filter_stop_shingles: bool,
    stop_shingles: Optional[Set[Any]],
    bag_of_tokens: bool,
    call_sequences: bool,
    audit_tests: bool,
    include_notebooks: bool,
    max_index_frequency: Optional[float],
    min_corpus_size: Optional[int],
    excludes: Optional[List[str]],
    target_scope: Optional[str],
    effective_min_freq: int,
    harvest_mode_opts: Dict[str, Any],
) -> Tuple[Set[Any], Optional[Dict[str, Any]]]:
    """Validates baseline corpus calibration compatibility and builds the active stop-shingle set."""
    effective_stop_shingles: Set[Any] = set()
    if filter_stop_shingles:
        effective_stop_shingles.update(DEFAULT_STOP_SHINGLES)
    if stop_shingles is not None:
        effective_stop_shingles.update(stop_shingles)
    if not isinstance(corpus_calibration, dict):
        return effective_stop_shingles, None

    calib_mismatch = _find_calibration_mode_mismatch(
        corpus_calibration,
        bag_of_tokens=bag_of_tokens,
        call_sequences=call_sequences,
        filter_stop_shingles=filter_stop_shingles,
        audit_tests=audit_tests,
        include_notebooks=include_notebooks,
        max_index_frequency=max_index_frequency,
        min_corpus_size=min_corpus_size,
        excludes=excludes,
        target_scope=target_scope,
        min_frequency=effective_min_freq,
        **harvest_mode_opts,
    )
    if calib_mismatch is not None:
        logger.info(
            "Corpus calibration was discarded due to configuration mismatch (%s); falling back to full corpus scan.",
            calib_mismatch,
        )
        try:
            corpus_calibration["discarded_mismatch"] = calib_mismatch
        except (TypeError, ValueError):
            pass
        return effective_stop_shingles, None

    calib_total = _safe_total_units(corpus_calibration.get("total_units"))
    if calib_total > 0:
        corpus_calibration["current_units"] = len(units)
        corpus_calibration["unit_drift"] = round(
            abs(len(units) - calib_total) / calib_total, 4
        )
    calib_stops = corpus_calibration.get("global_stop_shingles")
    if calib_stops and isinstance(calib_stops, (list, set, tuple)):
        from pydoppelgangerhunt._baseline_calibration import (  # pylint: disable=import-outside-toplevel
            _deep_tuple,
        )

        for s in calib_stops:
            try:
                effective_stop_shingles.add(_deep_tuple(s))
            except (TypeError, ValueError, RecursionError):
                continue
    return effective_stop_shingles, corpus_calibration


def _collect_candidate_pairs_from_index(
    units: Sequence[Dict[str, Any]],
    shingle_index: Dict[Any, List[int]],
    diff_unit_indices: Optional[Set[int]],
    corpus_calibration: Optional[Dict[str, Any]],
    *,
    max_index_frequency: Optional[float],
    min_corpus_size: Optional[int],
    filter_stop_shingles: bool,
    effective_novel_budget: int,
) -> Set[Tuple[int, int]]:
    """Generates bounded candidate unit index pairs from the inverted shingle index."""
    raw_min_corpus = (
        min_corpus_size
        if min_corpus_size is not None
        else (
            corpus_calibration.get("min_corpus_size")
            if corpus_calibration is not None and "min_corpus_size" in corpus_calibration
            else None
        )
    )
    effective_min_corpus = _safe_min_corpus(raw_min_corpus, filter_stop_shingles)

    candidate_pairs: Set[Tuple[int, int]] = set()
    calib_freqs_map: Optional[Dict[Any, Any]] = None
    calib_units = 0
    active_max_freq = _safe_index_frequency(max_index_frequency)
    if corpus_calibration is not None:
        calib_units = _safe_total_units(corpus_calibration.get("total_units"))
        total_corpus_units = max(len(units), calib_units)
        calib_freqs_raw = corpus_calibration.get("shingle_frequencies")
        calib_freqs_map = (
            calib_freqs_raw if isinstance(calib_freqs_raw, dict) else None
        )
        max_posting_len = _compute_max_posting_len(
            total_corpus_units, active_max_freq, effective_min_corpus, fallback=None
        )
    else:
        max_posting_len = _compute_max_posting_len(
            len(units), active_max_freq, effective_min_corpus, fallback=len(units) + 1
        ) or (len(units) + 1)

    effective_max_posting = max_posting_len
    if (
        effective_max_posting is None
        and active_max_freq is not None
        and len(units) >= effective_min_corpus
    ):
        effective_max_posting = _compute_max_posting_len(
            len(units), active_max_freq, effective_min_corpus, fallback=None
        )

    remaining_novel_pair_budget: int = effective_novel_budget
    skipped_novel_shingles: int = 0

    for sh in sorted(shingle_index.keys(), key=_shingle_sort_key):
        u_indices = shingle_index[sh]
        if len(u_indices) <= 1:
            continue
        if diff_unit_indices is not None:
            df_local = sum(1 for idx in u_indices if idx in diff_unit_indices)
            if df_local == 0:
                continue
        else:
            df_local = len(u_indices)

        is_global_shingle = False
        if calib_freqs_map is not None:
            raw_global = _lookup_calib_freq(calib_freqs_map, sh)
            df_global = 0
            if raw_global is not None and not isinstance(raw_global, bool):
                try:
                    val = int(raw_global)
                    if calib_units > 0 and val > 0:
                        is_global_shingle = True
                        df_global = min(calib_units, val)
                except (ValueError, TypeError, OverflowError):
                    df_global = 0
            if diff_unit_indices is not None:
                # Conservative Candidate Pruning (Mathematical Derivation):
                # unchanged_units = len(units) - len(diff_unit_indices).
                # If calib_units >= unchanged_units, at most
                #   max_removals = max((calib_units - unchanged_units) - df_local, 0)
                # baseline occurrences could have been removed, so
                #   pruning_df = max(len(u_indices), df_global - max_removals)
                # is a guaranteed lower bound on current occurrences.
                unchanged_units = max(0, len(units) - len(diff_unit_indices))
                if calib_units > 0 and calib_units >= unchanged_units:
                    max_touched = calib_units - unchanged_units
                    max_removals = max(max_touched - df_local, 0)
                    pruning_df = max(len(u_indices), df_global - max_removals)
                else:
                    pruning_df = len(u_indices)
            else:
                # Full-scan replacement model reconciles global baseline and local counts.
                pruning_df = max(df_local, df_global)
        else:
            pruning_df = len(u_indices)

        is_novel = calib_freqs_map is not None and not is_global_shingle
        if is_novel:
            if diff_unit_indices is not None:
                df_unmodified = len(u_indices) - df_local
                if effective_max_posting is not None and df_unmodified > effective_max_posting:
                    continue
                potential_pairs = (df_local * (df_local - 1)) // 2 + df_local * df_unmodified
            else:
                if effective_max_posting is not None and pruning_df > effective_max_posting:
                    continue
                potential_pairs = (len(u_indices) * (len(u_indices) - 1)) // 2
            if potential_pairs > remaining_novel_pair_budget:
                skipped_novel_shingles += 1
                logger.debug(
                    "Novel shingle pair budget exceeded (needed %d, remaining %d); skipping novel shingle pairs",
                    potential_pairs,
                    remaining_novel_pair_budget,
                )
                continue
        elif effective_max_posting is not None and pruning_df > effective_max_posting:
            continue

        pairs_before = len(candidate_pairs) if is_novel else 0
        _add_candidate_pairs(candidate_pairs, u_indices, diff_unit_indices)
        if is_novel:
            added_pairs = len(candidate_pairs) - pairs_before
            remaining_novel_pair_budget = max(0, remaining_novel_pair_budget - added_pairs)

    if skipped_novel_shingles > 0:
        logger.info(
            "Novel shingle pair budget reached: %d high-density novel shingle(s) skipped to limit quadratic candidate expansion. "
            "Consider re-recording baseline calibration to index new symbols.",
            skipped_novel_shingles,
        )
        if corpus_calibration is not None:
            corpus_calibration["skipped_novel_shingles"] = skipped_novel_shingles
    return candidate_pairs


def _compute_scan_idf_weights(
    units: Sequence[Dict[str, Any]],
    candidate_pairs: Set[Tuple[int, int]],
    diff_unit_indices: Optional[Set[int]],
    corpus_calibration: Optional[Dict[str, Any]],
    effective_stop_shingles: Set[Any],
    *,
    call_sequences: bool,
    bag_of_tokens: bool,
) -> Dict[Any, float]:
    """Computes TF-IDF shingle weights for active candidate units using optional baseline calibration."""
    if not units or not candidate_pairs:
        return {}
    if corpus_calibration is not None:
        calib_units_tfidf = _safe_total_units(corpus_calibration.get("total_units"))
        corpus_size = max(len(units), calib_units_tfidf)
        active_indices: Union[Set[int], range] = (
            diff_unit_indices if diff_unit_indices is not None else range(len(units))
        )
        calib_freqs_raw = corpus_calibration.get("shingle_frequencies")
        calib_freqs: Dict[Any, Any] = (
            calib_freqs_raw if isinstance(calib_freqs_raw, dict) else {}
        )
    else:
        calib_units_tfidf = 0
        corpus_size = len(units)
        active_indices = range(len(units))
        calib_freqs = {}

    df_counts: Dict[Any, int] = {}
    for idx in active_indices:
        keys = _extract_unit_shingle_keys(
            units[idx], call_sequences=call_sequences, bag_of_tokens=bag_of_tokens
        )
        for k in keys:
            if not (effective_stop_shingles and k in effective_stop_shingles):
                df_counts[k] = df_counts.get(k, 0) + 1

    keys_to_weight: Set[Any] = set(df_counts.keys())
    for u_idx in {idx for pair in candidate_pairs for idx in pair}:
        for k in _extract_unit_shingle_keys(
            units[u_idx], call_sequences=call_sequences, bag_of_tokens=bag_of_tokens
        ):
            if not (effective_stop_shingles and k in effective_stop_shingles):
                keys_to_weight.add(k)

    idf_weights: Dict[Any, float] = {}
    for k in keys_to_weight:
        df = df_counts.get(k, 0)
        valid_calib_df = 0
        if calib_units_tfidf > 0 and calib_freqs:
            calib_df = _lookup_calib_freq(calib_freqs, k)
            if calib_df is not None and not isinstance(calib_df, bool):
                try:
                    parsed_calib = int(calib_df)
                    if parsed_calib > 0:
                        valid_calib_df = min(calib_units_tfidf, parsed_calib)
                except (ValueError, TypeError, OverflowError):
                    valid_calib_df = 0
        combined_df = max(df, valid_calib_df)
        try:
            weight = math.log((1.0 + corpus_size) / (1.0 + combined_df)) + 1.0
            idf_weights[k] = max(0.0, weight)
        except (ValueError, TypeError, OverflowError):
            idf_weights[k] = 1.0
    return idf_weights


def _build_exemption_sets(
    exemptions: Optional[List[Tuple[str, str]]],
    effective_repo_root: Path,
) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str]]]:
    """Normalizes configured exemption pairs into full-path and basename lookup sets."""
    normalized_exemptions: Set[Tuple[str, str]] = set()
    basename_exemptions: Set[Tuple[str, str]] = set()
    for pair in exemptions or []:
        if len(pair) != 2:
            continue
        k1, k2 = pair
        ep1 = _normalize_exemption_endpoint(k1, repo_root=effective_repo_root)
        ep2 = _normalize_exemption_endpoint(k2, repo_root=effective_repo_root)
        normalized_exemptions.add(_sorted_pair(ep1, ep2))
        f1_part, sym1 = _split_exemption_endpoint(ep1)
        f2_part, sym2 = _split_exemption_endpoint(ep2)
        k1_file, _ = _split_exemption_endpoint(k1)
        k2_file, _ = _split_exemption_endpoint(k2)
        has_dir1 = ("/" in k1_file or "\\" in k1_file) and not (
            len(k1_file) == 1 and k1_file.isalpha()
        )
        has_dir2 = ("/" in k2_file or "\\" in k2_file) and not (
            len(k2_file) == 1 and k2_file.isalpha()
        )
        if not has_dir1 and not has_dir2:
            base_f1 = os.path.basename(f1_part)
            base_f2 = os.path.basename(f2_part)
            b1 = f"{base_f1}:{sym1}" if sym1 is not None else base_f1
            b2 = f"{base_f2}:{sym2}" if sym2 is not None else base_f2
            basename_exemptions.add(_sorted_pair(b1, b2))
    return normalized_exemptions, basename_exemptions


def _score_and_filter_candidate_pairs(
    units: Sequence[Dict[str, Any]],
    candidate_pairs: Set[Tuple[int, int]],
    *,
    target_dir: Union[str, os.PathLike[str]],
    effective_repo_root: Path,
    exemptions: Optional[List[Tuple[str, str]]],
    audit_tests: bool,
    call_sequences: bool,
    bag_of_tokens: bool,
    tfidf: bool,
    gapped_tolerance: bool,
    idf_weights: Dict[Any, float],
    threshold: float,
) -> List[Tuple[float, Dict[str, Any], Dict[str, Any]]]:
    """Filters candidate pairs by overlap, bounds, and exemptions, then scores passing pairs."""
    normalized_exemptions, basename_exemptions = _build_exemption_sets(
        exemptions, effective_repo_root
    )
    target_p = Path(target_dir)
    target_root_dir = target_p.parent if target_p.is_file() else target_p
    target_norm = ""
    try:
        rel_target = target_root_dir.resolve().relative_to(effective_repo_root.resolve())
        rel_str = rel_target.as_posix().rstrip("/")
        if rel_str and rel_str != ".":
            target_norm = canonical_path_key(rel_str, strip_anchor=True).rstrip("/")
    except (ValueError, OSError, RuntimeError):
        raw_target_norm = canonical_path_key(
            coerce_unit_file_str(target_dir), strip_anchor=True
        ).rstrip("/")
        if raw_target_norm and raw_target_norm != ".":
            target_norm = raw_target_norm
    target_pfx = f"{target_norm}/" if target_norm else ""

    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    # Sort (i, j) pairs explicitly for deterministic cross-platform ordering.
    for i, j in sorted(candidate_pairs):
        u1, u2 = units[i], units[j]
        if audit_tests and not (
            u1["name"].startswith("test_") and u2["name"].startswith("test_")
        ):
            continue

        f1 = _normalize_matcher_file(u1.get("file"))
        f2 = _normalize_matcher_file(u2.get("file"))
        if f1 == f2:
            u1_s, u1_e = resolve_unit_line_bounds(u1)
            u2_s, u2_e = resolve_unit_line_bounds(u2)
            if _spans_overlap_2d(u1_s, u1_e, u1, u2_s, u2_e, u2):
                continue

        t_count1 = u1["token_count"]
        t_count2 = u2["token_count"]
        if not call_sequences and not tfidf:
            if gapped_tolerance:
                if t_count1 > 0 and t_count2 > 0:
                    if (2.0 * min(t_count1, t_count2)) / (t_count1 + t_count2) + _BOUND_EPS < threshold:
                        continue
            elif bag_of_tokens:
                if t_count1 > 0 and t_count2 > 0:
                    if (min(t_count1, t_count2) / max(t_count1, t_count2)) + _BOUND_EPS < threshold:
                        continue
            else:
                s1_len = len(u1.get("shingles") or ())
                s2_len = len(u2.get("shingles") or ())
                if s1_len > 0 and s2_len > 0:
                    if (min(s1_len, s2_len) / max(s1_len, s2_len)) + _BOUND_EPS < threshold:
                        continue

        f1_pkg = f1[len(target_pfx) :] if target_pfx and f1.startswith(target_pfx) else f1
        f2_pkg = f2[len(target_pfx) :] if target_pfx and f2.startswith(target_pfx) else f2

        if (
            _sorted_pair(f"{f1}:{u1['name']}", f"{f2}:{u2['name']}") in normalized_exemptions
            or _sorted_pair(f"{f1_pkg}:{u1['name']}", f"{f2_pkg}:{u2['name']}") in normalized_exemptions
            or _sorted_pair(f1, f2) in normalized_exemptions
            or _sorted_pair(f1_pkg, f2_pkg) in normalized_exemptions
        ):
            continue
        if basename_exemptions and (
            _sorted_pair(
                f"{os.path.basename(f1)}:{u1['name']}",
                f"{os.path.basename(f2)}:{u2['name']}",
            )
            in basename_exemptions
            or _sorted_pair(os.path.basename(f1), os.path.basename(f2))
            in basename_exemptions
        ):
            continue

        sim = compute_pair_similarity(
            u1,
            u2,
            bag_of_tokens=bag_of_tokens,
            tfidf=tfidf,
            gapped_tolerance=gapped_tolerance,
            call_sequences=call_sequences,
            idf_weights=idf_weights if tfidf else None,
            threshold=threshold,
        )
        if sim >= threshold:
            clones.append((sim, u1, u2))
    return clones


@overload
def scan_target(
    target_dir: Union[str, Path],
    *,
    return_calibration: Literal[False] = False,
    diff_files: Optional[Sequence[str]] = None,
    call_sequences: bool = False,
    bag_of_tokens: bool = False,
    novel_pair_budget: Optional[int] = None,
    **kwargs: Any,
) -> List[Tuple[float, Dict[str, Any], Dict[str, Any]]]: ...


@overload
def scan_target(
    target_dir: Union[str, Path],
    *,
    return_calibration: Literal[True],
    diff_files: Optional[Sequence[str]] = None,
    call_sequences: bool = False,
    bag_of_tokens: bool = False,
    novel_pair_budget: Optional[int] = None,
    **kwargs: Any,
) -> Tuple[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], Dict[str, Any]]: ...


@overload
def scan_target(
    target_dir: Union[str, Path],
    *,
    return_calibration: bool = False,
    diff_files: Optional[Sequence[str]] = None,
    call_sequences: bool = False,
    bag_of_tokens: bool = False,
    novel_pair_budget: Optional[int] = None,
    **kwargs: Any,
) -> Union[
    List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    Tuple[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], Dict[str, Any]],
]: ...


def scan_target(
    target_dir: Union[str, Path],
    *,
    min_lines: int = 8,
    min_tokens: int = 15,
    threshold: float = 0.90,
    repo_root: Optional[Union[str, Path]] = None,
    diff_files: Optional[Sequence[str]] = None,
    excludes: Optional[List[str]] = None,
    functions_only: bool = False,
    sliding_window: bool = False,
    window_size: int = 5,
    blind_indexing: bool = False,
    merge_subtrees: bool = False,
    complex_expressions: bool = False,
    min_expr_complexity: int = 4,
    clause_level: bool = False,
    data_tables: bool = False,
    strip_annotations: bool = True,
    nms: bool = False,
    class_level: bool = False,
    blind_literals: bool = False,
    bag_of_tokens: bool = False,
    filter_boilerplate: bool = False,
    consistent_renaming: bool = False,
    tfidf: bool = False,
    harvest_closures: bool = False,
    commutative: bool = False,
    comprehensions: bool = False,
    idioms: bool = False,
    abstract_expressions: bool = False,
    gapped_tolerance: bool = False,
    call_sequences: bool = False,
    audit_tests: bool = False,
    exemptions: Optional[List[Tuple[str, str]]] = None,
    workers: Optional[int] = None,
    sort_by: str = "similarity",
    top_n: Optional[int] = None,
    include_notebooks: bool = False,
    strip_docstrings: bool = True,
    max_index_frequency: Optional[float] = 0.25,
    filter_stop_shingles: bool = False,
    stop_shingles: Optional[Set[Any]] = None,
    min_corpus_size: Optional[int] = None,
    corpus_calibration: Optional[Dict[str, Any]] = None,
    return_calibration: bool = False,
    min_frequency: int = 1,
    novel_pair_budget: Optional[int] = None,
    **kwargs: Any,
) -> Union[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], Tuple[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], Dict[str, Any]]]:
    effective_min_freq = min_frequency
    if "min_calibration_frequency" in kwargs and kwargs["min_calibration_frequency"] is not None:
        try:
            effective_min_freq = max(1, int(kwargs["min_calibration_frequency"]))
        except (ValueError, TypeError):
            pass

    effective_novel_budget = (
        _safe_int(novel_pair_budget, min_val=0)
        if novel_pair_budget is not None
        else MAX_NOVEL_SHINGLE_PAIR_BUDGET
    )
    if effective_novel_budget is None:
        effective_novel_budget = MAX_NOVEL_SHINGLE_PAIR_BUDGET

    target_root_dir, effective_repo_root, git_root_resolved = _resolve_scan_roots(
        target_dir, repo_root
    )
    if diff_files is not None and not diff_files and not return_calibration:
        return []
    file_list = find_python_files(
        target_dir,
        excludes=excludes,
        audit_tests=audit_tests,
        include_notebooks=include_notebooks,
    )
    harvest_mode_opts: Dict[str, Any] = {
        "min_lines": min_lines,
        "min_tokens": min_tokens,
        "functions_only": functions_only,
        "sliding_window": sliding_window,
        "window_size": window_size,
        "blind_indexing": blind_indexing,
        "complex_expressions": complex_expressions,
        "min_expr_complexity": min_expr_complexity,
        "clause_level": clause_level,
        "data_tables": data_tables,
        "strip_annotations": strip_annotations,
        "class_level": class_level,
        "blind_literals": blind_literals,
        "filter_boilerplate": filter_boilerplate,
        "consistent_renaming": consistent_renaming,
        "harvest_closures": harvest_closures,
        "commutative": commutative,
        "comprehensions": comprehensions,
        "idioms": idioms,
        "abstract_expressions": abstract_expressions,
        "strip_docstrings": strip_docstrings,
    }
    units = _harvest_target_units(
        file_list, effective_repo_root, harvest_mode_opts, workers=workers
    )
    effective_repo = (
        effective_repo_root
        if repo_root is not None
        else (git_root_resolved or effective_repo_root)
    )
    resolver = CanonicalPathResolver(target_root=target_root_dir, repo_root=effective_repo)

    def _build_calib() -> Dict[str, Any]:
        return _build_calibration_metadata(
            units,
            max_index_frequency=max_index_frequency,
            min_corpus_size=min_corpus_size,
            filter_stop_shingles=filter_stop_shingles,
            stop_shingles=stop_shingles,
            bag_of_tokens=bag_of_tokens,
            call_sequences=call_sequences,
            audit_tests=audit_tests,
            include_notebooks=include_notebooks,
            excludes=excludes,
            scope=resolver.target_in_repo,
            target_repo_relative=resolver.target_in_repo,
            min_frequency=effective_min_freq,
            **harvest_mode_opts,
        )

    diff_unit_indices: Optional[Set[int]] = None
    if diff_files is not None:
        diff_unit_indices = _resolve_diff_unit_indices(
            units,
            diff_files,
            resolver,
            is_target_relative_harvest=(effective_repo_root == target_root_dir),
        )
        if not diff_unit_indices:
            return ([], _build_calib()) if return_calibration else []

    effective_stop_shingles, corpus_calibration = _prepare_scan_calibration_and_stops(
        units,
        corpus_calibration,
        filter_stop_shingles=filter_stop_shingles,
        stop_shingles=stop_shingles,
        bag_of_tokens=bag_of_tokens,
        call_sequences=call_sequences,
        audit_tests=audit_tests,
        include_notebooks=include_notebooks,
        max_index_frequency=max_index_frequency,
        min_corpus_size=min_corpus_size,
        excludes=excludes,
        target_scope=resolver.target_in_repo,
        effective_min_freq=effective_min_freq,
        harvest_mode_opts=harvest_mode_opts,
    )

    shingle_index: Dict[Any, List[int]] = {}
    for idx, u in enumerate(units):
        for sh in _extract_unit_shingle_keys(
            u, call_sequences=call_sequences, bag_of_tokens=bag_of_tokens
        ):
            if not (effective_stop_shingles and sh in effective_stop_shingles):
                shingle_index.setdefault(sh, []).append(idx)

    candidate_pairs = _collect_candidate_pairs_from_index(
        units,
        shingle_index,
        diff_unit_indices,
        corpus_calibration,
        max_index_frequency=max_index_frequency,
        min_corpus_size=min_corpus_size,
        filter_stop_shingles=filter_stop_shingles,
        effective_novel_budget=effective_novel_budget,
    )
    idf_weights = (
        _compute_scan_idf_weights(
            units,
            candidate_pairs,
            diff_unit_indices,
            corpus_calibration,
            effective_stop_shingles,
            call_sequences=call_sequences,
            bag_of_tokens=bag_of_tokens,
        )
        if tfidf
        else {}
    )
    clones = _score_and_filter_candidate_pairs(
        units,
        candidate_pairs,
        target_dir=target_dir,
        effective_repo_root=effective_repo_root,
        exemptions=exemptions,
        audit_tests=audit_tests,
        call_sequences=call_sequences,
        bag_of_tokens=bag_of_tokens,
        tfidf=tfidf,
        gapped_tolerance=gapped_tolerance,
        idf_weights=idf_weights,
        threshold=threshold,
    )

    if merge_subtrees:
        clones = merge_adjacent_clones(
            clones,
            threshold=threshold,
            bag_of_tokens=bag_of_tokens,
            tfidf=tfidf,
            idf_weights=idf_weights if tfidf else None,
            gapped_tolerance=gapped_tolerance,
            call_sequences=call_sequences,
        )
    if nms:
        clones = suppress_subclones(clones)

    if sort_by == "priority":
        clones.sort(key=lambda x: compute_priority_score(x[0], x[1], x[2]), reverse=True)
    elif sort_by == "sloc":
        clones.sort(key=lambda x: _unit_sloc(x[1]) + _unit_sloc(x[2]), reverse=True)
    else:
        clones.sort(key=lambda x: x[0], reverse=True)

    if top_n is not None and top_n > 0:
        clones = clones[:top_n]
    if return_calibration:
        return clones, _build_calib()
    return clones


def _unit_sloc(unit: Dict[str, Any]) -> int:
    """Computes non-negative line count for an AST unit using parsed coordinates."""
    s, e = resolve_unit_line_bounds(unit)
    return max(0, e - s + 1)


def _safe_unit_complexity(unit: Dict[str, Any]) -> int:
    """Safely extracts integer cyclomatic complexity, defaulting to 1 on malformed values."""
    raw = unit.get("complexity")
    if raw is None:
        return 1
    try:
        val = int(raw)
        return max(1, val)
    except (ValueError, TypeError):
        return 1


def compute_priority_score(
    sim: float,
    u1: Dict[str, Any],
    u2: Dict[str, Any],
) -> float:
    """Calculates refactoring priority based on similarity, line length, and cyclomatic complexity."""
    if not isinstance(u1, dict) or not isinstance(u2, dict):
        return 0.0
    try:
        raw_s1 = parse_unit_coord(u1, "start", default=1)
        raw_e1 = parse_unit_coord(u1, "end", default=raw_s1)
        raw_s2 = parse_unit_coord(u2, "start", default=1)
        raw_e2 = parse_unit_coord(u2, "end", default=raw_s2)
        if (
            raw_e1 < raw_s1
            or raw_e2 < raw_s2
            or raw_s1 <= 0
            or raw_s2 <= 0
            or raw_e1 <= 0
            or raw_e2 <= 0
        ):
            return 0.0
        avg_sloc = (_unit_sloc(u1) + _unit_sloc(u2)) / 2.0
        max_comp = max(_safe_unit_complexity(u1), _safe_unit_complexity(u2))
        return float(round(sim * avg_sloc * max_comp, 1))
    except (ValueError, TypeError, AttributeError):
        return 0.0
