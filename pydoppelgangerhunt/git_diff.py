"""Git incremental diff line parsing and PR clone gating."""

from __future__ import annotations

import bisect
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from pydoppelgangerhunt.config import (
    canonical_path_key,
    find_matching_path_value,
    normalize_path_string,
)
from pydoppelgangerhunt.source_lines import (
    coerce_unit_file_str,
    parse_notebook_cell_anchor,
    resolve_unit_line_bounds,
    unit_file_str,
)

logger = logging.getLogger(__name__)

MAJOR_POLICY_THRESHOLD: float = 0.50
NEW_POLICY_THRESHOLD: float = 0.80


class DiffRangeMap(Dict[str, List[Tuple[int, int]]]):
    """Stores modified line ranges with isolated target-relative and repo-relative coordinate sets.

    Prevents coordinate collisions between target-relative and repository-relative paths
    (e.g., distinguishing repo/src/src/foo.py from repo/src/foo.py during subdirectory scans).
    """

    def __init__(
        self,
        *args: Any,
        target_ranges: Optional[Dict[str, List[Tuple[int, int]]]] = None,
        repo_ranges: Optional[Dict[str, List[Tuple[int, int]]]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.target_ranges: Dict[str, List[Tuple[int, int]]] = dict(target_ranges or {})
        self.repo_ranges: Dict[str, List[Tuple[int, int]]] = dict(repo_ranges or {})

    def _lookup_case_aware(
        self, mapping: Dict[str, List[Tuple[int, int]]], f_norm: str
    ) -> Optional[List[Tuple[int, int]]]:
        """Looks up f_norm in mapping with Windows case-folding fallback."""
        if f_norm in mapping:
            return mapping[f_norm]
        f_key = canonical_path_key(f_norm, strip_anchor=True)
        for k, val in mapping.items():
            if canonical_path_key(k, strip_anchor=True) == f_key:
                return val
        return None

    def get_ranges_for_unit(
        self,
        unit: Dict[str, Any],
        unit_basis: str = "repo",
    ) -> Optional[List[Tuple[int, int]]]:
        """Looks up modified ranges for a unit based on its coordinate basis."""
        raw_file = unit_file_str(unit)
        f_norm = normalize_path_string(raw_file, strip_anchor=True)
        if not f_norm:
            return None

        # 1. Coordinate-isolated lookup based on unit_basis
        if unit_basis == "repo" and self.repo_ranges:
            hit = self._lookup_case_aware(self.repo_ranges, f_norm)
            if hit is not None:
                return hit
        elif unit_basis == "target" and self.target_ranges:
            hit = self._lookup_case_aware(self.target_ranges, f_norm)
            if hit is not None:
                return hit

        # 2. Tagged lookup fallback (e.g. repo:<path> or target:<path>)
        tagged_key = f"{unit_basis}:{f_norm}"
        if tagged_key in self:
            return self[tagged_key]
        tagged_folded = f"{unit_basis}:{canonical_path_key(f_norm, strip_anchor=True)}"
        prefix = f"{unit_basis}:"
        prefix_len = len(prefix)
        for k, val in self.items():
            if k.startswith(prefix) and (
                f"{prefix}{canonical_path_key(k[prefix_len:], strip_anchor=True)}"
                == tagged_folded
            ):
                return val

        # 3. Direct un-tagged dict key lookup
        # Do not fall back to un-tagged dictionary keys if the requested coordinate
        # basis already has an authoritative coordinate set that did not match.
        if unit_basis == "repo" and self.repo_ranges:
            return None
        if unit_basis == "target" and self.target_ranges:
            return None

        return self._lookup_case_aware(self, f_norm)

_GIT_C_ESCAPES: Dict[int, int] = {
    ord(b"a"): 0x07,
    ord(b"b"): 0x08,
    ord(b"t"): 0x09,
    ord(b"n"): 0x0A,
    ord(b"v"): 0x0B,
    ord(b"f"): 0x0C,
    ord(b"r"): 0x0D,
    ord(b'"'): 0x22,
    ord(b"\\"): 0x5C,
}


def _run_git_command(args: Sequence[str], cwd: Optional[str] = None) -> Optional[str]:
    """Executes a git command safely and returns standard output, or None on failure."""
    effective_cwd = cwd or os.getcwd()
    try:
        if effective_cwd and os.path.isfile(effective_cwd):
            effective_cwd = os.path.dirname(effective_cwd) or "."
    except (OSError, ValueError):
        pass
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=effective_cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout
    except (OSError, ValueError):
        pass
    return None


def _decode_git_cstyle_path(raw_path: str) -> str:
    """Decodes C-style octal and escape sequences in git quotepath strings while preserving literal UTF-8."""
    trimmed = raw_path.rstrip("\r\n")
    if not trimmed or not trimmed.strip():
        return ""
    if trimmed.startswith('"') and trimmed.endswith('"') and len(trimmed) >= 2:
        inner = trimmed[1:-1]
        try:
            raw_bytes = bytearray()
            inner_bytes = inner.encode("utf-8", errors="replace")
            i = 0
            n = len(inner_bytes)
            while i < n:
                b = inner_bytes[i]
                if b == 0x5C and i + 1 < n:
                    nxt = inner_bytes[i + 1]
                    if 0x30 <= nxt <= 0x37:
                        octal_val = nxt - 0x30
                        i += 2
                        for _ in range(2):
                            if i < n and 0x30 <= inner_bytes[i] <= 0x37:
                                octal_val = (octal_val << 3) + (inner_bytes[i] - 0x30)
                                i += 1
                            else:
                                break
                        raw_bytes.append(octal_val & 0xFF)
                        continue
                    if nxt in _GIT_C_ESCAPES:
                        raw_bytes.append(_GIT_C_ESCAPES[nxt])
                        i += 2
                        continue
                    raw_bytes.append(nxt)
                    i += 2
                    continue
                raw_bytes.append(b)
                i += 1
            return raw_bytes.decode("utf-8", errors="replace")
        except (UnicodeError, ValueError):
            return inner
    return trimmed


def _split_git_lines(text: str) -> List[str]:
    """Splits git output strictly on LF/CRLF without breaking on Unicode line separators."""
    if not text:
        return []
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _skip_json_ws(text: str, pos: int) -> int:
    """Advances pos past RFC 8259 JSON whitespace characters."""
    length = len(text)
    while pos < length and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _extract_notebook_cell_source_chunks(
    nb_text: str, cell_idx: int
) -> Optional[List[Tuple[str, int, int]]]:
    """Extracts (chunk_text, start_offset, end_offset) spans for code cell cell_idx's JSON 'source'."""
    if cell_idx < 0 or not nb_text:
        return None
    decoder = json.JSONDecoder()
    length = len(nb_text)
    pos = _skip_json_ws(nb_text, 0)
    if pos >= length or nb_text[pos] != "{":
        return None
    pos += 1
    try:
        while pos < length:
            pos = _skip_json_ws(nb_text, pos)
            if pos >= length or nb_text[pos] == "}":
                return None
            key, pos = decoder.raw_decode(nb_text, pos)
            if not isinstance(key, str):
                return None
            pos = _skip_json_ws(nb_text, pos)
            if pos >= length or nb_text[pos] != ":":
                return None
            pos = _skip_json_ws(nb_text, pos + 1)
            if key == "cells":
                if pos >= length or nb_text[pos] != "[":
                    return None
                pos += 1
                cur_idx = 0
                while pos < length:
                    pos = _skip_json_ws(nb_text, pos)
                    if pos >= length or nb_text[pos] == "]":
                        return None
                    if cur_idx < cell_idx:
                        _, pos = decoder.raw_decode(nb_text, pos)
                        pos = _skip_json_ws(nb_text, pos)
                        if pos < length and nb_text[pos] == ",":
                            pos += 1
                            cur_idx += 1
                            continue
                        return None
                    # Target cell object
                    if nb_text[pos] != "{":
                        return None
                    pos += 1
                    cell_type: Optional[str] = None
                    chunks: Optional[List[Tuple[str, int, int]]] = None
                    while pos < length:
                        pos = _skip_json_ws(nb_text, pos)
                        if pos >= length or nb_text[pos] == "}":
                            break
                        c_key, pos = decoder.raw_decode(nb_text, pos)
                        if not isinstance(c_key, str):
                            return None
                        pos = _skip_json_ws(nb_text, pos)
                        if pos >= length or nb_text[pos] != ":":
                            return None
                        pos = _skip_json_ws(nb_text, pos + 1)
                        if c_key == "cell_type":
                            val, pos = decoder.raw_decode(nb_text, pos)
                            if isinstance(val, str):
                                cell_type = val
                        elif c_key == "source":
                            if pos < length and nb_text[pos] == "[":
                                pos += 1
                                arr_chunks: List[Tuple[str, int, int]] = []
                                while pos < length:
                                    pos = _skip_json_ws(nb_text, pos)
                                    if pos >= length or nb_text[pos] == "]":
                                        pos += 1
                                        break
                                    elem_start = pos
                                    elem_val, pos = decoder.raw_decode(nb_text, pos)
                                    if not isinstance(elem_val, str):
                                        return None
                                    arr_chunks.append((elem_val, elem_start, max(elem_start, pos - 1)))
                                    pos = _skip_json_ws(nb_text, pos)
                                    if pos < length and nb_text[pos] == ",":
                                        pos += 1
                                chunks = arr_chunks
                            elif pos < length and nb_text[pos] == '"':
                                str_start = pos
                                str_val, pos = decoder.raw_decode(nb_text, pos)
                                if not isinstance(str_val, str):
                                    return None
                                chunks = [(str_val, str_start, max(str_start, pos - 1))]
                            else:
                                return None
                        else:
                            _, pos = decoder.raw_decode(nb_text, pos)
                        pos = _skip_json_ws(nb_text, pos)
                        if pos < length and nb_text[pos] == ",":
                            pos += 1
                    if cell_type != "code" or chunks is None:
                        return None
                    return chunks
                return None
            _, pos = decoder.raw_decode(nb_text, pos)
            pos = _skip_json_ws(nb_text, pos)
            if pos < length and nb_text[pos] == ",":
                pos += 1
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None
    return None


def _map_notebook_cell_lines_to_json_spans(
    nb_text: str, cell_idx: int
) -> Optional[Dict[int, Tuple[int, int]]]:
    """Maps 1-based cell-local line numbers to 1-based raw .ipynb JSON line spans (start, end)."""
    chunks = _extract_notebook_cell_source_chunks(nb_text, cell_idx)
    if chunks is None:
        return None
    line_starts = [0]
    for idx, ch in enumerate(nb_text):
        if ch == "\n":
            line_starts.append(idx + 1)

    line_map: Dict[int, Tuple[int, int]] = {}
    cur_line = 1
    for chunk_str, c_start, c_end in chunks:
        if not chunk_str:
            continue
        j_start = bisect.bisect_right(line_starts, c_start)
        j_end = bisect.bisect_right(line_starts, c_end)
        normalized = chunk_str.replace("\r\n", "\n").replace("\r", "\n")
        parts = normalized.split("\n")
        for seg_idx, seg in enumerate(parts):
            is_last = seg_idx == len(parts) - 1
            if is_last and seg == "":
                continue
            prev = line_map.get(cur_line)
            if prev is None:
                line_map[cur_line] = (j_start, j_end)
            else:
                line_map[cur_line] = (min(prev[0], j_start), max(prev[1], j_end))
            if not is_last:
                cur_line += 1
    return line_map


def _load_notebook_raw_text_for_mapping(
    base_nb_path: str,
    *,
    unit: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Union[str, os.PathLike[str]]] = None,
) -> Optional[str]:
    """Loads raw .ipynb JSON text from inline nbformat buffers or disk for cell-line mapping."""
    if isinstance(unit, dict):
        buf_fmt = unit.get("buffer_format")
        if buf_fmt != "python":
            for key in ("file_source", "source_text"):
                val = unit.get(key)
                if isinstance(val, str) and val.lstrip().startswith("{"):
                    return val
    candidates: List[Path] = []
    if base_nb_path:
        raw_p = Path(base_nb_path)
        if repo_root is not None and not raw_p.is_absolute():
            candidates.append(Path(coerce_unit_file_str(repo_root)) / raw_p)
        candidates.append(raw_p)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.read_text(encoding="utf-8-sig", errors="replace")
        except (OSError, ValueError):
            continue
    return None


def _extract_diff_header_path(line_header: str) -> Optional[str]:
    """Extracts decoded file path from a unified diff --- or +++ header line."""
    rest = line_header.rstrip("\r\n")
    if rest.startswith('"'):
        idx = 1
        escaped = False
        closing_idx = -1
        while idx < len(rest):
            ch = rest[idx]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                closing_idx = idx
                break
            idx += 1
        if closing_idx > 0:
            rest = rest[: closing_idx + 1]
    elif "\t" in rest:
        rest = rest.split("\t", 1)[0]
    rest = _decode_git_cstyle_path(rest)
    if rest in ("/dev/null", ""):
        return None
    return rest


def parse_git_diff_hunks(
    diff_text: str,
    strip_prefix: Optional[bool] = None,
) -> Dict[str, List[Tuple[int, int]]]:
    """Parses unified diff output into mapping of file paths to changed line ranges.

    Args:
        diff_text: Raw unified diff output string.
        strip_prefix: Explicit prefix stripping control:
            - True: always strip standard destination prefixes (e.g. b/, i/, w/, c/).
            - False: preserve path strings verbatim without prefix stripping.
            - None (default): automatically infer from diff headers. Preserves identical
              source/dest pairs (e.g. --no-prefix diffs with paths like b/worker.py)
              while stripping standard paired prefixes (e.g. a/file.py -> b/file.py).
    """
    modified_ranges: Dict[str, List[Tuple[int, int]]] = {}
    current_file: Optional[str] = None
    last_source_file: Optional[str] = None
    old_rem = 0
    new_rem = 0
    seen_diff_git = False
    lines = _split_git_lines(diff_text)
    num_lines = len(lines)

    for idx, line in enumerate(lines):
        if line.startswith("diff --git "):
            seen_diff_git = True
            current_file = None
            last_source_file = None
            old_rem = 0
            new_rem = 0
            continue
        if old_rem > 0 or new_rem > 0:
            is_next_file_header = (
                not seen_diff_git
                and not (old_rem == 1 and new_rem == 1)
                and line.startswith("--- ")
                and idx + 1 < num_lines
                and lines[idx + 1].startswith("+++ ")
                and (
                    idx + 2 >= num_lines
                    or lines[idx + 2].startswith(("@@ ", "--- ", "diff --git "))
                )
            )
            if is_next_file_header:
                old_rem = 0
                new_rem = 0
            else:
                if line.startswith("\\"):
                    continue
                if line.startswith("-") and old_rem > 0:
                    old_rem -= 1
                    continue
                if line.startswith("+") and new_rem > 0:
                    new_rem -= 1
                    continue
                if (line.startswith(" ") or line == "") and old_rem > 0 and new_rem > 0:
                    old_rem -= 1
                    new_rem -= 1
                    continue
                old_rem = 0
                new_rem = 0

        if line.startswith("--- "):
            current_file = None
            last_source_file = _extract_diff_header_path(line[4:])
        elif line.startswith("+++ "):
            dst = _extract_diff_header_path(line[4:])
            if not dst:
                current_file = None
            else:
                has_dest_prefix = len(dst) > 2 and dst[1] == "/" and dst[0] in "biwc"
                if strip_prefix is True:
                    should_strip = has_dest_prefix
                elif strip_prefix is False:
                    should_strip = False
                else:
                    # Auto-detect: preserve --no-prefix paths when source/dest match identically
                    # or share the same leading 2-char directory prefix (e.g. b/old.py -> b/new.py).
                    if last_source_file is not None:
                        src_str = str(last_source_file)
                        if src_str == dst or (has_dest_prefix and src_str[:2] == dst[:2]):
                            should_strip = False
                        elif has_dest_prefix:
                            should_strip = True
                        else:
                            should_strip = False
                    elif has_dest_prefix:
                        should_strip = True
                    else:
                        should_strip = False

                if should_strip:
                    dst = dst[2:]
                current_file = normalize_path_string(dst, strip_anchor=False)
        elif line.startswith("@@ ") and current_file:
            parts = line.split(" ")
            minus_parts = [p for p in parts if p.startswith("-")]
            plus_parts = [p for p in parts if p.startswith("+")]
            old_rem = 0
            new_rem = 0
            if minus_parts:
                old_spec = minus_parts[0][1:]
                try:
                    old_rem = int(old_spec.split(",", 1)[1]) if "," in old_spec else 1
                except ValueError:
                    old_rem = 0
            if plus_parts:
                hunk_spec = plus_parts[0][1:]
                try:
                    if "," in hunk_spec:
                        start_str, count_str = hunk_spec.split(",", 1)
                        start = int(start_str)
                        count = int(count_str)
                    else:
                        start = int(hunk_spec)
                        count = 1
                    new_rem = max(0, count)
                    if count > 0:
                        modified_ranges.setdefault(current_file, []).append((start, start + count - 1))
                except ValueError:
                    new_rem = 0

    return modified_ranges


def _run_git_diff(
    diff_flags: Sequence[str],
    since_ref: Optional[str] = None,
    cwd: Optional[str] = None,
) -> Optional[str]:
    """Builds and executes a safe git diff command isolating revisions from pathspecs."""
    clean_ref = since_ref.strip() if since_ref else None
    if clean_ref and clean_ref.startswith("-"):
        return None
    args = ["diff", *diff_flags]
    if clean_ref:
        args.extend([clean_ref, "--"])
    else:
        args.append("--")
    return _run_git_command(args, cwd=cwd)


def get_git_modified_line_ranges(
    since_ref: Optional[str] = None,
    repo_root: Optional[str] = None,
    cwd: Optional[str] = None,
) -> Dict[str, List[Tuple[int, int]]]:
    """Extracts modified line ranges for files using git diff --unified=0."""
    diff_output = _run_git_diff(
        [
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--unified=0",
            "--src-prefix=a/",
            "--dst-prefix=b/",
        ],
        since_ref=since_ref,
        cwd=repo_root or cwd,
    )
    if not diff_output:
        return {}

    return parse_git_diff_hunks(diff_output, strip_prefix=True)


def get_git_modified_files(
    since_ref: Optional[str] = None,
    repo_root: Optional[str] = None,
    cwd: Optional[str] = None,
) -> List[str]:
    """Extracts normalized file paths of modified files from git diff."""
    diff_output = _run_git_diff(
        ["--no-color", "--name-only"],
        since_ref=since_ref,
        cwd=repo_root or cwd,
    )
    if not diff_output:
        return []
    modified_files: List[str] = []
    for line in _split_git_lines(diff_output):
        trimmed = _decode_git_cstyle_path(line)
        if trimmed:
            norm = normalize_path_string(trimmed, strip_anchor=False)
            if norm and norm not in modified_files:
                modified_files.append(norm)
    return modified_files


def get_git_repo_root(
    since_ref: Optional[str] = None,
    repo_root: Optional[Union[str, Path]] = None,
    cwd: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Resolves the top-level root directory of the current Git worktree, or None if not in a repository.

    Note:
        The since_ref parameter is accepted for signature compatibility with
        polymorphic git diff helper invocations in _safe_call_git_diff_helper,
        but is not utilized for repository root discovery.
    """
    _ = since_ref
    target_cwd = str(repo_root or cwd) if (repo_root or cwd) else None
    raw = _run_git_command(["rev-parse", "--show-toplevel"], cwd=target_cwd)
    if not raw:
        return None
    top = raw.rstrip("\r\n")
    if top and top.strip():
        return normalize_path_string(top, strip_anchor=False)
    return None


def get_git_head_commit(
    repo_root: Optional[Union[str, Path]] = None,
    cwd: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Resolves the current HEAD commit hash of the Git repository, or None if not available."""
    target_cwd = str(repo_root or cwd) if (repo_root or cwd) else None
    raw = _run_git_command(["rev-parse", "HEAD"], cwd=target_cwd)
    if not raw:
        return None
    commit = raw.strip()
    if len(commit) in (40, 64) and all(c in "0123456789abcdefABCDEF" for c in commit):
        return commit.lower()
    return None




def compute_unit_diff_overlap(
    unit: Dict[str, Any],
    modified_ranges: Dict[str, List[Tuple[int, int]]],
    unit_basis: str = "repo",
    *,
    repo_root: Optional[Union[str, os.PathLike[str]]] = None,
) -> Tuple[int, float]:
    """Computes the number of modified lines and the fractional overlap ratio for an AST unit.

    Returns:
        A tuple of (overlapping_modified_line_count, overlap_ratio) where ratio is in [0.0, 1.0].

    Example:
        >>> from pydoppelgangerhunt.git_diff import (
        ...     compute_unit_diff_overlap,
        ...     parse_git_diff_hunks,
        ... )
        >>> diff_text = (
        ...     "--- a/service.py\\n"
        ...     "+++ b/service.py\\n"
        ...     "@@ -10,0 +10,5 @@\\n"
        ... )
        >>> modified_ranges = parse_git_diff_hunks(diff_text)
        >>> unit = {"file": "service.py", "start": 8, "end": 15}
        >>> overlap_count, overlap_ratio = compute_unit_diff_overlap(unit, modified_ranges)
        >>> overlap_count
        5
        >>> overlap_ratio
        0.625
    """
    raw_f = unit_file_str(unit)
    f_with_anchor = normalize_path_string(raw_f, strip_anchor=False)
    matched_cell_local = False
    target_ranges: Optional[List[Tuple[int, int]]] = None
    if isinstance(modified_ranges, DiffRangeMap) or hasattr(modified_ranges, "get_ranges_for_unit"):
        target_ranges = modified_ranges.get_ranges_for_unit(unit, unit_basis=unit_basis)
    elif hasattr(modified_ranges, "repo_ranges") and unit_basis == "repo":
        repo_map = getattr(modified_ranges, "repo_ranges")
        if isinstance(repo_map, dict):
            f_norm = normalize_path_string(raw_f, strip_anchor=True)
            target_ranges = repo_map.get(f_norm)
    elif hasattr(modified_ranges, "target_ranges") and unit_basis == "target":
        target_map = getattr(modified_ranges, "target_ranges")
        if isinstance(target_map, dict):
            f_norm = normalize_path_string(raw_f, strip_anchor=True)
            target_ranges = target_map.get(f_norm)
    else:
        if f_with_anchor in modified_ranges and parse_notebook_cell_anchor(f_with_anchor) is not None:
            target_ranges = modified_ranges[f_with_anchor]
            matched_cell_local = True
        else:
            f_norm = normalize_path_string(raw_f, strip_anchor=True)
            if f_norm in modified_ranges:
                target_ranges = modified_ranges[f_norm]
            else:
                target_ranges = find_matching_path_value(raw_f, modified_ranges)

    if not target_ranges:
        return 0, 0.0

    u_start, u_end = resolve_unit_line_bounds(unit)
    total_unit_lines = max(1, u_end - u_start + 1)

    parsed_nb = None if matched_cell_local else parse_notebook_cell_anchor(raw_f)
    if parsed_nb is not None:
        nb_base, cell_idx = parsed_nb
        nb_text = _load_notebook_raw_text_for_mapping(
            nb_base, unit=unit, repo_root=repo_root
        )
        cell_map = (
            _map_notebook_cell_lines_to_json_spans(nb_text, cell_idx)
            if nb_text is not None
            else None
        )
        if cell_map is None:
            # Cell-local coordinates cannot be mapped to raw .ipynb JSON lines; treat
            # any modification to the enclosing notebook file conservatively.
            return total_unit_lines, 1.0
        modified_cell_lines = 0
        for ln in range(u_start, u_end + 1):
            j_span = cell_map.get(ln)
            if j_span is None:
                continue
            j_start, j_end = j_span
            if any(max(j_start, m_s) <= min(j_end, m_e) for m_s, m_e in target_ranges):
                modified_cell_lines += 1
        return modified_cell_lines, round(modified_cell_lines / total_unit_lines, 4)

    overlapping_lines: Set[int] = set()
    for m_start, m_end in target_ranges:
        overlap_start = max(u_start, m_start)
        overlap_end = min(u_end, m_end)
        if overlap_start <= overlap_end:
            overlapping_lines.update(range(overlap_start, overlap_end + 1))

    overlap_count = len(overlapping_lines)
    overlap_ratio = overlap_count / total_unit_lines
    return overlap_count, round(overlap_ratio, 4)


def is_unit_in_modified_ranges(
    unit: Dict[str, Any],
    modified_ranges: Dict[str, List[Tuple[int, int]]],
    min_overlap_ratio: float = 0.0,
    policy: str = "any",
    unit_basis: str = "repo",
    repo_root: Optional[Union[str, os.PathLike[str]]] = None,
) -> bool:
    """Checks if AST unit overlaps with git-modified line ranges according to the partial hunk policy.

    Policies:
        - "any": Overlaps if at least 1 line is modified (and overlap_ratio >= min_overlap_ratio).
        - "major": Overlaps if at least 50% of the unit lines are modified (or min_overlap_ratio if > 0).
        - "new": Overlaps if at least 80% of the unit lines are modified (or min_overlap_ratio if > 0).
    """
    overlap_count, ratio = compute_unit_diff_overlap(
        unit, modified_ranges, unit_basis=unit_basis, repo_root=repo_root
    )
    if overlap_count == 0:
        return False

    effective_ratio_floor = min_overlap_ratio
    if effective_ratio_floor <= 0.0:
        if policy == "major":
            effective_ratio_floor = MAJOR_POLICY_THRESHOLD
        elif policy == "new":
            effective_ratio_floor = NEW_POLICY_THRESHOLD

    return ratio >= effective_ratio_floor


def filter_clones_by_git_diff(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    modified_ranges: Dict[str, List[Tuple[int, int]]],
    policy: str = "any",
    min_overlap_ratio: float = 0.0,
    both_units: bool = False,
    unit_basis: str = "repo",
    repo_root: Optional[Union[str, os.PathLike[str]]] = None,
) -> List[Tuple[float, Dict[str, Any], Dict[str, Any]]]:
    """Filters clones based on git-modified line ranges and partial hunk policy."""
    if not modified_ranges:
        return []
    filtered: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    matched_units_count = 0
    total_units_count = 0
    for sim, u1, u2 in clones:
        total_units_count += 2
        u1_mod = is_unit_in_modified_ranges(
            u1,
            modified_ranges,
            min_overlap_ratio=min_overlap_ratio,
            policy=policy,
            unit_basis=unit_basis,
            repo_root=repo_root,
        )
        u2_mod = is_unit_in_modified_ranges(
            u2,
            modified_ranges,
            min_overlap_ratio=min_overlap_ratio,
            policy=policy,
            unit_basis=unit_basis,
            repo_root=repo_root,
        )
        if u1_mod:
            matched_units_count += 1
        if u2_mod:
            matched_units_count += 1
        if both_units:
            if u1_mod and u2_mod:
                filtered.append((sim, u1, u2))
        else:
            if u1_mod or u2_mod:
                filtered.append((sim, u1, u2))

    if clones and matched_units_count == 0:
        if isinstance(modified_ranges, DiffRangeMap) or (
            hasattr(modified_ranges, "repo_ranges") and hasattr(modified_ranges, "target_ranges")
        ):
            target_map = getattr(modified_ranges, "target_ranges", {})
            repo_map = getattr(modified_ranges, "repo_ranges", {})
            active_coord_set = repo_map if unit_basis == "repo" else target_map
            alt_coord_set = target_map if unit_basis == "repo" else repo_map
            if active_coord_set:
                alt_basis = "target" if unit_basis == "repo" else "repo"
                alt_matches = 0
                for _, u1, u2 in clones:
                    for u in (u1, u2):
                        rf = unit_file_str(u)
                        fn = normalize_path_string(rf, strip_anchor=True)
                        if fn and fn in alt_coord_set:
                            alt_matches += 1
                if alt_matches > 0:
                    logger.debug(
                        "DiffRangeMap lookup with authoritative coordinate set '%s' came back empty across all %d unit(s), "
                        "but %d unit(s) matched alternative basis '%s'. Possible basis mismatch.",
                        unit_basis,
                        total_units_count,
                        alt_matches,
                        alt_basis,
                    )
                else:
                    logger.debug(
                        "DiffRangeMap lookup with authoritative coordinate set '%s' came back empty across all %d unit(s).",
                        unit_basis,
                        total_units_count,
                    )

    return filtered


def get_git_blame_info(
    file_path: str,
    start_line: int,
    end_line: int,
    repo_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Extracts git commit and author metadata for a line range using git blame --porcelain."""
    unknown_blame: Dict[str, Any] = {
        "author": "Unknown",
        "commit": "unknown",
        "timestamp": 0,
        "summary": "",
    }
    norm_file = normalize_path_string(file_path, strip_anchor=True)
    if not norm_file:
        return unknown_blame
    start_l = max(1, start_line)
    end_l = max(start_l, end_line)
    parsed_nb = parse_notebook_cell_anchor(file_path)
    if parsed_nb is not None:
        nb_base, cell_idx = parsed_nb
        nb_text = _load_notebook_raw_text_for_mapping(nb_base, repo_root=repo_root)
        cell_map = (
            _map_notebook_cell_lines_to_json_spans(nb_text, cell_idx)
            if nb_text is not None
            else None
        )
        if not cell_map:
            return unknown_blame
        mapped_spans = [
            cell_map[ln] for ln in range(start_l, end_l + 1) if ln in cell_map
        ]
        if not mapped_spans:
            return unknown_blame
        start_l = min(sp[0] for sp in mapped_spans)
        end_l = max(sp[1] for sp in mapped_spans)
    args = ["blame", "-L", f"{start_l},{end_l}", "--porcelain", "--", norm_file]

    blame_text = _run_git_command(args, cwd=repo_root)
    if not blame_text:
        return unknown_blame

    latest_time = 0
    latest_commit = "unknown"
    commit_authors: Dict[str, str] = {}
    commit_summaries: Dict[str, str] = {}
    commit_times: Dict[str, int] = {}
    current_commit = ""

    for line in _split_git_lines(blame_text):
        parts = line.split(" ", 1)
        if len(parts[0]) in (40, 64) and all(c in "0123456789abcdefABCDEF" for c in parts[0]):
            current_commit = parts[0][:8]
            if latest_commit == "unknown":
                latest_commit = current_commit
        elif line.startswith("author "):
            commit_authors[current_commit] = line[7:].strip()
        elif line.startswith("author-time "):
            try:
                t_val = int(line[12:].strip())
                commit_times[current_commit] = t_val
                if t_val > latest_time:
                    latest_time = t_val
                    latest_commit = current_commit
            except ValueError:
                pass
        elif line.startswith("summary "):
            commit_summaries[current_commit] = line[8:].strip()

    return {
        "author": commit_authors.get(latest_commit, "Unknown"),
        "commit": latest_commit,
        "timestamp": latest_time,
        "summary": commit_summaries.get(latest_commit, ""),
    }


def check_temporal_divergence(
    u1: Dict[str, Any],
    u2: Dict[str, Any],
    repo_root: Optional[str] = None,
    max_divergence_days: int = 90,
) -> Optional[Dict[str, Any]]:
    """Detects whether two clone instances exhibit temporal divergence (asymmetric commit ages)."""
    f1 = normalize_path_string(unit_file_str(u1), strip_anchor=False)
    f2 = normalize_path_string(unit_file_str(u2), strip_anchor=False)
    if not f1 or not f2:
        return None
    s1, e1 = resolve_unit_line_bounds(u1)
    s2, e2 = resolve_unit_line_bounds(u2)
    b1 = get_git_blame_info(f1, s1, e1, repo_root=repo_root)
    b2 = get_git_blame_info(f2, s2, e2, repo_root=repo_root)

    t1 = b1.get("timestamp", 0)
    t2 = b2.get("timestamp", 0)
    if t1 <= 0 or t2 <= 0:
        return None

    delta_sec = abs(t1 - t2)
    delta_days = delta_sec / 86400.0
    if delta_days >= max_divergence_days:
        return {
            "divergence_days": round(delta_days, 1),
            "u1_blame": b1,
            "u2_blame": b2,
            "newer": u1 if t1 >= t2 else u2,
            "older": u2 if t1 >= t2 else u1,
        }
    return None
