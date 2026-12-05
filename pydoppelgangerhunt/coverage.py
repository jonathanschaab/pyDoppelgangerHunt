"""Pure standard library test coverage reader and asymmetric coverage analyzer."""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Optional, Set, Tuple, Union
import xml.etree.ElementTree as ET

from pydoppelgangerhunt.config import find_matching_path_value, normalize_path_string
from pydoppelgangerhunt.source_lines import (
    coerce_unit_file_str,
    resolve_unit_line_bounds,
    unit_file_str,
)


def _decode_numbits(bit_blob: bytes, covered_lines: Set[int], max_bits: Optional[int] = None, one_based: bool = False) -> None:
    """Decodes packed coverage bitfield bytes into covered_lines."""
    valid_max = (
        max_bits
        if isinstance(max_bits, int) and not isinstance(max_bits, bool)
        else None
    )
    offset = 1 if one_based else 0
    for byte_idx, byte_val in enumerate(bit_blob):
        if not byte_val:
            continue
        for bit_idx in range(8):
            line_num = byte_idx * 8 + bit_idx + offset
            if valid_max is not None and line_num > valid_max:
                return
            if line_num > 0 and ((byte_val >> bit_idx) & 1):
                covered_lines.add(line_num)


def _read_sqlite_coverage(coverage_path: str) -> Dict[str, Set[int]]:
    """Reads covered line sets per file from SQLite-based .coverage file."""
    coverage_map: Dict[str, Set[int]] = {}
    if not os.path.isfile(coverage_path):
        return coverage_map
    conn = None
    try:
        try:
            ro_uri = f"{Path(coverage_path).resolve().as_uri()}?mode=ro"
        except (OSError, ValueError):
            ro_uri = None
        if ro_uri is not None:
            conn = sqlite3.connect(ro_uri, uri=True)
        else:
            conn = sqlite3.connect(coverage_path)
        cursor = conn.cursor()

        cursor.execute("SELECT id, path FROM file")
        file_map = {
            row[0]: normalize_path_string(row[1], strip_anchor=False)
            for row in cursor.fetchall()
            if isinstance(row[1], str) and row[1]
        }

        try:
            cursor.execute("SELECT file_id, numbits FROM line_bits")
            for file_id, bit_blob in cursor.fetchall():
                fpath = file_map.get(file_id)
                if not fpath or not isinstance(bit_blob, (bytes, bytearray)):
                    continue
                _decode_numbits(bytes(bit_blob), coverage_map.setdefault(fpath, set()))
        except sqlite3.OperationalError:
            try:
                cursor.execute("SELECT file_id, num_bits, bits FROM line_bits")
                for file_id, num_bits, bit_blob in cursor.fetchall():
                    fpath = file_map.get(file_id)
                    if not fpath or not isinstance(bit_blob, (bytes, bytearray)):
                        continue
                    if num_bits is not None and (
                        isinstance(num_bits, bool) or not isinstance(num_bits, int)
                    ):
                        continue
                    _decode_numbits(
                        bytes(bit_blob),
                        coverage_map.setdefault(fpath, set()),
                        max_bits=num_bits,
                        one_based=True,
                    )
            except sqlite3.OperationalError:
                pass

        if not any(coverage_map.values()):
            try:
                cursor.execute(
                    "SELECT file_id, fromno, tono FROM arc WHERE fromno > 0 OR tono > 0"
                )
                for file_id, fromno, tono in cursor.fetchall():
                    fpath = file_map.get(file_id)
                    if fpath:
                        lines = coverage_map.setdefault(fpath, set())
                        if isinstance(fromno, int) and not isinstance(fromno, bool) and fromno > 0:
                            lines.add(fromno)
                        if isinstance(tono, int) and not isinstance(tono, bool) and tono > 0:
                            lines.add(tono)
            except sqlite3.OperationalError:
                pass
    except (sqlite3.Error, OSError, TypeError, ValueError):
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except (sqlite3.Error, OSError):
                pass

    return coverage_map


def _read_xml_coverage(xml_path: str) -> Dict[str, Set[int]]:
    """Reads covered line sets per file from Cobertura coverage.xml."""
    coverage_map: Dict[str, Set[int]] = {}
    if not os.path.isfile(xml_path):
        return coverage_map

    try:
        tree = ET.parse(xml_path)  # nosec B314
        root = tree.getroot()
        for class_node in root.findall(".//class"):
            filename = class_node.get("filename")
            if not filename:
                continue
            norm_file = normalize_path_string(filename, strip_anchor=False)
            covered_lines = coverage_map.setdefault(norm_file, set())
            for line_node in class_node.findall("./lines/line"):
                hits = line_node.get("hits", "0")
                try:
                    line_num = int(line_node.get("number", 0))
                    if int(hits) > 0 and line_num > 0:
                        covered_lines.add(line_num)
                except ValueError:
                    pass
    except (ET.ParseError, OSError):
        pass

    return coverage_map


def read_coverage_data(coverage_path: Union[str, os.PathLike[str]]) -> Dict[str, Set[int]]:
    """Dispatches to SQLite or XML coverage reader based on file format."""
    path_str = coerce_unit_file_str(coverage_path)
    if not path_str:
        return {}
    if path_str.lower().endswith(".xml"):
        return _read_xml_coverage(path_str)
    return _read_sqlite_coverage(path_str)


def compute_unit_coverage(
    unit: Dict[str, Any], coverage_data: Dict[str, Set[int]]
) -> float:
    """Computes statement coverage percentage for an AST unit's line range."""
    if not coverage_data or not unit:
        return 0.0

    covered_lines = find_matching_path_value(unit_file_str(unit), coverage_data)
    if not covered_lines:
        return 0.0

    start, end = resolve_unit_line_bounds(unit)
    total_lines = max(1, end - start + 1)
    covered_count = sum(1 for ln in range(start, end + 1) if ln in covered_lines)
    return min(1.0, covered_count / float(total_lines))


def check_asymmetric_coverage(
    u1: Dict[str, Any],
    u2: Dict[str, Any],
    coverage_data: Dict[str, Set[int]],
    min_diff: float = 0.40,
) -> Optional[Tuple[float, float]]:
    """Detects if a clone pair has asymmetrical test coverage, posing a silent bug risk."""
    cov1 = compute_unit_coverage(u1, coverage_data)
    cov2 = compute_unit_coverage(u2, coverage_data)
    if abs(cov1 - cov2) + 1e-12 >= min_diff:
        return cov1, cov2
    return None
