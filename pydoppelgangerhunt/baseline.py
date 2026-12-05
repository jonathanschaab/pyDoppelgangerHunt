"""Grandfathered clone baseline recording, loading, and filtering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from pydoppelgangerhunt._baseline_calibration import (  # pylint: disable=unused-import,useless-import-alias
    CALIBRATION_REDUCTION_METRIC_KEYS as CALIBRATION_REDUCTION_METRIC_KEYS,
    HARVEST_BOOLEAN_MODES as HARVEST_BOOLEAN_MODES,
    MAX_CALIBRATION_UNITS as MAX_CALIBRATION_UNITS,
    ShingleKeyWireFormat as ShingleKeyWireFormat,
    _attach_calibration_flags,
    _attach_reduction_metrics,
    _deep_tuple,
    _deserialize_shingle_key,
    _safe_hex_hash,
    _safe_index_frequency,
    _safe_str,
    _safe_total_units,
    _sanitize_shingle_frequency_dict,
    _serialize_shingle_key,
    compute_calibration_config_hash as compute_calibration_config_hash,
    compute_corpus_calibration as compute_corpus_calibration,
    normalize_calibration_max_index_frequency,
)
from pydoppelgangerhunt.canonical_path import (
    CanonicalPathResolver,
    is_case_fold_platform,
    lexical_relative_to,
    normalize_lexical_posix,
)
from pydoppelgangerhunt.config import (
    canonical_path_key,
    find_matching_path_value,
    normalize_path_string,
    paths_match_boundary,
)
from pydoppelgangerhunt.source_lines import coerce_unit_file_str, unit_file_str
from . import git_diff

logger = logging.getLogger(__name__)


# ==============================================================================
# Semantic Type Aliases for Fingerprints, Hashes, and Calibration Shingle Keys
# ==============================================================================
UnitStructuralHash = str
PureStructuralFingerprint = str
NamespacedStructuralFingerprint = str
ClonePairStructuralFingerprint = str
ClonePairFingerprint = str



def compute_unit_structural_hash(unit: Dict[str, Any]) -> UnitStructuralHash:
    """Computes deterministic structural content hash for an AST unit."""
    if "structural_hash" in unit and unit["structural_hash"]:
        return str(unit["structural_hash"])
    tokens = unit.get("tokens", [])
    # Truncating SHA-256 to 16 hex characters provides 64 bits of entropy (keyspace: 2^64 ≈ 1.84e19).
    # Per the Birthday Paradox, the collision probability P for N items is approximately P ≈ N^2 / (2 * 2^64).
    # For a large repository with N = 100,000 units, P ≈ 2.7e-10 (< 1 in 3.7 billion).
    # Even for N = 1,000,000 units, P ≈ 2.7e-8 (< 1 in 37 million). A 50% collision threshold requires ~5.06 billion units.
    if tokens:
        return hashlib.sha256(" ".join(tokens).encode("utf-8")).hexdigest()[:16]
    vec = unit.get("vector", {})
    sorted_vec = json.dumps(vec, sort_keys=True)
    return hashlib.sha256(sorted_vec.encode("utf-8")).hexdigest()[:16]


def _format_paired_endpoints(ep1: str, ep2: str) -> str:
    """Formats two endpoints into an order-invariant clone pair representation."""
    ordered = sorted([ep1, ep2])
    return f"{ordered[0]} <===> {ordered[1]}"


def extract_unit_namespace(file_path: str) -> str:
    """Extracts canonical module/package directory namespace from a file path."""
    norm_path = canonical_path_key(file_path, strip_anchor=False)
    if "/" not in norm_path:
        return "."
    parent = norm_path.rsplit("/", 1)[0]
    return parent if parent else "."


def _paired_hashed_fingerprint(
    u1: Dict[str, Any], u2: Dict[str, Any], prefix1: str, prefix2: str
) -> str:
    h1 = compute_unit_structural_hash(u1)
    h2 = compute_unit_structural_hash(u2)
    return _format_paired_endpoints(f"{prefix1}#{h1}", f"{prefix2}#{h2}")


def namespaced_structural_fingerprint(u1: Dict[str, Any], u2: Dict[str, Any]) -> NamespacedStructuralFingerprint:
    """Computes order-invariant structural content fingerprint bound to module/package namespaces."""
    ns1 = extract_unit_namespace(unit_file_str(u1))
    ns2 = extract_unit_namespace(unit_file_str(u2))
    return _paired_hashed_fingerprint(u1, u2, ns1, ns2)


def pure_structural_fingerprint(u1: Dict[str, Any], u2: Dict[str, Any]) -> PureStructuralFingerprint:
    """Computes path-independent, order-invariant structural content fingerprint for a clone pair."""
    return _format_paired_endpoints(compute_unit_structural_hash(u1), compute_unit_structural_hash(u2))


def clone_pair_structural_fingerprint(u1: Dict[str, Any], u2: Dict[str, Any]) -> ClonePairStructuralFingerprint:
    """Computes order-invariant structural content fingerprint for a clone pair."""
    f1 = canonical_path_key(unit_file_str(u1), strip_anchor=False)
    f2 = canonical_path_key(unit_file_str(u2), strip_anchor=False)
    return _paired_hashed_fingerprint(u1, u2, f1, f2)


def clone_pair_fingerprint(u1: Dict[str, Any], u2: Dict[str, Any]) -> ClonePairFingerprint:
    """Computes stable, order-invariant fingerprint for a clone pair."""
    f1 = canonical_path_key(unit_file_str(u1), strip_anchor=False)
    f2 = canonical_path_key(unit_file_str(u2), strip_anchor=False)
    n1 = str(u1.get("name") or "unit1")
    n2 = str(u2.get("name") or "unit2")
    return _format_paired_endpoints(f"{f1}:{n1}", f"{f2}:{n2}")


def _write_baseline_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    """Validates strict RFC 8259 JSON serialization and atomically replaces path via a sibling temp file."""
    payload = json.dumps(data, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            tmp_file.write(payload)
            tmp_file.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def record_baseline(
    clones: Sequence[Union[Tuple[float, Dict[str, Any], Dict[str, Any]], Dict[str, Any]]],
    baseline_path: Union[str, os.PathLike[str]],
    target: Union[str, os.PathLike[str]],
    threshold: float,
    *,
    corpus_calibration: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Union[str, os.PathLike[str]]] = None,
    clone_basis: Optional[str] = None,
) -> str:
    """Records detected clones into a JSON baseline file for grandfathering."""
    target_repo_rel = None
    res = _build_baseline_path_resolver(root=repo_root, target=target)
    if res is not None:
        target_repo_rel = res.target_in_repo

    active_clone_basis = _detect_clone_path_basis(
        clones,
        target_repo_rel,
        explicit_basis=clone_basis,
        repo_root=repo_root or (res.repo_resolved if res is not None else None),
        target=target,
    )

    fingerprints: List[Dict[str, Any]] = []
    for item in clones:
        raw_sim: Any = 1.0
        u1: Dict[str, Any] = {}
        u2: Dict[str, Any] = {}
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            raw_sim = item[0]
            u1 = item[1] if isinstance(item[1], dict) else {}
            u2 = item[2] if isinstance(item[2], dict) else {}
        elif isinstance(item, dict):
            raw_sim = item.get("similarity", 1.0)
            # Supports both nested unit dictionaries (item["u1"]/item["u2"] or item["unit_a"]/item["unit_b"])
            # and flat baseline records (where item directly contains file_a/b, name_a/b, hash_a/b).
            # When flat, both u1 and u2 reference item so endpoint lookups fall back to their _a and _b variants.
            u1 = item.get("u1") or item.get("unit_a") or item
            u2 = item.get("u2") or item.get("unit_b") or item
        if isinstance(raw_sim, bool):
            raise ValueError(f"Clone similarity must be a finite number, got {raw_sim!r}")
        sim = float(raw_sim)

        fa_raw = normalize_path_string(
            coerce_unit_file_str(u1.get("file") or u1.get("file_a")), strip_anchor=False
        )
        fb_raw = normalize_path_string(
            coerce_unit_file_str(u2.get("file") or u2.get("file_b")), strip_anchor=False
        )

        fa_target = fa_raw
        fb_target = fb_raw
        cf = res.case_fold if res is not None else is_case_fold_platform()
        if res is not None:
            resolved_a = res.resolve(fa_raw, basis=active_clone_basis)
            if resolved_a.target_relative:
                fa_target = resolved_a.target_relative
            resolved_b = res.resolve(fb_raw, basis=active_clone_basis)
            if resolved_b.target_relative:
                fb_target = resolved_b.target_relative
        elif target_repo_rel and active_clone_basis == "repo_relative":
            rel_a = lexical_relative_to(fa_raw, target_repo_rel, case_fold=cf)
            if rel_a:
                fa_target = rel_a
            rel_b = lexical_relative_to(fb_raw, target_repo_rel, case_fold=cf)
            if rel_b:
                fb_target = rel_b
        elif target is not None:
            t_norm = normalize_lexical_posix(coerce_unit_file_str(target))
            rel_a = lexical_relative_to(fa_raw, t_norm, case_fold=cf)
            if rel_a:
                fa_target = rel_a
            rel_b = lexical_relative_to(fb_raw, t_norm, case_fold=cf)
            if rel_b:
                fb_target = rel_b

        if isinstance(sim, bool) or not math.isfinite(sim):
            raise ValueError(f"Clone similarity must be a finite number, got {sim!r}")

        u1_rec = dict(u1, file=fa_target)
        u2_rec = dict(u2, file=fb_target)
        if "name" not in u1_rec and "name_a" in u1:
            u1_rec["name"] = u1["name_a"]
        if "name" not in u2_rec and "name_b" in u2:
            u2_rec["name"] = u2["name_b"]
        if "structural_hash" not in u1_rec and "hash_a" in u1:
            u1_rec["structural_hash"] = u1["hash_a"]
        if "structural_hash" not in u2_rec and "hash_b" in u2:
            u2_rec["structural_hash"] = u2["hash_b"]

        fingerprints.append({
            "fingerprint": clone_pair_fingerprint(u1_rec, u2_rec),
            "structural_fingerprint": clone_pair_structural_fingerprint(u1_rec, u2_rec),
            "namespaced_structural_fingerprint": namespaced_structural_fingerprint(u1_rec, u2_rec),
            "pure_structural_fingerprint": pure_structural_fingerprint(u1_rec, u2_rec),
            "similarity": round(sim, 4),
            "file_a": fa_target,
            "name_a": str(u1_rec.get("name") or "unit1"),
            "hash_a": compute_unit_structural_hash(u1_rec),
            "namespace_a": extract_unit_namespace(fa_target),
            "file_b": fb_target,
            "name_b": str(u2_rec.get("name") or "unit2"),
            "hash_b": compute_unit_structural_hash(u2_rec),
            "namespace_b": extract_unit_namespace(fb_target),
        })

    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ValueError(f"Baseline threshold must be a finite number, got {threshold!r}")
    target_serialized = coerce_unit_file_str(target) if isinstance(target, os.PathLike) else target
    data: Dict[str, Any] = {
        "version": "1.5.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": target_serialized,
        "path_basis": "target_relative",
        "threshold": threshold,
        "clone_count": len(fingerprints),
        "fingerprints": fingerprints,
    }
    target_p = Path(baseline_path)
    if target_repo_rel:
        data["target_repo_relative"] = target_repo_rel
    probe_target = repo_root or target
    probe_dir: Optional[Union[str, Path]] = None
    try:
        t_p = Path(probe_target) if probe_target is not None else None
        probe_dir = (
            t_p.parent
            if (t_p and (t_p.is_file() or (not t_p.is_dir() and t_p.suffix.lower() in (".py", ".ipynb"))))
            else t_p
        )
    except (ValueError, OSError, RuntimeError):
        probe_dir = (
            os.fspath(probe_target)
            if isinstance(probe_target, os.PathLike)
            else probe_target
        )
    head_commit = git_diff.get_git_head_commit(repo_root=probe_dir)
    if head_commit:
        data["recorded_commit"] = head_commit
    if isinstance(corpus_calibration, dict):
        total_units_val = _safe_total_units(corpus_calibration.get("total_units"))

        safe_max_freq: Optional[float] = normalize_calibration_max_index_frequency(
            corpus_calibration
        )

        safe_stops: List[Any] = []
        raw_stops = corpus_calibration.get("global_stop_shingles", [])
        if isinstance(raw_stops, (list, set, tuple)):
            for sh in raw_stops:
                try:
                    elem = list(sh) if isinstance(sh, (tuple, list)) else sh
                    try:
                        json.dumps(elem, allow_nan=False)
                        safe_stops.append(elem)
                    except (TypeError, ValueError):
                        safe_stops.append(str(elem))
                except (TypeError, ValueError, RecursionError):
                    continue
        safe_stops.sort(key=_serialize_shingle_key)

        safe_shingle_freqs = _sanitize_shingle_frequency_dict(
            corpus_calibration.get("shingle_frequencies", {}),
            _serialize_shingle_key,
            max_units=total_units_val,
        )

        calib_entry: Dict[str, Any] = {
            "total_units": total_units_val,
            "max_index_frequency": safe_max_freq,
            "global_stop_shingles": safe_stops,
            "shingle_frequencies": dict(sorted(safe_shingle_freqs.items(), key=lambda item: item[0])),
        }
        _attach_calibration_flags(calib_entry, corpus_calibration)
        _attach_reduction_metrics(calib_entry, corpus_calibration)
        if target_repo_rel:
            calib_entry["target_repo_relative"] = target_repo_rel
            calib_entry["scope"] = target_repo_rel
        elif target_repo_rel == "":
            calib_entry.pop("target_repo_relative", None)
            calib_entry.pop("scope", None)
        elif not calib_entry.get("scope"):
            raw_sc = corpus_calibration.get("scope") or corpus_calibration.get("target_repo_relative")
            if raw_sc:
                norm_sc = normalize_lexical_posix(str(raw_sc)).strip("/")
                eff_sc = norm_sc if (norm_sc and norm_sc != ".") else None
                calib_entry["scope"] = eff_sc
                calib_entry["target_repo_relative"] = eff_sc
        if target_serialized:
            calib_entry["target"] = target_serialized
        calib_config_hash = compute_calibration_config_hash(calib_entry)
        calib_entry["config_hash"] = calib_config_hash
        if head_commit:
            calib_entry["recorded_commit"] = head_commit
        data["corpus_calibration"] = calib_entry
        data["config_hash"] = calib_config_hash
    _write_baseline_json_atomic(target_p, data)
    return str(target_p)


class BaselineFingerprints(set):  # type: ignore[type-arg]
    """Set of baseline fingerprints with structured record metadata for granular disambiguation."""

    def __init__(
        self,
        fps: Optional[Set[str]] = None,
        records: Optional[List[Dict[str, Any]]] = None,
        corpus_calibration: Optional[Dict[str, Any]] = None,
        path_basis: Optional[str] = None,
        target_repo_relative: Optional[str] = None,
        config_hash: Optional[str] = None,
        recorded_commit: Optional[str] = None,
        target: Optional[str] = None,
    ) -> None:
        super().__init__(fps or set())
        self.records: List[Dict[str, Any]] = records or []
        self.corpus_calibration: Optional[Dict[str, Any]] = corpus_calibration
        self.path_basis: Optional[str] = path_basis
        self.target_repo_relative: Optional[str] = target_repo_relative
        self.config_hash: Optional[str] = config_hash
        self.recorded_commit: Optional[str] = recorded_commit
        self.target: Optional[str] = target

    def _get_calibration_float(self, key: str) -> Optional[float]:
        """Extracts a finite floating-point metric from corpus calibration, or None."""
        if isinstance(self.corpus_calibration, dict):
            val = self.corpus_calibration.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
                return float(val)
        return None

    @property
    def calibration_reduction_ratio(self) -> Optional[float]:
        """Returns shingle reduction ratio from corpus calibration, if available."""
        return self._get_calibration_float("shingle_reduction_ratio")

    @property
    def calibration_compression_ratio(self) -> Optional[float]:
        """Returns shingle compression ratio from corpus calibration, if available."""
        return self._get_calibration_float("shingle_compression_ratio")


def _split_fingerprint_endpoint(endpoint: str) -> Optional[Tuple[str, str]]:
    """Splits a fingerprint endpoint 'path:symbol' on the first ':' after directory separators / Windows drive."""
    if ":" not in endpoint:
        return None
    drive_start = (
        2
        if (
            len(endpoint) >= 2
            and endpoint[0].isalpha()
            and endpoint[1] == ":"
        )
        else 0
    )
    last_sep = max(endpoint.rfind("/"), endpoint.rfind("\\"))
    search_start = max(drive_start, last_sep + 1)
    colon_idx = endpoint.find(":", search_start)
    if colon_idx < 0:
        return None
    return endpoint[:colon_idx], endpoint[colon_idx + 1 :]


def _parse_legacy_fingerprint_record(raw_fp: str) -> Dict[str, Any]:
    """Parses a legacy string fingerprint into a baseline record dictionary."""
    rec: Dict[str, Any] = {"fingerprint": raw_fp}
    parts = raw_fp.split(" <===> ")
    if len(parts) == 2:
        for idx, suffix in enumerate(["a", "b"]):
            split_ep = _split_fingerprint_endpoint(parts[idx])
            if split_ep is not None:
                rec[f"file_{suffix}"], rec[f"name_{suffix}"] = split_ep
    return rec


def load_baseline(baseline_path: str) -> BaselineFingerprints:
    """Loads grandfathered clone fingerprints and structural hashes from a JSON baseline file."""
    path = Path(baseline_path)
    if not path.exists():
        return BaselineFingerprints()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            return BaselineFingerprints()
        raw_fingerprints = data.get("fingerprints", [])
        fingerprints = raw_fingerprints if isinstance(raw_fingerprints, list) else []
        fps: Set[str] = set()
        records: List[Dict[str, Any]] = []
        for raw_item in fingerprints:
            if isinstance(raw_item, str):
                item_str = str(raw_item).strip()
                if item_str:
                    fps.add(item_str)
                    records.append(_parse_legacy_fingerprint_record(item_str))
                continue
            if not isinstance(raw_item, dict):
                continue
            item = raw_item
            rec = dict(item)
            raw_fp = item.get("fingerprint")
            if isinstance(raw_fp, str) and raw_fp:
                fp_str = raw_fp
                fps.add(fp_str)
                parts = fp_str.split(" <===> ")
                if len(parts) == 2:
                    for idx, suffix in enumerate(["a", "b"]):
                        split_ep = _split_fingerprint_endpoint(parts[idx])
                        if split_ep is not None:
                            rec.setdefault(f"file_{suffix}", split_ep[0])
                            rec.setdefault(f"name_{suffix}", split_ep[1])

            raw_sfp = item.get("structural_fingerprint")
            raw_hash_a = item.get("hash_a")
            raw_hash_b = item.get("hash_b")
            has_valid_hashes = (
                isinstance(raw_hash_a, str)
                and bool(raw_hash_a)
                and isinstance(raw_hash_b, str)
                and bool(raw_hash_b)
            )
            if isinstance(raw_sfp, str) and raw_sfp:
                fps.add(raw_sfp)
            elif has_valid_hashes:
                f_a = canonical_path_key(str(rec.get("file_a") or ""), strip_anchor=False)
                f_b = canonical_path_key(str(rec.get("file_b") or ""), strip_anchor=False)
                sfp = _format_paired_endpoints(f"{f_a}#{raw_hash_a}", f"{f_b}#{raw_hash_b}")
                rec["structural_fingerprint"] = sfp
                fps.add(sfp)

            raw_ns_sfp = item.get("namespaced_structural_fingerprint")
            if isinstance(raw_ns_sfp, str) and raw_ns_sfp:
                fps.add(raw_ns_sfp)
            elif has_valid_hashes:
                ns_a = (
                    item["namespace_a"]
                    if isinstance(item.get("namespace_a"), str) and item["namespace_a"]
                    else extract_unit_namespace(str(rec.get("file_a") or ""))
                )
                ns_b = (
                    item["namespace_b"]
                    if isinstance(item.get("namespace_b"), str) and item["namespace_b"]
                    else extract_unit_namespace(str(rec.get("file_b") or ""))
                )
                rec["namespace_a"] = ns_a
                rec["namespace_b"] = ns_b
                ns_sfp = _format_paired_endpoints(f"{ns_a}#{raw_hash_a}", f"{ns_b}#{raw_hash_b}")
                rec["namespaced_structural_fingerprint"] = ns_sfp
                fps.add(ns_sfp)

            raw_pure_sfp = item.get("pure_structural_fingerprint")
            if isinstance(raw_pure_sfp, str) and raw_pure_sfp:
                pure_sfp = raw_pure_sfp
                fps.add(pure_sfp)
                if not rec.get("hash_a") or not rec.get("hash_b"):
                    fh_a, fh_b = _extract_record_structural_hashes(rec)
                    if not rec.get("hash_a") and fh_a:
                        rec["hash_a"] = fh_a
                    if not rec.get("hash_b") and fh_b:
                        rec["hash_b"] = fh_b
            elif "hash_a" in item and "hash_b" in item and item["hash_a"] and item["hash_b"]:
                pure_sfp = _format_paired_endpoints(str(item["hash_a"]), str(item["hash_b"]))
                rec["pure_structural_fingerprint"] = pure_sfp
                fps.add(pure_sfp)

            records.append(rec)

        raw_calib = data.get("corpus_calibration")
        corpus_calibration: Optional[Dict[str, Any]] = None
        calib_cfg_hash: Optional[str] = None
        raw_explicit_hash: Optional[str] = None
        raw_hash_absent = True
        explicit_hash_was_valid = False
        calib_commit: Optional[str] = None
        if isinstance(raw_calib, dict):
            raw_stops = raw_calib.get("global_stop_shingles", [])
            decoded_stops: Set[Any] = set()
            if isinstance(raw_stops, (list, set, tuple)):
                for sh in raw_stops:
                    try:
                        decoded_stops.add(_deep_tuple(sh))
                    except (TypeError, ValueError, RecursionError):
                        continue
            calib_total_units = _safe_total_units(raw_calib.get("total_units"))
            raw_freqs = raw_calib.get("shingle_frequencies")
            decoded_freqs: Optional[Dict[Any, int]] = None
            if isinstance(raw_freqs, dict):
                decoded_freqs = _sanitize_shingle_frequency_dict(
                    raw_freqs,
                    _deserialize_shingle_key,
                    max_units=calib_total_units,
                )
            max_idx_freq = normalize_calibration_max_index_frequency(raw_calib)

            raw_hash = raw_calib.get("config_hash")
            raw_hash_absent = not isinstance(raw_hash, str) or not raw_hash.strip()
            raw_explicit_hash = _safe_hex_hash(raw_hash, (64,))
            raw_expected_hash = compute_calibration_config_hash(raw_calib)
            explicit_hash_was_valid = (
                raw_explicit_hash is not None and raw_explicit_hash == raw_expected_hash
            )
            if raw_explicit_hash is not None:
                calib_cfg_hash = raw_explicit_hash
            elif isinstance(raw_hash, str) and raw_hash.strip():
                calib_cfg_hash = raw_hash.strip()
            else:
                calib_cfg_hash = raw_expected_hash

            raw_commit = raw_calib.get("recorded_commit")
            calib_commit = _safe_hex_hash(raw_commit, (40, 64))

            corpus_calibration = {
                "total_units": calib_total_units,
                "max_index_frequency": max_idx_freq,
                "global_stop_shingles": decoded_stops,
                "shingle_frequencies": decoded_freqs,
                "config_hash": calib_cfg_hash,
            }
            if calib_commit:
                corpus_calibration["recorded_commit"] = calib_commit
            _attach_calibration_flags(corpus_calibration, raw_calib)
            _attach_reduction_metrics(corpus_calibration, raw_calib)

        top_cfg_hash = (
            _safe_hex_hash(calib_cfg_hash, (64,))
            or _safe_hex_hash(data.get("config_hash"), (64,))
        )
        top_commit = calib_commit or _safe_hex_hash(data.get("recorded_commit"), (40, 64))

        raw_path_basis = data.get("path_basis")
        target_repo_rel = data.get("target_repo_relative")
        top_target = _safe_str(data.get("target"))

        if raw_path_basis:
            path_basis = (
                "repo_relative"
                if raw_path_basis in ("repo", "repo_relative", "worktree_relative")
                else "target_relative"
            )
        else:
            base_offset_inferred = None
            if target_repo_rel:
                base_offset_inferred = target_repo_rel
            elif top_target:
                norm_top = normalize_lexical_posix(top_target).rstrip("/")
                base_offset_inferred = "" if norm_top == "." else norm_top
            path_basis = _detect_clone_path_basis(
                records or [],
                base_offset_inferred,
                repo_root=path.parent,
                target=top_target,
            )

        if corpus_calibration is not None and isinstance(corpus_calibration, dict):
            scope_backfilled = False
            if target_repo_rel and not corpus_calibration.get("target_repo_relative"):
                corpus_calibration["target_repo_relative"] = target_repo_rel
                scope_backfilled = True
            if target_repo_rel and not corpus_calibration.get("scope"):
                corpus_calibration["scope"] = target_repo_rel
                scope_backfilled = True
            elif not corpus_calibration.get("scope") and corpus_calibration.get("target_repo_relative"):
                corpus_calibration["scope"] = corpus_calibration.get("target_repo_relative")
                scope_backfilled = True
            if "target" not in corpus_calibration and top_target:
                corpus_calibration["target"] = top_target
            if raw_hash_absent or (explicit_hash_was_valid and scope_backfilled):
                recomputed_hash = compute_calibration_config_hash(corpus_calibration)
                if not calib_cfg_hash or calib_cfg_hash != recomputed_hash:
                    calib_cfg_hash = recomputed_hash
                    corpus_calibration["config_hash"] = recomputed_hash
                    top_cfg_hash = recomputed_hash
        return BaselineFingerprints(
            fps,
            records=records,
            corpus_calibration=corpus_calibration,
            path_basis=path_basis,
            target_repo_relative=target_repo_rel,
            config_hash=top_cfg_hash,
            recorded_commit=top_commit,
            target=top_target,
        )
    except (json.JSONDecodeError, OSError, UnicodeDecodeError, ValueError, TypeError, AttributeError, RecursionError) as err:
        logger.debug("Failed to load baseline at %s: %s", baseline_path, err, exc_info=True)
        return BaselineFingerprints()



def _is_absolute_path_str(path_str: str) -> bool:
    """Returns True if the path string represents an absolute POSIX or Windows path."""
    if not path_str:
        return False
    return (
        (
            len(path_str) >= 3
            and path_str[1] == ":"
            and path_str[0].isalpha()
            and path_str[2] in ("/\\")
        )
        or path_str.startswith("/")
        or path_str.startswith("\\")
    )


def _canonicalize_endpoint_path(
    path: str,
    offset: Optional[str],
    path_basis: Optional[str] = "target_relative",
) -> str:
    """Canonicalizes an endpoint path relative to a repository root given an optional target offset."""
    norm = normalize_lexical_posix(path, strip_anchor=False)
    if not norm:
        return ""
    if path_basis in ("repo_relative", "worktree_relative", "repo"):
        return norm
    if _is_absolute_path_str(norm):
        return norm
    if offset:
        off_norm = normalize_lexical_posix(offset, strip_anchor=False).strip("/")
        if off_norm:
            return f"{off_norm}/{norm}"
    return norm


def _compute_path_offset(
    sub_path: Optional[Union[str, Path]], root_path: Optional[Union[str, Path]]
) -> Optional[str]:
    """Computes normalized relative offset between a sub path and root path if distinct."""
    if sub_path is None or root_path is None:
        return None
    try:
        sub_p = Path(sub_path)
        root_p = Path(root_path)
        if not sub_p.is_absolute():
            sub_cand = root_p / sub_p
            try:
                if sub_cand.exists() or root_p.is_absolute():
                    sub_p = sub_cand
            except (ValueError, OSError, RuntimeError):
                pass
        try:
            sub_res = sub_p.resolve()
            root_res = root_p.resolve()
        except (ValueError, OSError, RuntimeError):
            sub_res = sub_p
            root_res = root_p

        try:
            if sub_res.is_file() or (not sub_res.is_dir() and sub_p.suffix.lower() in (".py", ".ipynb")):
                sub_res = sub_res.parent
                sub_p = sub_p.parent
            if root_res.is_file() or (not root_res.is_dir() and root_p.suffix.lower() in (".py", ".ipynb")):
                root_res = root_res.parent
                root_p = root_p.parent
        except (ValueError, OSError, RuntimeError):
            pass

        sub_norm = normalize_lexical_posix(str(sub_res))
        root_norm = normalize_lexical_posix(str(root_res))
        if sub_norm and root_norm and sub_norm != root_norm:
            rel = lexical_relative_to(sub_norm, root_norm, case_fold=is_case_fold_platform())
            if rel is not None:
                return rel.strip("/")

        raw_sub = normalize_lexical_posix(str(sub_p))
        raw_root = normalize_lexical_posix(str(root_p))
        if raw_sub and raw_root and raw_sub != raw_root:
            rel = lexical_relative_to(raw_sub, raw_root, case_fold=is_case_fold_platform())
            if rel is not None:
                return rel.strip("/")
    except (ValueError, TypeError):
        pass
    return None


def _path_dir_for_nesting(raw_path: Union[str, os.PathLike[str]]) -> str:
    """Returns normalized POSIX directory string for nesting comparisons."""
    try:
        p = Path(raw_path)
        p_dir = (
            p.parent
            if (p.is_file() or (not p.is_dir() and p.suffix.lower() in (".py", ".ipynb")))
            else p
        )
    except (ValueError, OSError, RuntimeError):
        p_dir = Path(raw_path)
    return normalize_lexical_posix(str(p_dir))


def _infer_nested_repo_root(
    root: Optional[Union[str, os.PathLike[str]]],
    git_root: Optional[Union[str, os.PathLike[str]]],
    baseline_target: Optional[Union[str, os.PathLike[str]]],
    target: Optional[Union[str, os.PathLike[str]]],
) -> Optional[Union[str, os.PathLike[str]]]:
    """Infers an outer common root when nested targets are compared outside a Git repository."""
    if git_root or baseline_target is None or target is None:
        return None
    t_norm = _path_dir_for_nesting(target)
    b_norm = _path_dir_for_nesting(baseline_target)
    if not t_norm or not b_norm or t_norm == b_norm:
        return None
    outer: Optional[Union[str, os.PathLike[str]]] = None
    outer_norm = ""
    if lexical_relative_to(t_norm, b_norm, case_fold=is_case_fold_platform()) is not None:
        outer, outer_norm = baseline_target, b_norm
    elif lexical_relative_to(b_norm, t_norm, case_fold=is_case_fold_platform()) is not None:
        outer, outer_norm = target, t_norm
    if outer is None:
        return None
    if root is None:
        return outer
    r_norm = _path_dir_for_nesting(root)
    if r_norm and r_norm != outer_norm:
        rel_to_outer = lexical_relative_to(r_norm, outer_norm, case_fold=is_case_fold_platform())
        if rel_to_outer is not None and rel_to_outer != "":
            return outer
    return None


def _derive_target_offsets(
    base_target: Optional[Union[str, Path]],
    base_target_rel: Optional[str],
    repo_root: Optional[Union[str, Path]],
    target: Optional[Union[str, Path]] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Derives normalized baseline and active scan offsets relative to repo root."""
    effective_repo = repo_root
    git_root = None
    try:
        cand = target or repo_root or base_target
        if cand:
            c_p = Path(cand)
            cand_dir: Union[str, Path] = (
                c_p.parent
                if (c_p.is_file() or (not c_p.is_dir() and c_p.suffix.lower() in (".py", ".ipynb")))
                else c_p
            )
            git_root = git_diff.get_git_repo_root(repo_root=cand_dir)
            if git_root:
                effective_repo = git_root
    except (ValueError, OSError, RuntimeError, TypeError):
        pass

    nested_outer = _infer_nested_repo_root(repo_root, git_root, base_target, target)
    if nested_outer is not None:
        effective_repo = (
            nested_outer
            if isinstance(nested_outer, (str, Path))
            else os.fspath(nested_outer)
        )

    if base_target_rel:
        norm_base_rel = normalize_lexical_posix(str(base_target_rel)).strip("/")
        base_offset: Optional[str] = (
            norm_base_rel if (norm_base_rel and norm_base_rel != ".") else None
        )
    else:
        base_offset = _compute_path_offset(base_target, effective_repo)
    scan_offset = _compute_path_offset(target, effective_repo)
    return base_offset, scan_offset


def _parse_structural_fingerprint(sfp: str) -> Tuple[str, str, str, str]:
    """Parses a paired structural fingerprint string into (file_a, hash_a, file_b, hash_b)."""
    parts = sfp.split(" <===> ")
    if len(parts) == 2 and "#" in parts[0] and "#" in parts[1]:
        f_a, h_a = parts[0].rsplit("#", 1)
        f_b, h_b = parts[1].rsplit("#", 1)
        return f_a, h_a, f_b, h_b
    return "", "", "", ""


def _fill_missing_hash_pair(h_a: str, h_b: str, p0: str, p1: str) -> Tuple[str, str]:
    """Fills missing hash endpoints from a two-hash pair without duplicating an existing side."""
    if not h_a and not h_b:
        return p0, p1
    if not h_b:
        return h_a, (p1 if h_a == p0 else p0)
    if not h_a:
        return (p1 if h_b == p0 else p0), h_b
    return h_a, h_b


def _align_structural_fingerprint_hashes(
    fa: str,
    fb: str,
    ha: str,
    hb: str,
    raw_sfp: str,
) -> Tuple[str, str, str, str]:
    """Aligns missing structural hashes (and empty file paths) from a structural_fingerprint."""
    p_fa, p_ha, p_fb, p_hb = _parse_structural_fingerprint(raw_sfp)
    p_fa = normalize_path_string(p_fa, strip_anchor=False)
    p_fb = normalize_path_string(p_fb, strip_anchor=False)
    if not fa and not fb:
        fa, fb = p_fa, p_fb
    fa_k = canonical_path_key(fa, strip_anchor=False)
    fb_k = canonical_path_key(fb, strip_anchor=False)
    p_fa_k = canonical_path_key(p_fa, strip_anchor=False)
    p_fb_k = canonical_path_key(p_fb, strip_anchor=False)
    exact_swapped = fa_k != fb_k and fa_k == p_fb_k and fb_k == p_fa_k
    folded_swapped = (
        not exact_swapped
        and fa_k.lower() != fb_k.lower()
        and fa_k.lower() == p_fb_k.lower()
        and fb_k.lower() == p_fa_k.lower()
    )
    if exact_swapped or folded_swapped:
        p_ha, p_hb = p_hb, p_ha
    ha, hb = _fill_missing_hash_pair(ha, hb, p_ha, p_hb)
    return fa, fb, ha, hb


def _extract_record_endpoint_data(
    item: Dict[str, Any],
) -> Tuple[str, str, str, str, str, str]:
    """Extracts (file_a, name_a, hash_a, file_b, name_b, hash_b) from a clone or baseline dictionary."""
    fa = normalize_path_string(str(item.get("file_a") or ""), strip_anchor=False)
    fb = normalize_path_string(str(item.get("file_b") or ""), strip_anchor=False)
    na = str(item.get("name_a") or "")
    nb = str(item.get("name_b") or "")
    ha = str(item.get("hash_a") or item.get("structural_hash_a") or item.get("structural_hash") or "")
    hb = str(item.get("hash_b") or item.get("structural_hash_b") or item.get("structural_hash") or "")

    raw_fp = item.get("fingerprint") or item.get("fp")
    if not fa and not fb and raw_fp:
        parsed = _parse_legacy_fingerprint_record(str(raw_fp))
        fa = normalize_path_string(str(parsed.get("file_a") or ""), strip_anchor=False)
        fb = normalize_path_string(str(parsed.get("file_b") or ""), strip_anchor=False)
        na = str(parsed.get("name_a") or "")
        nb = str(parsed.get("name_b") or "")

    raw_sfp = item.get("structural_fingerprint") or item.get("sfp")
    if (not ha or not hb) and isinstance(raw_sfp, str) and raw_sfp:
        fa, fb, ha, hb = _align_structural_fingerprint_hashes(fa, fb, ha, hb, raw_sfp)

    return fa, na, ha, fb, nb, hb


def _get_rec_repo_data(
    rec: Dict[str, Any],
    base_offset: Optional[str],
    path_basis: Optional[str] = "target_relative",
) -> Tuple[str, str, str, str, str, List[str], str, str]:
    """Derives canonical repository-relative path and fingerprint representation for a baseline record."""
    r_fa, r_na, r_ha, r_fb, r_nb, r_hb = _extract_record_endpoint_data(rec)
    rec_basis = rec.get("path_basis") or path_basis or "target_relative"
    r_repo_fa = _canonicalize_endpoint_path(r_fa, base_offset, path_basis=rec_basis)
    r_repo_fb = _canonicalize_endpoint_path(r_fb, base_offset, path_basis=rec_basis)
    r_key_fa = canonical_path_key(r_repo_fa, strip_anchor=False)
    r_key_fb = canonical_path_key(r_repo_fb, strip_anchor=False)

    r_repo_fp = _format_paired_endpoints(f"{r_key_fa}:{r_na}", f"{r_key_fb}:{r_nb}")
    r_repo_sfp = _format_paired_endpoints(f"{r_key_fa}#{r_ha}", f"{r_key_fb}#{r_hb}")
    r_repo_ns_a = extract_unit_namespace(r_repo_fa)
    r_repo_ns_b = extract_unit_namespace(r_repo_fb)
    r_repo_ns_sfp = _format_paired_endpoints(f"{r_repo_ns_a}#{r_ha}", f"{r_repo_ns_b}#{r_hb}")
    r_repo_namespaces = sorted([r_repo_ns_a, r_repo_ns_b])
    return (
        r_repo_fa,
        r_repo_fb,
        r_repo_fp,
        r_repo_sfp,
        r_repo_ns_sfp,
        r_repo_namespaces,
        r_ha,
        r_hb,
    )


def _rec_has_file_endpoints(rec: Dict[str, Any]) -> bool:
    """Returns True when a baseline record carries path-based endpoint fields."""
    return bool(
        rec.get("file_a")
        or rec.get("file_b")
        or rec.get("fingerprint")
        or rec.get("fp")
        or rec.get("structural_fingerprint")
        or rec.get("sfp")
    )


def _get_rec_fingerprint_value(
    rec: Dict[str, Any],
    key: str,
    base_offset: Optional[str],
    path_basis: Optional[str],
) -> str:
    """Retrieves cached fingerprint from record or recomputes repo-offset representation."""
    val = str(rec.get(key) or "")
    has_files = _rec_has_file_endpoints(rec)
    has_explicit_files = bool(rec.get("file_a") and rec.get("file_b"))
    if not val or (
        has_files and (base_offset or is_case_fold_platform() or has_explicit_files)
    ):
        repo_data = _get_rec_repo_data(rec, base_offset, path_basis=path_basis)
        if key == "structural_fingerprint":
            if (repo_data[6] and repo_data[7]) or not val:
                return repo_data[3]
            return val
        if key == "namespaced_structural_fingerprint":
            if (repo_data[6] and repo_data[7]) or not val:
                return repo_data[4]
            return val
        if key in ("fingerprint", "fp"):
            if (
                base_offset
                or is_case_fold_platform()
                or (rec.get("name_a") and rec.get("name_b"))
                or not val
            ):
                return repo_data[2]
            return val
        return repo_data[3]
    if is_case_fold_platform() and key == "namespaced_structural_fingerprint" and " <===> " in val:
        parts = val.split(" <===> ", 1)
        folded_parts = []
        for part in parts:
            if "#" in part:
                ns_part, h_part = part.rsplit("#", 1)
                folded_parts.append(f"{canonical_path_key(ns_part, strip_anchor=False)}#{h_part}")
            else:
                folded_parts.append(part)
        return _format_paired_endpoints(folded_parts[0], folded_parts[1])
    return val



def _record_matches_names(rec: Dict[str, Any], target_names: List[str]) -> bool:
    """Checks if a baseline record's paired symbol names match target clone names."""
    rec_names = sorted([str(rec.get("name_a") or ""), str(rec.get("name_b") or "")])
    return rec_names == target_names


def _matches_boundary_and_structural_hashes(
    r_fa: str,
    r_fb: str,
    r_ha: str,
    r_hb: str,
    c_fa: str,
    c_fb: str,
    c_ha: str,
    c_hb: str,
    resolver: Optional[CanonicalPathResolver] = None,
) -> bool:
    """Checks if two clone endpoints match directory boundary paths and identical structural hashes."""
    if not (r_ha and r_hb and c_ha and c_hb):
        return False
    if resolver is not None:
        rk_r_fa = resolver.repo_key(r_fa, basis="repo")
        rk_r_fb = resolver.repo_key(r_fb, basis="repo")
        rk_c_fa = resolver.repo_key(c_fa, basis="repo")
        rk_c_fb = resolver.repo_key(c_fb, basis="repo")
        if rk_r_fa and rk_r_fb and rk_c_fa and rk_c_fb:
            if r_ha == c_ha and r_hb == c_hb:
                if rk_r_fa == rk_c_fa and rk_r_fb == rk_c_fb:
                    return True
            if r_ha == c_hb and r_hb == c_ha:
                if rk_r_fa == rk_c_fb and rk_r_fb == rk_c_fa:
                    return True
            return False

    if r_ha == c_ha and r_hb == c_hb:
        if paths_match_boundary(r_fa, c_fa) and paths_match_boundary(r_fb, c_fb):
            return True
    if r_ha == c_hb and r_hb == c_ha:
        if paths_match_boundary(r_fa, c_fb) and paths_match_boundary(r_fb, c_fa):
            return True
    return False


def _build_baseline_path_resolver(
    root: Optional[Union[str, os.PathLike[str]]] = None,
    baseline_target: Optional[Union[str, os.PathLike[str]]] = None,
    target: Optional[Union[str, os.PathLike[str]]] = None,
) -> Optional[CanonicalPathResolver]:
    """Constructs a CanonicalPathResolver against enclosing Git worktree root or baseline target if available."""
    anchor = root or target or baseline_target
    if anchor is None:
        return None
    try:
        a_p = Path(anchor)
        anchor_dir: Union[str, Path] = (
            a_p.parent
            if (a_p.is_file() or (not a_p.is_dir() and a_p.suffix.lower() in (".py", ".ipynb")))
            else a_p
        )
    except (ValueError, OSError, RuntimeError):
        anchor_dir = os.fspath(anchor) if isinstance(anchor, os.PathLike) else anchor
    try:
        git_root = git_diff.get_git_repo_root(repo_root=anchor_dir)
        effective_repo: Union[str, os.PathLike[str]] = root or git_root or anchor
        effective_target: Union[str, os.PathLike[str]] = (
            target or baseline_target or root or anchor
        )
        nested_outer = _infer_nested_repo_root(root, git_root, baseline_target, target)
        if nested_outer is not None:
            effective_repo = nested_outer
            if nested_outer is target and baseline_target is not None:
                effective_target = baseline_target
        try:
            et_p = Path(effective_target)
            er_p = Path(effective_repo)
            if not et_p.is_absolute() and er_p.is_absolute():
                effective_target = er_p / et_p
        except (ValueError, OSError, TypeError):
            pass
        eff_target_str: Union[str, Path] = (
            effective_target
            if isinstance(effective_target, (str, Path))
            else os.fspath(effective_target)
        )
        eff_repo_str: Union[str, Path] = (
            effective_repo
            if isinstance(effective_repo, (str, Path))
            else os.fspath(effective_repo)
        )
        return CanonicalPathResolver(target_root=eff_target_str, repo_root=eff_repo_str)
    except (ValueError, OSError, RuntimeError):
        return None


def _detect_clone_path_basis(
    clones: Sequence[Any],
    scan_offset: Optional[str],
    explicit_basis: Optional[str] = None,
    repo_root: Optional[Union[str, os.PathLike[str]]] = None,
    target: Optional[Union[str, os.PathLike[str]]] = None,
) -> str:
    """Detects whether active clone paths are repository-relative or target-relative."""
    if explicit_basis:
        return (
            "repo_relative"
            if explicit_basis in ("repo", "repo_relative", "worktree_relative")
            else "target_relative"
        )
    if not scan_offset:
        return "target_relative"
    off = normalize_lexical_posix(scan_offset).strip("/")
    if not off:
        return "target_relative"

    target_p: Optional[Path] = None
    repo_p: Optional[Path] = None
    try:
        if target is not None:
            tp = Path(target)
            if not tp.is_absolute() and repo_root is not None:
                tp = Path(repo_root) / tp
            tp = tp.resolve()
            target_p = (
                tp.parent
                if (tp.is_file() or (not tp.is_dir() and tp.suffix.lower() in (".py", ".ipynb")))
                else tp
            )
        if repo_root is not None:
            rp = Path(repo_root).resolve()
            repo_p = (
                rp.parent
                if (rp.is_file() or (not rp.is_dir() and rp.suffix.lower() in (".py", ".ipynb")))
                else rp
            )
    except (ValueError, OSError, RuntimeError):
        target_p = None
        repo_p = None

    candidate_files: List[str] = []
    for item in clones[:50]:
        u1, u2 = None, None
        if isinstance(item, str):
            parsed = _parse_legacy_fingerprint_record(item)
            raw_fa = parsed.get("file_a")
            raw_fb = parsed.get("file_b")
            if raw_fa:
                candidate_files.append(normalize_lexical_posix(str(raw_fa)))
            if raw_fb:
                candidate_files.append(normalize_lexical_posix(str(raw_fb)))
            continue
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            u1, u2 = item[1], item[2]
        elif isinstance(item, dict):
            fa, _, _, fb, _, _ = _extract_record_endpoint_data(item)
            if fa:
                candidate_files.append(normalize_lexical_posix(fa))
            if fb:
                candidate_files.append(normalize_lexical_posix(fb))
            u1 = item.get("u1") or item.get("unit_a") or (item if not fa and not fb else None)
            u2 = item.get("u2") or item.get("unit_b")
        if isinstance(u1, dict):
            f1 = normalize_lexical_posix(unit_file_str(u1))
            if f1:
                candidate_files.append(f1)
        if isinstance(u2, dict):
            f2 = normalize_lexical_posix(unit_file_str(u2))
            if f2:
                candidate_files.append(f2)

    candidate_files = [f for f in candidate_files if f]
    if not candidate_files:
        return "target_relative"

    off_cmp = off.lower() if is_case_fold_platform() else off
    prefix_cmp = f"{off_cmp}/"
    cand_cmp = [f.lower() if is_case_fold_platform() else f for f in candidate_files]

    # Any candidate that does not start with the scan offset prefix proves target-relative
    if any(not (f == off_cmp or f.startswith(prefix_cmp)) for f in cand_cmp):
        return "target_relative"

    # Filesystem disambiguation when target and repo_root directories are provided
    if target_p is not None and repo_p is not None and target_p != repo_p:
        found_target_only = False
        found_repo_only = False
        has_ambiguous_probe = False
        for f in candidate_files:
            f_clean = normalize_lexical_posix(f, strip_anchor=True)
            try:
                exists_target = (target_p / f_clean).is_file()
            except (ValueError, OSError):
                exists_target = False
            try:
                exists_repo = (repo_p / f_clean).is_file()
            except (ValueError, OSError):
                exists_repo = False

            if exists_target and not exists_repo:
                found_target_only = True
                break
            if exists_repo and not exists_target:
                found_repo_only = True
                break
            if exists_target and exists_repo:
                has_ambiguous_probe = True

        if found_target_only:
            return "target_relative"
        if found_repo_only:
            return "repo_relative"
        if has_ambiguous_probe:
            return "target_relative"

    if all(f == off_cmp or f.startswith(prefix_cmp) for f in cand_cmp):
        return "repo_relative"

    return "target_relative"


def _match_exact_and_namespaced_passes(
    unconsumed: List[Dict[str, Any]],
    *,
    c_repo_fp: str,
    c_repo_sfp: str,
    c_sfp: str,
    c_ns_sfp: str,
    c_names: List[str],
    c_ha: str,
    c_hb: str,
    base_offset: Optional[str] = None,
    path_basis: Optional[str] = "target_relative",
    consumed_ids: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluates Pass 1 (symbol-path), Pass 2 (path-structural), and Pass 3 (namespaced structural)."""
    # Pass 1: exact symbol-path fingerprint (file:name <===> file:name) prioritizing matching structural hash
    cand_pass1: Optional[Dict[str, Any]] = None
    for rec in unconsumed:
        if consumed_ids is not None and id(rec) in consumed_ids:
            continue

        r_repo_fp = rec.get("fingerprint")
        r_repo_sfp = rec.get("structural_fingerprint")
        has_explicit_files = bool(rec.get("file_a") and rec.get("file_b"))
        if _rec_has_file_endpoints(rec) and (
            base_offset
            or is_case_fold_platform()
            or has_explicit_files
            or not r_repo_fp
            or not r_repo_sfp
        ):
            repo_data = _get_rec_repo_data(rec, base_offset, path_basis=path_basis)
            if (
                base_offset
                or is_case_fold_platform()
                or not r_repo_fp
                or (rec.get("name_a") and rec.get("name_b"))
            ):
                r_repo_fp = repo_data[2]
            if (
                base_offset
                or is_case_fold_platform()
                or not r_repo_sfp
                or (repo_data[6] and repo_data[7])
            ):
                r_repo_sfp = repo_data[3]

        if r_repo_fp == c_repo_fp:
            if c_ha and c_hb and r_repo_sfp == c_repo_sfp:
                return rec
            if cand_pass1 is None:
                cand_pass1 = rec
    if cand_pass1 is not None:
        return cand_pass1

    # Pass 2: exact path-structural fingerprint (file#hash <===> file#hash) resilient to function renames
    for rec in unconsumed:
        if consumed_ids is not None and id(rec) in consumed_ids:
            continue
        if _get_rec_fingerprint_value(rec, "structural_fingerprint", base_offset, path_basis) == c_sfp:
            return rec

    # Pass 3: namespaced structural fingerprint (namespace#hash <===> namespace#hash) resilient to file renames within package
    cand_pass3: Optional[Dict[str, Any]] = None
    for rec in unconsumed:
        if consumed_ids is not None and id(rec) in consumed_ids:
            continue
        if _get_rec_fingerprint_value(rec, "namespaced_structural_fingerprint", base_offset, path_basis) == c_ns_sfp:
            if _record_matches_names(rec, c_names):
                return rec
            if cand_pass3 is None:
                cand_pass3 = rec
    if cand_pass3 is not None:
        return cand_pass3

    return None


def _extract_record_structural_hashes(rec: Dict[str, Any]) -> Tuple[str, str]:
    """Extracts endpoint structural hashes from explicit fields or fingerprint fallbacks."""
    h_a = str(rec.get("hash_a") or "")
    h_b = str(rec.get("hash_b") or "")
    raw_sfp = rec.get("structural_fingerprint")
    if (not h_a or not h_b) and isinstance(raw_sfp, str) and raw_sfp:
        _, _, h_a, h_b = _align_structural_fingerprint_hashes(
            str(rec.get("file_a") or ""),
            str(rec.get("file_b") or ""),
            h_a,
            h_b,
            raw_sfp,
        )
    if (not h_a or not h_b) and rec.get("pure_structural_fingerprint"):
        parts = str(rec["pure_structural_fingerprint"]).split(" <===> ")
        if len(parts) == 2:
            h_a, h_b = _fill_missing_hash_pair(h_a, h_b, parts[0], parts[1])
    return h_a, h_b


def _match_structural_and_boundary_passes(
    unconsumed: List[Dict[str, Any]],
    *,
    c_pure_sfp: str,
    c_namespaces: List[str],
    c_names: List[str],
    c_repo_fa: str,
    c_repo_fb: str,
    c_ha: str,
    c_hb: str,
    resolver: Optional[CanonicalPathResolver] = None,
    base_offset: Optional[str] = None,
    path_basis: Optional[str] = "target_relative",
    consumed_ids: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Evaluates Pass 4 (pure structural with namespace), Pass 5 (cross-namespace moved), and Pass 6 (boundary)."""
    # Pass 4: pure structural fingerprint (hash <===> hash) strictly requiring matching module namespaces,
    # preventing identical boilerplate functions across different modules from colliding
    cand_pass4: Optional[Dict[str, Any]] = None
    for rec in unconsumed:
        if consumed_ids is not None and id(rec) in consumed_ids:
            continue
        if rec.get("pure_structural_fingerprint") == c_pure_sfp:
            if _rec_has_file_endpoints(rec) and (
                base_offset
                or is_case_fold_platform()
                or bool(rec.get("file_a") and rec.get("file_b"))
            ):
                r_namespaces = _get_rec_repo_data(
                    rec, base_offset, path_basis=path_basis
                )[5]
            else:
                raw_ns = [
                    x for x in (rec.get("namespace_a"), rec.get("namespace_b")) if x is not None
                ]
                if raw_ns:
                    r_namespaces = sorted(
                        canonical_path_key(str(x), strip_anchor=False)
                        if is_case_fold_platform()
                        else str(x)
                        for x in raw_ns
                    )
                else:
                    r_namespaces = _get_rec_repo_data(
                        rec, base_offset, path_basis=path_basis
                    )[5]
            if r_namespaces == c_namespaces:
                if _record_matches_names(rec, c_names):
                    return rec
                if cand_pass4 is None:
                    cand_pass4 = rec
    if cand_pass4 is not None:
        return cand_pass4

    # Pass 5: pure structural fallback for cross-namespace moved files; requires distinct structural hashes
    # (h_a != h_b) and matching symbols, preventing a grandfathered entry from being hijacked by unrelated cross-namespace code
    for rec in unconsumed:
        if consumed_ids is not None and id(rec) in consumed_ids:
            continue
        if rec.get("pure_structural_fingerprint") == c_pure_sfp:
            h_a, h_b = _extract_record_structural_hashes(rec)
            if h_a and h_b and h_a != h_b:
                if not rec.get("name_a") or _record_matches_names(rec, c_names):
                    return rec

    # Pass 6: cross-root boundary-aware matching (e.g. baseline recorded at repo root vs scan targeting subdirectory)
    for rec in unconsumed:
        if consumed_ids is not None and id(rec) in consumed_ids:
            continue
        repo_data = _get_rec_repo_data(rec, base_offset, path_basis=path_basis)
        r_repo_fa = repo_data[0]
        r_repo_fb = repo_data[1]
        r_ha = repo_data[6]
        r_hb = repo_data[7]
        if _matches_boundary_and_structural_hashes(
            r_repo_fa, r_repo_fb, r_ha, r_hb, c_repo_fa, c_repo_fb, c_ha, c_hb, resolver=resolver
        ):
            if not rec.get("name_a") or _record_matches_names(rec, c_names):
                return rec

    return None


def _resolve_clone_endpoint_repo_path(
    file_path: str,
    scan_offset: Optional[str],
    active_basis: str,
    resolver: Optional[CanonicalPathResolver] = None,
) -> str:
    """Resolves an endpoint file path to its canonical repository-relative path."""
    if resolver is not None and _is_absolute_path_str(file_path):
        res = resolver.resolve(file_path, basis=active_basis)
        return res.repo_relative or file_path
    return _canonicalize_endpoint_path(file_path, scan_offset, path_basis=active_basis)


@dataclass
class _CloneMatchCandidateContext:
    """Canonical representations and query fingerprints for baseline candidate matching."""

    c_repo_fa: str
    c_repo_fb: str
    c_names: List[str]
    c_ha: str
    c_hb: str
    c_repo_fp: str
    c_repo_sfp: str
    c_sfp: str
    c_ns_sfp: str
    c_namespaces: List[str]
    c_pure_sfp: str


def _prepare_clone_candidate_context(
    c_keys: Dict[str, Any],
    *,
    resolver: Optional[CanonicalPathResolver],
    base_offset: Optional[str],
    scan_offset: Optional[str],
    clone_basis: Optional[str],
) -> Optional[_CloneMatchCandidateContext]:
    """Derives and validates canonical candidate representations for matching against baseline records."""
    c_fa, c_na, c_ha, c_fb, c_nb, c_hb = _extract_record_endpoint_data(c_keys)
    active_basis = (
        "repo_relative"
        if clone_basis in ("repo", "repo_relative", "worktree_relative")
        else "target_relative"
    )
    c_repo_fa = _resolve_clone_endpoint_repo_path(c_fa, scan_offset, active_basis, resolver)
    c_repo_fb = _resolve_clone_endpoint_repo_path(c_fb, scan_offset, active_basis, resolver)

    if base_offset:
        cf = resolver.case_fold if resolver is not None else is_case_fold_platform()
        rel_a = lexical_relative_to(c_repo_fa, base_offset, case_fold=cf)
        rel_b = lexical_relative_to(c_repo_fb, base_offset, case_fold=cf)
        if rel_a is None or rel_b is None:
            return None

    c_names = c_keys.get("names") or sorted([c_na, c_nb])
    c_key_fa = canonical_path_key(c_repo_fa, strip_anchor=False)
    c_key_fb = canonical_path_key(c_repo_fb, strip_anchor=False)
    c_repo_fp = _format_paired_endpoints(f"{c_key_fa}:{c_na}", f"{c_key_fb}:{c_nb}")
    c_repo_sfp = _format_paired_endpoints(f"{c_key_fa}#{c_ha}", f"{c_key_fb}#{c_hb}")
    c_repo_ns_a = extract_unit_namespace(c_repo_fa)
    c_repo_ns_b = extract_unit_namespace(c_repo_fb)
    c_repo_ns_sfp = _format_paired_endpoints(f"{c_repo_ns_a}#{c_ha}", f"{c_repo_ns_b}#{c_hb}")
    c_repo_namespaces = sorted([c_repo_ns_a, c_repo_ns_b])
    c_pure_sfp = c_keys.get("pure_sfp") or _format_paired_endpoints(c_ha, c_hb)
    c_sfp = c_repo_sfp if scan_offset else (c_keys.get("sfp") or c_repo_sfp)
    c_ns_sfp = c_repo_ns_sfp if scan_offset else (c_keys.get("ns_sfp") or c_repo_ns_sfp)
    c_namespaces = c_repo_namespaces if scan_offset else (c_keys.get("namespaces") or c_repo_namespaces)

    return _CloneMatchCandidateContext(
        c_repo_fa=c_repo_fa,
        c_repo_fb=c_repo_fb,
        c_names=c_names,
        c_ha=c_ha,
        c_hb=c_hb,
        c_repo_fp=c_repo_fp,
        c_repo_sfp=c_repo_sfp,
        c_sfp=c_sfp,
        c_ns_sfp=c_ns_sfp,
        c_namespaces=c_namespaces,
        c_pure_sfp=c_pure_sfp,
    )


def _match_clone_record(
    c_keys: Dict[str, Any],
    unconsumed: List[Dict[str, Any]],
    resolver: Optional[CanonicalPathResolver] = None,
    base_offset: Optional[str] = None,
    scan_offset: Optional[str] = None,
    path_basis: Optional[str] = "target_relative",
    clone_basis: Optional[str] = None,
    *,
    consumed_ids: Optional[Set[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Finds matching unconsumed baseline record prioritizing exact and namespaced fingerprints."""
    ctx = _prepare_clone_candidate_context(
        c_keys,
        resolver=resolver,
        base_offset=base_offset,
        scan_offset=scan_offset,
        clone_basis=clone_basis,
    )
    if ctx is None:
        return None

    matched = _match_exact_and_namespaced_passes(
        unconsumed,
        c_repo_fp=ctx.c_repo_fp,
        c_repo_sfp=ctx.c_repo_sfp,
        c_sfp=ctx.c_sfp,
        c_ns_sfp=ctx.c_ns_sfp,
        c_names=ctx.c_names,
        c_ha=ctx.c_ha,
        c_hb=ctx.c_hb,
        base_offset=base_offset,
        path_basis=path_basis,
        consumed_ids=consumed_ids,
    )
    if matched is not None:
        return matched

    return _match_structural_and_boundary_passes(
        unconsumed,
        c_pure_sfp=ctx.c_pure_sfp,
        c_namespaces=ctx.c_namespaces,
        c_names=ctx.c_names,
        c_repo_fa=ctx.c_repo_fa,
        c_repo_fb=ctx.c_repo_fb,
        c_ha=ctx.c_ha,
        c_hb=ctx.c_hb,
        resolver=resolver,
        base_offset=base_offset,
        path_basis=path_basis,
        consumed_ids=consumed_ids,
    )



def _filter_clones_by_baseline_records(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    records: Sequence[Dict[str, Any]],
    *,
    resolver: Optional[CanonicalPathResolver],
    base_offset: Optional[str],
    scan_offset: Optional[str],
    base_basis: str,
    active_clone_basis: str,
) -> Tuple[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], int]:
    """Filters active clones against structured baseline fingerprint records."""
    unconsumed = list(records)
    if not unconsumed:
        return list(clones), 0

    consumed_ids: Set[int] = set()
    total_records = len(unconsumed)
    new_clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    suppressed_count = 0
    for sim, u1, u2 in clones:
        if len(consumed_ids) >= total_records:
            new_clones.append((sim, u1, u2))
            continue
        c_keys = {
            "fp": clone_pair_fingerprint(u1, u2),
            "sfp": clone_pair_structural_fingerprint(u1, u2),
            "ns_sfp": namespaced_structural_fingerprint(u1, u2),
            "pure_sfp": pure_structural_fingerprint(u1, u2),
            "namespaces": sorted([
                extract_unit_namespace(unit_file_str(u1)),
                extract_unit_namespace(unit_file_str(u2)),
            ]),
            "names": sorted([str(u1.get("name") or ""), str(u2.get("name") or "")]),
            "file_a": unit_file_str(u1),
            "name_a": str(u1.get("name") or ""),
            "file_b": unit_file_str(u2),
            "name_b": str(u2.get("name") or ""),
            "hash_a": str(u1.get("structural_hash") or compute_unit_structural_hash(u1)),
            "hash_b": str(u2.get("structural_hash") or compute_unit_structural_hash(u2)),
        }
        matched_rec = _match_clone_record(
            c_keys,
            unconsumed,
            resolver=resolver,
            base_offset=base_offset,
            scan_offset=scan_offset,
            path_basis=base_basis,
            clone_basis=active_clone_basis,
            consumed_ids=consumed_ids,
        )
        if matched_rec is not None:
            suppressed_count += 1
            consumed_ids.add(id(matched_rec))
        else:
            new_clones.append((sim, u1, u2))
    return new_clones, suppressed_count


def _filter_clones_by_plain_fingerprint_set(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    baseline_fingerprints: Union[Set[str], Sequence[str]],
) -> Tuple[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], int]:
    """Filters active clones against a plain set of grandfathered fingerprint strings."""
    new_clones_plain: List[Tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    suppressed_count_plain = 0
    avail_fps = set(baseline_fingerprints)
    for sim, u1, u2 in clones:
        fp = clone_pair_fingerprint(u1, u2)
        sfp = clone_pair_structural_fingerprint(u1, u2)
        ns_sfp = namespaced_structural_fingerprint(u1, u2)
        pure_sfp = pure_structural_fingerprint(u1, u2)
        matched_key: Optional[str] = None
        if fp in avail_fps:
            matched_key = fp
        elif sfp in avail_fps:
            matched_key = sfp
        elif ns_sfp in avail_fps:
            matched_key = ns_sfp
        elif pure_sfp in avail_fps:
            matched_key = pure_sfp

        if matched_key is not None:
            suppressed_count_plain += 1
            avail_fps.remove(matched_key)
        else:
            new_clones_plain.append((sim, u1, u2))
    return new_clones_plain, suppressed_count_plain


@dataclass
class _BaselineCoordinateContext:
    """Encapsulates resolved path offsets, coordinate basis, and canonical path resolver."""

    resolver: Optional[CanonicalPathResolver]
    base_offset: Optional[str]
    scan_offset: Optional[str]
    base_basis: str
    base_target: Optional[str]


def _resolve_baseline_coordinate_context(
    source: Any,
    repo_root: Optional[str],
    target: Optional[str],
) -> _BaselineCoordinateContext:
    """Derives canonical path resolver, base/scan offsets, and coordinate basis from baseline metadata."""
    if isinstance(source, dict):
        base_target = _safe_str(source.get("target"))
        target_repo_rel = source.get("target_repo_relative")
        raw_base_basis = source.get("path_basis")
        sample_records = source.get("fingerprints") or []
    else:
        raw_target = getattr(source, "target", None)
        base_target = _safe_str(raw_target) if raw_target is not None else None
        target_repo_rel = getattr(source, "target_repo_relative", None)
        raw_base_basis = getattr(source, "path_basis", None)
        sample_records = getattr(source, "records", None) or []

    resolver = _build_baseline_path_resolver(repo_root, baseline_target=base_target, target=target)
    base_offset, scan_offset = _derive_target_offsets(
        base_target,
        target_repo_rel,
        repo_root,
        target=target,
    )
    if not raw_base_basis and sample_records:
        norm_base_target = (
            normalize_lexical_posix(base_target).rstrip("/") if base_target else ""
        )
        inferred_offset = (
            base_offset
            or (norm_base_target if norm_base_target and norm_base_target != "." else None)
        )
        raw_base_basis = _detect_clone_path_basis(
            sample_records,
            inferred_offset,
            repo_root=repo_root or (resolver.repo_resolved if resolver is not None else None),
            target=base_target or target,
        )
    base_basis = (
        "repo_relative"
        if raw_base_basis in ("repo", "repo_relative", "worktree_relative")
        else "target_relative"
    )
    return _BaselineCoordinateContext(
        resolver=resolver,
        base_offset=base_offset,
        scan_offset=scan_offset,
        base_basis=base_basis,
        base_target=base_target,
    )


def filter_clones_by_baseline(
    clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    baseline_fingerprints: Union[Set[str], BaselineFingerprints],
    repo_root: Optional[str] = None,
    target: Optional[str] = None,
    clone_basis: Optional[str] = None,
) -> Tuple[List[Tuple[float, Dict[str, Any], Dict[str, Any]]], int]:
    """Filters out grandfathered clones, returning newly introduced clones and count of suppressed clones."""
    if not baseline_fingerprints:
        return clones, 0

    records = getattr(baseline_fingerprints, "records", None)
    if records:
        ctx = _resolve_baseline_coordinate_context(
            baseline_fingerprints, repo_root=repo_root, target=target
        )
        active_clone_basis = _detect_clone_path_basis(
            clones,
            ctx.scan_offset,
            explicit_basis=clone_basis,
            repo_root=repo_root or (ctx.resolver.repo_resolved if ctx.resolver is not None else None),
            target=target,
        )
        return _filter_clones_by_baseline_records(
            clones,
            records,
            resolver=ctx.resolver,
            base_offset=ctx.base_offset,
            scan_offset=ctx.scan_offset,
            base_basis=ctx.base_basis,
            active_clone_basis=active_clone_basis,
        )

    return _filter_clones_by_plain_fingerprint_set(clones, baseline_fingerprints)


class PruneResult(tuple):  # type: ignore[type-arg]
    """Result of prune_baseline with backward-compatible 2-tuple unpacking."""

    def __new__(
        cls,
        pruned_count: int,
        retained_count: int,
        skipped_dirty_count: int = 0,
    ) -> PruneResult:
        return super().__new__(cls, (pruned_count, retained_count))

    def __init__(
        self,
        pruned_count: int,
        retained_count: int,
        skipped_dirty_count: int = 0,
    ) -> None:
        super().__init__()
        self.pruned_count = pruned_count
        self.retained_count = retained_count
        self.skipped_dirty_count = skipped_dirty_count


def prune_baseline(
    baseline_path: str,
    active_clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    unstaged_modified_ranges: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    repo_root: Optional[str] = None,
    target: Optional[str] = None,
    clone_basis: Optional[str] = None,
) -> PruneResult:
    """Prunes dead or refactored clone fingerprints from an existing baseline file.

    On subdirectory scans (when ``target`` lies beneath ``repo_root``), records with any
    endpoint outside the active scan offset are preserved rather than pruned, while
    absolute in-scope endpoints are relativized before checking scope membership.

    Returns:
        A PruneResult tuple of (pruned_count, retained_count) with ``skipped_dirty_count``.
    """
    path = Path(baseline_path)
    if not path.exists():
        return PruneResult(0, 0, 0)

    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (
        json.JSONDecodeError,
        OSError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        RecursionError,
    ):
        return PruneResult(0, 0, 0)

    raw_fingerprints = data.get("fingerprints") if isinstance(data, dict) else None
    if not isinstance(data, dict) or not isinstance(raw_fingerprints, list):
        return PruneResult(0, 0, 0)

    ctx = _resolve_baseline_coordinate_context(data, repo_root=repo_root, target=target)
    resolved_repo_root: Optional[str] = repo_root or (
        str(ctx.resolver.repo_resolved)
        if ctx.resolver is not None and ctx.resolver.repo_resolved is not None
        else None
    )
    effective_git_dir = resolved_repo_root
    if effective_git_dir is None and target is not None:
        target_str = coerce_unit_file_str(target)
        try:
            t_p = Path(target_str)
            effective_git_dir = str(
                t_p.parent
                if (t_p.is_file() or (not t_p.is_dir() and t_p.suffix.lower() in (".py", ".ipynb")))
                else t_p
            )
        except (ValueError, OSError, RuntimeError):
            effective_git_dir = target_str
    if unstaged_modified_ranges is None:
        unstaged_modified_ranges = _resolve_unstaged_modified_ranges(effective_git_dir)

    active_clone_basis = _detect_clone_path_basis(
        active_clones,
        ctx.scan_offset,
        explicit_basis=clone_basis,
        repo_root=resolved_repo_root,
        target=target,
    )
    indices = _build_pruning_active_clone_indices(
        active_clones,
        ctx.base_offset,
        ctx.scan_offset,
        active_clone_basis,
        resolver=ctx.resolver,
    )

    retained: List[Dict[str, Any]] = []
    pruned_count = 0
    skipped_dirty_count = 0

    for raw_item in raw_fingerprints:
        item, is_pruned, is_skipped_dirty = _evaluate_single_prune_record(
            raw_item,
            indices=indices,
            ctx=ctx,
            active_clone_basis=active_clone_basis,
            unstaged_modified_ranges=unstaged_modified_ranges,
        )
        if item is not None:
            retained.append(item)
            if is_skipped_dirty:
                skipped_dirty_count += 1
        elif is_pruned:
            pruned_count += 1

    _update_pruned_calibration_metadata(
        data, ctx.base_offset, ctx.base_target, resolved_repo_root, ctx.base_basis
    )
    data["clone_count"] = len(retained)
    data["fingerprints"] = retained
    _write_baseline_json_atomic(path, data)
    return PruneResult(pruned_count, len(retained), skipped_dirty_count)


@dataclass
class _ActivePruningIndices:
    """Indexed collections of active clone representations for baseline pruning."""

    active_target_fps: Set[str]
    active_target_sfps: Set[str]
    active_repo_fps: Set[str]
    active_repo_sfps: Set[str]
    active_repo_ns_sfps: Set[str]
    active_pure_sfps: Set[str]
    repo_sfp_to_clone: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]
    repo_fp_to_clone: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]]
    repo_ns_sfp_to_clones: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]]
    pure_sfp_to_clones: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]]
    scoped_clone_metadata: List[
        Tuple[Dict[str, Any], Dict[str, Any], str, str, str, str, List[str]]
    ]


def _build_pruning_active_clone_indices(
    active_clones: List[Tuple[float, Dict[str, Any], Dict[str, Any]]],
    base_offset: Optional[str],
    scan_offset: Optional[str],
    active_clone_basis: str,
    resolver: Optional[CanonicalPathResolver] = None,
) -> _ActivePruningIndices:
    """Builds active clone index sets and lookup tables for baseline pruning."""
    active_target_fps: Set[str] = set()
    active_target_sfps: Set[str] = set()
    active_repo_fps: Set[str] = set()
    active_repo_sfps: Set[str] = set()
    active_repo_ns_sfps: Set[str] = set()
    active_pure_sfps: Set[str] = set()
    repo_sfp_to_clone: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    repo_fp_to_clone: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    repo_ns_sfp_to_clones: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    pure_sfp_to_clones: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    scoped_clone_metadata: List[
        Tuple[Dict[str, Any], Dict[str, Any], str, str, str, str, List[str]]
    ] = []

    for _sim, u1, u2 in active_clones:
        u1_repo = _resolve_clone_endpoint_repo_path(
            unit_file_str(u1), scan_offset, active_clone_basis, resolver
        )
        u2_repo = _resolve_clone_endpoint_repo_path(
            unit_file_str(u2), scan_offset, active_clone_basis, resolver
        )
        if base_offset:
            cf = resolver.case_fold if resolver is not None else is_case_fold_platform()
            rel_1 = lexical_relative_to(u1_repo, base_offset, case_fold=cf)
            rel_2 = lexical_relative_to(u2_repo, base_offset, case_fold=cf)
            if rel_1 is None or rel_2 is None:
                continue

        active_target_fps.add(clone_pair_fingerprint(u1, u2))
        active_target_sfps.add(clone_pair_structural_fingerprint(u1, u2))

        u1_name = str(u1.get("name") or "")
        u2_name = str(u2.get("name") or "")
        u1_hash = str(u1.get("structural_hash") or compute_unit_structural_hash(u1))
        u2_hash = str(u2.get("structural_hash") or compute_unit_structural_hash(u2))
        scoped_clone_metadata.append(
            (u1, u2, u1_repo, u2_repo, u1_hash, u2_hash, sorted([u1_name, u2_name]))
        )
        u1_ns = extract_unit_namespace(u1_repo)
        u2_ns = extract_unit_namespace(u2_repo)
        u1_key = canonical_path_key(u1_repo, strip_anchor=False)
        u2_key = canonical_path_key(u2_repo, strip_anchor=False)

        repo_fp = _format_paired_endpoints(f"{u1_key}:{u1_name}", f"{u2_key}:{u2_name}")
        repo_sfp = _format_paired_endpoints(f"{u1_key}#{u1_hash}", f"{u2_key}#{u2_hash}")
        repo_ns_sfp = _format_paired_endpoints(f"{u1_ns}#{u1_hash}", f"{u2_ns}#{u2_hash}")
        pure_sfp = _format_paired_endpoints(u1_hash, u2_hash)

        active_repo_fps.add(repo_fp)
        active_repo_sfps.add(repo_sfp)
        active_repo_ns_sfps.add(repo_ns_sfp)
        active_pure_sfps.add(pure_sfp)
        repo_sfp_to_clone[repo_sfp] = (u1, u2)
        repo_fp_to_clone[repo_fp] = (u1, u2)
        repo_ns_sfp_to_clones.setdefault(repo_ns_sfp, []).append((u1, u2))
        pure_sfp_to_clones.setdefault(pure_sfp, []).append((u1, u2))

    return _ActivePruningIndices(
        active_target_fps=active_target_fps,
        active_target_sfps=active_target_sfps,
        active_repo_fps=active_repo_fps,
        active_repo_sfps=active_repo_sfps,
        active_repo_ns_sfps=active_repo_ns_sfps,
        active_pure_sfps=active_pure_sfps,
        repo_sfp_to_clone=repo_sfp_to_clone,
        repo_fp_to_clone=repo_fp_to_clone,
        repo_ns_sfp_to_clones=repo_ns_sfp_to_clones,
        pure_sfp_to_clones=pure_sfp_to_clones,
        scoped_clone_metadata=scoped_clone_metadata,
    )


def _match_record_against_active_indices(
    item: Dict[str, Any],
    indices: _ActivePruningIndices,
    r_repo_fa: str,
    r_repo_fb: str,
    r_repo_fp: Optional[str],
    r_repo_sfp: Optional[str],
    r_repo_ns_sfp: Optional[str],
    r_repo_namespaces: List[str],
    h_a: str,
    h_b: str,
    item_pure_sfp: Optional[str],
    *,
    resolver: Optional[CanonicalPathResolver],
    scan_offset: Optional[str],
    active_clone_basis: str,
    aligned_hashes: Optional[Tuple[str, str]] = None,
) -> Tuple[bool, Optional[Tuple[Dict[str, Any], Dict[str, Any]]], bool]:
    """Matches a baseline record against active clone indices across fingerprint tiers."""
    if r_repo_sfp and r_repo_sfp in indices.active_repo_sfps:
        return True, indices.repo_sfp_to_clone.get(r_repo_sfp), False
    if r_repo_fp and r_repo_fp in indices.active_repo_fps:
        return True, indices.repo_fp_to_clone.get(r_repo_fp), False
    if r_repo_ns_sfp and r_repo_ns_sfp in indices.active_repo_ns_sfps:
        item_names = sorted([str(item.get("name_a") or ""), str(item.get("name_b") or "")])
        for u1, u2 in indices.repo_ns_sfp_to_clones.get(r_repo_ns_sfp, []):
            u_names = sorted([str(u1.get("name") or ""), str(u2.get("name") or "")])
            if not item.get("name_a") or u_names == item_names:
                return True, (u1, u2), False
        if indices.repo_ns_sfp_to_clones.get(r_repo_ns_sfp):
            return True, indices.repo_ns_sfp_to_clones[r_repo_ns_sfp][0], False

    if isinstance(item_pure_sfp, str) and item_pure_sfp and item_pure_sfp in indices.active_pure_sfps:
        item_ns = r_repo_namespaces
        item_names = sorted([
            str(item.get("name_a") or ""),
            str(item.get("name_b") or ""),
        ])
        for u1, u2 in indices.pure_sfp_to_clones.get(item_pure_sfp, []):
            u1_repo = _resolve_clone_endpoint_repo_path(
                unit_file_str(u1), scan_offset, active_clone_basis, resolver
            )
            u2_repo = _resolve_clone_endpoint_repo_path(
                unit_file_str(u2), scan_offset, active_clone_basis, resolver
            )
            u_ns = sorted([
                extract_unit_namespace(u1_repo),
                extract_unit_namespace(u2_repo),
            ])
            u_names = sorted([str(u1.get("name") or ""), str(u2.get("name") or "")])
            if u_ns == item_ns or (
                h_a and h_b and h_a != h_b and (not item.get("name_a") or u_names == item_names)
            ):
                return True, (u1, u2), False

    b_ha, b_hb = aligned_hashes if aligned_hashes is not None else (h_a, h_b)
    for u1, u2, u1_f, u2_f, u1_h, u2_h, c_names in indices.scoped_clone_metadata:
        if _matches_boundary_and_structural_hashes(
            r_repo_fa, r_repo_fb, b_ha, b_hb, u1_f, u2_f, u1_h, u2_h, resolver=resolver
        ):
            if not item.get("name_a") or _record_matches_names(item, c_names):
                return True, (u1, u2), True

    return False, None, False


def _project_pruned_endpoint(
    raw_path: str,
    base_basis: str,
    active_clone_basis: str,
    scan_offset: Optional[str],
    resolver: Optional[CanonicalPathResolver],
) -> str:
    """Projects an active clone endpoint path into the baseline's coordinate basis."""
    if resolver is not None:
        cp = resolver.resolve(raw_path, basis=active_clone_basis)
        proj = (
            cp.target_relative
            if base_basis == "target_relative"
            else cp.repo_relative
        )
        if proj:
            return proj
    if base_basis == "target_relative" and active_clone_basis == "repo_relative" and scan_offset:
        rel = lexical_relative_to(raw_path, scan_offset, case_fold=is_case_fold_platform())
        if rel:
            return rel
    elif (
        base_basis in ("repo_relative", "worktree_relative")
        and active_clone_basis == "target_relative"
        and scan_offset
    ):
        off_prefix = normalize_lexical_posix(scan_offset).strip("/")
        if off_prefix and off_prefix != ".":
            return f"{off_prefix}/{raw_path}"
    return raw_path


def _rewrite_pruned_record(
    item: Dict[str, Any],
    matched_clone: Tuple[Dict[str, Any], Dict[str, Any]],
    base_basis: str,
    active_clone_basis: str,
    scan_offset: Optional[str],
    resolver: Optional[CanonicalPathResolver] = None,
) -> None:
    """Updates baseline record metadata in-place to match active clone endpoint state."""
    u1, u2 = matched_clone
    rw_fa = _project_pruned_endpoint(
        unit_file_str(u1), base_basis, active_clone_basis, scan_offset, resolver
    )
    rw_fb = _project_pruned_endpoint(
        unit_file_str(u2), base_basis, active_clone_basis, scan_offset, resolver
    )
    f_a_norm = normalize_path_string(rw_fa, strip_anchor=False)
    f_b_norm = normalize_path_string(rw_fb, strip_anchor=False)
    u1_rewritten = dict(u1, file=f_a_norm)
    u2_rewritten = dict(u2, file=f_b_norm)
    item["file_a"] = f_a_norm
    item["file_b"] = f_b_norm
    item["name_a"] = str(u1.get("name") or "unit1")
    item["name_b"] = str(u2.get("name") or "unit2")
    item["namespace_a"] = extract_unit_namespace(f_a_norm)
    item["namespace_b"] = extract_unit_namespace(f_b_norm)
    item["fingerprint"] = clone_pair_fingerprint(u1_rewritten, u2_rewritten)
    item["structural_fingerprint"] = clone_pair_structural_fingerprint(u1_rewritten, u2_rewritten)
    item["namespaced_structural_fingerprint"] = namespaced_structural_fingerprint(u1_rewritten, u2_rewritten)
    item["pure_structural_fingerprint"] = pure_structural_fingerprint(u1, u2)
    item["hash_a"] = compute_unit_structural_hash(u1)
    item["hash_b"] = compute_unit_structural_hash(u2)


def _is_pruned_record_dirty(
    f_a: str,
    f_b: str,
    r_repo_fa: str,
    r_repo_fb: str,
    unstaged_modified_ranges: Optional[Dict[str, List[Tuple[int, int]]]],
) -> bool:
    """Checks whether any endpoint of a pruned record touches unstaged modified files."""
    if not unstaged_modified_ranges:
        return False
    return (
        find_matching_path_value(f_a, unstaged_modified_ranges) is not None
        or find_matching_path_value(f_b, unstaged_modified_ranges) is not None
        or find_matching_path_value(r_repo_fa, unstaged_modified_ranges) is not None
        or find_matching_path_value(r_repo_fb, unstaged_modified_ranges) is not None
    )


def _resolve_unstaged_modified_ranges(
    repo_root: Optional[str],
) -> Dict[str, List[Tuple[int, int]]]:
    """Queries git for unstaged modified line ranges, falling back cleanly if git fails."""
    try:
        return git_diff.get_git_modified_line_ranges(since_ref=None, repo_root=repo_root)
    except MemoryError:
        raise
    except Exception as err:  # pylint: disable=broad-exception-caught
        logger.debug(
            "Failed to query unstaged git modified line ranges during baseline pruning: %s",
            err,
        )
        return {}


def _evaluate_single_prune_record(
    raw_item: Any,
    *,
    indices: _ActivePruningIndices,
    ctx: _BaselineCoordinateContext,
    active_clone_basis: str,
    unstaged_modified_ranges: Optional[Dict[str, List[Tuple[int, int]]]],
) -> Tuple[Optional[Dict[str, Any]], bool, bool]:
    """Evaluates a single baseline fingerprint record for retention, pruning, or dirty skipping.

    Returns:
        A tuple of (retained_item, is_pruned, is_skipped_dirty).
        retained_item is None when the record is discarded (pruned) or invalid.
    """
    if isinstance(raw_item, str):
        item = _parse_legacy_fingerprint_record(raw_item)
    elif isinstance(raw_item, dict):
        item = dict(raw_item)
    else:
        return None, False, False

    f_a = str(item.get("file_a") or "")
    f_b = str(item.get("file_b") or "")
    if not f_a and not f_b:
        f_a, _, _, f_b, _, _ = _extract_record_endpoint_data(item)

    h_a, h_b = _extract_record_structural_hashes(item)

    (
        r_repo_fa,
        r_repo_fb,
        r_repo_fp,
        r_repo_sfp,
        r_repo_ns_sfp,
        r_repo_namespaces,
        r_ha,
        r_hb,
    ) = _get_rec_repo_data(item, ctx.base_offset, path_basis=ctx.base_basis)
    if not h_a:
        h_a = r_ha
    if not h_b:
        h_b = r_hb

    raw_pure_sfp = item.get("pure_structural_fingerprint")
    item_pure_sfp = raw_pure_sfp if isinstance(raw_pure_sfp, str) and raw_pure_sfp else None
    if not item_pure_sfp and h_a and h_b:
        item_pure_sfp = _format_paired_endpoints(h_a, h_b)
        item["pure_structural_fingerprint"] = item_pure_sfp

    is_active, matched_clone, is_boundary_matched = _match_record_against_active_indices(
        item,
        indices,
        r_repo_fa,
        r_repo_fb,
        r_repo_fp,
        r_repo_sfp,
        r_repo_ns_sfp,
        r_repo_namespaces,
        h_a,
        h_b,
        item_pure_sfp,
        resolver=ctx.resolver,
        scan_offset=ctx.scan_offset,
        active_clone_basis=active_clone_basis,
        aligned_hashes=(r_ha, r_hb),
    )

    if is_active:
        item_fp_val = item.get("fingerprint")
        item_sfp_val = item.get("structural_fingerprint")
        can_rewrite = (
            ctx.base_offset == ctx.scan_offset
            and not is_boundary_matched
            and matched_clone is not None
            and (
                not isinstance(item_fp_val, str)
                or item_fp_val not in indices.active_target_fps
                or not isinstance(item_sfp_val, str)
                or item_sfp_val not in indices.active_target_sfps
            )
        )
        if can_rewrite and matched_clone is not None:
            _rewrite_pruned_record(
                item,
                matched_clone,
                ctx.base_basis,
                active_clone_basis,
                ctx.scan_offset,
                resolver=ctx.resolver,
            )
        return item, False, False

    if ctx.scan_offset and (r_repo_fa or r_repo_fb):
        cf = ctx.resolver.case_fold if ctx.resolver is not None else is_case_fold_platform()
        scope_endpoints = [
            (
                ctx.resolver.resolve(ep, basis="repo").repo_relative or ep
                if ctx.resolver is not None and _is_absolute_path_str(ep)
                else ep
            )
            for ep in (r_repo_fa, r_repo_fb)
        ]
        if any(
            lexical_relative_to(ep, ctx.scan_offset, case_fold=cf) is None
            for ep in scope_endpoints
        ):
            return item, False, False

    if _is_pruned_record_dirty(f_a, f_b, r_repo_fa, r_repo_fb, unstaged_modified_ranges):
        return item, False, True

    return None, True, False


def _update_pruned_calibration_metadata(
    data: Dict[str, Any],
    base_offset: Optional[str],
    base_target: Optional[str],
    repo_root: Optional[str],
    base_basis: str,
) -> None:
    """Normalizes baseline version, path basis, and calibration scope after pruning."""
    data["version"] = "1.5.0"
    if "path_basis" not in data or not data["path_basis"]:
        data["path_basis"] = base_basis
    if "target_repo_relative" not in data:
        if base_offset:
            data["target_repo_relative"] = base_offset
        elif base_target is not None:
            base_res = _build_baseline_path_resolver(root=repo_root, baseline_target=base_target)
            if base_res is not None and base_res.target_in_repo:
                data["target_repo_relative"] = base_res.target_in_repo
    if isinstance(data.get("corpus_calibration"), dict):
        calib_entry = data["corpus_calibration"]
        prior_hash = calib_entry.get("config_hash")
        prior_valid_or_absent = (
            not prior_hash or prior_hash == compute_calibration_config_hash(calib_entry)
        )
        if prior_valid_or_absent:
            target_rel = data.get("target_repo_relative")
            if target_rel:
                if not calib_entry.get("target_repo_relative"):
                    calib_entry["target_repo_relative"] = target_rel
                if not calib_entry.get("scope"):
                    calib_entry["scope"] = target_rel
            recomputed_calib_hash = compute_calibration_config_hash(calib_entry)
            calib_entry["config_hash"] = recomputed_calib_hash
            data["config_hash"] = recomputed_calib_hash
