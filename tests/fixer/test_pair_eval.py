"""Unit tests for the shared clone-pair evaluation pipeline (_pair_eval.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from pydoppelgangerhunt.fixer._pair_eval import (
    check_pair_core_hazards,
    classify_pair_rejection_reasons,
    evaluate_clone_pair_scopes,
)
from pydoppelgangerhunt.fixer.patch import generate_refactoring_patch
from pydoppelgangerhunt.reporters import synthesize_refactoring_suggestion


@pytest.mark.parametrize(
    ("s1_patch", "s2_patch", "is_same_file", "allow_u2_ph", "stage", "expected_reason", "expected_detail"),
    [
        pytest.param(
            {"control_flow_hazards": ["unavailable_source_placeholder"]},
            {},
            True,
            True,
            "terminal",
            "unavailable source placeholder",
            None,
            id="u1_placeholder_always_blocked",
        ),
        pytest.param(
            {},
            {"control_flow_hazards": ["unavailable_source_placeholder"]},
            True,
            True,
            "terminal",
            None,
            None,
            id="u2_placeholder_allowed_when_permitted",
        ),
        pytest.param(
            {},
            {"control_flow_hazards": ["unavailable_source_placeholder"]},
            True,
            False,
            "terminal",
            "unavailable source placeholder",
            None,
            id="u2_placeholder_blocked_when_disallowed",
        ),
        pytest.param(
            {"control_flow_hazards": ["stale_source_code"]},
            {},
            True,
            False,
            "terminal",
            "stale source code",
            None,
            id="stale_source_code_blocked",
        ),
        pytest.param(
            {"is_async": True},
            {"is_async": False},
            True,
            False,
            "compatibility",
            "mismatched async state",
            None,
            id="async_mismatch_blocked",
        ),
        pytest.param(
            {"globals": ["G"]},
            {"globals": ["G"]},
            False,
            False,
            "compatibility",
            "cross-file global variables",
            None,
            id="cross_file_globals_blocked",
        ),
        pytest.param(
            {"control_flow_hazards": ["severed_closure_cell"], "closure_hazard_reasons": ["late_mutation"]},
            {},
            True,
            False,
            "post_compat",
            "severed closure cell",
            "late mutation",
            id="severed_closure_cell_with_detail",
        ),
    ],
)
def test_check_pair_core_hazards_stages(
    s1_patch: Dict[str, Any],
    s2_patch: Dict[str, Any],
    is_same_file: bool,
    allow_u2_ph: bool,
    stage: str,
    expected_reason: str | None,
    expected_detail: str | None,
) -> None:
    """Verifies check_pair_core_hazards enforces shared blocking hazards across stages."""
    base: Dict[str, Any] = {
        "is_async": False,
        "has_yield": False,
        "nonlocals": [],
        "globals": [],
        "control_flow_hazards": [],
        "closure_hazard_reasons": [],
    }
    res = check_pair_core_hazards(
        {**base, **s1_patch},
        {**base, **s2_patch},
        is_same_file=is_same_file,
        allow_u2_placeholder=allow_u2_ph,
        check_stage=stage,
    )
    assert res.skip_reason == expected_reason
    if expected_detail is None:
        assert res.detail is None
    else:
        assert res.detail is not None
        assert expected_detail in res.detail


def test_preview_and_patch_share_pair_scope_evaluation_parity(tmp_path: Path) -> None:
    """Verifies preview suggestion synthesis and patch generation agree on closure hazard rejection."""
    mod = tmp_path / "pair_mod.py"
    src = (
        "def outer(items):\n"
        "    x = 1\n"
        "    cb = lambda: x\n"
        "    for it in items:\n"
        "        x = it + 1\n"
        "        res = cb()\n"
        "    return res\n"
        "\n"
        "def outer2(items):\n"
        "    x = 1\n"
        "    cb = lambda: x\n"
        "    for it in items:\n"
        "        x = it + 1\n"
        "        res = cb()\n"
        "    return res\n"
    )
    mod.write_text(src, encoding="utf-8")
    u1: Dict[str, Any] = {
        "file": str(mod),
        "name": "outer:loop",
        "kind": "compound_block",
        "start": 4,
        "end": 6,
    }
    u2: Dict[str, Any] = {
        "file": str(mod),
        "name": "outer2:loop",
        "kind": "compound_block",
        "start": 12,
        "end": 14,
    }
    eval_res = evaluate_clone_pair_scopes(
        dict(u1),
        dict(u2),
        default_strictness="pedantic",
        source_text1=src,
        source_text2=src,
        repo_root=str(tmp_path),
    )
    assert eval_res.policy.effective_mode == "pedantic"
    assert "severed_closure_cell" in eval_res.scope1["control_flow_hazards"]
    rej = classify_pair_rejection_reasons(
        u1,
        u2,
        eval_res.scope1,
        eval_res.scope2,
        pair_skip_reason=None,
        has_async_gen_hazard=False,
    )
    assert rej.has_safety_hazard is True
    assert any("severed closure cell" in r for r in rej.reasons)
    patch = generate_refactoring_patch([(1.0, u1, u2)], repo_root=str(tmp_path))
    suggestion = synthesize_refactoring_suggestion(
        u1, u2, repo_root=str(tmp_path), closure_strictness="pedantic"
    )
    assert patch == ""
    assert "severed closure cell" in suggestion.lower()


def test_notebook_anchor_cross_cell_globals_and_receiver_attr_normalization() -> None:
    """Verifies distinct notebook cells report cross-file global access and receiver attrs normalize this./klass."""
    from pydoppelgangerhunt.fixer._df_pairing import resolve_clone_pair_outputs
    from pydoppelgangerhunt.fixer._scope_visitor import _normalize_receiver_attr_name

    sc_glob: Dict[str, Any] = {
        "is_control_flow_safe": True,
        "control_flow_hazards": [],
        "globals": ["G"],
        "is_async": False,
        "has_yield": False,
    }
    rej = classify_pair_rejection_reasons(
        {"file": "nb.ipynb#cell_1", "start": 1, "end": 2},
        {"file": "nb.ipynb#cell_2", "start": 1, "end": 2},
        sc_glob,
        sc_glob,
        pair_skip_reason=None,
        has_async_gen_hazard=False,
    )
    assert "cross-file global access" in rej.reasons
    assert _normalize_receiver_attr_name("this.x", None) == "<rec>.x"
    assert _normalize_receiver_attr_name("klass.y", None) == "<rec>.y"

    # precomputed_outputs triggers strict output pairing in resolve_clone_pair_outputs
    u1_pre = {
        "file": "a.py",
        "start": 1,
        "end": 2,
        "kind": "function",
        "source_text": "def f1():\n    a = 1\n",
        "precomputed_outputs": ["a"],
    }
    u2_pre = {
        "file": "b.py",
        "start": 1,
        "end": 2,
        "kind": "function",
        "source_text": "def f2():\n    b = 1\n    c = 2\n",
        "precomputed_outputs": ["b", "c"],
    }
    from pydoppelgangerhunt.fixer.scope import inspect_single_unit_scope

    sc1_pre = inspect_single_unit_scope(u1_pre)
    sc2_pre = inspect_single_unit_scope(u2_pre)
    assert resolve_clone_pair_outputs(u1_pre, u2_pre, sc1_pre, sc2_pre) is None


def test_pair_eval_suppresses_u2_placeholder_detail_and_normalizes_same_file_globals(
    tmp_path: Path,
) -> None:
    """Verifies check_pair_core_hazards omits suppressed u2 placeholder reasons and case-normalizes file checks."""
    from pydoppelgangerhunt.fixer._pair_eval import (
        check_pair_core_hazards,
        classify_pair_rejection_reasons,
    )

    sc1 = {
        "is_control_flow_safe": False,
        "control_flow_hazards": ["severed_closure_cell"],
        "closure_hazard_reasons": ["cell_severing"],
        "is_async": False,
        "has_yield": False,
    }
    sc2 = {
        "is_control_flow_safe": False,
        "control_flow_hazards": ["unavailable_source_placeholder"],
        "closure_hazard_reasons": ["unavailable_source_placeholder"],
        "is_async": False,
        "has_yield": False,
    }
    chk = check_pair_core_hazards(
        sc1, sc2, is_same_file=False, allow_u2_placeholder=True
    )
    assert chk.skip_reason == "severed closure cell"
    assert chk.detail is None

    # Same file with different relative/absolute representations must not report cross-file global access
    mod_p = tmp_path / "shared_mod.py"
    mod_p.write_text("G = 1\n", encoding="utf-8")
    sc_g: Dict[str, Any] = {
        "is_control_flow_safe": True,
        "control_flow_hazards": [],
        "globals": ["G"],
        "is_async": False,
        "has_yield": False,
    }
    rej = classify_pair_rejection_reasons(
        {"file": str(mod_p), "start": 1, "end": 1},
        {"file": "shared_mod.py", "start": 1, "end": 1},
        sc_g,
        sc_g,
        pair_skip_reason=None,
        has_async_gen_hazard=False,
        repo_root=str(tmp_path),
    )
    assert "cross-file global access" not in rej.reasons
