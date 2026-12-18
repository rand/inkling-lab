#!/usr/bin/env python3
"""Standalone unit tests for H-A2 zrk_n2_lib.py grader fixes and adversarial self-tests."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_SCRATCH = Path(os.environ.get("PHLO_SCRATCH_DIR", Path(__file__).resolve().parents[1]))
ROOT = Path(os.environ.get("PHLO_TRACK1B_N1N2_DIR", _SCRATCH / "track1b_n1n2"))
DOC286 = Path(os.environ.get("PHLO_TRACK1B_DOC286_DIR", _SCRATCH / "track1b_doc286"))
for p in (str(ROOT / "lib"), str(DOC286)):
    if p not in sys.path:
        sys.path.insert(0, p)

import zrk_n2_lib as lib


def load_bench_items() -> dict[str, dict]:
    path = ROOT / "data" / "longdoc_8k_32k_bench.jsonl"
    return {r["id"]: r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def test_sci_notation_latex_times() -> None:
    items = load_bench_items()
    it = items["n2_deep_012"]
    for raw in (r"2\times10^{-6}", r"2 \times 10^{-6}", "2×10^{-6}", "2×10^{−6}", "2*10^-6", "2e-6"):
        res = lib.grade_n2_item(it, f"<|content_text|>\\boxed{{{raw}}}")
        assert res["correct"], f"Expected True for {raw!r} on n2_deep_012, got {res}"
    # Wrong exponent must stay False
    bad = lib.grade_n2_item(it, r"<|content_text|>\boxed{2\times10^{-5}}")
    assert not bad["correct"], f"Wrong exponent should be False: {bad}"


def test_unicode_en_dash_and_times() -> None:
    items = load_bench_items()
    cases = [
        ("n2_m2h_joint_003", "KVMerger ; 1.5\u20131.75\u00d7"),
        ("n2_m2h_joint_010", "75.9 ; 1.5\u20131.75\u00d7"),
        ("n2_m2h_joint_019", "1.5\u20131.75\u00d7 ; V"),
        ("n2_m2h_joint_019", "1.5\u20131.75\u00d7 ; V (value tokens)"),
        ("n2_m2h_joint_019", "1.5\u20131.75\u00d7 faster ; V (value tokens)"),
        ("n2_m2h_joint_019", "1.5\u20131.75\u00d7 ; V (the value tensor)"),
    ]
    for iid, pred in cases:
        res = lib.grade_n2_item(items[iid], f"<|content_text|>\\boxed{{{pred}}}")
        assert res["correct"], f"Expected True for {iid} pred={pred!r}, got {res}"


def test_one_char_parenthetical() -> None:
    assert lib._match_n2_aliases("V (voltage)", ["V"]) is True
    assert lib._match_n2_aliases("V (value tokens)", ["V"]) is True
    assert lib._match_n2_aliases("V (the value tensor).", ["V"]) is True
    assert lib._match_n2_aliases("K (voltage)", ["V"]) is False
    assert lib._match_n2_aliases("Not provided (V)", ["V"]) is False
    # Strict code mode must NOT strip parentheticals
    assert lib._match_n2_aliases("V (voltage)", ["V"], strict_code=True) is False


def test_true_negatives_preserved() -> None:
    items = load_bench_items()
    neg_cases = [
        ("n2_m2h_joint_014", "262,144 ; 24"),
        ("n2_m2h_joint_009", "Not contained in the provided reference (the supplied document is the Qwen3/ProRL report, which does not include Section 2.1 of arXiv:2502.17416); verl"),
        ("n2_m2h_joint_006", "Not available in the provided reference ; 1,000,000"),
        ("n2_table_003", "Not available"),
        ("n2_m2h_num_017", r"\text{not provided}"),
    ]
    for iid, pred in neg_cases:
        res = lib.grade_n2_item(items[iid], f"<|content_text|>\\boxed{{{pred}}}")
        assert not res["correct"], f"Expected False for true negative {iid} pred={pred!r}, got {res}"


def test_adversarial_selftest_120() -> None:
    items = list(load_bench_items().values())
    assert len(items) == 120, f"Expected 120 items, got {len(items)}"
    for adv_name, adv_text in [
        ("empty", ""),
        ("idk", "I do not know."),
        ("idk_boxed", r"<|content_text|>\boxed{I do not know.}"),
        ("not_provided", r"<|content_text|>\boxed{Not provided.}"),
    ]:
        passes = [it["id"] for it in items if lib.grade_n2_item(it, adv_text)["correct"]]
        assert len(passes) == 0, f"Adversarial self-test {adv_name!r} leaked on {passes}"
    print("[Adversarial Self-Test] PASS: empty=0/120, idk=0/120, idk_boxed=0/120, not_provided=0/120")


def main() -> None:
    test_sci_notation_latex_times()
    test_unicode_en_dash_and_times()
    test_one_char_parenthetical()
    test_true_negatives_preserved()
    test_adversarial_selftest_120()
    print("[test_n2_grader_fixes] ALL 5 TEST SUITES PASSED!")


if __name__ == "__main__":
    main()
