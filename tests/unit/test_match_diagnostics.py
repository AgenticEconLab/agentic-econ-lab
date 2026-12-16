# SPDX-License-Identifier: MIT
# Copyright (c) 2026 AgenticEconLab
"""Offline behavioral tests for numerical match diagnostics."""

import pytest

from ReportingTeam.ael.report_harness import check_consistency, diagnose_matches


def test_rounding_collision_and_unchanged_report():
    artifacts = {"baseline": {"estimate": 0.065272}, "adjusted": {"estimate": 0.080862},
                 "rural": {"ci_low": 0.065282}}
    text = "The adjusted coefficient is 0.0653."
    before = check_consistency(text, artifacts).model_dump()
    result, = diagnose_matches(text, artifacts)
    assert result.ambiguous
    assert [(c.matched_value, c.match, c.locations[0].pointer) for c in result.candidates] == [
        (0.065272, "rounding", "/estimate"), (0.065282, "rounding", "/ci_low")]
    assert before == check_consistency(text, artifacts).model_dump()
    assert before["verdict"] == "consistent"
    assert "candidates" not in before["verified_numbers"][0]


def test_exact_does_not_hide_rounding_and_order_is_stable():
    arts = {"b": [0.134, 0.13], "a": [0.126, 0.13]}
    result, = diagnose_matches("Estimate 0.13", arts)
    assert result == diagnose_matches("Estimate 0.13", dict(reversed(arts.items())))[0]
    assert [c.matched_value for c in result.candidates] == [0.13, 0.126, 0.134]
    assert [loc.source for loc in result.candidates[0].locations] == ["a", "b"]


def test_same_value_multiple_locations_is_not_value_ambiguity():
    result, = diagnose_matches("Year 2020", {"x": {"a/b~c": [{"2020": "2020"}]}})
    assert not result.ambiguous
    candidate, = result.candidates
    assert [(p.pointer, p.is_key) for p in candidate.locations] == [
        ("/a~1b~0c/0/2020", False), ("/a~1b~0c/0/2020", True)]


@pytest.mark.parametrize("text,value,kind", [
    ("Share 12.8%", 0.128, "percent_scaling"),
    ("Estimate 12.8", 0.128, None),
    ("Estimate 0.1300", 0.134, None),
    ("Estimate 2.2e-05", 2.223e-05, "significant_figures"),
    ("Estimate 0.13", "0.13", "exact"),
    ("Estimate 0.13", "The coefficient is 0.13", None),
    ("Estimate 0.13", float("nan"), None),
    ("Estimate 0.13", float("inf"), None),
    ("Estimate 1.0", True, None),
])
def test_match_policy(text, value, kind):
    result, = diagnose_matches(text, iter([value]))
    assert [c.match for c in result.candidates] == ([kind] if kind else [])
    assert check_consistency(text, [value]).verified == int(kind is not None)
    if kind:
        loc, = result.candidates[0].locations
        assert (loc.source, loc.pointer) == ("artifact[0]", "")


def test_offsets_unmatched_and_exempt_numbers():
    text = "Section 3 reports 0.13 and 0.13 versus 0.48."
    rows = diagnose_matches(text, [0.13])
    assert [r.offset for r in rows] == [text.index("0.13"), text.rindex("0.13"), text.index("0.48")]
    assert [r.printed for r in rows] == ["0.13", "0.13", "0.48"]
    assert not rows[-1].candidates
    assert diagnose_matches("No estimates.", []) == []


def test_negative_range_and_retrieved_title_paths():
    artifacts = {"a": {"bounds": "[-0.25, 0.75]", "papers": [{"title": "S&P 500"}]}}
    low, index = diagnose_matches("−0.25 and 500", artifacts)
    assert (low.printed, low.offset) == ("−0.25", 0)
    assert low.candidates[0].locations[0].pointer == "/bounds"
    assert index.candidates[0].locations[0].pointer == "/papers/0/title"
