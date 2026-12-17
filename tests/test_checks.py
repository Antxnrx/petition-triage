import pytest
from conftest import draft

from petition_triage.common.checks import GuardrailError, finalise, rule_issues
from petition_triage.common.schemas import ReviewDecision


def memo(words: int) -> str:
    return " ".join(["ED-1"] + ["word"] * (words - 1))


def test_valid_draft_passes():
    assert rule_issues("exam_deferral", draft()) == []


def test_word_limit_is_strictly_under_90():
    assert rule_issues("exam_deferral", draft(memo=memo(89))) == []
    assert "90 words" in rule_issues("exam_deferral", draft(memo=memo(90)))[0]


def test_citation_must_exist_in_this_category():
    issues = rule_issues("credit_transfer", draft(citation="ED-1"))
    assert any("not a Credit Transfer rule" in i for i in issues)


def test_rule_must_support_the_action():
    assert any("supports APPROVE" in i for i in rule_issues("exam_deferral", draft(action="DENY")))


def test_memo_must_name_the_cited_rule():
    issues = rule_issues("exam_deferral", draft(memo="Approved under ED-10."))
    assert any("must name the cited rule ED-1" in i for i in issues)
    assert any("unknown rules: ED-10" in i for i in issues)


def test_finalise_refuses_bad_drafts():
    with pytest.raises(GuardrailError):
        finalise("exam_deferral", draft(memo=memo(200)))


@pytest.mark.parametrize(
    "bad",
    [
        {"decision": "reject"},
        {"decision": "edit"},
        {"decision": "approve", "decision_memo": "sneaky change"},
        {"decision": "maybe"},
    ],
)
def test_review_input_is_validated(bad):
    with pytest.raises(ValueError):
        ReviewDecision(**bad)
