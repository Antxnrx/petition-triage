"""Every test runs on both engines. A difference here is a parity bug."""

import pytest
from conftest import FAIL, PASS, draft

from petition_triage.common import trace
from petition_triage.common.results import NotPaused

LONG = draft(memo="ED-1 " + "word " * 120)


@pytest.mark.parametrize(
    "category, rule, action",
    [
        ("exam_deferral", "ED-3", "DENY"),
        ("credit_transfer", "CT-2", "DENY"),
        ("late_course_drop", "LD-4", "REQUEST_INFO"),
    ],
)
def test_routes_to_the_matching_specialist_and_its_rules(engine, category, rule, action):
    e = engine(category=category, drafts=[draft(rule, action, f"Decided under {rule}.")])
    result = e.start()
    assert result.final is None and result.petition_type == category
    drafted = [x for x in e.events if x["event"] == "drafted"]
    assert [x["specialist"] for x in drafted] == [category]
    final = e.review(decision="approve").final
    assert final.model_dump() == {
        "petition_type": category,
        "recommended_action": action,
        "policy_citation": rule,
        "decision_memo": f"Decided under {rule}.",
    }
    assert trace.verify(e.events) == []


def test_rule_failure_is_fixed_by_one_revision(engine):
    e = engine(drafts=[LONG, draft()])
    result = e.start()
    assert result.revisions_used == 1 and result.unresolved == []
    assert "must be under 90" in e.script.draft_prompts[1]


def test_substance_failure_is_fixed_by_one_revision(engine):
    e = engine(verdicts=[FAIL, PASS])
    result = e.start()
    assert result.revisions_used == 1 and result.unresolved == []
    assert "Evidence is not cited" in e.script.draft_prompts[1]


@pytest.mark.parametrize(
    "script",
    [
        {"drafts": [LONG]},
        {"verdicts": [FAIL]},
        {"drafts": [LONG, draft()], "verdicts": [FAIL]},
    ],
    ids=["rules", "substance", "mixed"],
)
def test_never_more_than_two_automated_revisions(engine, script):
    e = engine(**script)
    result = e.start()
    assert e.script.calls.count("draft") == 3
    assert result.revisions_used == 2 and result.unresolved
    assert trace.verify(e.events) == []


def test_reject_redrafts_with_feedback_and_without_reclassifying(engine):
    e = engine()
    e.start()
    result = e.review(decision="reject", feedback="Mention the discharge date")
    assert result.final is None
    assert "Mention the discharge date" in e.script.draft_prompts[-1]
    assert e.script.calls.count("classify") == 1
    assert e.review(decision="approve").final
    assert trace.verify(e.events) == []


def test_reject_gives_a_fresh_revision_budget(engine):
    e = engine(verdicts=[FAIL])
    e.start()
    result = e.review(decision="reject", feedback="Try again")
    assert e.script.calls.count("draft") == 6 and result.revisions_used == 2
    assert trace.verify(e.events) == []


def test_edit_changes_only_the_given_fields(engine):
    e = engine()
    e.start()
    final = e.review(decision="edit", decision_memo="Approved under ED-1.").final
    assert final.decision_memo == "Approved under ED-1."
    assert final.recommended_action == "APPROVE"


def test_human_cannot_issue_a_draft_that_breaks_a_rule(engine):
    e = engine()
    e.start()
    blocked = e.review(decision="edit", policy_citation="ED-99")
    assert blocked.final is None and "ED-99" in blocked.review_error
    again = e.review(decision="approve")
    assert again.final is None
    assert e.review(decision="edit", policy_citation="ED-1").final
    assert trace.verify(e.events) == []


def test_cannot_review_twice_or_review_an_unknown_run(engine):
    e = engine()
    with pytest.raises(NotPaused):
        e.review(decision="approve")
    e.start()
    e.review(decision="approve")
    with pytest.raises(NotPaused):
        e.review(decision="approve")


def test_crash_during_redraft_can_be_retried(engine):
    boom = ConnectionError("ollama is down")
    # LangGraph's RetryPolicy retries connection errors once, so fail it twice.
    e = engine(drafts=[draft(), boom, boom, boom, boom, draft()])
    e.start()
    reject = {"decision": "reject", "feedback": "Try again"}
    with pytest.raises(Exception, match="ollama is down"):
        e.review(**reject)
    for _ in range(5):
        try:
            result = e.review(**reject)
            break
        except ConnectionError:
            continue
    assert result.final is None
    assert e.review(decision="approve").final
    assert trace.verify(e.events) == []


def test_braces_in_a_petition_are_plain_text(engine):
    e = engine()
    e.start("I was ill {rules} {revision_notes} {unknown}")
    assert "{rules} {revision_notes} {unknown}" in e.script.draft_prompts[0]
