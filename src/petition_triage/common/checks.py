"""Deterministic guardrail. No LLM here, so every result is reproducible."""

import re

from .config import WORD_LIMIT
from .policy import policy_for
from .schemas import Draft, FinalDecision, PetitionType, ReviewDecision

RULE_ID = re.compile(r"\b[A-Z]{2}-\d+\b")


class GuardrailError(ValueError):
    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("; ".join(issues))


def rule_issues(petition_type: PetitionType | str, draft: Draft) -> list[str]:
    """Return every violation at once, so one revision can fix them all."""
    policy = policy_for(petition_type)
    valid_ids = ", ".join(r.id for r in policy.rules)
    issues = []

    words = len(draft.decision_memo.split())
    if words >= WORD_LIMIT:
        issues.append(f"decision_memo has {words} words; it must be under {WORD_LIMIT}.")
    if words == 0:
        issues.append("decision_memo is empty.")

    rule = policy.rule(draft.policy_citation)
    if rule is None:
        issues.append(
            f"policy_citation '{draft.policy_citation}' is not a {policy.title} rule; "
            f"use exactly one of: {valid_ids}."
        )
    else:
        if draft.recommended_action not in rule.actions:
            issues.append(
                f"{rule.id} supports {'/'.join(rule.actions)}, "
                f"not {draft.recommended_action}; change the rule or the action."
            )
        if rule.id not in RULE_ID.findall(draft.decision_memo):
            issues.append(f"decision_memo must name the cited rule {rule.id}.")

    strays = sorted(set(RULE_ID.findall(draft.decision_memo)) - {r.id for r in policy.rules})
    if strays:
        issues.append(f"decision_memo names unknown rules: {', '.join(strays)}.")
    return issues


def apply_edit(draft: Draft, review: ReviewDecision) -> Draft:
    changes = review.model_dump(
        include={"recommended_action", "policy_citation", "decision_memo"}, exclude_none=True
    )
    return draft.model_copy(update=changes)


def finalise(petition_type: PetitionType | str, draft: Draft) -> FinalDecision:
    """The only way to build a FinalDecision. Human approval does not bypass it."""
    if issues := rule_issues(petition_type, draft):
        raise GuardrailError(issues)
    return FinalDecision(
        petition_type=petition_type,
        **draft.model_dump(include={"recommended_action", "policy_citation", "decision_memo"}),
    )
