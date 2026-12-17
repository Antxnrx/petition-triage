"""Pydantic contracts shared by both engines."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PetitionType(StrEnum):
    EXAM_DEFERRAL = "exam_deferral"
    CREDIT_TRANSFER = "credit_transfer"
    LATE_COURSE_DROP = "late_course_drop"


class Action(StrEnum):
    APPROVE = "APPROVE"
    DENY = "DENY"
    REQUEST_INFO = "REQUEST_INFO"


class Classification(BaseModel):
    """What the triage LLM returns."""

    petition_type: PetitionType
    reason: str = Field(description="One short sentence explaining the choice")


class Draft(BaseModel):
    """What a specialist LLM returns.

    Deliberately loose: limits and citations are enforced in `checks.py`, where a
    failure becomes feedback for a revision instead of a parsing exception.
    Field order matters. The model writes the facts and rule before the action.
    """

    key_facts: str = Field(description="The petition facts that decide the case")
    policy_citation: str = Field(description="Exactly one rule id, for example ED-1")
    recommended_action: Action
    decision_memo: str = Field(
        description="Formal memo to the student, 40 to 70 words, naming the rule id"
    )


class SubstanceVerdict(BaseModel):
    """What the critic LLM returns."""

    reasoning: str = Field(description="One or two sentences comparing rule and facts")
    passed: bool = Field(description="true if the draft is sound, false if it must change")
    issue: str = Field(description="What must change, or an empty string when passed")


class Finding(BaseModel):
    """One critic result. Findings are appended, never overwritten."""

    check: Literal["rules", "substance"]
    revision: int
    passed: bool
    issues: list[str] = []


class ReviewDecision(BaseModel):
    """The human's input. Parsed by code, never interpreted by an LLM."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "edit", "reject"]
    feedback: str = ""
    recommended_action: Action | None = None
    policy_citation: str | None = None
    decision_memo: str | None = None

    @model_validator(mode="after")
    def _has_required_content(self):
        edits = (self.recommended_action, self.policy_citation, self.decision_memo)
        if self.decision == "reject" and not self.feedback.strip():
            raise ValueError("reject needs feedback for the drafter to act on")
        if self.decision == "edit" and all(e is None for e in edits):
            raise ValueError("edit needs at least one changed field")
        if self.decision != "edit" and any(e is not None for e in edits):
            raise ValueError("changed fields are only allowed with edit")
        return self


class FinalDecision(BaseModel):
    """The issued result. `checks.finalise` is the only place that builds one."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    petition_type: PetitionType
    recommended_action: Action
    policy_citation: str
    decision_memo: str
