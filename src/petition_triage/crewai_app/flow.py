"""The outer Flow: owns routing, the revision loop, the pause and persistence."""

import json
from typing import Literal

from . import crews  # first: it disables CrewAI telemetry before crewai loads

from crewai.flow.async_feedback import HumanFeedbackPending, PendingFeedbackContext
from crewai.flow.flow import Flow, listen, or_, router, start
from crewai.flow.human_feedback import HumanFeedbackResult, human_feedback
from crewai.flow.persistence import SQLiteFlowPersistence, persist
from pydantic import BaseModel

from ..common import trace
from ..common.checks import GuardrailError, apply_edit, finalise
from ..common.config import MAX_AUTO_REVISIONS, VAR_DIR
from ..common.schemas import Draft, FinalDecision, Finding, PetitionType, ReviewDecision

VAR_DIR.mkdir(parents=True, exist_ok=True)
PERSISTENCE = SQLiteFlowPersistence(str(VAR_DIR / "crewai.db"))

Category = Literal["exam_deferral", "credit_transfer", "late_course_drop"]


class PetitionState(BaseModel):
    id: str = ""
    petition_text: str = ""
    petition_type: PetitionType | None = None
    draft: Draft | None = None
    findings: list[Finding] = []
    revision: int = 0
    next_cause: Literal["initial", "critic", "human"] = "initial"
    human_feedback: str = ""
    review_round: int = 0
    review_error: str = ""
    final: FinalDecision | None = None

    def open_issues(self) -> list[str]:
        return [
            i
            for f in self.findings
            if f.revision == self.revision and not f.passed
            for i in f.issues
        ]


class PauseForReviewer:
    """Feedback provider that freezes the flow instead of blocking on stdin."""

    def request_feedback(self, context: PendingFeedbackContext, flow: Flow) -> str:
        raise HumanFeedbackPending(context=context)


@persist(PERSISTENCE)
class PetitionFlow(Flow[PetitionState]):
    @start()
    def classify_petition(self):
        result = crews.classify(self.state.id, self.state.petition_text)
        self.state.petition_type = result.petition_type
        trace.emit(self.state.id, "classified", **result.model_dump())

    @router(classify_petition)
    def route_category(self) -> Category:
        return self.state.petition_type.value

    @listen("exam_deferral")
    def exam_deferral_desk(self):
        self._run_specialist()

    @listen("credit_transfer")
    def credit_transfer_desk(self):
        self._run_specialist()

    @listen("late_course_drop")
    def late_course_drop_desk(self):
        self._run_specialist()

    def _run_specialist(self):
        """One crew run. The revision budget is shared with the Task Guardrail's retries."""
        s = self.state
        feedback = {
            "initial": [],
            "critic": s.open_issues(),
            "human": [s.human_feedback],
        }[s.next_cause]
        if s.next_cause == "critic":
            s.revision += 1
        else:
            s.revision, s.findings = 0, []

        notes = ""
        if feedback:
            source = "faculty reviewer" if s.next_cause == "human" else "policy critic"
            notes = (
                f"Your previous draft:\n{s.draft.model_dump_json(indent=2)}\n\n"
                f"The {source} sent it back:\n" + "\n".join(f"- {f}" for f in feedback)
                + "\n\nWrite a corrected draft that resolves every point."
            )
        result = crews.draft_and_critique(
            s.id,
            s.petition_type,
            s.petition_text,
            cause=s.next_cause,
            revision=s.revision,
            retries_left=MAX_AUTO_REVISIONS - s.revision,
            revision_notes=notes,
        )
        s.draft, s.revision = result.draft, result.revision
        s.findings = s.findings + result.findings

    @router(or_(exam_deferral_desk, credit_transfer_desk, late_course_drop_desk))
    def critic_gate(self) -> Literal[
        "exam_deferral", "credit_transfer", "late_course_drop", "needs_review"
    ]:
        if self.state.open_issues() and self.state.revision < MAX_AUTO_REVISIONS:
            self.state.next_cause = "critic"
            return self.state.petition_type.value
        return "needs_review"

    # No `emit=` here: with it, CrewAI asks an LLM which outcome the reviewer meant.
    # An approval must not depend on a model's reading of it.
    @human_feedback(message="Approve, edit or reject this draft", provider=PauseForReviewer())
    @listen(or_("needs_review", "review_again"))
    def human_review(self):
        return self.state.draft.model_dump(mode="json")

    @router(human_review)
    def route_review(self, result: HumanFeedbackResult) -> Literal[
        "exam_deferral", "credit_transfer", "late_course_drop", "decided"
    ]:
        review = ReviewDecision.model_validate(json.loads(result.feedback))
        self.state.review_round += 1
        trace.emit(
            self.state.id,
            "reviewed",
            round=self.state.review_round,
            **review.model_dump(mode="json"),
        )
        if review.decision == "reject":
            self.state.human_feedback = review.feedback
            self.state.review_error = ""
            self.state.next_cause = "human"
            return self.state.petition_type.value  # skips classify_petition
        self.state.draft = apply_edit(self.state.draft, review)
        return "decided"

    @router("decided")
    def finalize(self) -> Literal["review_again", "issued"]:
        try:
            self.state.final = finalise(self.state.petition_type, self.state.draft)
        except GuardrailError as e:
            self.state.review_error = str(e)
            trace.emit(self.state.id, "issue_blocked", issues=e.issues)
            return "review_again"
        self.state.review_error = ""
        trace.emit(self.state.id, "issued", **self.state.final.model_dump())
        return "issued"
