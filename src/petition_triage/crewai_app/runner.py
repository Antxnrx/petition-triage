"""Start and resume CrewAI runs. Same interface as the LangGraph runner."""

from ..common import trace
from ..common.config import MODEL
from ..common.results import NotPaused, RunResult
from ..common.schemas import ReviewDecision
from .flow import PERSISTENCE, PetitionFlow


def _result(flow: PetitionFlow) -> RunResult:
    s = flow.state
    result = RunResult(
        run_id=s.id,
        petition_type=s.petition_type,
        draft=s.draft,
        unresolved=s.open_issues(),
        revisions_used=s.revision,
        review_error=s.review_error,
        final=s.final,
    )
    if not result.final:
        trace.emit(s.id, "paused", **result.model_dump(mode="json", exclude={"run_id", "final"}))
    return result


def start(run_id: str, petition_text: str) -> RunResult:
    trace.emit(run_id, "started", engine="crewai", model=MODEL)
    flow = PetitionFlow(persistence=PERSISTENCE, suppress_flow_events=True)
    flow.kickoff(inputs={"id": run_id, "petition_text": petition_text})
    return _result(flow)


def resume(run_id: str, review: ReviewDecision) -> RunResult:
    pending = PERSISTENCE.load_pending_feedback(run_id)
    if pending is None:
        raise NotPaused(run_id)
    state, context = pending
    flow = PetitionFlow.from_pending(run_id, PERSISTENCE, suppress_flow_events=True)
    try:
        flow.resume(review.model_dump_json())
    except Exception:
        # CrewAI clears the pending record before it runs the next step, so a crash
        # there would strand the petition. Put the record back and allow a retry.
        PERSISTENCE.save_pending_feedback(run_id, context, state)
        trace.emit(run_id, "paused", restored_after_error=True)
        raise
    return _result(flow)
