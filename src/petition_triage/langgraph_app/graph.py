"""Parent graph: classify -> specialist subgraph -> human review -> finalize."""

from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt

from ..common import trace
from ..common.checks import GuardrailError, apply_edit, finalise
from ..common.schemas import Classification, PetitionType, ReviewDecision
from . import prompts
from .llm import ask
from .specialist import build_specialist, failed_issues
from .state import TriageState

# LangGraph reads these flat Literals to learn a node's outgoing edges. A union of
# Literals is silently ignored, which drops the edges from the compiled graph.
Specialist = Literal["exam_deferral", "credit_transfer", "late_course_drop"]
AfterReview = Literal["finalize", "exam_deferral", "credit_transfer", "late_course_drop"]


def classify(state: TriageState) -> Command[Specialist]:
    result = ask(
        Classification,
        prompts.CLASSIFY,
        f"<petition>\n{state['petition_text']}\n</petition>",
        tags=["classifier"],
    )
    trace.emit(state["run_id"], "classified", **result.model_dump())
    return Command(goto=result.petition_type.value, update={"petition_type": result.petition_type})


def human_review(state: TriageState) -> Command[AfterReview]:
    """Freeze until a person decides.

    LangGraph re-runs this node from its first line on resume, so nothing above
    `interrupt` may call an LLM or write anything.
    """
    raw = interrupt(
        {
            "petition_type": state["petition_type"],
            "draft": state["draft"].model_dump(mode="json"),
            "unresolved": _latest_issues(state),
            "revisions_used": state["revision"],
            "review_error": state.get("review_error", ""),
        }
    )
    review = ReviewDecision.model_validate(raw)
    review_round = state.get("review_round", 0) + 1
    trace.emit(state["run_id"], "reviewed", round=review_round, **review.model_dump(mode="json"))

    if review.decision == "reject":
        return Command(
            goto=state["petition_type"].value,  # back to the specialist, not to classify
            update={
                "human_feedback": review.feedback,
                "review_round": review_round,
                "review_error": "",
            },
        )
    return Command(
        goto="finalize",
        update={"draft": apply_edit(state["draft"], review), "review_round": review_round},
    )


def _latest_issues(state: TriageState) -> list[str]:
    # Findings accumulate over rounds, and each draft adds exactly two.
    return failed_issues(state["findings"][-2:], state["revision"])


def finalize(state: TriageState) -> Command[Literal["human_review", "__end__"]]:
    try:
        final = finalise(state["petition_type"], state["draft"])
    except GuardrailError as e:
        trace.emit(state["run_id"], "issue_blocked", issues=e.issues)
        return Command(goto="human_review", update={"review_error": str(e)})
    trace.emit(state["run_id"], "issued", **final.model_dump())
    return Command(goto=END, update={"final": final, "review_error": ""})


def build_graph(checkpointer=None):
    builder = StateGraph(TriageState)
    builder.add_node("classify", classify, retry_policy=RetryPolicy(max_attempts=2))
    for petition_type in PetitionType:
        builder.add_node(petition_type.value, build_specialist(petition_type))
        builder.add_edge(petition_type.value, "human_review")
    builder.add_node("human_review", human_review)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "classify")
    return builder.compile(checkpointer=checkpointer, name="petition_triage")
