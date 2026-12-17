"""Specialist subgraph: draft -> (rules || substance) -> verdict -> draft or exit."""

from typing import Literal

from langgraph.graph import START, StateGraph
from langgraph.types import Command, RetryPolicy

from ..common import trace
from ..common.checks import rule_issues
from ..common.config import MAX_AUTO_REVISIONS
from ..common.policy import policy_for
from ..common.schemas import Draft, Finding, PetitionType, SubstanceVerdict
from . import prompts
from .llm import ask
from .state import SpecialistInput, SpecialistOutput, SpecialistState


def failed_issues(findings: list[Finding], revision: int) -> list[str]:
    return [i for f in findings if f.revision == revision and not f.passed for i in f.issues]


def build_specialist(petition_type: PetitionType):
    """Same topology for every category; the rules baked in are what differ."""
    policy = policy_for(petition_type)
    context = {"title": policy.title, "rules": policy.as_prompt()}

    def draft(state: SpecialistState) -> dict:
        revision = state.get("revision", 0)
        if revision > 0:
            cause, source = "critic", "policy critic"
            feedback = failed_issues(state["findings"], revision - 1)
        elif state.get("human_feedback"):
            cause, source = "human", "faculty reviewer"
            feedback = [state["human_feedback"]]
        else:
            cause, source, feedback = "initial", "", []

        result = ask(
            Draft,
            prompts.DRAFT.format(**context),
            prompts.draft_request(
                state["petition_text"],
                state.get("draft") if feedback else None,
                feedback,
                source,
            ),
            tags=["drafter", petition_type.value],
            revision=revision,
        )
        trace.emit(
            state["run_id"],
            "drafted",
            cause=cause,
            revision=revision,
            specialist=petition_type,
            draft=result.model_dump(mode="json"),
        )
        return {"draft": result, "revision": revision}

    def record(state: SpecialistState, finding: Finding) -> dict:
        trace.emit(state["run_id"], "checked", **finding.model_dump())
        return {"findings": [finding]}

    def rule_check(state: SpecialistState) -> dict:
        issues = rule_issues(petition_type, state["draft"])
        return record(
            state,
            Finding(check="rules", revision=state["revision"], passed=not issues, issues=issues),
        )

    def substance_check(state: SpecialistState) -> dict:
        verdict = ask(
            SubstanceVerdict,
            prompts.CRITIC.format(**context),
            f"<petition>\n{state['petition_text']}\n</petition>\n\n"
            f"Draft under review:\n{state['draft'].model_dump_json(indent=2)}",
            tags=["critic", petition_type.value],
            revision=state["revision"],
        )
        issues = [] if verdict.passed else [verdict.issue or verdict.reasoning]
        return record(
            state,
            Finding(
                check="substance",
                revision=state["revision"],
                passed=verdict.passed,
                issues=issues,
            ),
        )

    def verdict(state: SpecialistState) -> Command[Literal["draft", "__end__"]]:
        """Join both critic branches, then revise or hand over to the human."""
        issues = failed_issues(state["findings"], state["revision"])
        if issues and state["revision"] < MAX_AUTO_REVISIONS:
            return Command(goto="draft", update={"revision": state["revision"] + 1})
        return Command(goto="__end__")

    retry = RetryPolicy(max_attempts=2)
    builder = StateGraph(
        SpecialistState, input_schema=SpecialistInput, output_schema=SpecialistOutput
    )
    builder.add_node("draft", draft, retry_policy=retry)
    builder.add_node("rule_check", rule_check)
    builder.add_node("substance_check", substance_check, retry_policy=retry)
    builder.add_node("verdict", verdict)
    builder.add_edge(START, "draft")
    builder.add_edge("draft", "rule_check")
    builder.add_edge("draft", "substance_check")
    builder.add_edge(["rule_check", "substance_check"], "verdict")
    return builder.compile()
