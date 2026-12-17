"""Explicit state schemas and reducers.

Keys without a reducer are last-write-wins. `findings` is written by two parallel
critic branches in the same superstep, so it needs one: without `operator.add`
LangGraph raises InvalidUpdateError.
"""

import operator
from typing import Annotated, TypedDict

from ..common.schemas import Draft, Finding, FinalDecision, PetitionType


class TriageState(TypedDict, total=False):
    """Parent graph."""

    run_id: str
    petition_text: str
    petition_type: PetitionType
    draft: Draft
    findings: Annotated[list[Finding], operator.add]
    revision: int
    human_feedback: str
    review_round: int
    review_error: str
    final: FinalDecision


class SpecialistInput(TypedDict, total=False):
    """What enters a specialist subgraph.

    `findings` and `revision` are left out on purpose. They start fresh each round,
    so a human reject gets a new revision budget, and the parent's reducer does not
    append findings it already holds.
    """

    run_id: str
    petition_text: str
    draft: Draft
    human_feedback: str


class SpecialistState(SpecialistInput, total=False):
    findings: Annotated[list[Finding], operator.add]
    revision: int


class SpecialistOutput(TypedDict, total=False):
    draft: Draft
    findings: list[Finding]
    revision: int
