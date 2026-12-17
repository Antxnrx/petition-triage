"""The Crews inside the Flow. Agents and tasks come from YAML; only wiring is here."""

import os
import re

# Petitions are personal data, so keep CrewAI's telemetry off. Set before the import.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from crewai import LLM, Agent, Crew, Process, Task
from crewai.tasks.task_output import TaskOutput
from pydantic import ValidationError

from ..common import trace
from ..common.checks import rule_issues
from ..common.config import MODEL, OLLAMA_URL
from ..common.policy import policy_for
from ..common.schemas import Classification, Draft, Finding, PetitionType, SubstanceVerdict

CONFIG = Path(__file__).parent / "config"
AGENTS = yaml.safe_load((CONFIG / "agents.yaml").read_text())
TASKS = yaml.safe_load((CONFIG / "tasks.yaml").read_text())


def _agent(name: str) -> Agent:
    llm = LLM(model=f"ollama/{MODEL}", base_url=OLLAMA_URL, temperature=0, max_tokens=600)
    return Agent(config=AGENTS[name], llm=llm, allow_delegation=False, verbose=False)


def _task_config(name: str, **values: str) -> dict:
    """Fill a YAML task's placeholders in a single pass.

    `crew.kickoff(inputs=...)` substitutes one key after another, so a petition that
    contains the text "{rules}" would have the rulebook expanded inside it.
    """
    config = dict(TASKS[name])
    config["description"] = re.sub(
        r"\{(\w+)\}", lambda m: values[m.group(1)], config["description"]
    )
    return config


def _kickoff(run_id: str, name: str, crew: Crew):
    start = time.perf_counter()
    result = crew.kickoff()
    trace.emit(
        run_id,
        "crew_run",
        crew=name,
        tags=["petition-triage", "crewai", name],
        seconds=round(time.perf_counter() - start, 2),
        tokens=result.token_usage.total_tokens,
    )
    return result


def classify(run_id: str, petition: str) -> Classification:
    agent = _agent("triage_officer")
    task = Task(
        name="classify_petition",
        config=_task_config("classify_petition", petition=petition),
        agent=agent,
        output_pydantic=Classification,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    return _kickoff(run_id, "triage", crew).pydantic


@dataclass
class DraftingRound:
    """What one specialist crew run produced, including guardrail retries."""

    draft: Draft | None = None
    findings: list[Finding] = field(default_factory=list)
    revision: int = 0


def draft_and_critique(
    run_id: str,
    petition_type: PetitionType,
    petition: str,
    *,
    cause: str,
    revision: int,
    retries_left: int,
    revision_notes: str = "",
) -> DraftingRound:
    policy = policy_for(petition_type)
    out = DraftingRound(revision=revision)
    attempts = 0

    def policy_guardrail(output: TaskOutput) -> tuple[bool, Any]:
        """Deterministic Task Guardrail. CrewAI re-runs the task when it returns False."""
        nonlocal attempts
        out.revision = revision + attempts
        attempt_cause = cause if attempts == 0 else "critic"
        attempts += 1
        try:
            draft = output.pydantic or Draft.model_validate_json(output.raw)
            issues = rule_issues(petition_type, draft)
        except ValidationError as e:
            draft, issues = None, [f"Output is not valid draft JSON: {e.errors()[0]['msg']}"]
        out.draft = draft or out.draft
        trace.emit(
            run_id,
            "drafted",
            cause=attempt_cause,
            revision=out.revision,
            specialist=petition_type,
            draft=draft and draft.model_dump(mode="json"),
        )
        finding = Finding(
            check="rules", revision=out.revision, passed=not issues, issues=issues
        )
        out.findings.append(finding)
        trace.emit(run_id, "checked", **finding.model_dump())
        return (False, " ".join(issues)) if issues else (True, draft.model_dump_json())

    specialist, critic = _agent(f"{petition_type.value}_specialist"), _agent("policy_critic")
    draft_task = Task(
        name="draft_decision",
        config=_task_config(
            "draft_decision",
            petition=petition,
            rules=policy.as_prompt(),
            revision_notes=revision_notes,
        ),
        agent=specialist,
        output_pydantic=Draft,
        guardrail=policy_guardrail,
        guardrail_max_retries=retries_left,
    )
    critique_task = Task(
        name="critique_decision",
        config=_task_config("critique_decision", petition=petition, rules=policy.as_prompt()),
        agent=critic,
        context=[draft_task],
        output_pydantic=SubstanceVerdict,
    )
    crew = Crew(
        agents=[specialist, critic],
        tasks=[draft_task, critique_task],
        process=Process.sequential,
        verbose=False,
    )
    try:
        verdict: SubstanceVerdict = _kickoff(run_id, "specialist", crew).pydantic
    except Exception:
        # An exhausted guardrail raises a bare Exception and the crew's output is lost.
        # The closure kept the last draft, so a person can still see it. Any other
        # error (Ollama down, for example) is re-raised.
        exhausted = attempts > retries_left and out.findings and not out.findings[-1].passed
        if not exhausted or out.draft is None:
            raise
        trace.emit(run_id, "guardrail_exhausted", revision=out.revision)
        return out

    finding = Finding(
        check="substance",
        revision=out.revision,
        passed=verdict.passed,
        issues=[] if verdict.passed else [verdict.issue or verdict.reasoning],
    )
    out.findings.append(finding)
    trace.emit(run_id, "checked", **finding.model_dump())
    return out
