"""Runs the real engines with scripted model replies, so parity is testable offline."""

import os
import tempfile

# Must be set before the package reads its config.
os.environ["PETITION_VAR_DIR"] = tempfile.mkdtemp(prefix="petition-tests-")

import uuid
from dataclasses import dataclass, field
from importlib import import_module

import pytest

from petition_triage.common import trace
from petition_triage.common.schemas import Classification, Draft, SubstanceVerdict

GOOD_MEMO = (
    "Dear Student, your request to defer the examination is approved under rule ED-1 "
    "because you were in hospital on the exam date and attached the discharge summary."
)


def draft(citation="ED-1", action="APPROVE", memo=GOOD_MEMO) -> Draft:
    return Draft(
        key_facts="In hospital on the exam date",
        policy_citation=citation,
        recommended_action=action,
        decision_memo=memo,
    )


PASS = SubstanceVerdict(reasoning="Rule fits", passed=True, issue="")
FAIL = SubstanceVerdict(reasoning="Rule does not fit", passed=False, issue="Evidence is not cited")


@dataclass
class Script:
    """Scripted replies. The last one repeats, and an exception is raised."""

    category: str = "exam_deferral"
    drafts: list = field(default_factory=lambda: [draft()])
    verdicts: list = field(default_factory=lambda: [PASS])
    calls: list = field(default_factory=list)
    draft_prompts: list = field(default_factory=list)

    def reply(self, kind: str, prompt: str):
        n = self.calls.count(kind)
        self.calls.append(kind)
        if kind == "classify":
            return Classification(petition_type=self.category, reason="scripted")
        if kind == "draft":
            self.draft_prompts.append(prompt)
        queue = self.drafts if kind == "draft" else self.verdicts
        item = queue[min(n, len(queue) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


class Engine:
    def __init__(self, name: str, script: Script):
        self.name, self.script = name, script
        self.runner = import_module(f"petition_triage.{name}_app.runner")
        self.run_id = f"{name}-{uuid.uuid4().hex[:8]}"

    def start(self, text="I was in hospital on the exam date. Discharge summary attached."):
        return self.runner.start(self.run_id, text)

    def review(self, **kw):
        from petition_triage.common.schemas import ReviewDecision

        return self.runner.resume(self.run_id, ReviewDecision(**kw))

    @property
    def events(self):
        return trace.read(self.run_id)


def _script_langgraph(monkeypatch, script):
    from petition_triage.langgraph_app import graph, specialist

    kinds = {Classification: "classify", Draft: "draft", SubstanceVerdict: "critic"}

    def ask(schema, system, user, **kw):
        return script.reply(kinds[schema], user)

    monkeypatch.setattr(graph, "ask", ask)
    monkeypatch.setattr(specialist, "ask", ask)


def _script_crewai(monkeypatch, script):
    from petition_triage.crewai_app import crews
    from crewai import BaseLLM

    class ScriptedLLM(BaseLLM):
        def call(self, messages, *args, **kw):
            text = messages if isinstance(messages, str) else "\n".join(
                str(m["content"]) for m in messages
            )
            if "Choose the one category" in text:
                kind = "classify"
            elif "Review the draft decision" in text:
                kind = "critic"
            else:
                kind = "draft"
            return script.reply(kind, text).model_dump_json()

    monkeypatch.setattr(crews, "LLM", lambda **kw: ScriptedLLM(model="scripted"))


@pytest.fixture(params=["langgraph", "crewai"])
def engine(request, monkeypatch):
    def make(**kw) -> Engine:
        script = Script(**kw)
        {"langgraph": _script_langgraph, "crewai": _script_crewai}[request.param](
            monkeypatch, script
        )
        return Engine(request.param, script)

    return make
