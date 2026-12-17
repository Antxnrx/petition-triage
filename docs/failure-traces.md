# Failure Tracing

Failures found while building this, how each was traced, and the line that fixes it.

## 1. A weak model never produces a valid draft

Run on `llama3.2:1b` (before fix 6 below), LangGraph, `exam_deferral_approve.txt`. Shortened from
`petition trace lg-a0f4949c`:

```
 2.56s  classified   exam_deferral
 5.86s  checked      rules      revision 0  FAILED  policy_citation 'ED-1 [action: APPROVE] Approve when...'
 7.60s  checked      substance  revision 0  passed
10.17s  checked      rules      revision 1  FAILED
13.14s  checked      substance  revision 1  passed
16.06s  checked      rules      revision 2  FAILED
17.57s  checked      substance  revision 2  passed
17.58s  paused       unresolved issue shown to the reviewer
```

**Reading it:** the model copied the whole rule line into the citation field. The LLM critic
passed it every time, and the Python check failed it every time. After two revisions `verdict` stopped the
loop and escalated. The reviewer then tried three things:

```
126.08s  reviewed       approve
126.08s  issue_blocked  the same citation issue
126.79s  reviewed       reject, with feedback
         (drafted again, and no second "classified" event)
143.86s  reviewed       edit
143.86s  issued         APPROVE under ED-1
```

Each command ran in a separate process, so the state came from SQLite and not from memory.

## 2. The same failure in CrewAI looks different

```
 7.50s  checked              rules  revision 0  FAILED  ED-4 supports REQUEST_INFO, not DENY
10.90s  checked              rules  revision 1  FAILED
14.66s  checked              rules  revision 2  FAILED
14.66s  guardrail_exhausted
14.67s  paused
```

There are no `substance` lines. The Task Guardrail blocked the draft before the critic task
could start. `guardrail_exhausted` marks where CrewAI raised and `crews.py` recovered the draft.

## 3. Missing edges after `human_review`

**Symptom:** the generated diagram had no edge from `human_review` to `finalize` or to any specialist.
**Cause:** the return type was `Command[Literal["finalize"] | Specialist]`. LangGraph reads edges
from a flat `Literal` and silently ignores a union of them.
**Fix:** the flat `AfterReview` literal in `graph.py`.
**Lesson:** compare the generated diagram with the intended one. No error was raised.

## 4. Petition text expanded as a template

**Symptom:** `test_braces_in_a_petition_are_plain_text` passed on LangGraph and failed on CrewAI.
**Cause:** `crew.kickoff(inputs=...)` replaces placeholders one at a time, so `{rules}` typed by a
student was replaced by the real rulebook.
**Fix:** `_task_config` in `crews.py` fills the template in a single pass.

## 5. The model goes down during a redraft

`test_crash_during_redraft_can_be_retried` makes the model fail right after a reject.
LangGraph keeps the accepted review in its checkpoint and continues from the `draft` node.
CrewAI has already cleared the pending review, so `crewai_app/runner.py` writes it back and the reviewer
submits again.

## 6. Right control flow, wrong decisions

**Symptom:** every scripted test passed, but on `granite4:3b` LangGraph approved a transfer with a
C+ grade. On the 12 labelled petitions it got 5 actions right, and CrewAI got 9 with the same
model and rules.
**Cause:** Ollama's schema mode restricts which tokens can come out, but the model is never shown the
field descriptions. CrewAI writes the schema into the prompt. Our LangGraph call did not.
**Fix:** `ask` in `langgraph_app/llm.py` adds the schema to the prompt. With only that change,
LangGraph went from 5 to 9 of 12.
**Lesson:** scripted tests prove the orchestration. Only a labelled run on the real model says
anything about the decisions.

## Where to look

| Symptom | Event to find | Code |
| --- | --- | --- |
| Wrong specialist | `classified`, with the model's reason | `classify` |
| Too many redrafts | `drafted`, by `cause` and `revision` | `verdict` / `critic_gate` |
| Approved but not issued | `issue_blocked`, with the issues | `checks.finalise` |
| Slow run | `llm_call` (LangGraph) or `crew_run` (CrewAI), by `seconds` | `llm.py` / `crews.py` |

`petition trace <run-id>` also checks each run: classified exactly once, at most two automated
revisions per round, and nothing issued without a pause and a human review.
