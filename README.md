# Petition Triage

Triages student petitions (exam deferral, credit transfer, late course drop), drafts a decision
from the matching rulebook, checks it, and waits for a faculty reviewer before issuing anything.
The same workflow is built twice, in LangGraph and in CrewAI, on a local Ollama model.

| Deliverable | Where |
| --- | --- |
| 1. Architecture and diagrams | [docs/architecture.md](docs/architecture.md) |
| 2. LangGraph implementation | [src/petition_triage/langgraph_app](src/petition_triage/langgraph_app) |
| 3. CrewAI variant | [src/petition_triage/crewai_app](src/petition_triage/crewai_app) |
| 4. Comparative defense | [docs/defense.md](docs/defense.md) |
| Failure tracing | [docs/failure-traces.md](docs/failure-traces.md) |

## Setup

Needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv sync
ollama pull granite4:3b
```

To use another model, set `PETITION_MODEL`. For example, `export PETITION_MODEL=lfm3`, which
needs an Ollama release newer than 0.34.2.

## Use

```bash
# Triage and draft. Stops at PAUSED FOR REVIEW and prints a run id.
uv run petition submit data/petitions/exam_deferral_approve.txt --engine langgraph
uv run petition submit data/petitions/exam_deferral_approve.txt --engine crewai

# Review, from any terminal, at any later time. Pick one.
uv run petition review <run-id> approve
uv run petition review <run-id> edit --memo "..." --citation ED-1 --action APPROVE
uv run petition review <run-id> reject --feedback "Mention the discharge date"

# Print what happened and check it against the required behaviour.
uv run petition trace <run-id>
```

## Test

```bash
uv run pytest
```

The tests run offline. They use the real LangGraph and CrewAI engines with scripted model
replies, and every behaviour test runs on both.

To score the drafts on the real model against 12 labelled petitions (about 3 minutes per engine on
an M4):

```bash
uv run python scripts/evaluate.py langgraph
uv run python scripts/evaluate.py crewai
```

With `granite4:3b`, both engines route 12/12 correctly and draft the right action for 9/12. Expect
wrong drafts: the reviewer is there to catch them.

## Layout

```
data/policies.json     the rules, and the actions each rule supports
data/petitions/        sample petitions
data/eval.json         labelled petitions for scoring
src/petition_triage/
  common/              schemas, deterministic checks, tracing (shared by both engines)
  langgraph_app/       state, specialist subgraph, parent graph, SQLite checkpointer
  crewai_app/          Flow, crews, config/agents.yaml, config/tasks.yaml
  cli.py
scripts/make_diagrams.py   regenerates docs/diagrams
var/                   checkpoints and traces (not in git: they contain petition text)
```
