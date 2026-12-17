"""Start and resume runs. Each call opens the checkpoint DB afresh, so `resume`
works from a different process, days later."""

from contextlib import contextmanager

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from ..common import schemas, trace
from ..common.config import MODEL, VAR_DIR
from ..common.results import NotPaused, RunResult
from ..common.schemas import ReviewDecision
from .graph import build_graph
from .llm import TraceCallback

# Only these types may be rebuilt from a checkpoint.
SERDE = JsonPlusSerializer(
    allowed_msgpack_modules=[
        schemas.PetitionType,
        schemas.Action,
        schemas.Draft,
        schemas.Finding,
        schemas.FinalDecision,
    ]
)


@contextmanager
def _graph():
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    with SqliteSaver.from_conn_string(str(VAR_DIR / "langgraph.db")) as saver:
        saver.serde = SERDE
        yield build_graph(saver)


def _config(run_id: str) -> dict:
    return {
        "configurable": {"thread_id": run_id},
        "callbacks": [TraceCallback(run_id)],
        "tags": ["petition-triage", "langgraph"],
        "metadata": {"model": MODEL},
        "recursion_limit": 50,
    }


def _result(graph, config, run_id: str) -> RunResult:
    snapshot = graph.get_state(config)
    values = snapshot.values
    if values.get("final"):
        return RunResult(run_id=run_id, revisions_used=values["revision"],
                         **{k: values[k] for k in ("petition_type", "draft", "final")})
    payload = snapshot.interrupts[0].value
    # Emitted here and not in the node, which runs again on resume.
    trace.emit(run_id, "paused", **payload)
    return RunResult(run_id=run_id, **payload)


def start(run_id: str, petition_text: str) -> RunResult:
    with _graph() as graph:
        config = _config(run_id)
        trace.emit(run_id, "started", engine="langgraph", model=MODEL)
        graph.invoke({"run_id": run_id, "petition_text": petition_text}, config)
        return _result(graph, config, run_id)


def resume(run_id: str, review: ReviewDecision) -> RunResult:
    with _graph() as graph:
        config = _config(run_id)
        snapshot = graph.get_state(config)
        if snapshot.interrupts:
            graph.invoke(Command(resume=review.model_dump(mode="json")), config)
        elif snapshot.next:
            # The last review was accepted but a later node crashed. Continue from
            # the failed node; that review is already in the checkpoint.
            graph.invoke(None, config)
        else:
            raise NotPaused(run_id)
        return _result(graph, config, run_id)
