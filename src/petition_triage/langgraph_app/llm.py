"""Ollama access with tagged, traced, schema-constrained calls."""

import json
import time
from typing import TypeVar

from langchain_core.callbacks import BaseCallbackHandler
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from ..common import trace
from ..common.config import MODEL, OLLAMA_URL

T = TypeVar("T", bound=BaseModel)


class TraceCallback(BaseCallbackHandler):
    """Writes one `llm_call` event per model call, with tags, latency and tokens."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self._started: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, metadata=None, **kw):
        self._started[run_id] = (time.perf_counter(), tags or [], metadata or {})

    def _finish(self, run_id, **data):
        start, tags, meta = self._started.pop(run_id)
        trace.emit(
            self.run_id,
            "llm_call",
            tags=[t for t in tags if not t.startswith("seq:")],
            node=meta.get("langgraph_node"),
            step=meta.get("langgraph_step"),
            revision=meta.get("revision"),
            seconds=round(time.perf_counter() - start, 2),
            **data,
        )

    def on_llm_end(self, response, *, run_id, **kw):
        usage = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
        self._finish(run_id, tokens=usage.get("total_tokens"))

    def on_llm_error(self, error, *, run_id, **kw):
        self._finish(run_id, error=str(error))


def ask(schema: type[T], system: str, user: str, *, tags: list[str], **metadata) -> T:
    """Ask for `schema`, and show it to the model as well as enforcing it.

    Ollama's schema mode only restricts which tokens can come out. The model never sees
    the field descriptions unless the prompt contains them.
    """
    system += "\n\nReply with JSON matching this schema:\n" + json.dumps(schema.model_json_schema())
    llm = ChatOllama(model=MODEL, base_url=OLLAMA_URL, temperature=0, num_predict=600)
    structured = llm.with_structured_output(schema, method="json_schema")
    return structured.invoke(
        [("system", system), ("human", user)],
        config={"tags": tags, "metadata": metadata},
    )
