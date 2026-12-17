"""Score the drafts a person would see, against labelled petitions. Needs Ollama.

Usage: python scripts/evaluate.py langgraph|crewai
"""

import json
import sys
import time
import uuid
from importlib import import_module
from pathlib import Path

DATA = Path(__file__).parents[1] / "data"
engine = sys.argv[1]
runner = import_module(f"petition_triage.{engine}_app.runner")
prefix = {"langgraph": "lg", "crewai": "cr"}[engine]

cases = json.loads((DATA / "eval.json").read_text())
routed = correct = flagged = 0
start = time.time()
for case in cases:
    text = case.get("text") or (DATA / "petitions" / case["file"]).read_text().strip()
    r = runner.start(f"{prefix}-{uuid.uuid4().hex[:8]}", text)
    right = r.draft.recommended_action == case["action"]
    routed += r.petition_type == case["type"]
    correct += right
    flagged += bool(r.unresolved) and not right
    print(
        f"RESULT {case['id']:<17} want {case['action']:<13} got {r.draft.recommended_action:<13}"
        f"{r.draft.policy_citation[:6]:<7} {'ok ' if right else 'BAD'} "
        f"revisions={r.revisions_used} unresolved={len(r.unresolved)} {r.run_id}"
    )
n = len(cases)
print(
    f"RESULT {engine}: routed {routed}/{n}, action correct {correct}/{n}, "
    f"wrong but flagged to the reviewer {flagged}/{n - correct}, {time.time() - start:.0f}s"
)
