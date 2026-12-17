"""Local structured telemetry: one JSONL file per run, plus a verifier.

Both engines emit the same event names, so `verify` can hold them to one contract.
"""

import json
import time
from pathlib import Path

from .config import MAX_AUTO_REVISIONS, VAR_DIR


def trace_path(run_id: str) -> Path:
    return VAR_DIR / "traces" / f"{run_id}.jsonl"


def emit(run_id: str, event: str, **data) -> None:
    path = trace_path(run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"ts": round(time.time(), 3), "event": event, **data}) + "\n")


def read(run_id: str) -> list[dict]:
    return [json.loads(line) for line in trace_path(run_id).read_text().splitlines()]


def verify(events: list[dict]) -> list[str]:
    """Check the required behaviour against what actually ran. Empty means it holds."""
    problems = []
    names = [e["event"] for e in events]

    if names.count("classified") != 1:
        problems.append(f"expected exactly 1 classification, saw {names.count('classified')}")

    auto = 0
    for e in events:
        if e["event"] == "drafted":
            auto = auto + 1 if e["cause"] == "critic" else 0
            if auto > MAX_AUTO_REVISIONS:
                problems.append(f"{auto} automated revisions in one round")

    paused = reviewed = False
    for name in names:
        if name == "paused":
            paused, reviewed = True, False
        elif name == "reviewed":
            if not paused:
                problems.append("human review recorded without a pause")
            reviewed, paused = True, False
        elif name == "issued" and not reviewed:
            problems.append("decision issued without a preceding human review")
    if names.count("issued") > 1:
        problems.append("decision issued more than once")
    return problems
