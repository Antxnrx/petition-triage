"""Command line: submit a petition, then review it from a separate process."""

import argparse
import json
import sys
import uuid
from pathlib import Path

from pydantic import ValidationError

from .common import trace
from .common.results import NotPaused, RunResult
from .common.schemas import Action, ReviewDecision

ENGINES = {"langgraph": "lg", "crewai": "cr"}


def _runner(engine: str):
    # Imported on demand: each framework is slow to load.
    if engine == "langgraph":
        from .langgraph_app import runner
    else:
        from .crewai_app import runner
    return runner


def _engine_of(run_id: str) -> str:
    for engine, prefix in ENGINES.items():
        if run_id.startswith(prefix + "-"):
            return engine
    sys.exit(f"Unknown run id: {run_id}")


def _show(r: RunResult) -> None:
    if r.final:
        print(f"\nISSUED  {r.run_id}\n{r.final.model_dump_json(indent=2)}")
        return
    print(f"\nPAUSED FOR REVIEW  {r.run_id}")
    print(f"  category   {r.petition_type}")
    print(f"  action     {r.draft.recommended_action}")
    print(f"  citation   {r.draft.policy_citation}")
    print(f"  revisions  {r.revisions_used} automated")
    print(f"  memo       {r.draft.decision_memo}")
    for issue in r.unresolved:
        print(f"  UNRESOLVED {issue}")
    if r.review_error:
        print(f"  NOT ISSUED {r.review_error}")
    print(f"\n  petition review {r.run_id} approve")
    print(f"  petition review {r.run_id} edit --memo '...' [--action ...] [--citation ...]")
    print(f"  petition review {r.run_id} reject --feedback '...'")


def main() -> None:
    parser = argparse.ArgumentParser(prog="petition")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("submit", help="triage and draft, then pause for a reviewer")
    p.add_argument("file", type=Path)
    p.add_argument("--engine", choices=ENGINES, default="langgraph")

    p = sub.add_parser("review", help="resume a paused petition")
    p.add_argument("run_id")
    p.add_argument("decision", choices=["approve", "edit", "reject"])
    p.add_argument("--feedback", default="")
    p.add_argument("--action", choices=list(Action))
    p.add_argument("--citation")
    p.add_argument("--memo")

    p = sub.add_parser("trace", help="print a run's events and verify them")
    p.add_argument("run_id")

    args = parser.parse_args()

    if args.cmd == "submit":
        run_id = f"{ENGINES[args.engine]}-{uuid.uuid4().hex[:8]}"
        _show(_runner(args.engine).start(run_id, args.file.read_text().strip()))

    elif args.cmd == "review":
        try:
            review = ReviewDecision(
                decision=args.decision,
                feedback=args.feedback,
                recommended_action=args.action,
                policy_citation=args.citation,
                decision_memo=args.memo,
            )
        except ValidationError as e:
            sys.exit(e.errors()[0]["msg"])
        try:
            _show(_runner(_engine_of(args.run_id)).resume(args.run_id, review))
        except NotPaused:
            sys.exit(f"{args.run_id} is not waiting for a review")

    else:
        if not trace.trace_path(args.run_id).exists():
            sys.exit(f"No trace for {args.run_id}")
        events = trace.read(args.run_id)
        t0 = events[0]["ts"]
        for e in events:
            data = {k: v for k, v in e.items() if k not in ("ts", "event")}
            print(f"{e['ts'] - t0:8.2f}s  {e['event']:<20} {json.dumps(data)[:160]}")
        problems = trace.verify(events)
        print("\nTRACE OK" if not problems else "\nTRACE FAILED\n- " + "\n- ".join(problems))
        sys.exit(bool(problems))


if __name__ == "__main__":
    main()
