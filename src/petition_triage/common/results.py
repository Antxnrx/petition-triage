"""What either engine hands back to the CLI."""

from pydantic import BaseModel

from .schemas import Draft, FinalDecision, PetitionType


class RunResult(BaseModel):
    """Either paused for a person, or finished with a final decision."""

    run_id: str
    petition_type: PetitionType
    draft: Draft
    unresolved: list[str] = []
    revisions_used: int = 0
    review_error: str = ""
    final: FinalDecision | None = None


class NotPaused(RuntimeError):
    """The run does not exist, or is not waiting for a review."""
