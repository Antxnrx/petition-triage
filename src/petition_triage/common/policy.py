"""Loads the rulebook. A specialist only ever sees its own category."""

import json
from functools import lru_cache

from pydantic import BaseModel

from .config import POLICY_FILE
from .schemas import Action, PetitionType


class Rule(BaseModel):
    id: str
    actions: list[Action]
    text: str


class Policy(BaseModel):
    title: str
    rules: list[Rule]

    def rule(self, rule_id: str) -> Rule | None:
        return next((r for r in self.rules if r.id == rule_id), None)

    def as_prompt(self) -> str:
        return "\n".join(
            f"{r.id} [action: {'/'.join(r.actions)}] {r.text}" for r in self.rules
        )


@lru_cache
def _all_policies() -> dict[PetitionType, Policy]:
    raw = json.loads(POLICY_FILE.read_text())
    return {PetitionType(k): Policy.model_validate(v) for k, v in raw.items()}


def policy_for(petition_type: PetitionType | str) -> Policy:
    return _all_policies()[PetitionType(petition_type)]
