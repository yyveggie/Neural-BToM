from __future__ import annotations

import json
import os
import string
from dataclasses import dataclass
from typing import Optional

from core.action_space import ActionCandidate, ActionSpace

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass(frozen=True)
class DomainSpec:
    name: str
    expert_role: str
    environment_name: str
    action_space_name: str
    agent: str
    action_space: ActionSpace
    positive_label: Optional[str] = None

    def prompt_values(self):
        return {
            "DOMAIN_EXPERT_ROLE": self.expert_role,
            "ENVIRONMENTAL_STATE": self.environment_name,
            "ACTION_SPACE": self.action_space_name,
            "AGENT": self.agent,
            "LIST_OF_POSSIBLE_ACTIONS": self.action_space.listing(),
            "ACTION_OPTIONS": self.action_space.options(),
        }


def finance_domain():
    return DomainSpec(
        name="finance",
        expert_role="financial market analyst",
        environment_name="market state (daily prices, volumes and social-media posts over the past trading days)",
        action_space_name="next-trading-day price movement",
        agent="the aggregate market participant trading this stock",
        action_space=ActionSpace([
            ActionCandidate("UP", "UP", "the closing price rises on the next trading day"),
            ActionCandidate("DOWN", "DOWN", "the closing price falls on the next trading day"),
        ]),
        positive_label="UP",
    )


def psychiatry_domain(categories_file=None):
    path = categories_file or os.path.join(PROJECT_ROOT, "data", "icd10_categories.json")
    with open(path, "r", encoding="utf-8") as f:
        spec = json.load(f)
    categories = spec["categories"]
    if len(categories) > len(string.ascii_uppercase):
        raise ValueError("too many categories for single-letter option keys")
    candidates = [ActionCandidate(letter, c["code"], c["name"])
                  for letter, c in zip(string.ascii_uppercase, categories)]
    return DomainSpec(
        name="psychiatry",
        expert_role="board-certified psychiatrist",
        environment_name="patient record (complaint, history, examination and collateral information available at admission)",
        action_space_name="principal discharge diagnosis (ICD-10 category)",
        agent="the patient",
        action_space=ActionSpace(candidates),
        positive_label=None,
    )


def get_domain(name, **kwargs):
    if name == "finance":
        return finance_domain()
    if name == "psychiatry":
        return psychiatry_domain(kwargs.get("categories_file"))
    raise ValueError("unknown domain: %s" % name)
