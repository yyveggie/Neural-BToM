from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Dict, Optional

from core.action_space import locate_value_token
from core.llm import LLMError, llm_tags, user_message
from core.prompts import load_template

logger = logging.getLogger("neural_btom.system1")


@dataclass
class System1Result:
    prior: Dict[str, float]
    predicted_action: str
    verbalized: Optional[Dict[str, float]]
    reasoning: str
    source: str

    def to_dict(self):
        return asdict(self)


def parse_verbalized(obj, domain):
    raw = obj.get("action_distribution")
    if not isinstance(raw, dict):
        return None
    dist = {label: 0.0 for label in domain.action_space.labels}
    for key, value in raw.items():
        label = domain.action_space.parse(key)
        try:
            p = float(value)
        except (TypeError, ValueError):
            return None
        if label is None or p < 0:
            return None
        dist[label] += p
    total = sum(dist.values())
    if total <= 0:
        return None
    return {label: p / total for label, p in dist.items()}


class System1:
    def __init__(self, llm, domain, *, temperature=1.0, prior_source="logprobs", attempts=3):
        if prior_source not in ("logprobs", "verbalized"):
            raise ValueError("prior_source must be 'logprobs' or 'verbalized'")
        self.llm = llm
        self.domain = domain
        self.temperature = temperature
        self.prior_source = prior_source
        self.attempts = attempts
        self.template = load_template("system1_fast_inference")

    def render(self, environment):
        values = dict(self.domain.prompt_values())
        values["RAW_INPUT_DATA"] = environment
        values["ACTION_DISTRIBUTION_SCHEMA"] = "{" + ", ".join(
            '"%s": 0.0' % key for key in self.domain.action_space.keys) + "}"
        return self.template.render(values)

    def infer(self, environment, seed=None):
        with llm_tags(component="system1"):
            return self._infer(environment, seed)

    def _infer(self, environment, seed):
        messages = user_message(self.render(environment))
        space = self.domain.action_space

        def validate(obj):
            if space.parse(obj.get("predicted_action")) is None:
                return "predicted_action %r is not an action candidate" % obj.get("predicted_action")
            if self.prior_source == "verbalized" and parse_verbalized(obj, self.domain) is None:
                return "action_distribution is missing or invalid"
            return None

        problems = []
        for attempt in range(self.attempts):
            attempt_seed = None if seed is None else seed + 104729 * attempt
            obj, response = self.llm.chat_json(messages, validate=validate, attempts=self.attempts,
                                               seed=attempt_seed, temperature=self.temperature,
                                               logprobs=self.prior_source == "logprobs")
            verbalized = parse_verbalized(obj, self.domain)
            if self.prior_source == "verbalized":
                prior = verbalized
            else:
                index = locate_value_token(response.tokens, "predicted_action")
                prior = None if index is None else space.distribution_from_top(response.tokens[index].top)
            if prior is not None:
                return System1Result(prior=prior, predicted_action=space.parse(obj["predicted_action"]),
                                     verbalized=verbalized, reasoning=str(obj.get("reasoning", "")),
                                     source=self.prior_source)
            problems.append("no action candidate among the top-K tokens at the action position")
            self.llm.record_rejection(response, problems[-1])
            logger.warning("System 1: %s (attempt %d/%d)", problems[-1], attempt + 1, self.attempts)
        raise LLMError("System 1 prior unavailable: %s" % "; ".join(problems))
