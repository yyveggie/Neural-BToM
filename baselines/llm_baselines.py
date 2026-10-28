from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from core.action_space import locate_value_token
from core.llm import LLMError, derive_seed, user_message
from core.prompts import load_template
from core.types import Prediction, Predictor

logger = logging.getLogger("neural_btom.baselines")

JSON_ATTEMPTS = 3


def baseline_settings(config, name, defaults):
    section = (config or {}).get("baselines", {}) or {}
    settings = dict(defaults)
    if "temperature" in section:
        settings["temperature"] = section["temperature"]
    specific = section.get(name)
    if isinstance(specific, dict):
        settings.update(specific)
    return settings


def render_prompt(template, domain, **values):
    merged: Dict[str, Any] = dict(domain.prompt_values())
    merged.update(values)
    return load_template("baselines/" + template).render(merged)


def distribution_schema(action_space):
    share = round(1.0 / len(action_space), 4)
    return json.dumps({key: share for key in action_space.keys})


def verbalized_distribution(raw, action_space):
    if not isinstance(raw, dict) or not raw:
        return None
    mass = {label: 0.0 for label in action_space.labels}
    for key, value in raw.items():
        label = action_space.parse(key)
        if label is None or isinstance(value, bool):
            return None
        try:
            prob = float(value)
        except (TypeError, ValueError):
            return None
        if prob < 0:
            return None
        mass[label] += prob
    total = sum(mass.values())
    if total <= 0:
        return None
    return {label: m / total for label, m in mass.items()}


def logprob_action_call(llm, messages, action_space, *,
                        temperature, seed,
                        validate,
                        field="predicted_action", attempts=JSON_ATTEMPTS,
                        follow_up=None
                        ):
    problems: List[str] = []
    for attempt in range(attempts):
        attempt_seed = None if seed is None else seed + 104729 * attempt
        obj, response = llm.chat_json(messages, validate=validate, attempts=attempts, seed=attempt_seed,
                                      temperature=temperature, logprobs=True)
        if follow_up is not None and obj.get(field) is None:
            turn = messages + [{"role": "assistant", "content": response.text},
                               {"role": "user", "content": follow_up}]
            answer, response = llm.chat_json(turn, validate=_action_validator(action_space, field),
                                             attempts=attempts, seed=attempt_seed, temperature=temperature,
                                             logprobs=True)
            obj = dict(obj, answer_follow_up=True)
            obj[field] = answer[field]
        index = locate_value_token(response.tokens, field)
        if index is None:
            problems.append("answer token of '%s' not found" % field)
            continue
        dist = action_space.distribution_from_top(response.tokens[index].top)
        if dist is None:
            problems.append("no candidate among the top-%d tokens at the answer position" % len(response.tokens[index].top))
            continue
        return obj, dist, response
    raise LLMError("no usable answer-token distribution after %d attempts: %s" % (attempts, "; ".join(problems)))


def _action_validator(action_space, field):
    def validate(obj):
        if action_space.parse(obj.get(field)) is None:
            return "%s %r is not one of %s" % (field, obj.get(field), action_space.options())
        return None
    return validate


def _text(value):
    return value.strip() if isinstance(value, str) else ""


class _PromptingBaseline(Predictor):
    adaptive = False
    template = ""
    explanation_field = ""
    answer_follow_up = False

    def __init__(self, domain, llm, config=None, name=None, **kwargs):
        self.domain = domain
        self.llm = llm
        self.name = name or self.name
        self.settings = baseline_settings(config, self.name, {"temperature": 0.0, "json_attempts": JSON_ATTEMPTS})
        self.seed = 0

    def start_run(self, run_dir, seed):
        self.seed = int(seed)

    def _validator(self, verbalized, action_optional=False):
        space = self.domain.action_space

        def validate(obj):
            action = obj.get("predicted_action")
            if not (action_optional and action is None) and space.parse(action) is None:
                return "predicted_action %r is not one of %s" % (obj.get("predicted_action"), space.options())
            if not _text(obj.get(self.explanation_field)):
                return "missing '%s'" % self.explanation_field
            if verbalized and verbalized_distribution(obj.get("action_distribution"), space) is None:
                return "action_distribution must map every candidate key to a non-negative probability"
            return None
        return validate

    def predict(self, instance):
        space = self.domain.action_space
        verbalized = not self.llm.supports_logprobs
        template = self.template + ("_verbalized" if verbalized else "")
        prompt = render_prompt(template, self.domain, RAW_INPUT_DATA=instance.environment,
                               ACTION_DISTRIBUTION_SCHEMA=distribution_schema(space))
        messages = user_message(prompt)
        seed = derive_seed(self.seed, self.name, instance.instance_id)
        temperature = float(self.settings["temperature"])
        attempts = int(self.settings["json_attempts"])
        if verbalized:
            obj, response = self.llm.chat_json(messages, validate=self._validator(True), attempts=attempts,
                                               seed=seed, temperature=temperature)
            dist = verbalized_distribution(obj["action_distribution"], space)
            source = "verbalized"
        else:
            follow_up = render_prompt("cot_answer_follow_up", self.domain) if self.answer_follow_up else None
            obj, dist, response = logprob_action_call(self.llm, messages, space, temperature=temperature,
                                                      seed=seed,
                                                      validate=self._validator(False, follow_up is not None),
                                                      attempts=attempts, follow_up=follow_up)
            source = "logprobs"
        assert dist is not None
        details = {
            "explanation": _text(obj.get(self.explanation_field)),
            "probability_source": source,
            "written_action": space.parse(obj.get("predicted_action")),
            "answer_follow_up": bool(obj.get("answer_follow_up")),
            "model": response.model or self.llm.model,
        }
        return Prediction.from_distribution(dist, space.labels, details)


class DirectLLMBaseline(_PromptingBaseline):
    name = "gpt4o_std"
    template = "direct_answer"
    explanation_field = "explanation"


class CoTLLMBaseline(_PromptingBaseline):
    name = "gpt4o_cot"
    template = "cot_reasoning"
    explanation_field = "reasoning"
    answer_follow_up = True
