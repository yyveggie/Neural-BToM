from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from core.llm import InvalidOutputError, derive_seed, llm_tags, user_message
from core.prompts import load_template
from core.system2 import NO_STRATEGY

logger = logging.getLogger("neural_btom.adaptation")


@dataclass
class AdaptationResult:
    triggered: bool
    reason: str
    erroneous_chains: List[int] = field(default_factory=list)
    min_error_entropy: Optional[float] = None
    selected_chain: Optional[int] = None
    diagnosis: Optional[Dict[str, Any]] = None
    operations: List[Dict[str, Any]] = field(default_factory=list)
    applied_strategies: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


class StrategyAdapter:
    def __init__(self, llm, domain, library, *, delta, temperature=0.0, structured=True, attempts=3):
        self.llm = llm
        self.domain = domain
        self.library = library
        self.delta = delta
        self.temperature = temperature
        self.structured = structured
        self.attempts = attempts
        self.template = load_template("strategy_diagnosis" if structured else "strategy_diagnosis_unstructured")

    def adapt(self, *, environment, chains, committed_action, label, seed, instance_id):
        result = self.plan(environment=environment, chains=chains, committed_action=committed_action,
                           label=label, seed=seed, instance_id=instance_id)
        return self.apply(result, instance_id)

    def plan(self, *, environment, chains, committed_action, label, seed, instance_id):
        if committed_action == label:
            return AdaptationResult(False, "committed prediction is correct")
        erroneous = [c for c in chains if c.action != label]
        if not erroneous:
            return AdaptationResult(False, "no erroneous chain (K_err is empty)")
        worst = min(erroneous, key=lambda c: (c.mean_entropy, c.chain_id))
        result = AdaptationResult(False, "", erroneous_chains=[c.chain_id for c in erroneous],
                                  min_error_entropy=worst.mean_entropy, selected_chain=worst.chain_id)
        if worst.mean_entropy >= self.delta:
            result.reason = "min entropy of erroneous chains %.4f >= delta %.4f" % (worst.mean_entropy, self.delta)
            return result

        result.triggered = True
        result.reason = "high-confidence error"
        prompt = self.template.render(self._values(environment, worst, label))
        with llm_tags(component="diagnosis", chain=worst.chain_id):
            try:
                obj, _ = self.llm.chat_json(user_message(prompt), validate=_validate_diagnosis,
                                            attempts=self.attempts, seed=derive_seed(seed, instance_id, "diagnosis"),
                                            temperature=self.temperature)
            except InvalidOutputError as exc:
                logger.warning("%s: diagnosis discarded: %s", instance_id, exc)
                result.reason = "high-confidence error; diagnosis output invalid, library not updated"
                return result
        result.diagnosis = obj
        result.applied_strategies = list(worst.strategy_ids())
        return result

    def apply(self, result, instance_id):
        if not result.triggered or result.diagnosis is None:
            return result
        applied = set(result.applied_strategies)
        for update in result.diagnosis["strategy_updates"]:
            decision = str(update["decision_type"]).strip().upper()
            content = str(update["new_strategy_content"]).strip()
            target = str(update.get("original_strategy_id") or "").strip()
            if decision == "MODIFY" and target in applied and self.library.get(target) is not None:
                strategy = self.library.update(target, content, provenance=instance_id)
                result.operations.append({"op": "MODIFY", "strategy_id": strategy.id, "version": strategy.version})
            else:
                strategy = self.library.add(content, provenance=instance_id)
                op = {"op": "CREATE", "strategy_id": strategy.id}
                if decision == "MODIFY":
                    op["note"] = "MODIFY target %r not applied in the failed chain; created instead" % target
                result.operations.append(op)
        logger.info("adaptation on %s: %s", instance_id, result.operations)
        return result

    def _values(self, environment, chain, label):
        space = self.domain.action_space
        values: Dict[str, Any] = dict(self.domain.prompt_values())
        values.update({"RAW_INPUT_DATA": environment,
                       "PREDICTED_ACTION": space.describe(chain.action),
                       "ACTUAL_ACTION": space.describe(label)})
        for node in chain.nodes:
            prefix = node.node.upper()
            values[prefix + "_STATE"] = node.state
            values[prefix + "_STRATEGY_ID"] = node.strategy_id or ""
            values[prefix + "_STRATEGY_CONTENT"] = node.strategy_content or NO_STRATEGY
        return values


def _validate_diagnosis(obj):
    updates = obj.get("strategy_updates")
    if not isinstance(updates, list) or not updates:
        return "strategy_updates must be a non-empty list"
    for update in updates:
        if not isinstance(update, dict):
            return "each strategy update must be an object"
        if str(update.get("decision_type", "")).strip().upper() not in ("MODIFY", "CREATE"):
            return "decision_type must be MODIFY or CREATE"
        if not str(update.get("new_strategy_content", "")).strip():
            return "new_strategy_content is empty"
    return None
