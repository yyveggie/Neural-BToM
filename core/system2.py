from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import contextvars

from core.llm import InvalidOutputError, LLMError, derive_seed, entropy_totals, llm_tags, user_message
from core.prompts import load_template

logger = logging.getLogger("neural_btom.system2")

BDI_NODES = ("Belief", "Desire", "Intention")
UNSTRUCTURED_NODE = "Reasoning"
_STATE_KEY = {"Belief": "belief", "Desire": "desire", "Intention": "intention", "Reasoning": "reasoning"}
_TEMPLATE = {"Belief": "system2_belief", "Desire": "system2_desire", "Intention": "system2_intention",
             "Reasoning": "system2_unstructured"}
NO_STRATEGY = ("None. The Strategy Library holds no applicable rule; reason from the "
               "causal structure alone.")


@dataclass
class ChainNode:
    node: str
    state: str
    reasoning: str
    strategy_id: Optional[str]
    strategy_content: Optional[str]
    strategy_similarity: Optional[float]
    n_tokens: int
    entropy_sum: float


@dataclass
class Chain:
    chain_id: int
    nodes: List[ChainNode]
    action: str
    action_text: str
    mean_entropy: float
    n_tokens: int
    extra: Dict[str, Any] = field(default_factory=dict)

    def strategy_ids(self):
        return [n.strategy_id for n in self.nodes if n.strategy_id]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        nodes = [ChainNode(**n) for n in data["nodes"]]
        return cls(chain_id=int(data["chain_id"]), nodes=nodes, action=data["action"],
                   action_text=data.get("action_text", ""), mean_entropy=float(data["mean_entropy"]),
                   n_tokens=int(data["n_tokens"]), extra=data.get("extra", {}))


class System2:
    def __init__(self, llm, domain, library, *,
                 n_chains=10, chain_length=3, temperature=1.0,
                 node_context="parents", structured=True,
                 max_workers=10, attempts=3):
        if structured and chain_length != len(BDI_NODES):
            raise ValueError("BDI chains have exactly m = 3 states (Belief, Desire, Intention)")
        if node_context not in ("parents", "parents_and_environment"):
            raise ValueError("node_context must be 'parents' or 'parents_and_environment'")
        self.llm = llm
        self.domain = domain
        self.library = library
        self.n_chains = n_chains
        self.temperature = temperature
        self.node_context = node_context
        self.structured = structured
        self.max_workers = max(1, max_workers)
        self.attempts = attempts
        self.nodes = BDI_NODES if structured else (UNSTRUCTURED_NODE,)

    def simulate(self, environment, *, seed, instance_id):
        first = self.library.retrieve(environment)
        workers = min(self.max_workers, self.n_chains)
        if workers == 1:
            chains = [self._chain(k, environment, seed, instance_id, first) for k in range(self.n_chains)]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(contextvars.copy_context().run, self._chain, k, environment, seed,
                                       instance_id, first)
                           for k in range(self.n_chains)]
                chains = [f.result() for f in futures]
        return [c for c in chains if c is not None]

    def _chain(self, k, environment, seed, instance_id, first_retrieval):
        nodes: List[ChainNode] = []
        parent = environment
        last_obj: Dict[str, Any] = {}
        for i, node in enumerate(self.nodes):
            retrieved = first_retrieval if i == 0 else self.library.retrieve(parent)
            strategy, similarity = retrieved[0] if retrieved else (None, None)
            prompt = self._render(node, environment, parent, strategy)
            final = i == len(self.nodes) - 1
            with llm_tags(component="system2", chain=k, node=node):
                try:
                    obj, response = self.llm.chat_json(
                        user_message(prompt), validate=self._validator(node, final), attempts=self.attempts,
                        seed=derive_seed(seed, instance_id, "chain", k, node), temperature=self.temperature,
                        logprobs=True)
                except InvalidOutputError as exc:
                    logger.warning("%s: chain %d discarded at %s: %s", instance_id, k, node, exc)
                    return None
            entropy_sum, n_tokens = entropy_totals(response.tokens)
            if n_tokens == 0:
                raise LLMError("no top-K log-probabilities for chain %d node %s" % (k, node))
            state = str(obj[_STATE_KEY[node]]).strip()
            nodes.append(ChainNode(node=node, state=state, reasoning=str(obj.get("reasoning", "")).strip(),
                                   strategy_id=strategy.id if strategy else None,
                                   strategy_content=strategy.content if strategy else None,
                                   strategy_similarity=similarity, n_tokens=n_tokens,
                                   entropy_sum=entropy_sum))
            parent = state
            last_obj = obj
        action_text = str(last_obj["predicted_action"])
        action = self.domain.action_space.parse(action_text)
        total_tokens = sum(n.n_tokens for n in nodes)
        mean_entropy = sum(n.entropy_sum for n in nodes) / total_tokens
        return Chain(chain_id=k, nodes=nodes, action=action, action_text=action_text,
                     mean_entropy=mean_entropy, n_tokens=total_tokens)

    def _validator(self, node, final):
        key = _STATE_KEY[node]
        space = self.domain.action_space

        def validate(obj):
            if not str(obj.get(key, "")).strip():
                return "missing %s state" % key
            if final and space.parse(obj.get("predicted_action")) is None:
                return "predicted_action %r is not an action candidate" % obj.get("predicted_action")
            return None

        return validate

    def _render(self, node, environment, parent, strategy):
        values = dict(self.domain.prompt_values())
        values.update({
            "RAW_INPUT_DATA": environment,
            "PARENT_STATE": parent,
            "STRATEGY_ID": strategy.id if strategy else "",
            "SELECTED_STRATEGY_CONTENT": strategy.content if strategy else NO_STRATEGY,
            "CONTEXT_INPUTS": "",
        })
        if self.node_context == "parents_and_environment":
            values["CONTEXT_INPUTS"] = ("    <EnvironmentalState>\n%s\n    </EnvironmentalState>\n" % environment)
        return load_template(_TEMPLATE[node]).render(values)
