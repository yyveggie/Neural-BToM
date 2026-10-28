from __future__ import annotations

import logging
from typing import Any, Dict, List

from core.adaptation import StrategyAdapter
from core.fusion import fuse
from core.llm import derive_seed
from core.readout import trajectory_readout
from core.strategy_library import SentenceTransformerEmbedder, StrategyLibrary
from core.system1 import System1
from core.system2 import Chain, System2
from core.types import Prediction, Predictor

logger = logging.getLogger("neural_btom.model")

VARIANTS = ("full", "system1_only", "system2_only", "no_bdi", "no_adaptation", "uniform_evidence",
            "no_bdi_no_adaptation")


class NeuralBToM(Predictor):
    def __init__(self, domain, llm, config, *, variant="full", embedder=None):
        if variant not in VARIANTS:
            raise ValueError("unknown variant %r (choose from %s)" % (variant, ", ".join(VARIANTS)))
        self.domain = domain
        self.llm = llm
        self.variant = variant
        self.hp = dict(config["neural_btom"])
        self.max_workers = int(config.get("llm", {}).get("max_concurrency", 10))
        self.embedder = embedder or SentenceTransformerEmbedder(self.hp["embedding_model"])
        self.name = "neural_btom" if variant == "full" else "neural_btom-" + variant
        self.use_system1 = variant != "system2_only"
        self.use_system2 = variant != "system1_only"
        self.adaptive = self.use_system2 and variant not in ("no_adaptation", "no_bdi_no_adaptation")
        self.seed = 0
        self.library = self._new_library()
        self._build_components()

    def _new_library(self):
        return StrategyLibrary(self.embedder, top_k=int(self.hp["retrieval_top_k"]),
                               min_similarity=self.hp.get("retrieval_min_similarity"))

    def _build_components(self):
        hp = self.hp
        attempts = int(hp.get("json_attempts", 3))
        structured = self.variant not in ("no_bdi", "no_bdi_no_adaptation")
        self.system1 = System1(self.llm, self.domain, temperature=float(hp["temperature_system1"]),
                               prior_source=hp.get("prior_source", "logprobs"), attempts=attempts)
        self.system2 = System2(self.llm, self.domain, self.library, n_chains=int(hp["N"]),
                               chain_length=int(hp["m"]), temperature=float(hp["temperature_system2"]),
                               node_context=hp.get("node_context", "parents"), structured=structured,
                               max_workers=self.max_workers, attempts=attempts)
        self.adapter = StrategyAdapter(self.llm, self.domain, self.library, delta=float(hp["delta"]),
                                       temperature=float(hp["temperature_diagnosis"]),
                                       structured=structured, attempts=attempts)

    def start_run(self, run_dir, seed):
        self.seed = int(seed)
        self.library = self._new_library()
        self._build_components()

    def predict(self, instance):
        labels = self.domain.action_space.labels
        s1 = None
        if self.use_system1:
            s1 = self.system1.infer(instance.environment,
                                    seed=derive_seed(self.seed, instance.instance_id, "system1"))
        chains: List[Chain] = []
        if self.use_system2:
            chains = self.system2.simulate(instance.environment, seed=self.seed,
                                           instance_id=instance.instance_id)
        fusion = fuse(s1.prior if s1 else None, [(c.action, c.mean_entropy) for c in chains], labels,
                      gamma=float(self.hp["gamma"]), k=int(self.hp["K"]), c_base=float(self.hp["C_base"]),
                      lam=float(self.hp["lambda"]), uniform_evidence=self.variant == "uniform_evidence")
        details: Dict[str, Any] = {
            "variant": self.variant,
            "system1": s1.to_dict() if s1 else None,
            "chains": [c.to_dict() for c in chains],
            "chains_discarded": self.system2.n_chains - len(chains) if self.use_system2 else 0,
            "fusion": fusion.to_dict(),
            "library_size": len(self.library),
        }
        prediction = Prediction.from_distribution(fusion.posterior, labels, details)
        prediction.details["explanation"] = self._explanation(prediction.action, chains, fusion.evidence, s1)
        return prediction

    def observe(self, instance, prediction, label):
        return self.finish_observe(instance, prediction, label, self.prepare_observe(instance, prediction, label))

    def prepare_observe(self, instance, prediction, label):
        chains = [Chain.from_dict(c) for c in prediction.details.get("chains", [])]
        evidence = prediction.details.get("fusion", {}).get("evidence", [])
        prepared: Dict[str, Any] = {"readout": None, "plan": None}
        if chains:
            prepared["readout"] = trajectory_readout(chains, evidence, label)
        if self.adaptive and chains:
            prepared["plan"] = self.adapter.plan(environment=instance.environment, chains=chains,
                                                 committed_action=prediction.action, label=label,
                                                 seed=self.seed, instance_id=instance.instance_id)
        return prepared

    def finish_observe(self, instance, prediction, label, prepared):
        out: Dict[str, Any] = {"readout": prepared["readout"],
                               "adaptation": {"triggered": False, "reason": "disabled"}}
        if prepared["plan"] is not None:
            out["adaptation"] = self.adapter.apply(prepared["plan"], instance.instance_id).to_dict()
        out["library_size"] = len(self.library)
        return out

    def state_dict(self):
        return {"seed": self.seed, "library": self.library.to_dict()}

    def load_state_dict(self, state):
        self.seed = int(state.get("seed", self.seed))
        self.library = StrategyLibrary.from_dict(state.get("library", {}), self.embedder,
                                                 top_k=int(self.hp["retrieval_top_k"]),
                                                 min_similarity=self.hp.get("retrieval_min_similarity"))
        self._build_components()

    def _explanation(self, action, chains, evidence, s1):
        describe = self.domain.action_space.describe
        if not chains:
            return "System 1: %s\nAction: %s" % (s1.reasoning if s1 else "", describe(action))
        ranked = sorted(zip(chains, evidence), key=lambda ce: (-ce[1], ce[0].chain_id))
        supporting = [ce for ce in ranked if ce[0].action == action] or ranked
        chain = supporting[0][0]
        lines = ["%s: %s" % (node.node, node.state) for node in chain.nodes]
        lines.append("Action: %s" % describe(action))
        return "\n".join(lines)
