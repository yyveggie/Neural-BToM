from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


def evidence_strength(mean_entropy, gamma, k):
    return 1.0 / (gamma + mean_entropy / math.log(k))


@dataclass
class FusionResult:
    posterior: Dict[str, float]
    alpha_prior: Dict[str, float]
    alpha_post: Dict[str, float]
    concentration: Optional[float]
    global_entropy: Optional[float]
    evidence: List[float] = field(default_factory=list)
    e2: float = 0.0
    pi2: Optional[Dict[str, float]] = None
    w1: Optional[float] = None
    w2: Optional[float] = None

    def to_dict(self):
        return asdict(self)


def fuse(prior, chains, labels, *, gamma, k, c_base, lam, uniform_evidence=False):
    labels = list(labels)
    if prior is None and not chains:
        raise ValueError("fusion needs a prior, chains, or both")

    if not chains:
        posterior = {a: float(prior.get(a, 0.0)) for a in labels}
        return FusionResult(posterior=posterior, alpha_prior=dict(posterior), alpha_post=dict(posterior),
                            concentration=None, global_entropy=None)

    for action, _ in chains:
        if action not in labels:
            raise ValueError("chain action %r is not an action label" % action)

    global_entropy = sum(h for _, h in chains) / len(chains)
    evidence = [1.0 if uniform_evidence else evidence_strength(h, gamma, k) for _, h in chains]
    e2 = sum(evidence)
    counts = {a: 0.0 for a in labels}
    for (action, _), e in zip(chains, evidence):
        counts[action] += e
    pi2 = {a: counts[a] / e2 for a in labels}

    if prior is None:
        concentration = 0.0
        alpha_prior = {a: 0.0 for a in labels}
    else:
        concentration = c_base * math.exp(-lam * global_entropy)
        alpha_prior = {a: concentration * float(prior.get(a, 0.0)) for a in labels}
    alpha_post = {a: alpha_prior[a] + counts[a] for a in labels}
    total = sum(alpha_post.values())
    posterior = {a: alpha_post[a] / total for a in labels}
    w1 = concentration / (concentration + e2)
    return FusionResult(posterior=posterior, alpha_prior=alpha_prior, alpha_post=alpha_post,
                        concentration=concentration, global_entropy=global_entropy, evidence=evidence,
                        e2=e2, pi2=pi2, w1=w1, w2=1.0 - w1)
