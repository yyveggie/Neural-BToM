from __future__ import annotations


def trajectory_readout(chains, evidence, realized):
    if len(chains) != len(evidence):
        raise ValueError("one evidence strength per chain is required")
    compatible = [(c.chain_id, e) for c, e in zip(chains, evidence) if c.action == realized]
    if not compatible:
        return {"available": False, "reason": "no sampled chain predicts the realized action",
                "weights": {}, "top_chain": None}
    total = sum(e for _, e in compatible)
    weights = {str(cid): e / total for cid, e in compatible}
    top = max(compatible, key=lambda item: (item[1], -item[0]))[0]
    return {"available": True, "weights": weights, "top_chain": top}
