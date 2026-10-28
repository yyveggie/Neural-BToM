from __future__ import annotations


from core.config import build_llm
from core.neural_btom import NeuralBToM, VARIANTS
from core.strategy_library import HashingEmbedder

EXTERNAL_METHODS = ("cmin", "melody_gcn", "acm24", "llmfactor")
NEURAL_BTOM_METHODS = tuple(["neural_btom"] + ["neural_btom-" + v for v in VARIANTS if v != "full"])


def known_methods():
    from baselines import BASELINES
    return list(NEURAL_BTOM_METHODS) + sorted(BASELINES) + list(EXTERNAL_METHODS)


def build_predictor(method, domain, config, *, dataset=None,
                    mock_llm=False, mock_seed=0, replay_file=None,
                    runs_dir=None, embedder=None):
    if method == "neural_btom" or method.startswith("neural_btom-"):
        variant = "full" if method == "neural_btom" else method[len("neural_btom-"):]
        llm = build_llm(config, mock=mock_llm, mock_seed=mock_seed)
        if embedder is None and mock_llm:
            embedder = HashingEmbedder()
        return NeuralBToM(domain, llm, config, variant=variant, embedder=embedder)

    if method in EXTERNAL_METHODS:
        if not replay_file:
            raise ValueError("method %s is an external model: pass --replay-file with its predictions" % method)
        from baselines.replay import ReplayBaseline
        return ReplayBaseline(method, replay_file, domain.action_space.labels)

    from baselines import BASELINES, build_baseline
    if method not in BASELINES:
        raise ValueError("unknown method %r; known: %s" % (method, ", ".join(known_methods())))

    def llm_for(provider):
        return build_llm(config, provider=provider, mock=mock_llm, mock_seed=mock_seed)

    return build_baseline(method, domain, config, llm_for, dataset=dataset, runs_dir=runs_dir)
