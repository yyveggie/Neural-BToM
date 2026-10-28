from __future__ import annotations

from typing import Any, Dict

from baselines.bip_alm import BIPALMBaseline
from baselines.bird import BIRDBaseline
from baselines.llm_baselines import CoTLLMBaseline, DirectLLMBaseline
from baselines.replay import ReplayBaseline

BASELINES: Dict[str, Dict[str, Any]] = {
    "gpt4o_std": {"cls": DirectLLMBaseline, "provider_setting": None, "domains": ("finance", "psychiatry")},
    "gpt4o_cot": {"cls": CoTLLMBaseline, "provider_setting": None, "domains": ("finance", "psychiatry")},
    "gemini_cot": {"cls": CoTLLMBaseline, "provider_setting": "gemini_provider", "domains": ("finance", "psychiatry")},
    "bird": {"cls": BIRDBaseline, "provider_setting": None, "domains": ("finance", "psychiatry")},
    "bip_alm": {"cls": BIPALMBaseline, "provider_setting": None, "domains": ("finance",)},
}
EXTERNAL_BASELINES = ("cmin", "melody_gcn", "acm24", "llmfactor")


def baseline_provider(method, config):
    setting = BASELINES[method]["provider_setting"]
    if setting is None:
        return None
    return (config.get("baselines", {}) or {}).get(setting) or "gemini"


def build_baseline(method, domain, config, llm_for, **kwargs):
    if method not in BASELINES:
        raise KeyError("unknown baseline '%s' (external baselines use ReplayBaseline)" % method)
    spec = BASELINES[method]
    if domain.name not in spec["domains"]:
        raise ValueError("baseline '%s' is not defined for domain '%s'" % (method, domain.name))
    llm = llm_for(baseline_provider(method, config))
    return spec["cls"](domain, llm, config, name=method, **kwargs)


__all__ = ["BASELINES", "EXTERNAL_BASELINES", "BIPALMBaseline", "BIRDBaseline", "CoTLLMBaseline",
           "DirectLLMBaseline", "ReplayBaseline", "baseline_provider", "build_baseline"]
