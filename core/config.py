from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict

from core.domains import PROJECT_ROOT
from core.llm import LLMClient

DEFAULT_CONFIG: Dict[str, Any] = {
    "api": {
        "active_llm_provider": "openai",
        "providers": {
            "openai": {"api_key": "", "api_key_env": "OPENAI_API_KEY", "base_url": "",
                       "llm_model_default": "gpt-4o-2024-11-20",
                       "supports_logprobs": True, "supports_seed": True},
            "gemini": {"api_key": "", "api_key_env": "GEMINI_API_KEY",
                       "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                       "llm_model_default": "gemini-2.0-flash",
                       "supports_logprobs": False, "supports_seed": False, "supports_json_mode": False},
        },
    },
    "llm": {
        "max_retries": 6,
        "base_delay_seconds": 2.0,
        "max_delay_seconds": 60.0,
        "request_timeout_seconds": 60,
        "max_concurrency": 10,
    },
    "neural_btom": {
        "N": 10,
        "m": 3,
        "K": 5,
        "gamma": 0.5,
        "C_base": 10.0,
        "lambda": 2.0,
        "delta": 0.3,
        "temperature_system1": 1.0,
        "temperature_system2": 1.0,
        "temperature_diagnosis": 0.0,
        "retrieval_top_k": 1,
        "retrieval_min_similarity": None,
        "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "node_context": "parents",
        "prior_source": "logprobs",
        "json_attempts": 3,
    },
    "baselines": {
        "temperature": 0.0,
        "gemini_provider": "gemini",
    },
    "finance": {
        "datasets": {"ACL18": "StockNet", "CMIN-US": "CMIN_US", "CMIN-CN": "CMIN_CN"},
        "window_size": 5,
        "anonymize_entities": True,
        "mask_dates": True,
        "max_posts_per_day": None,
    },
    "psychiatry": {
        "data_file": "data/mental_illness_data.xlsx",
        "categories_file": "data/icd10_categories.json",
        "order_column": None,
        "test_fraction": 0.2,
        "split_seed": 2024,
    },
    "evaluation": {
        "ece_bins": 10,
        "bootstrap_resamples": 10000,
        "significance_level": 0.05,
        "volatility_window": 20,
        "volatility_percentile": 80,
        "volatility_sensitivity_percentiles": [70, 90],
        "coverage_levels": [1.0, 0.5, 0.2],
        "reliability_min_bin_count": 20,
    },
    "paths": {"data_dir": "data", "runs_dir": "runs"},
}


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path=None):
    path = path or os.path.join(PROJECT_ROOT, "config.json")
    config = copy.deepcopy(DEFAULT_CONFIG)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            config = _merge(config, json.load(f))
    return config


def resolve_path(config, relative):
    return relative if os.path.isabs(relative) else os.path.join(PROJECT_ROOT, relative)


def public_config(config):
    clean = copy.deepcopy(config)
    for provider in clean.get("api", {}).get("providers", {}).values():
        if isinstance(provider, dict) and provider.get("api_key"):
            provider["api_key"] = "<redacted>"
    return clean


def build_llm(config, provider=None, *, mock=False, mock_seed=0):
    api = config.get("api", {})
    name = provider or api.get("active_llm_provider", "openai")
    spec = api.get("providers", {}).get(name)
    if spec is None:
        raise ValueError("provider '%s' is not configured under api.providers" % name)
    llm_cfg = config.get("llm", {})
    common = dict(max_retries=int(llm_cfg.get("max_retries", 6)),
                  base_delay=float(llm_cfg.get("base_delay_seconds", 2.0)),
                  max_delay=float(llm_cfg.get("max_delay_seconds", 60.0)),
                  top_logprobs=int(config.get("neural_btom", {}).get("K", 5)),
                  provider=name,
                  supports_seed=bool(spec.get("supports_seed", True)),
                  supports_logprobs=bool(spec.get("supports_logprobs", True)),
                  supports_json_mode=bool(spec.get("supports_json_mode", True)),
                  extra_body=spec.get("extra_body") or None)
    model = spec.get("llm_model_default") or spec.get("model")
    if mock:
        from core.llm_testing import FakeOpenAI
        return LLMClient(FakeOpenAI(seed=mock_seed), "mock-" + str(model),
                         **dict(common, max_retries=0, supports_logprobs=True, supports_seed=True))
    api_key = os.environ.get(spec.get("api_key_env") or "", "") or spec.get("api_key", "")
    if not api_key or api_key.isupper():
        raise ValueError("no API key for provider '%s' (set %s or api.providers.%s.api_key)"
                         % (name, spec.get("api_key_env") or "the api_key field", name))
    import openai
    base_url = (spec.get("base_url") or "").strip() or None

    def make_transport():
        return openai.OpenAI(api_key=api_key, base_url=base_url, max_retries=0)

    return LLMClient(make_transport(), model, timeout=llm_cfg.get("request_timeout_seconds"),
                     transport_factory=make_transport, **common)
