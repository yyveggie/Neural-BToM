from __future__ import annotations

import itertools
import json
import logging
import math
import os
import random
import re
import contextvars
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from baselines.llm_baselines import baseline_settings, render_prompt
from core.llm import derive_seed, user_message
from core.types import Prediction, Predictor

logger = logging.getLogger("neural_btom.baselines")

FACTORS: Dict[str, Tuple[str, ...]] = {
    "finance": ("market trend", "volume confirmation", "volatility", "news",
                "event anticipation", "sector context"),
    "psychiatry": ("symptom clusters", "duration and course", "functional impairment",
                   "psychotic features", "substance or medication exposure",
                   "medical exclusions", "collateral evidence"),
}
COARSE_SCALE: Tuple[Tuple[str, float], ...] = (
    ("very unlikely", 0.1), ("unlikely", 0.3), ("neutral", 0.5), ("likely", 0.7), ("very likely", 0.9))
UNKNOWN = "unknown"
SETUP_VERSION = 1

DEFAULTS: Dict[str, Any] = {
    "temperature": 0.0,
    "json_attempts": 3,
    "setup_seed": 20240601,
    "setup_temperature": 0.0,
    "n_assignments": 64,
    "n_assignments_per_class": 48,
    "fit_steps": 3000,
    "fit_learning_rate": 0.05,
    "fit_l2": 1e-3,
    "max_enumeration": 4096,
    "mc_samples": 2048,
    "setup_workers": None,
}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def fit_product_model(assignments, targets, n_values, *, steps=3000, learning_rate=0.05, l2=1e-3):
    X = np.asarray(assignments, dtype=int)
    y = np.asarray(targets, dtype=float)
    n, n_factors = X.shape
    theta = [np.zeros(k) for k in n_values]
    first = [np.zeros(k) for k in n_values]
    second = [np.zeros(k) for k in n_values]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for step in range(1, steps + 1):
        z = np.zeros(n)
        for j in range(n_factors):
            z += theta[j][X[:, j]]
        p = sigmoid(z)
        g = 2.0 * (p - y) * p * (1.0 - p) / n
        for j in range(n_factors):
            grad = np.bincount(X[:, j], weights=g, minlength=n_values[j]) + 2.0 * l2 * theta[j]
            first[j] = beta1 * first[j] + (1 - beta1) * grad
            second[j] = beta2 * second[j] + (1 - beta2) * grad ** 2
            m_hat = first[j] / (1 - beta1 ** step)
            v_hat = second[j] / (1 - beta2 ** step)
            theta[j] = theta[j] - learning_rate * m_hat / (np.sqrt(v_hat) + eps)
    return theta


def product_probability(theta, assignment):
    return float(sigmoid(sum(float(theta[j][v]) for j, v in enumerate(assignment))))


def marginal_probability(theta, observed, *, max_enumeration=4096, mc_samples=2048, rng=None):
    known = 0.0
    unknown: List[int] = []
    for j, value in enumerate(observed):
        if value is None:
            unknown.append(j)
        else:
            known += float(theta[j][value])
    if not unknown:
        return float(sigmoid(known))
    if math.prod(len(theta[j]) for j in unknown) <= max_enumeration:
        grid = np.zeros(1)
        for j in unknown:
            grid = np.add.outer(grid, theta[j]).ravel()
        return float(np.mean(sigmoid(known + grid)))
    generator = rng if rng is not None else np.random.default_rng(0)
    total = np.full(mc_samples, known)
    for j in unknown:
        total = total + theta[j][generator.integers(0, len(theta[j]), size=mc_samples)]
    return float(np.mean(sigmoid(total)))


def sample_assignments(n_values, n, rng):
    total = math.prod(n_values)
    if total <= n:
        return list(itertools.product(*[range(k) for k in n_values]))
    chosen: Dict[Tuple[int, ...], None] = {}
    while len(chosen) < n:
        chosen[tuple(rng.randrange(k) for k in n_values)] = None
    return list(chosen)


def _normalize(text):
    return re.sub(r"\s+", " ", str(text)).strip().strip(".,;:!\"'").lower()


def match_value(value, values):
    if not isinstance(value, str):
        return None
    norm = _normalize(value)
    if not norm or norm == UNKNOWN:
        return None
    normalized = [_normalize(v) for v in values]
    if norm in normalized:
        return normalized.index(norm)
    hits = [i for i, v in enumerate(normalized) if norm in v or v in norm]
    return hits[0] if len(hits) == 1 else None


class BIRDBaseline(Predictor):
    name = "bird"
    adaptive = False

    def __init__(self, domain, llm, config=None, name=None, dataset=None, runs_dir=None, setup_path=None, **kwargs):
        if domain.name not in FACTORS:
            raise ValueError("BIRD has no factor set for domain '%s'" % domain.name)
        self.domain = domain
        self.llm = llm
        self.name = name or self.name
        self.settings = baseline_settings(config, self.name, DEFAULTS)
        workers = self.settings.get("setup_workers") or (config or {}).get("llm", {}).get("max_concurrency", 1)
        self.workers = max(1, int(workers))
        self.dataset = dataset
        self.runs_dir = runs_dir
        self.setup_path = setup_path
        self.factor_names = list(FACTORS[domain.name])
        if domain.name == "finance":
            if not domain.positive_label:
                raise ValueError("finance BIRD needs a positive label")
            self.outcome_labels = [domain.positive_label]
        else:
            self.outcome_labels = list(domain.action_space.labels)
        self.setup: Optional[Dict[str, Any]] = None
        self.seed = 0

    def start_run(self, run_dir, seed):
        self.seed = int(seed)
        if self.setup is None:
            self.setup = self.load_or_build_setup(self.setup_file(run_dir))

    def setup_file(self, run_dir):
        if self.setup_path:
            return self.setup_path
        dataset = self.dataset
        runs_dir = self.runs_dir
        if runs_dir is None:
            parts = [os.path.abspath(run_dir)]
            for _ in range(5):
                parts.append(os.path.dirname(parts[-1]))
            if os.path.basename(parts[4]) == self.domain.name:
                runs_dir = parts[5]
                dataset = dataset or os.path.basename(parts[3])
            else:
                runs_dir = os.path.dirname(os.path.abspath(run_dir))
                logger.warning("run_dir does not follow the runs layout; caching BIRD setup under %s", runs_dir)
        return os.path.join(runs_dir, "_setup", "bird", "%s-%s.json" % (self.domain.name, dataset or "default"))

    def load_or_build_setup(self, path):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                setup = json.load(f)
            self._check_setup(setup, path)
            logger.info("loaded BIRD setup from %s", path)
            return setup
        setup = self.build_setup()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(setup, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
        logger.info("saved BIRD setup to %s", path)
        return setup

    def predict(self, instance):
        if self.setup is None:
            raise RuntimeError("start_run must be called before predict")
        factors = self.setup["factors"]
        observed, observed_text, unrecognized, evidence = self._entail(instance, factors)
        rng = np.random.default_rng(derive_seed(self.seed, self.name, instance.instance_id, "mc"))
        scores: Dict[str, float] = {}
        for label in self.outcome_labels:
            theta = [np.asarray(t, dtype=float) for t in self.setup["outcomes"][label]["theta"]]
            scores[label] = marginal_probability(theta, observed,
                                                 max_enumeration=int(self.settings["max_enumeration"]),
                                                 mc_samples=int(self.settings["mc_samples"]), rng=rng)
        labels = self.domain.action_space.labels
        if self.domain.name == "finance":
            positive = self.outcome_labels[0]
            dist = {label: (scores[positive] if label == positive else 1.0 - scores[positive]) for label in labels}
        else:
            total = sum(scores.values())
            dist = {label: scores[label] / total for label in labels}
        prediction = Prediction.from_distribution(dist, labels)
        prediction.details = {
            "explanation": self._explain(prediction, observed, observed_text, evidence),
            "probability_source": "bird",
            "observations": observed_text,
            "unrecognized_observations": unrecognized,
            "outcome_scores": scores,
        }
        return prediction

    def build_setup(self):
        seed = int(self.settings["setup_seed"])
        dataset = self.dataset or "default"
        values = self._generate_vocabulary(seed, dataset)
        factors = [{"name": name, "values": values[name]} for name in self.factor_names]
        n_values = [len(f["values"]) for f in factors]
        per_outcome = int(self.settings["n_assignments"] if self.domain.name == "finance"
                          else self.settings["n_assignments_per_class"])
        outcomes: Dict[str, Any] = {}
        for label in self.outcome_labels:
            rng = random.Random(derive_seed("bird-assignments", seed, self.domain.name, dataset, label))
            assignments = sample_assignments(n_values, per_outcome, rng)
            assessments = self._assess(assignments, factors, label, seed, dataset)
            theta = fit_product_model([a["assignment"] for a in assessments],
                                      [a["target"] for a in assessments], n_values,
                                      steps=int(self.settings["fit_steps"]),
                                      learning_rate=float(self.settings["fit_learning_rate"]),
                                      l2=float(self.settings["fit_l2"]))
            fitted = [product_probability(theta, a["assignment"]) for a in assessments]
            mse = float(np.mean([(f - a["target"]) ** 2 for f, a in zip(fitted, assessments)]))
            outcomes[label] = {"theta": [t.tolist() for t in theta], "fit_mse": mse,
                               "assessments": assessments}
            logger.info("BIRD %s/%s: fitted %d assessments (mse %.4f)", self.domain.name, label,
                        len(assessments), mse)
        return {"version": SETUP_VERSION, "domain": self.domain.name, "dataset": dataset,
                "setup_seed": seed, "model": self.llm.model, "factors": factors,
                "outcome_labels": list(self.outcome_labels), "outcomes": outcomes,
                "created_at": datetime.now().isoformat(timespec="seconds")}

    def _check_setup(self, setup, path):
        names = [f["name"] for f in setup.get("factors", [])]
        if names != self.factor_names or setup.get("outcome_labels") != self.outcome_labels:
            raise ValueError("BIRD setup %s does not match the current domain; delete it to rebuild" % path)
        if setup.get("model") != self.llm.model:
            logger.warning("BIRD setup %s was built with model %s (current: %s)", path,
                           setup.get("model"), self.llm.model)

    def _generate_vocabulary(self, seed, dataset):
        slots = {"value_1": "first value", "value_2": "second value",
                 "value_3": "optional third value, or an empty string",
                 "value_4": "optional fourth value, or an empty string"}
        schema = {"factors": {name: dict(slots) for name in self.factor_names}}
        prompt = render_prompt("bird_factor_values", self.domain,
                               FACTOR_LIST="\n".join("- " + n for n in self.factor_names),
                               VALUE_SCHEMA=json.dumps(schema))
        parsed: Dict[str, List[str]] = {}

        def validate(obj):
            table = obj.get("factors")
            if not isinstance(table, dict):
                return "missing 'factors' object"
            result: Dict[str, List[str]] = {}
            for name in self.factor_names:
                entry = table.get(name)
                raw = list(entry.values()) if isinstance(entry, dict) else (entry if isinstance(entry, list) else [])
                cleaned: List[str] = []
                for value in raw:
                    if not isinstance(value, str):
                        continue
                    text = re.sub(r"\s+", " ", value.replace("|", "/")).strip()
                    if text and _normalize(text) != UNKNOWN and _normalize(text) not in [_normalize(c) for c in cleaned]:
                        cleaned.append(text)
                if not 2 <= len(cleaned) <= 4:
                    return "factor '%s' needs 2-4 distinct values, got %d" % (name, len(cleaned))
                result[name] = cleaned
            parsed.clear()
            parsed.update(result)
            return None

        self.llm.chat_json(user_message(prompt), validate=validate, attempts=int(self.settings["json_attempts"]),
                           seed=derive_seed("bird-vocabulary", seed, self.domain.name, dataset),
                           temperature=float(self.settings["setup_temperature"]))
        return dict(parsed)

    def _outcome_description(self, label):
        candidate = self.domain.action_space.candidate(label)
        if self.domain.name == "finance":
            return "%s: %s" % (label, candidate.description)
        return "The principal discharge diagnosis is %s (%s)." % (label, candidate.description)

    def _assess(self, assignments, factors, label, seed, dataset):
        scale = dict(COARSE_SCALE)
        outcome = self._outcome_description(label)

        def validate(obj):
            if _normalize(obj.get("likelihood", "")) not in scale:
                return "likelihood must be one of %s" % ", ".join(scale)
            return None

        def assess(item):
            index, assignment = item
            lines = "\n".join("- %s: %s" % (f["name"], f["values"][v]) for f, v in zip(factors, assignment))
            prompt = render_prompt("bird_coarse_probability", self.domain, FACTOR_ASSIGNMENT=lines,
                                   OUTCOME_DESCRIPTION=outcome)
            obj, _ = self.llm.chat_json(user_message(prompt), validate=validate,
                                        attempts=int(self.settings["json_attempts"]),
                                        seed=derive_seed("bird-assessment", seed, self.domain.name, dataset,
                                                         label, index),
                                        temperature=float(self.settings["setup_temperature"]))
            likelihood = _normalize(obj["likelihood"])
            return {"assignment": list(assignment), "likelihood": likelihood, "target": scale[likelihood],
                    "reasoning": obj.get("reasoning", "") if isinstance(obj.get("reasoning"), str) else ""}

        items = list(enumerate(assignments))
        if self.workers > 1:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = [pool.submit(contextvars.copy_context().run, assess, item) for item in items]
                return [f.result() for f in futures]
        return [assess(item) for item in items]

    def _entail(self, instance, factors):
        schema = {f["name"]: " | ".join(list(f["values"]) + [UNKNOWN]) for f in factors}
        factor_list = "\n".join("- %s: %s" % (f["name"], " / ".join(f["values"])) for f in factors)
        prompt = render_prompt("bird_entailment", self.domain, RAW_INPUT_DATA=instance.environment,
                               FACTOR_LIST=factor_list, OBSERVATION_SCHEMA=json.dumps(schema, ensure_ascii=False))

        def validate(obj):
            return None if isinstance(obj.get("observations"), dict) else "missing 'observations' object"

        obj, _ = self.llm.chat_json(user_message(prompt), validate=validate,
                                    attempts=int(self.settings["json_attempts"]),
                                    seed=derive_seed(self.seed, self.name, instance.instance_id, "entailment"),
                                    temperature=float(self.settings["temperature"]))
        raw = obj["observations"]
        observed: List[Optional[int]] = []
        observed_text: Dict[str, str] = {}
        unrecognized: List[str] = []
        for f in factors:
            value = raw.get(f["name"])
            index = match_value(value, f["values"])
            observed.append(index)
            observed_text[f["name"]] = f["values"][index] if index is not None else UNKNOWN
            if index is None and isinstance(value, str) and _normalize(value) not in ("", UNKNOWN):
                unrecognized.append(f["name"])
        if unrecognized:
            logger.warning("%s: unrecognized factor values for %s treated as unknown",
                           instance.instance_id, ", ".join(unrecognized))
        evidence = obj.get("explanation", "")
        return observed, observed_text, unrecognized, evidence if isinstance(evidence, str) else ""

    def _explain(self, prediction, observed, observed_text, evidence):
        assert self.setup is not None
        target = prediction.action if prediction.action in self.setup["outcomes"] else self.outcome_labels[0]
        theta = self.setup["outcomes"][target]["theta"]
        contributions: List[Tuple[float, str]] = []
        for j, (f, value) in enumerate(zip(self.setup["factors"], observed)):
            if value is not None:
                centered = theta[j][value] - sum(theta[j]) / len(theta[j])
                contributions.append((centered, "%s = %s" % (f["name"], f["values"][value])))
        contributions.sort(key=lambda c: -abs(c[0]))
        space = self.domain.action_space
        parts = ["Observed factors: %s." % "; ".join("%s = %s" % kv for kv in observed_text.items()),
                 "Prediction: %s with probability %.2f." % (space.describe(prediction.action), prediction.confidence)]
        if contributions:
            parts.append("Most decisive observed factors (contribution to the %s logit): %s." % (
                target, "; ".join("%s (%+.2f)" % (text, c) for c, text in contributions[:3])))
        if evidence:
            parts.append("Evidence: " + evidence.strip())
        return " ".join(parts)
