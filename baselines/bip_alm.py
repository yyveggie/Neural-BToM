from __future__ import annotations

import json
import logging
import math
import contextvars
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from baselines.llm_baselines import baseline_settings, render_prompt
from core.llm import derive_seed, user_message
from core.types import Prediction, Predictor

logger = logging.getLogger("neural_btom.baselines")

GOALS: Tuple[Tuple[str, str], ...] = (
    ("accumulation", "aggregate participants intend to build positions (net buying intent)"),
    ("distribution", "aggregate participants intend to unload positions (net selling intent)"),
)
BELIEFS: Tuple[Tuple[str, str], ...] = (
    ("under-reacted", "the current information is not yet fully reflected in the price"),
    ("priced-in", "the current information is already priced in"),
    ("adverse-risk", "the information environment is dominated by adverse risk"),
)
HYPOTHESES: Tuple[Tuple[str, str, str, str], ...] = tuple(
    (goal, goal_text, belief, belief_text) for goal, goal_text in GOALS for belief, belief_text in BELIEFS)

POLARITIES = ("positive", "negative", "neutral")
POLARITY_SYNONYMS = {"mixed": "neutral"}
ANTICIPATION = ("yes", "no")


def news_polarity(value):
    text = str(value or "").strip().lower()
    return POLARITY_SYNONYMS.get(text, text)


DEFAULTS: Dict[str, Any] = {
    "temperature": 0.0,
    "json_attempts": 3,
    "flat_threshold": 0.002,
    "high_volatility_ratio": 1.5,
    "low_volatility_ratio": 0.5,
    "probability_floor": 0.01,
    "workers": None,
}


def hypothesis_key(goal, belief):
    return "%s/%s" % (goal, belief)


def symbolic_states(window, *, flat_threshold=0.002, high_ratio=1.5, low_ratio=0.5):
    returns: List[Optional[float]] = []
    for day in window:
        prev = day.get("prev_close")
        returns.append(day["close"] / prev - 1.0 if prev else None)
    volumes = [float(day["volume"]) for day in window]
    mean_volume = sum(volumes) / len(volumes) if volumes else 0.0
    moves = [abs(r) for r in returns if r is not None]
    mean_move = sum(moves) / len(moves) if moves else 0.0
    states: List[Dict[str, Any]] = []
    for index, (day, ret) in enumerate(zip(window, returns)):
        if ret is None:
            momentum, agreement, volatility = "unknown", "neutral", "unknown"
        else:
            momentum = "rising" if ret > flat_threshold else ("falling" if ret < -flat_threshold else "flat")
            if momentum == "flat":
                agreement = "neutral"
            else:
                agreement = "confirming" if float(day["volume"]) >= mean_volume else "diverging"
            if mean_move <= 0:
                volatility = "normal"
            elif abs(ret) > high_ratio * mean_move:
                volatility = "high"
            elif abs(ret) < low_ratio * mean_move:
                volatility = "low"
            else:
                volatility = "normal"
        states.append({"day": index + 1, "return": None if ret is None else round(ret, 6),
                       "price_momentum": momentum, "price_volume": agreement, "volatility": volatility})
    return states


def observed_moves(window):
    return ["up" if window[i + 1]["close"] > window[i]["close"] else "down" for i in range(len(window) - 1)]


def hypothesis_posterior(policy, moves, floor=0.01):
    log_post: Dict[str, float] = {}
    for h, probs in policy.items():
        total = 0.0
        for tau, move in enumerate(moves):
            p = min(1.0 - floor, max(floor, float(probs[tau])))
            total += math.log(p if move == "up" else 1.0 - p)
        log_post[h] = total
    peak = max(log_post.values())
    weights = {h: math.exp(v - peak) for h, v in log_post.items()}
    norm = sum(weights.values())
    return {h: w / norm for h, w in weights.items()}


def marginal_up(posterior, next_step):
    return sum(posterior[h] * next_step[h] for h in posterior)


class BIPALMBaseline(Predictor):
    name = "bip_alm"
    adaptive = False

    def __init__(self, domain, llm, config=None, name=None, **kwargs):
        if domain.name != "finance":
            raise ValueError("BIP-ALM is only defined for financial forecasting (a diagnosis is not an agent goal)")
        if set(domain.action_space.labels) != {"UP", "DOWN"}:
            raise ValueError("BIP-ALM expects the binary UP/DOWN action space")
        self.domain = domain
        self.llm = llm
        self.name = name or self.name
        self.settings = baseline_settings(config, self.name, DEFAULTS)
        workers = self.settings.get("workers") or (config or {}).get("llm", {}).get("max_concurrency", 1)
        self.workers = max(1, min(len(HYPOTHESES), int(workers)))
        self.seed = 0

    def start_run(self, run_dir, seed):
        self.seed = int(seed)

    def predict(self, instance):
        window = instance.meta.get("_window")
        if not window:
            raise ValueError("%s: BIP-ALM needs meta['_window']" % instance.instance_id)
        states = symbolic_states(window, flat_threshold=float(self.settings["flat_threshold"]),
                                 high_ratio=float(self.settings["high_volatility_ratio"]),
                                 low_ratio=float(self.settings["low_volatility_ratio"]))
        news = self._label_news(instance, window)
        for state, labels in zip(states, news):
            state.update(labels)
        moves = observed_moves(window)
        policy, rationales = self._policies(instance, states)
        floor = float(self.settings["probability_floor"])
        posterior = hypothesis_posterior({h: p[:-1] for h, p in policy.items()}, moves, floor)
        next_step = {h: float(p[-1]) for h, p in policy.items()}
        p_up = min(1.0, max(0.0, marginal_up(posterior, next_step)))
        prediction = Prediction.from_distribution({"UP": p_up, "DOWN": 1.0 - p_up}, self.domain.action_space.labels)
        prediction.details = {
            "explanation": self._explain(prediction, moves, posterior, next_step, rationales),
            "probability_source": "bip_alm",
            "states": states,
            "observed_moves": moves,
            "hypothesis_posterior": posterior,
            "next_step_up": next_step,
        }
        return prediction

    def _label_news(self, instance, window):
        blocks = []
        for index, day in enumerate(window):
            posts = [p for p in day.get("posts", []) if isinstance(p, str) and p.strip()]
            body = "\n".join("- " + p.strip() for p in posts) if posts else "(no posts)"
            blocks.append('<Day name="Day %d">\n%s\n</Day>' % (index + 1, body))
        names = ["Day %d" % (i + 1) for i in range(len(window))]
        schema = {name: {"news_polarity": " | ".join(POLARITIES), "event_anticipation": " | ".join(ANTICIPATION)}
                  for name in names}
        prompt = render_prompt("bip_alm_news", self.domain, DAY_POSTS="\n".join(blocks),
                               DAY_SCHEMA=json.dumps(schema))

        def validate(obj):
            days = obj.get("days")
            if not isinstance(days, dict):
                return "missing 'days' object"
            for name in names:
                entry = days.get(name)
                if not isinstance(entry, dict):
                    return "missing %s" % name
                if news_polarity(entry.get("news_polarity")) not in POLARITIES:
                    return "%s: news_polarity must be one of %s" % (name, POLARITIES)
                if str(entry.get("event_anticipation", "")).strip().lower() not in ANTICIPATION:
                    return "%s: event_anticipation must be yes or no" % name
            return None

        obj, _ = self.llm.chat_json(user_message(prompt), validate=validate,
                                    attempts=int(self.settings["json_attempts"]),
                                    seed=derive_seed(self.seed, self.name, instance.instance_id, "news"),
                                    temperature=float(self.settings["temperature"]))
        return [{"news_polarity": news_polarity(obj["days"][n]["news_polarity"]),
                 "event_anticipation": str(obj["days"][n]["event_anticipation"]).strip().lower()} for n in names]

    def _policies(self, instance, states):
        names = ["State %d" % s["day"] for s in states]
        state_list = "\n".join(
            "%s (end of Day %d): price momentum = %s; price-volume = %s; volatility = %s; "
            "news polarity = %s; event anticipation = %s" % (
                name, s["day"], s["price_momentum"], s["price_volume"], s["volatility"],
                s["news_polarity"], s["event_anticipation"]) for name, s in zip(names, states))
        schema = json.dumps({name: {"p_up": 0.5} for name in names})

        def validate(obj):
            table = obj.get("next_day_up_probability")
            if not isinstance(table, dict):
                return "missing 'next_day_up_probability' object"
            for name in names:
                entry = table.get(name)
                value = entry.get("p_up") if isinstance(entry, dict) else entry
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
                    return "%s: p_up must be a probability" % name
            return None

        def call(hypothesis):
            goal, goal_text, belief, belief_text = hypothesis
            key = hypothesis_key(goal, belief)
            prompt = render_prompt("bip_alm_policy", self.domain, GOAL="%s (%s)" % (goal, goal_text),
                                   BELIEF="%s (%s)" % (belief, belief_text), STATE_LIST=state_list,
                                   STATE_SCHEMA=schema)
            obj, _ = self.llm.chat_json(user_message(prompt), validate=validate,
                                        attempts=int(self.settings["json_attempts"]),
                                        seed=derive_seed(self.seed, self.name, instance.instance_id, "policy", key),
                                        temperature=float(self.settings["temperature"]))
            table = obj["next_day_up_probability"]
            probs = [float(table[n]["p_up"] if isinstance(table[n], dict) else table[n]) for n in names]
            rationale = obj.get("rationale", "")
            return key, probs, rationale if isinstance(rationale, str) else ""

        if self.workers > 1:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = [pool.submit(contextvars.copy_context().run, call, h) for h in HYPOTHESES]
                results = [f.result() for f in futures]
        else:
            results = [call(h) for h in HYPOTHESES]
        return {k: p for k, p, _ in results}, {k: r for k, _, r in results}

    def _explain(self, prediction, moves, posterior, next_step, rationales):
        best = max(posterior, key=lambda h: posterior[h])
        goal, belief = best.split("/")
        belief_text = dict(BELIEFS)[belief]
        text = ("Inverse planning over %d goal-belief hypotheses. Observed moves: %s. Most probable hypothesis: "
                "%s intent, and %s (posterior %.2f), implying P(up next) = %.2f. "
                "Marginal prediction: %s with probability %.2f." % (
                    len(posterior), ", ".join(moves) if moves else "none", goal, belief_text,
                    posterior[best], next_step[best], prediction.action, prediction.confidence))
        if rationales.get(best):
            text += " " + rationales[best].strip()
        return text
