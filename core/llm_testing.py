from __future__ import annotations

import json
import math
import random
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple, Union

_SCHEMA = re.compile(r"<JSONSchema>(.*?)</JSONSchema>", re.S)
_TOKEN = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)
_WORDS = ("signal", "volume", "trend", "belief", "risk", "evidence", "context", "pattern",
          "expectation", "pressure", "symptom", "history", "stress", "mood", "sleep", "support")

TokenSpec = Tuple[str, float, Sequence[Tuple[str, float]]]
ResponderResult = Union[str, Tuple[str, Sequence[TokenSpec]]]


def pseudo_tokenize(text):
    return _TOKEN.findall(text)


def schema_options(prompt):
    m = _SCHEMA.search(prompt)
    if not m:
        return []
    found: List[str] = []
    for literal in re.findall(r'"([^"]*\|[^"]*)"', m.group(1)):
        found.extend(o.strip() for o in literal.split("|") if o.strip())
    return found


class SchemaResponder:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def __call__(self, kwargs):
        prompt = kwargs["messages"][-1]["content"]
        m = _SCHEMA.search(prompt)
        if not m:
            return json.dumps({"answer": self._sentence()})
        example = json.loads(m.group(1))
        ids = re.findall(r'ID="([^"]+)"', prompt)
        return json.dumps(self._fill(example, ids, None), ensure_ascii=False)

    def _fill(self, node, ids, key):
        if isinstance(node, dict):
            out = {k: self._fill(v, ids, k) for k, v in node.items()}
            numeric = [v for v in out.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if out and len(numeric) == len(out) and len(out) > 1:
                total = sum(numeric) or 1.0
                out = {k: v / total for k, v in out.items()}
            return out
        if isinstance(node, list):
            return [self._fill(node[0], ids, key)] if node else []
        if isinstance(node, bool):
            return self.rng.random() < 0.5
        if isinstance(node, (int, float)):
            return round(self.rng.uniform(0.05, 0.95), 3)
        if isinstance(node, str):
            if "|" in node:
                return self.rng.choice([o.strip() for o in node.split("|") if o.strip()])
            if re.search(r"\sOR\s", node):
                return self.rng.choice([o.strip() for o in re.split(r"\s+OR\s+", node)])
            if key is not None and (key.endswith("_id") or "ID_IF_MODIFY" in node):
                return self.rng.choice(ids) if ids and self.rng.random() < 0.7 else ""
            return self._sentence()
        return node

    def _sentence(self):
        return " ".join(self.rng.choice(_WORDS) for _ in range(self.rng.randint(6, 14))) + "."


class FakeOpenAI:
    def __init__(self, responder=None, seed=0, fail_times=0, omit_logprobs_times=0):
        self.responder = responder or SchemaResponder(seed)
        self.rng = random.Random(seed + 1)
        self.fail_times = fail_times
        self.omit_logprobs_times = omit_logprobs_times
        self.calls: List[Dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("simulated transient outage")
        result = self.responder(kwargs)
        if isinstance(result, tuple):
            text, specs = result
        else:
            text, specs = result, None
        logprobs = None
        if kwargs.get("logprobs"):
            if self.omit_logprobs_times > 0:
                self.omit_logprobs_times -= 1
            else:
                if specs is None:
                    specs = self._random_specs(text, kwargs)
                logprobs = SimpleNamespace(content=[
                    SimpleNamespace(token=tok, logprob=lp, bytes=None,
                                    top_logprobs=[SimpleNamespace(token=a, logprob=alp, bytes=None) for a, alp in alts])
                    for tok, lp, alts in specs])
        prompt = kwargs["messages"][-1]["content"]
        choice = SimpleNamespace(message=SimpleNamespace(content=text, role="assistant"),
                                 logprobs=logprobs, finish_reason="stop", index=0)
        usage = SimpleNamespace(prompt_tokens=len(prompt) // 4, completion_tokens=len(pseudo_tokenize(text)))
        return SimpleNamespace(choices=[choice], usage=usage, model=kwargs.get("model", "fake"))

    def _random_specs(self, text, kwargs):
        k = int(kwargs.get("top_logprobs", 5))
        options = schema_options(kwargs["messages"][-1]["content"])
        specs: List[TokenSpec] = []
        for tok in pseudo_tokenize(text):
            p = self.rng.uniform(0.45, 0.99)
            alts = [(tok, math.log(p))]
            pool = [o for o in options if o != tok] if tok in options else []
            pool += [w for w in ("the", "a", "of", ",", ".", "and", "to") if w != tok]
            rest = 1.0 - p
            for alt in pool[: max(0, k - 1)]:
                q = rest * self.rng.uniform(0.2, 0.7)
                rest -= q
                alts.append((alt, math.log(max(q, 1e-12))))
            specs.append((tok, alts[0][1], alts))
        return specs
