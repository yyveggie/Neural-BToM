from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List


_ICD_CODE = re.compile(r"^F(\d{2})(?:\.\d+)?$", re.IGNORECASE)
_ICD_RANGE = re.compile(r"^F(\d{2})-F(\d{2})$", re.IGNORECASE)


@dataclass(frozen=True)
class ActionCandidate:
    key: str
    label: str
    description: str = ""


class ActionSpace:
    def __init__(self, candidates):
        if len(candidates) < 2:
            raise ValueError("an action space needs at least two candidates")
        keys = [c.key.upper() for c in candidates]
        labels = [c.label.upper() for c in candidates]
        if len(set(keys)) != len(keys) or len(set(labels)) != len(labels):
            raise ValueError("candidate keys and labels must be unique")
        self.candidates: List[ActionCandidate] = list(candidates)

    @property
    def labels(self):
        return [c.label for c in self.candidates]

    @property
    def keys(self):
        return [c.key for c in self.candidates]

    def __len__(self):
        return len(self.candidates)

    def listing(self):
        lines = []
        for c in self.candidates:
            name = c.key if c.key == c.label else "%s = %s" % (c.key, c.label)
            lines.append("- %s: %s" % (name, c.description) if c.description else "- %s" % name)
        return "\n".join(lines)

    def options(self):
        return " | ".join(self.keys)

    def candidate(self, label):
        for c in self.candidates:
            if c.label == label:
                return c
        raise KeyError(label)

    def describe(self, label):
        c = self.candidate(label)
        if c.key == c.label:
            return c.key
        return "%s = %s (%s)" % (c.key, c.label, c.description) if c.description else "%s = %s" % (c.key, c.label)

    def parse(self, value):
        if value is None:
            return None
        text = str(value).strip().strip("\"'").strip()
        if not text:
            return None
        upper = text.upper()
        for c in self.candidates:
            if upper == c.key.upper() or upper == c.label.upper():
                return c.label
        lead = re.match(r"^([A-Za-z0-9.\-]+)\s*[:)\]—–-]", text)
        first = lead.group(1) if lead else re.split(r"[\s,;(]", text)[0]
        first_up = first.upper().rstrip(".")
        for c in self.candidates:
            if first_up == c.label.upper():
                return c.label
            if first_up == c.key.upper() and (lead or len(c.key) > 1):
                return c.label
        code = _ICD_CODE.match(first_up)
        if code:
            number = int(code.group(1))
            for c in self.candidates:
                exact = _ICD_CODE.match(c.label.upper())
                if exact and int(exact.group(1)) == number:
                    return c.label
                span = _ICD_RANGE.match(c.label.upper())
                if span and int(span.group(1)) <= number <= int(span.group(2)):
                    return c.label
        for c in self.candidates:
            if c.description and upper == c.description.upper():
                return c.label
        return None

    def distribution_from_top(self, top):
        mass = {c.label: 0.0 for c in self.candidates}
        for token, logprob in top:
            t = token.strip().strip("\"'").strip().upper()
            if not t:
                continue
            hits = [c for c in self.candidates if c.key.upper().startswith(t)]
            if len(hits) == 1:
                mass[hits[0].label] += math.exp(logprob)
        total = sum(mass.values())
        if total <= 0:
            return None
        return {label: m / total for label, m in mass.items()}


def locate_value_token(tokens, field):
    joined = "".join(t.token for t in tokens)
    matches = list(re.finditer(r'"%s"\s*:\s*"' % re.escape(field), joined))
    if not matches:
        return None
    value_start = matches[-1].end()
    offset = 0
    for index, tok in enumerate(tokens):
        end = offset + len(tok.token)
        if offset <= value_start < end:
            if tok.token[value_start - offset:].strip():
                return index
            return index + 1 if index + 1 < len(tokens) else None
        offset = end
    return None
