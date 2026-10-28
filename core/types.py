from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Instance:
    instance_id: str
    domain: str
    environment: str
    release_step: int
    meta: Dict[str, Any] = field(default_factory=dict)

    def public_meta(self):
        return {k: v for k, v in self.meta.items() if not k.startswith("_")}


@dataclass(frozen=True)
class LabeledInstance:
    instance: Instance
    label: str


@dataclass
class Prediction:
    distribution: Dict[str, float]
    action: str
    confidence: float
    details: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_distribution(cls, distribution, labels, details=None):
        dist = {label: float(distribution.get(label, 0.0)) for label in labels}
        total = sum(dist.values())
        if total <= 0:
            raise ValueError("distribution has no probability mass")
        dist = {label: p / total for label, p in dist.items()}
        action = max(labels, key=lambda label: (dist[label], -list(labels).index(label)))
        return cls(distribution=dist, action=action, confidence=dist[action], details=details or {})

    def to_record(self):
        return {"distribution": self.distribution, "action": self.action,
                "confidence": self.confidence, "details": self.details}

    @classmethod
    def from_record(cls, record):
        return cls(distribution=dict(record["distribution"]), action=record["action"],
                   confidence=float(record["confidence"]), details=record.get("details", {}))


class Predictor:
    name = "predictor"
    adaptive = False

    def start_run(self, run_dir, seed):
        pass

    def predict(self, instance):
        raise NotImplementedError

    def observe(self, instance, prediction, label):
        return {}

    def prepare_observe(self, instance, prediction, label):
        return None

    def finish_observe(self, instance, prediction, label, prepared):
        return self.observe(instance, prediction, label)

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass


@dataclass
class StockDay:
    split: str
    day_in_split: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    label: Optional[int]
    posts: List[str] = field(default_factory=list)


@dataclass
class StockSeries:
    dataset: str
    stock: str
    days: List[StockDay] = field(default_factory=list)

    def closes(self):
        return [d.close for d in self.days]

    def indices_in_split(self, split):
        return [i for i, d in enumerate(self.days) if d.split == split]
