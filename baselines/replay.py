from __future__ import annotations

import csv
import json
from typing import Dict, Optional, Tuple

from core.types import Prediction, Predictor


class ReplayBaseline(Predictor):
    adaptive = False

    def __init__(self, name, predictions_path, labels, positive_label="UP", **kwargs):
        self.name = name
        self.labels = list(labels)
        self.positive_label = positive_label
        self.path = predictions_path
        self.table: Dict[Tuple[Optional[int], str], Tuple[Dict[str, float], str]] = {}
        self.seed: Optional[int] = None
        for row in self._rows(predictions_path):
            self._add(row)

    def start_run(self, run_dir, seed):
        self.seed = int(seed)

    def predict(self, instance):
        entry = self.table.get((self.seed, instance.instance_id)) or self.table.get((None, instance.instance_id))
        if entry is None:
            raise KeyError("%s: no external prediction for seed %s, instance %s in %s"
                           % (self.name, self.seed, instance.instance_id, self.path))
        dist, source = entry
        return Prediction.from_distribution(dist, self.labels, {"explanation": "", "probability_source": source})

    @staticmethod
    def _rows(path):
        with open(path, "r", encoding="utf-8") as f:
            if path.endswith((".jsonl", ".json")):
                return [json.loads(line) for line in f if line.strip()]
            return list(csv.DictReader(f))

    def _add(self, row):
        instance_id = str(row.get("instance_id") or "").strip()
        if not instance_id:
            raise ValueError("%s: row without instance_id in %s" % (self.name, self.path))
        raw_seed = row.get("seed")
        seed = None if raw_seed in (None, "") else int(raw_seed)
        dist, source = self._distribution(row)
        key = (seed, instance_id)
        if key in self.table:
            raise ValueError("%s: duplicate prediction for seed %s, instance %s" % (self.name, seed, instance_id))
        self.table[key] = (dist, source)

    def _distribution(self, row):
        raw = row.get("distribution")
        if raw not in (None, ""):
            dist = json.loads(raw) if isinstance(raw, str) else dict(raw)
            unknown = set(dist) - set(self.labels)
            if unknown:
                raise ValueError("%s: unknown labels %s" % (self.name, sorted(unknown)))
            return {label: float(dist.get(label, 0.0)) for label in self.labels}, "external"
        if row.get("prob_up") not in (None, ""):
            if len(self.labels) != 2 or self.positive_label not in self.labels:
                raise ValueError("%s: prob_up needs a binary action space with label %s" % (self.name, self.positive_label))
            p = float(row["prob_up"])
            if not 0.0 <= p <= 1.0:
                raise ValueError("%s: prob_up %r is not a probability" % (self.name, row["prob_up"]))
            negative = [label for label in self.labels if label != self.positive_label][0]
            return {self.positive_label: p, negative: 1.0 - p}, "external"
        hard = row.get("prediction")
        if hard not in (None, ""):
            label = str(hard).strip()
            if label in ("1", "0") and len(self.labels) == 2 and self.positive_label in self.labels:
                negative = [x for x in self.labels if x != self.positive_label][0]
                label = self.positive_label if label == "1" else negative
            if label not in self.labels:
                raise ValueError("%s: unknown label %r" % (self.name, hard))
            return {x: (1.0 if x == label else 0.0) for x in self.labels}, "external-hard"
        raise ValueError("%s: row needs 'distribution', 'prob_up' or 'prediction'" % self.name)
