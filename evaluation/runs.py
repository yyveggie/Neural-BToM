from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger("neural_btom.evaluation")

_SEED_DIR = re.compile(r"^seed(\d+)$")
GroupKey = Tuple[str, str, str, str]


class RunFormatError(ValueError):
    pass


@dataclass(frozen=True)
class RunInfo:
    run_dir: str
    domain: str
    dataset: str
    split: str
    method: str
    seed: int
    complete: bool

    @property
    def key(self):
        return (self.domain, self.dataset, self.split, self.method)


def discover_runs(runs_dir):
    found: List[RunInfo] = []
    if not os.path.isdir(runs_dir):
        return found
    for root, dirs, files in os.walk(runs_dir):
        dirs.sort()
        match = _SEED_DIR.match(os.path.basename(root))
        if not match or "predictions.jsonl" not in files:
            continue
        parts = os.path.relpath(root, runs_dir).split(os.sep)
        if len(parts) != 5:
            logger.warning("ignoring %s: expected <domain>/<dataset>/<split>/<method>/seed<k>", root)
            continue
        domain, dataset, split, method, _ = parts
        found.append(RunInfo(root, domain, dataset, split, method, int(match.group(1)),
                             os.path.exists(os.path.join(root, "DONE"))))
    return sorted(found, key=lambda r: (r.key, r.seed))


def iter_jsonl(path):
    if not os.path.exists(path):
        return
    pending: Optional[Tuple[int, str]] = None
    with open(path, "r", encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            if pending is not None:
                try:
                    yield json.loads(pending[1])
                except json.JSONDecodeError:
                    raise RunFormatError("corrupt line %d in %s" % (pending[0], path))
            pending = (number, line)
    if pending is not None:
        try:
            yield json.loads(pending[1])
        except json.JSONDecodeError:
            logger.warning("skipping truncated last line of %s", path)


def read_jsonl(path):
    return list(iter_jsonl(path))


def read_run_config(run_dir):
    path = os.path.join(run_dir, "run_config.json")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _by_t(rows, path):
    indexed: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        t = int(row["t"])
        if t in indexed:
            raise RunFormatError("duplicate t=%d in %s" % (t, path))
        indexed[t] = row
    return indexed


Projection = Callable[[Dict[str, Any], Dict[str, Any], bool], Dict[str, Any]]


def _joined(run_dir, include_incomplete, project):
    complete = os.path.exists(os.path.join(run_dir, "DONE"))
    if not complete and not include_incomplete:
        raise RunFormatError("%s is incomplete (no DONE marker)" % run_dir)
    pred_path = os.path.join(run_dir, "predictions.jsonl")
    out_path = os.path.join(run_dir, "outcomes.jsonl")
    outcomes = _by_t(read_jsonl(out_path), out_path)
    records: Dict[int, Dict[str, Any]] = {}
    committed: Set[int] = set()
    for p in iter_jsonl(pred_path):
        t = int(p["t"])
        if t in committed:
            raise RunFormatError("duplicate t=%d in %s" % (t, pred_path))
        committed.add(t)
        o = outcomes.get(t)
        if o is None:
            continue
        if p["instance_id"] != o["instance_id"]:
            raise RunFormatError("%s: instance mismatch at t=%d" % (run_dir, t))
        correct = p["action"] == o["label"]
        if bool(o.get("correct", correct)) != correct:
            raise RunFormatError("%s: stored correctness disagrees with action == label at t=%d" % (run_dir, t))
        records[t] = project(p, o, correct)
    orphan = sorted(set(outcomes) - committed)
    if orphan:
        raise RunFormatError("%s has outcomes without a committed prediction (t=%s)" % (run_dir, orphan[:5]))
    pending = sorted(committed - set(outcomes))
    if pending:
        if complete:
            raise RunFormatError("%s is marked DONE but %d predictions have no outcome" % (run_dir, len(pending)))
        logger.warning("%s: skipping %d committed predictions without a revealed label", run_dir, len(pending))
    return [records[t] for t in sorted(records)]


def load_run(run_dir, include_details=False, include_incomplete=False):
    def project(p, o, correct):
        record = {"t": int(p["t"]), "instance_id": p["instance_id"], "release_step": p.get("release_step"),
                  "meta": p.get("meta", {}), "distribution": p["distribution"], "action": p["action"],
                  "confidence": float(p["confidence"]), "label": o["label"], "correct": correct}
        if include_details:
            record["details"] = p.get("details", {})
            record["observe"] = o.get("observe", {})
        return record

    return _joined(run_dir, include_incomplete, project)


def load_run_chains(run_dir, include_incomplete=False):
    def project(p, o, correct):
        chains = []
        for chain in (p.get("details") or {}).get("chains") or []:
            chains.append({"chain_id": chain.get("chain_id"), "action": chain["action"],
                           "mean_entropy": float(chain["mean_entropy"])})
        adaptation = ((o.get("observe") or {}).get("adaptation")) or {}
        reason = str(adaptation.get("reason", ""))
        return {"t": int(p["t"]), "instance_id": p["instance_id"], "label": o["label"], "action": p["action"],
                "correct": correct, "chains": chains,
                "adaptation": {"enabled": bool(adaptation) and reason != "disabled",
                               "triggered": bool(adaptation.get("triggered", False)), "reason": reason}}

    return _joined(run_dir, include_incomplete, project)


def load_runs(runs_dir, include_incomplete=False, include_details=False):
    groups: Dict[GroupKey, Dict[int, List[Dict[str, Any]]]] = {}
    for info in discover_runs(runs_dir):
        if not info.complete and not include_incomplete:
            logger.warning("skipping incomplete run %s (use include_incomplete to load it)", info.run_dir)
            continue
        records = load_run(info.run_dir, include_details=include_details, include_incomplete=True)
        if not records:
            logger.warning("skipping empty run %s", info.run_dir)
            continue
        groups.setdefault(info.key, {})[info.seed] = records
    return groups


def load_run_configs(runs_dir, include_incomplete=False):
    configs: Dict[GroupKey, Dict[int, Dict[str, Any]]] = {}
    for info in discover_runs(runs_dir):
        if info.complete or include_incomplete:
            configs.setdefault(info.key, {})[info.seed] = read_run_config(info.run_dir)
    return configs


def load_chain_runs(runs_dir, include_incomplete=False, accept=None):
    groups: Dict[GroupKey, Dict[int, List[Dict[str, Any]]]] = {}
    for info in discover_runs(runs_dir):
        if (not info.complete and not include_incomplete) or (accept is not None and not accept(info.key)):
            continue
        records = load_run_chains(info.run_dir, include_incomplete=True)
        if records:
            groups.setdefault(info.key, {})[info.seed] = records
    return groups


def backbone_model(run_config):
    if not isinstance(run_config, dict):
        return None
    for holder in (run_config.get("config"), run_config):
        backbone = holder.get("backbone") if isinstance(holder, dict) else None
        model = backbone.get("model") if isinstance(backbone, dict) else None
        if model:
            return str(model)
    return None


def run_probability_source(run_dir):
    for record in iter_jsonl(os.path.join(run_dir, "predictions.jsonl")):
        source = (record.get("details") or {}).get("probability_source")
        return None if source is None else str(source)
    return None


def load_probability_sources(runs_dir, include_incomplete=False):
    sources: Dict[GroupKey, Set[str]] = {}
    for info in discover_runs(runs_dir):
        if info.complete or include_incomplete:
            source = run_probability_source(info.run_dir)
            if source:
                sources.setdefault(info.key, set()).add(source)
    return sources


def config_delta(run_config):
    value = (((run_config or {}).get("config") or {}).get("neural_btom") or {}).get("delta")
    return None if value is None else float(value)


def run_dir_for(runs_dir, domain, dataset, split, method, seed):
    return os.path.join(runs_dir, domain, dataset, split, method, "seed%d" % seed)


def infer_domain(run_dir, records=None):
    parts = os.path.normpath(os.path.abspath(run_dir)).split(os.sep)
    for name in ("finance", "psychiatry"):
        if len(parts) >= 6 and parts[-5] == name:
            return name
    config_domain = read_run_config(run_dir).get("domain")
    if config_domain in ("finance", "psychiatry"):
        return config_domain
    if records and {r["label"] for r in records} <= {"UP", "DOWN"}:
        return "finance"
    return "psychiatry"


def domain_labels(domain):
    try:
        from core.domains import finance_domain, psychiatry_domain
        spec = finance_domain() if domain == "finance" else psychiatry_domain()
        return list(spec.action_space.labels)
    except Exception as exc:
        logger.warning("label order of %s unavailable (%s); using the labels found in the runs", domain, exc)
        return ["UP", "DOWN"] if domain == "finance" else []
