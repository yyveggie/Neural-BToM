from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.llm import CallRecorder, LLMClient, llm_tags
from core.types import Prediction

logger = logging.getLogger("neural_btom.prequential")

PREDICTIONS = "predictions.jsonl"
OUTCOMES = "outcomes.jsonl"
STATE = "state.json"
RUN_CONFIG = "run_config.json"
DONE = "DONE"
LOCK = "LOCK"


@dataclass
class RunSummary:
    run_dir: str
    method: str
    seed: int
    instances: int
    observed: int
    accuracy: Optional[float]
    finished: bool
    llm_usage: Dict[str, int]


def stream_fingerprint(stream):
    h = hashlib.sha256()
    for item in stream:
        h.update(("%s\t%d\n" % (item.instance.instance_id, item.instance.release_step)).encode("utf-8"))
    return h.hexdigest()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _repair_jsonl(path):
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return
    try:
        json.loads(lines[-1])
        return
    except json.JSONDecodeError:
        logger.warning("%s: dropping a torn final line", path)
        lines.pop()
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(line + "\n" for line in lines))
        f.flush()
        os.fsync(f.fileno())


def _append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _write_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _acquire_lock(run_dir):
    path = os.path.join(run_dir, LOCK)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as f:
                f.write(str(os.getpid()))
            return path
        except FileExistsError:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    pid = int(f.read().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and pid != os.getpid():
                try:
                    os.kill(pid, 0)
                    raise RuntimeError("%s is being written by process %d" % (run_dir, pid))
                except ProcessLookupError:
                    pass
                except PermissionError:
                    raise RuntimeError("%s is locked by process %d" % (run_dir, pid))
            logger.warning("%s: removing stale lock of process %d", run_dir, pid)
            os.remove(path)
    raise RuntimeError("could not lock %s" % run_dir)


def _llm_clients(predictor):
    found: List[LLMClient] = []
    for value in vars(predictor).values():
        if isinstance(value, LLMClient) and all(value is not c for c in found):
            found.append(value)
    return found


def _tagged(fn, tags, *args):
    with llm_tags(**tags):
        return fn(*args)


def _validate_stream(stream):
    seen = set()
    previous = None
    for item in stream:
        inst = item.instance
        if inst.instance_id in seen:
            raise ValueError("duplicate instance id %s" % inst.instance_id)
        seen.add(inst.instance_id)
        if previous is not None and inst.release_step < previous:
            raise ValueError("stream is not sorted by release_step at %s" % inst.instance_id)
        previous = inst.release_step


def run_prequential(predictor, stream, run_dir, seed, *, run_config=None, llm_usage=None, progress=True, workers=1):
    _validate_stream(stream)
    os.makedirs(run_dir, exist_ok=True)
    lock = _acquire_lock(run_dir)
    try:
        return _run_locked(predictor, stream, run_dir, seed, run_config, llm_usage, progress, workers)
    finally:
        os.remove(lock)


def _run_locked(predictor, stream, run_dir, seed, run_config, llm_usage, progress, workers):
    fingerprint = stream_fingerprint(stream)
    config_path = os.path.join(run_dir, RUN_CONFIG)
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("stream_fingerprint") != fingerprint or existing.get("method") != predictor.name \
                or int(existing.get("seed", -1)) != int(seed):
            raise RuntimeError("%s holds a different run (method/seed/stream); refusing to mix results" % run_dir)
    else:
        _write_json_atomic(config_path, {"method": predictor.name, "seed": int(seed), "instances": len(stream),
                                         "stream_fingerprint": fingerprint, "created_at": _now(),
                                         "config": run_config or {}})

    predictions_path = os.path.join(run_dir, PREDICTIONS)
    outcomes_path = os.path.join(run_dir, OUTCOMES)
    state_path = os.path.join(run_dir, STATE)
    if os.path.exists(os.path.join(run_dir, DONE)):
        return _summary(run_dir, predictor, seed, stream, llm_usage, finished=True)

    recorder = CallRecorder(os.path.join(run_dir, "llm_calls"))
    clients = _llm_clients(predictor)
    for client in clients:
        client.recorder = recorder
    try:
        return _run_steps(predictor, stream, run_dir, seed, llm_usage, progress, workers,
                          predictions_path, outcomes_path, state_path)
    finally:
        for client in clients:
            client.recorder = None
        recorder.close()


def _run_steps(predictor, stream, run_dir, seed,
               llm_usage, progress, workers,
               predictions_path, outcomes_path, state_path):
    base_tags = {"method": predictor.name, "seed": int(seed)}

    def tags(i, phase):
        inst = stream[i].instance
        return dict(base_tags, phase=phase, instance_id=inst.instance_id, release_step=inst.release_step)

    with llm_tags(phase="setup", **base_tags):
        predictor.start_run(run_dir, seed)
    _repair_jsonl(predictions_path)
    _repair_jsonl(outcomes_path)
    observed = 0
    if os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        observed = int(state["observed"])
        predictor.load_state_dict(state.get("predictor", {}))
        outcomes = _read_jsonl(outcomes_path)
        if len(outcomes) == observed - 1 and state.get("last_outcome"):
            _append_jsonl(outcomes_path, state["last_outcome"])
        elif len(outcomes) != observed:
            raise RuntimeError("%s: %d outcome lines but state says %d observed" % (run_dir, len(outcomes), observed))

    committed: Dict[int, Prediction] = {}
    for record in _read_jsonl(predictions_path):
        t = int(record["t"])
        if t != len(committed) or stream[t].instance.instance_id != record["instance_id"]:
            raise RuntimeError("%s: predictions.jsonl does not match the stream at t=%d" % (run_dir, t))
        committed[t] = Prediction.from_record(record)
    if len(committed) < observed:
        raise RuntimeError("%s: fewer committed predictions than observed outcomes" % run_dir)
    if observed or committed:
        logger.info("resuming %s: %d committed, %d observed", run_dir, len(committed), observed)

    correct_so_far = sum(1 for o in _read_jsonl(outcomes_path) if o.get("correct"))
    started = time.time()
    t = 0
    while t < len(stream):
        step = stream[t].instance.release_step
        end = t
        while end < len(stream) and stream[end].instance.release_step == step:
            end += 1
        if end <= observed:
            t = end
            continue
        pending = [i for i in range(t, end) if i not in committed]

        def commit(i, prediction):
            instance = stream[i].instance
            record = {"t": i, "instance_id": instance.instance_id, "release_step": instance.release_step,
                      "meta": instance.public_meta()}
            record.update(prediction.to_record())
            record["committed_at"] = _now()
            _append_jsonl(predictions_path, record)
            committed[i] = prediction

        if workers > 1 and len(pending) > 1:
            pool = ThreadPoolExecutor(max_workers=min(workers, len(pending)))
            futures = {i: pool.submit(_tagged, predictor.predict, tags(i, "predict"), stream[i].instance)
                       for i in pending}
            try:
                for i in pending:
                    commit(i, futures[i].result())
            finally:
                for future in futures.values():
                    future.cancel()
                pool.shutdown(wait=True)
        else:
            for i in pending:
                commit(i, _tagged(predictor.predict, tags(i, "predict"), stream[i].instance))
        to_observe = list(range(max(t, observed), end))
        prepared: Dict[int, Any] = {}
        if workers > 1 and len(to_observe) > 1:
            pool = ThreadPoolExecutor(max_workers=min(workers, len(to_observe)))
            futures = {i: pool.submit(_tagged, predictor.prepare_observe, tags(i, "observe"), stream[i].instance,
                                      committed[i], stream[i].label)
                       for i in to_observe}
            try:
                for i in to_observe:
                    prepared[i] = futures[i].result()
            finally:
                for future in futures.values():
                    future.cancel()
                pool.shutdown(wait=True)
        for i in to_observe:
            item = stream[i]
            prediction = committed[i]
            if i in prepared:
                prep = prepared[i]
            else:
                prep = _tagged(predictor.prepare_observe, tags(i, "observe"), item.instance, prediction, item.label)
            update = _tagged(predictor.finish_observe, tags(i, "observe"), item.instance, prediction, item.label, prep)
            outcome = {"t": i, "instance_id": item.instance.instance_id, "label": item.label,
                       "correct": prediction.action == item.label, "observe": update, "observed_at": _now()}
            observed = i + 1
            _write_json_atomic(state_path, {"observed": observed, "predictor": predictor.state_dict(),
                                            "last_outcome": outcome})
            _append_jsonl(outcomes_path, outcome)
            correct_so_far += int(outcome["correct"])
            if progress:
                elapsed = time.time() - started
                logger.info("[%d/%d] %s pred=%s (%.3f) label=%s | acc=%.4f | %.0fs",
                            observed, len(stream), item.instance.instance_id, prediction.action,
                            prediction.confidence, item.label, correct_so_far / observed, elapsed)
        t = end

    summary = _summary(run_dir, predictor, seed, stream, llm_usage, finished=True)
    _write_json_atomic(os.path.join(run_dir, DONE), asdict(summary))
    return summary


def _summary(run_dir, predictor, seed, stream, llm_usage, finished):
    outcomes = _read_jsonl(os.path.join(run_dir, OUTCOMES))
    accuracy = sum(1 for o in outcomes if o["correct"]) / len(outcomes) if outcomes else None
    return RunSummary(run_dir=run_dir, method=predictor.name, seed=int(seed), instances=len(stream),
                      observed=len(outcomes), accuracy=accuracy, finished=finished,
                      llm_usage=dict(llm_usage or {}))
