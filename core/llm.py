from __future__ import annotations

import contextlib
import contextvars
import glob
import gzip
import json
import logging
import math
import os
import random
import re
import shutil
import threading
import time
import uuid
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("neural_btom.llm")

_CALL_TAGS: "contextvars.ContextVar[Dict[str, Any]]" = contextvars.ContextVar("llm_call_tags", default={})


@contextlib.contextmanager
def llm_tags(**tags):
    token = _CALL_TAGS.set(dict(_CALL_TAGS.get(), **tags))
    try:
        yield
    finally:
        _CALL_TAGS.reset(token)


def current_tags():
    return dict(_CALL_TAGS.get())


class DiskSpaceError(RuntimeError):
    pass


class CallRecorder:
    def __init__(self, directory, min_free_gb=5.0):
        os.makedirs(directory, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.path = os.path.join(directory, "%s.%d.jsonl.gz" % (stamp, os.getpid()))
        self.min_free_gb = min_free_gb
        self.records = 0
        self._lock = threading.Lock()
        self._file = gzip.open(self.path, "at", encoding="utf-8")
        self._check_disk()

    def write(self, record):
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            if self._file is None:
                return
            self._file.write(line + "\n")
            self._file.flush()
            self.records += 1
            if self.records % 1000 == 0:
                self._check_disk()

    def _check_disk(self):
        free_gb = shutil.disk_usage(os.path.dirname(self.path)).free / 1e9
        if free_gb < self.min_free_gb:
            raise DiskSpaceError("only %.1f GB free (< %.1f GB): stopping before the disk fills up"
                                 % (free_gb, self.min_free_gb))

    def close(self):
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None


def iter_call_records(run_dir):
    for path in sorted(glob.glob(os.path.join(run_dir, "llm_calls", "*.jsonl.gz"))):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.endswith("\n"):
                        yield json.loads(line)
        except (EOFError, OSError, zlib.error) as exc:
            logger.warning("%s: truncated segment (%s); earlier records were read", path, exc)


class LLMError(RuntimeError):
    pass


class InvalidOutputError(LLMError):
    pass


class MissingLogprobsError(Exception):
    def __init__(self, message, text=""):
        super().__init__(message)
        self.text = text


def _now():
    return datetime.now(timezone.utc).isoformat()


def _response_record(response):
    return {"text": response.text, "finish_reason": response.finish_reason, "model": response.model,
            "usage": response.usage,
            "tokens": [[t.token, t.logprob, [[alt, lp] for alt, lp in t.top]] for t in response.tokens]}


@dataclass
class TokenLogprob:
    token: str
    logprob: float
    top: List[Tuple[str, float]] = field(default_factory=list)


@dataclass
class LLMResponse:
    text: str
    tokens: List[TokenLogprob]
    model: str = ""
    finish_reason: str = ""
    usage: Dict[str, int] = field(default_factory=dict)
    call_id: str = ""


def token_entropy(top):
    probs = [math.exp(lp) for _, lp in top]
    total = sum(probs)
    if total <= 0:
        return None
    return -sum((p / total) * math.log(p / total) for p in probs if p > 0)


def entropy_totals(tokens):
    total, count = 0.0, 0
    for tok in tokens:
        if not tok.top:
            continue
        h = token_entropy(tok.top)
        if h is None:
            continue
        total += h
        count += 1
    return total, count


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_json_object(text):
    cleaned = _FENCE.sub("", text.strip())
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("response is not JSON")
        try:
            obj = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("response is not valid JSON: %s" % exc)
    if not isinstance(obj, dict):
        raise ValueError("response JSON is not an object")
    return obj


def _is_connection_error(exc):
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        import openai
    except ImportError:
        return False
    return isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError))


def _non_retryable_error_types():
    try:
        import openai
    except ImportError:
        return ()
    names = ("BadRequestError", "AuthenticationError", "PermissionDeniedError",
             "NotFoundError", "UnprocessableEntityError")
    return tuple(getattr(openai, n) for n in names if hasattr(openai, n))


class LLMClient:
    def __init__(self, transport, model, *, max_retries=6,
                 base_delay=2.0, max_delay=60.0, top_logprobs=5,
                 timeout=None, provider="openai",
                 supports_seed=True, supports_logprobs=True, supports_json_mode=True,
                 extra_body=None,
                 transport_factory=None, reconnect_after=3):
        self.transport = transport
        self.model = model
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.top_logprobs = top_logprobs
        self.timeout = timeout
        self.provider = provider
        self.supports_seed = supports_seed
        self.supports_logprobs = supports_logprobs
        self.supports_json_mode = supports_json_mode
        self.extra_body = dict(extra_body or {})
        self.transport_factory = transport_factory
        self.reconnect_after = reconnect_after
        self._connection_failures = 0
        self.recorder: Optional[CallRecorder] = None
        self._lock = threading.Lock()
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._non_retryable = _non_retryable_error_types()

    def chat(self, messages, *, temperature=1.0, seed=None, json_mode=True, logprobs=False, max_tokens=None):
        if logprobs and not self.supports_logprobs:
            raise LLMError("provider '%s' is configured without logprob support" % self.provider)
        kwargs: Dict[str, Any] = {"model": self.model, "messages": messages,
                                  "temperature": temperature}
        if seed is not None and self.supports_seed:
            kwargs["seed"] = int(seed)
        if json_mode and self.supports_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = self.top_logprobs
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        if self.timeout:
            kwargs["timeout"] = self.timeout
        if self.extra_body:
            kwargs["extra_body"] = dict(self.extra_body)

        call_id = uuid.uuid4().hex[:16]
        self._record({"type": "request", "call_id": call_id, "time": _now(), "tags": current_tags(),
                      "provider": self.provider,
                      "request": {k: v for k, v in kwargs.items() if k != "timeout"}})
        last_exc: Optional[BaseException] = None
        for attempt in range(self.max_retries + 1):
            started = _now()
            try:
                raw = self.transport.chat.completions.create(**kwargs)
                result = self._convert(raw, logprobs)
            except LLMError:
                raise
            except self._non_retryable as exc:
                self._record_error(call_id, attempt, started, exc)
                raise LLMError("non-retryable API error: %s" % exc) from exc
            except Exception as exc:
                self._record_error(call_id, attempt, started, exc)
                last_exc = exc
                if _is_connection_error(exc):
                    self._note_connection_failure()
                if attempt == self.max_retries:
                    break
                delay = min(self.max_delay, self.base_delay * (2 ** attempt)) * (1 + random.random() * 0.25)
                logger.warning("LLM call failed (%s); retry %d/%d in %.1fs",
                               exc, attempt + 1, self.max_retries, delay)
                time.sleep(delay)
                continue
            self._connection_failures = 0
            result.call_id = call_id
            self._record({"type": "response", "call_id": call_id, "attempt": attempt, "started": started,
                          "finished": _now(), "response": _response_record(result)})
            return result
        raise LLMError("LLM call failed after %d attempts: %s" % (self.max_retries + 1, last_exc)) from last_exc

    def record_rejection(self, response, reason):
        self._record({"type": "rejected", "call_id": response.call_id, "time": _now(), "reason": reason})

    def _record(self, record):
        if self.recorder is not None:
            self.recorder.write(record)

    def _record_error(self, call_id, attempt, started, exc):
        record: Dict[str, Any] = {"type": "error", "call_id": call_id, "attempt": attempt, "started": started,
                                  "finished": _now(), "error": "%s: %s" % (type(exc).__name__, exc)}
        if isinstance(exc, MissingLogprobsError) and exc.text:
            record["response_text"] = exc.text
        self._record(record)

    def chat_json(self, messages, *, validate=None, attempts=3, seed=None, **kwargs):
        errors: List[str] = []
        for attempt in range(attempts):
            attempt_seed = None if seed is None else seed + 7919 * attempt
            response = self.chat(messages, seed=attempt_seed, json_mode=True, **kwargs)
            try:
                obj = parse_json_object(response.text)
                if validate is not None:
                    problem = validate(obj)
                    if problem:
                        raise ValueError(problem)
                return obj, response
            except ValueError as exc:
                errors.append(str(exc))
                self.record_rejection(response, str(exc))
                logger.warning("rejected LLM output (attempt %d/%d): %s", attempt + 1, attempts, exc)
        raise InvalidOutputError("no valid JSON output after %d attempts: %s" % (attempts, "; ".join(errors)))

    def _note_connection_failure(self):
        with self._lock:
            self._connection_failures += 1
            if self.transport_factory is None or self._connection_failures < self.reconnect_after:
                return
            self._connection_failures = 0
            logger.warning("rebuilding the HTTP client after %d consecutive connection failures",
                           self.reconnect_after)
            self.transport = self.transport_factory()

    def _convert(self, raw, want_logprobs):
        choice = raw.choices[0]
        text = choice.message.content or ""
        tokens: List[TokenLogprob] = []
        if want_logprobs:
            content = getattr(getattr(choice, "logprobs", None), "content", None)
            if not content:
                raise MissingLogprobsError("endpoint returned no logprobs although they were requested", text)
            for item in content:
                top = [(alt.token, float(alt.logprob)) for alt in (item.top_logprobs or [])]
                tokens.append(TokenLogprob(token=item.token, logprob=float(item.logprob), top=top))
        usage: Dict[str, int] = {}
        raw_usage = getattr(raw, "usage", None)
        if raw_usage is not None:
            usage = {"prompt_tokens": int(getattr(raw_usage, "prompt_tokens", 0) or 0),
                     "completion_tokens": int(getattr(raw_usage, "completion_tokens", 0) or 0)}
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
            self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
        return LLMResponse(text=text, tokens=tokens, model=str(getattr(raw, "model", self.model)),
                           finish_reason=str(getattr(choice, "finish_reason", "") or ""), usage=usage)


def user_message(text):
    return [{"role": "user", "content": text}]


def derive_seed(*parts):
    text = "|".join(str(p) for p in parts)
    value = 2166136261
    for ch in text.encode("utf-8"):
        value = ((value ^ ch) * 16777619) & 0xFFFFFFFF
    return value & 0x7FFFFFFF
