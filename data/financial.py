from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from typing import Dict, List

from core.domains import PROJECT_ROOT
from core.types import Instance, LabeledInstance, StockDay, StockSeries
from data.anonymize import Anonymizer

logger = logging.getLogger("neural_btom.data")

DATASET_DIRS: Dict[str, str] = {"ACL18": "StockNet", "CMIN-US": "CMIN_US", "CMIN-CN": "CMIN_CN"}
SPLITS = ("Train", "Validation", "Test")
PLACEHOLDER_POSTS = frozenset({"No relevant news on this day"})
_OHLCV = ("open", "high", "low", "close", "volume")


def _root(data_root):
    return os.path.abspath(data_root) if data_root else os.path.join(PROJECT_ROOT, "data")


def dataset_dir(dataset, data_root=None):
    if dataset not in DATASET_DIRS:
        raise ValueError("unknown dataset '%s' (expected one of %s)" % (dataset, sorted(DATASET_DIRS)))
    return os.path.join(_root(data_root), DATASET_DIRS[dataset])


def list_stocks(dataset, split="Test", data_root=None):
    split_dir = os.path.join(dataset_dir(dataset, data_root), split)
    if not os.path.isdir(split_dir):
        return []
    return sorted(name for name in os.listdir(split_dir)
                  if os.path.isdir(os.path.join(split_dir, name)) and not name.endswith("_backup"))


def _day_number(key):
    digits = re.sub(r"\D", "", str(key))
    if not digits:
        raise ValueError("unexpected day key %r" % key)
    return int(digits)


def _normalize_post(content):
    if isinstance(content, list):
        content = " ".join(str(c) for c in content)
    return " ".join(str(content or "").split())


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_split_days(split_dir, split):
    prices = _read_json(os.path.join(split_dir, "price_data.json"))["price_data"]
    labels_path = os.path.join(split_dir, "labels.json")
    labels = {}
    if os.path.exists(labels_path):
        labels = {_day_number(d["day"]): int(d["label"]) for d in _read_json(labels_path)["labels"]}
    text_path = os.path.join(split_dir, "text_data.json")
    texts: Dict[int, List[str]] = {}
    if os.path.exists(text_path):
        for key, day_posts in _read_json(text_path).items():
            items = day_posts.values() if isinstance(day_posts, dict) else day_posts
            posts = []
            for item in items:
                content = item.get("content", "") if isinstance(item, dict) else item
                text = _normalize_post(content)
                if text and text not in PLACEHOLDER_POSTS:
                    posts.append(text)
            texts[_day_number(key)] = posts
    days = []
    for record in sorted(prices, key=lambda r: _day_number(r["day"])):
        n = _day_number(record["day"])
        days.append(StockDay(split=split, day_in_split=n,
                             open=float(record["open"]), high=float(record["high"]),
                             low=float(record["low"]), close=float(record["close"]),
                             volume=float(record["volume"]), label=labels.get(n),
                             posts=texts.get(n, [])))
    return days


def _same_bar(a, b):
    return all(abs(getattr(a, k) - getattr(b, k)) <= 1e-9 * max(1.0, abs(getattr(a, k))) for k in _OHLCV)


@lru_cache(maxsize=None)
def _load_stock_series(root, dataset, stock):
    base = os.path.join(root, DATASET_DIRS[dataset])
    days: List[StockDay] = []
    for split in SPLITS:
        split_dir = os.path.join(base, split, stock)
        if not os.path.isdir(split_dir):
            continue
        split_days = _load_split_days(split_dir, split)
        if days and split_days and _same_bar(days[-1], split_days[0]):
            days.pop()
        days.extend(split_days)
    if not days:
        raise ValueError("no data for stock '%s' in dataset %s" % (stock, dataset))
    return StockSeries(dataset=dataset, stock=stock, days=days)


def load_stock_series(dataset, stock, data_root=None):
    dataset_dir(dataset, data_root)
    return _load_stock_series(_root(data_root), dataset, stock)


@lru_cache(maxsize=None)
def _split_length(root, dataset, split, stock):
    path = os.path.join(root, DATASET_DIRS[dataset], split, stock, "price_data.json")
    return len(_read_json(path)["price_data"]) if os.path.exists(path) else 0


def _format_change(close, prev_close):
    if prev_close is None or prev_close == 0:
        return "n/a"
    return "%+.2f%%" % ((close / prev_close - 1.0) * 100.0)


def render_environment(window, stock_label):
    w = len(window)
    lines = ["Stock: %s" % stock_label,
             "Window: the last %d trading days, oldest first. Day %d is the most recent trading day; "
             "the task concerns the move from Day %d's close to the next trading day's close." % (w, w, w),
             ""]
    for i, day in enumerate(window, start=1):
        lines.append("Day %d | Open %.2f | High %.2f | Low %.2f | Close %.2f | Volume %s | Change vs. previous close: %s"
                     % (i, day["open"], day["high"], day["low"], day["close"],
                        "{:,}".format(int(round(day["volume"]))), _format_change(day["close"], day["prev_close"])))
        if day["posts"]:
            lines.append("Posts:")
            lines.extend("- %s" % post for post in day["posts"])
        else:
            lines.append("Posts: (none)")
    return "\n".join(lines)


def build_stream(dataset, split="Test", *, window_size=5,
                 stocks=None, anonymize_entities=True,
                 mask_dates=True, max_posts_per_day=None,
                 data_root=None):
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    root = _root(data_root)
    all_stocks = list_stocks(dataset, split, root)
    if not all_stocks:
        raise ValueError("no stocks found for %s/%s under %s" % (dataset, split, root))
    selected = list(all_stocks) if stocks is None else list(stocks)
    unknown = [s for s in selected if s not in all_stocks]
    if unknown:
        raise ValueError("stocks not in %s/%s: %s" % (dataset, split, unknown))
    lengths = {s: _split_length(root, dataset, split, s) for s in all_stocks}
    max_len = max(lengths.values())
    anonymizer = None
    if anonymize_entities or mask_dates:
        anonymizer = Anonymizer.for_dataset(dataset, mask_dates=mask_dates, mask_entities=anonymize_entities)
    stock_label = "COMPANY_X (identity anonymized)" if anonymize_entities else None

    stream: List[LabeledInstance] = []
    for stock in selected:
        series = load_stock_series(dataset, stock, root)
        offset = max_len - lengths[stock]
        post_cache: Dict[int, List[str]] = {}

        def posts_of(index):
            if index not in post_cache:
                raw = series.days[index].posts
                if max_posts_per_day is not None:
                    raw = raw[:max_posts_per_day]
                post_cache[index] = [anonymizer.anonymize(p, stock) for p in raw] if anonymizer else list(raw)
            return post_cache[index]

        for index, day in enumerate(series.days):
            if day.split != split or day.label is None or index < window_size - 1:
                continue
            window = []
            for j in range(index - window_size + 1, index + 1):
                d = series.days[j]
                window.append({"split": d.split, "day_in_split": d.day_in_split,
                               "open": d.open, "high": d.high, "low": d.low, "close": d.close,
                               "volume": d.volume,
                               "prev_close": series.days[j - 1].close if j > 0 else None,
                               "posts": posts_of(j)})
            aligned_day = day.day_in_split + offset
            instance = Instance(
                instance_id="%s/%s/%s/day%03d" % (dataset, split, stock, day.day_in_split),
                domain="finance",
                environment=render_environment(window, stock_label or stock),
                release_step=aligned_day,
                meta={"dataset": dataset, "stock": stock, "split": split,
                      "day_in_split": day.day_in_split, "aligned_day": aligned_day,
                      "series_index": index, "_window": window},
            )
            stream.append(LabeledInstance(instance=instance, label="UP" if day.label == 1 else "DOWN"))
    stream.sort(key=lambda item: (item.instance.meta["aligned_day"], item.instance.meta["stock"]))
    return stream


def stream_summary(stream):
    if not stream:
        return {"instances": 0, "stocks": 0, "steps": 0, "up_rate": None}
    steps = [item.instance.release_step for item in stream]
    return {
        "instances": len(stream),
        "stocks": len({item.instance.meta.get("stock") for item in stream}),
        "steps": len(set(steps)),
        "first_step": min(steps),
        "last_step": max(steps),
        "up_rate": sum(1 for item in stream if item.label == "UP") / float(len(stream)),
    }
