from __future__ import annotations

import json
import logging
import math
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from core.domains import PROJECT_ROOT
from core.types import Instance, LabeledInstance

logger = logging.getLogger("neural_btom.data")

INPUT_FIELDS: List[Tuple[str, str]] = [
    ("主诉", "Chief Complaint"),
    ("现病史", "History of Present Illness"),
    ("既往史", "Past Medical History"),
    ("个人史", "Personal History"),
    ("婚育史", "Marital and Childbearing History"),
    ("家族史", "Family History"),
    ("过敏史", "Allergy History"),
    ("体格检查", "Physical Examination"),
    ("性别", "Sex"),
]
EXCLUDED_FIELDS: Tuple[str, ...] = ("出生日期", "诊疗经过", "出院诊断", "出院医嘱")
REQUIRED_ANY: Tuple[str, ...] = ("主诉", "现病史")
DEFAULT_DIAGNOSIS_COLUMN = "出院诊断"

_HTML_ENTITY = re.compile(r"&#?\w+;")
_PUNCT = " \t\r\n　：:；;，,。.．、"
_LEADING_NUMBER = re.compile(r"^[0-9０-９]{1,2}\s*([.．、。,，)）]?)")
_NEXT_NUMBER = re.compile(r"(?<![0-9０-９A-Za-z])[0-9０-９]{1,2}\s*[.．、。,，)）](?![0-9０-９])")
_NEXT_BARE_NUMBER = re.compile(r"(?<![0-9０-９A-Za-z])[0-9０-９]{1,2}(?=[㐀-鿿])")
_ITEM_SEPARATOR = re.compile(r"[；;]")
_CJK = re.compile(r"[㐀-鿿]")


def _cell_text(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in ("nan", "none", "nat") else text


def principal_diagnosis(text):
    s = _HTML_ENTITY.sub("", _cell_text(text)).lstrip(_PUNCT)
    if not s:
        return ""
    bare = False
    lead = _LEADING_NUMBER.match(s)
    if lead:
        rest = s[lead.end():]
        bare = lead.group(1) == "" and bool(rest) and bool(_CJK.match(rest))
        if lead.group(1) or bare:
            s = rest.lstrip(_PUNCT)
    cuts = [len(s)]
    for pattern in ([_NEXT_NUMBER, _NEXT_BARE_NUMBER] if bare else [_NEXT_NUMBER]):
        m = pattern.search(s)
        if m:
            cuts.append(m.start())
    m = _ITEM_SEPARATOR.search(s)
    if m:
        cuts.append(m.start())
    return s[:min(cuts)].strip(_PUNCT)


def load_categories(categories_file):
    with open(categories_file, "r", encoding="utf-8") as f:
        spec = json.load(f)
    spec["_compiled"] = [(re.compile(rule["pattern"]), rule["code"]) for rule in spec["rules"]]
    return spec


def map_category(principal, rules):
    if not principal:
        return None
    for rule in rules:
        if isinstance(rule, dict):
            if re.search(rule["pattern"], principal):
                return rule["code"]
        else:
            pattern, code = rule
            if pattern.search(principal):
                return code
    return None


def build_environment(row):
    parts = []
    for column, label in INPUT_FIELDS:
        value = _HTML_ENTITY.sub("", _cell_text(row.get(column)))
        value = " ".join(value.split())
        if value:
            parts.append("%s (%s): %s" % (label, column, value))
    return "\n\n".join(parts)


def _resolve(path, data_root):
    return path if os.path.isabs(path) else os.path.join(data_root or PROJECT_ROOT, path)


@lru_cache(maxsize=4)
def _read_table(path, mtime):
    if path.lower().endswith((".csv", ".tsv")):
        return pd.read_csv(path, header=0, sep="\t" if path.lower().endswith(".tsv") else ",")
    return pd.read_excel(path, header=0)


def load_records(path):
    return _read_table(os.path.abspath(path), os.path.getmtime(path))


def _labelled_records(psych_cfg, data_root):
    data_file = _resolve(psych_cfg.get("data_file", "data/mental_illness_data.xlsx"), data_root)
    categories_file = _resolve(psych_cfg.get("categories_file", "data/icd10_categories.json"), data_root)
    df = load_records(data_file)
    spec = load_categories(categories_file)
    codes = [c["code"] for c in spec["categories"]]
    column = spec.get("diagnosis_column", DEFAULT_DIAGNOSIS_COLUMN)
    if column not in df.columns:
        raise ValueError("diagnosis column '%s' not found in %s" % (column, data_file))
    excluded = {"empty_diagnosis": 0, "unmapped": 0, "out_of_space": 0, "no_input": 0}
    out_of_space: Dict[str, int] = {}
    kept: List[Dict[str, Any]] = []
    for record_index, (_, row) in enumerate(df.iterrows()):
        principal = principal_diagnosis(row.get(column))
        if not principal:
            excluded["empty_diagnosis"] += 1
            continue
        code = map_category(principal, spec["_compiled"])
        if code is None:
            excluded["unmapped"] += 1
            continue
        if code not in codes:
            excluded["out_of_space"] += 1
            out_of_space[code] = out_of_space.get(code, 0) + 1
            continue
        if not any(_cell_text(row.get(c)) for c in REQUIRED_ANY):
            excluded["no_input"] += 1
            continue
        kept.append({"record_index": record_index, "code": code})
    spec["_out_of_space"] = out_of_space
    return df, spec, kept, excluded


def _assign_splits(kept, codes, test_fraction, split_seed):
    rng = np.random.RandomState(split_seed)
    for code in codes:
        members = sorted((r for r in kept if r["code"] == code), key=lambda r: r["record_index"])
        n = len(members)
        if n == 0:
            continue
        n_test = int(math.floor(test_fraction * n + 0.5))
        n_test = min(n, max(1, n_test))
        order = rng.permutation(n)
        test_positions = set(int(i) for i in order[:n_test])
        for position, record in enumerate(members):
            record["split"] = "test" if position in test_positions else "train"


def build_stream(psych_cfg, split="test", data_root=None):
    if split not in ("test", "train", "all"):
        raise ValueError("split must be 'test', 'train' or 'all'")
    df, spec, kept, _ = _labelled_records(psych_cfg, data_root)
    codes = [c["code"] for c in spec["categories"]]
    _assign_splits(kept, codes, float(psych_cfg.get("test_fraction", 0.2)),
                   int(psych_cfg.get("split_seed", 2024)))
    chosen = [r for r in kept if split == "all" or r["split"] == split]

    order_column = psych_cfg.get("order_column")
    if order_column and order_column in df.columns:
        values = df[order_column].tolist()

        def order_key(record):
            value = values[record["record_index"]]
            missing = _cell_text(value) == ""
            return (1 if missing else 0, None if missing else value, record["record_index"])

        try:
            chosen.sort(key=order_key)
        except TypeError:
            chosen.sort(key=lambda r: (order_key(r)[0], str(order_key(r)[1]), r["record_index"]))
    else:
        if order_column:
            logger.warning("order_column '%s' not found; ordering by record index", order_column)
        chosen.sort(key=lambda r: r["record_index"])

    stream: List[LabeledInstance] = []
    for position, record in enumerate(chosen):
        row = df.iloc[record["record_index"]]
        instance = Instance(
            instance_id="PSY/%05d" % record["record_index"],
            domain="psychiatry",
            environment=build_environment(row),
            release_step=position,
            meta={"record_index": record["record_index"], "split": record["split"]},
        )
        stream.append(LabeledInstance(instance=instance, label=record["code"]))
    return stream


def dataset_summary(psych_cfg, data_root=None):
    df, spec, kept, excluded = _labelled_records(psych_cfg, data_root)
    codes = [c["code"] for c in spec["categories"]]
    _assign_splits(kept, codes, float(psych_cfg.get("test_fraction", 0.2)),
                   int(psych_cfg.get("split_seed", 2024)))
    per_category = {code: {"train": 0, "test": 0, "total": 0} for code in codes}
    for record in kept:
        entry = per_category[record["code"]]
        entry[record["split"]] += 1
        entry["total"] += 1
    return {
        "rows": int(len(df)),
        "kept": len(kept),
        "excluded": excluded,
        "out_of_space_codes": dict(sorted(spec["_out_of_space"].items(), key=lambda kv: -kv[1])),
        "per_category": per_category,
        "test": sum(v["test"] for v in per_category.values()),
        "train": sum(v["train"] for v in per_category.values()),
    }
