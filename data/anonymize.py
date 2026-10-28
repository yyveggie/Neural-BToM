from __future__ import annotations

import json
import logging
import os
import re
from typing import Dict, List, Optional, Pattern, Tuple

logger = logging.getLogger("neural_btom.data")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ALIASES_FILE = os.path.join(DATA_DIR, "entity_aliases.json")

DATE_TOKEN = "[DATE]"
YEAR_TOKEN = "[YEAR]"

_CJK = re.compile(r"[㐀-鿿豈-﫿]")
_LATIN_WORD = "A-Za-z0-9_"
_YEAR = r"(?:19|20)\d{2}"
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
          r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_MONTH_NO_MAY = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?"
                 r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_SEP = r"(?:\s*,\s*|\s+)"


def _date_patterns():
    ci = re.IGNORECASE
    return [
        (re.compile(r"(?<![0-9])%s\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*[日号]" % _YEAR), DATE_TOKEN),
        (re.compile(r"(?<![0-9])%s\s*年\s*\d{1,2}\s*月" % _YEAR), DATE_TOKEN),
        (re.compile(r"(?<![0-9])\d{1,2}\s*月\s*\d{1,2}\s*[日号]"), DATE_TOKEN),
        (re.compile(r"(?<![0-9])%s\s*年(?:度)?" % _YEAR), YEAR_TOKEN),
        (re.compile(r"(?<![0-9.])%s[-/.]\d{1,2}[-/.]\d{1,2}(?![0-9])" % _YEAR), DATE_TOKEN),
        (re.compile(r"(?<![0-9./])\d{1,2}/\d{1,2}/(?:%s|\d{2})(?![0-9/])" % _YEAR), DATE_TOKEN),
        (re.compile(r"\b%s\.?\s+%s%s%s\b" % (_MONTH, _DAY, _SEP, _YEAR), ci), DATE_TOKEN),
        (re.compile(r"\b%s\s+(?:of\s+)?%s\.?%s%s\b" % (_DAY, _MONTH, _SEP, _YEAR), ci), DATE_TOKEN),
        (re.compile(r"\b%s\.?,?\s+%s\b" % (_MONTH, _YEAR), ci), DATE_TOKEN),
        (re.compile(r"\b%s\.?\s+%s\b(?![:.,]?\d)" % (_MONTH_NO_MAY, _DAY), ci), DATE_TOKEN),
        (re.compile(r"\bMay\s+%s\b(?![:.,]?\d)" % _DAY), DATE_TOKEN),
        (re.compile(r"\b%s\s+(?:of\s+)?%s\b" % (_DAY, _MONTH_NO_MAY), ci), DATE_TOKEN),
        (re.compile(r"\bQ[1-4]\s*(?:%s|['’]\d{2})\b" % _YEAR, ci), DATE_TOKEN),
        (re.compile(r"\b[1-4]Q\s*(?:%s|['’]?\d{2})\b" % _YEAR, ci), DATE_TOKEN),
        (re.compile(r"\bFY\s*['’]?\s*(?:%s|\d{2})\b" % _YEAR, ci), YEAR_TOKEN),
        (re.compile(r"(?<![0-9])%s(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?![0-9])" % _YEAR), DATE_TOKEN),
        (re.compile(r"(?<![%s.,$€¥£#])%s(?![%s%%]|[.,]\d)" % (_LATIN_WORD, _YEAR, _LATIN_WORD)), YEAR_TOKEN),
    ]


_DATE_PATTERNS = _date_patterns()


def has_cjk(text):
    return bool(_CJK.search(text))


def mask_dates(text):
    for pattern, token in _DATE_PATTERNS:
        text = pattern.sub(token, text)
    return text


def cjk_name_variants(name):
    variants = {name}
    base = re.sub(r"^\*?ST", "", name)
    variants.add(base)
    for v in list(variants):
        if re.search(r"[㐀-鿿][AB]$", v):
            variants.add(v[:-1])
            variants.add(v[:-1] + chr(ord(v[-1]) - ord("A") + 0xFF21))
    return sorted((v for v in variants if len(v) >= 2), key=len, reverse=True)


def _ticker_regex(ticker):
    return r"[-./]".join(re.escape(part) for part in ticker.split("-"))


def _latin_alias_regex(alias):
    out = []
    for ch in alias:
        if ch.isspace():
            out.append(r"\s+")
        elif ch in "'’":
            out.append(r"\s*['’]?\s*")
        elif ch == "-":
            out.append(r"[-\s]?")
        elif ch == ".":
            out.append(r"\s*\.?\s*")
        elif ch == "&":
            out.append(r"\s*&\s*")
        else:
            out.append(re.escape(ch))
    return r"(?<![%s])%s(?![%s])" % (_LATIN_WORD, "".join(out), _LATIN_WORD)


class Anonymizer:
    def __init__(self, aliases, mask_dates=True, placeholder="COMPANY_X", mask_entities=True):
        self.aliases = {k: list(v) for k, v in aliases.items() if not k.startswith("_")}
        self.mask_dates = mask_dates
        self.mask_entities = mask_entities
        self.placeholder = placeholder
        self._patterns: Dict[str, List[Tuple[Pattern[str], str]]] = {}

    @classmethod
    def for_dataset(cls, dataset, mask_dates=True, aliases_file=None, mask_entities=True):
        path = aliases_file or DEFAULT_ALIASES_FILE
        table: Dict[str, Dict[str, List[str]]] = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                table = json.load(f)
        else:
            logger.warning("alias file %s not found; only tickers and folder names are masked", path)
        return cls(table.get(dataset, {}), mask_dates=mask_dates, mask_entities=mask_entities)

    def entity_patterns(self, stock):
        cached = self._patterns.get(stock)
        if cached is not None:
            return cached
        entries = self.aliases.get(stock, [])
        names = [e for e in entries if not e.startswith("$")]
        cashtags = [e[1:].strip() for e in entries if e.startswith("$") and e[1:].strip()]
        ticker: Optional[str] = None
        if has_cjk(stock):
            names.extend(cjk_name_variants(stock))
        else:
            ticker = stock.upper()
            cashtags.append(ticker)

        placeholder = self.placeholder
        patterns: List[Tuple[Pattern[str], str]] = []
        for tag in sorted(set(cashtags), key=len, reverse=True):
            patterns.append((re.compile(r"\$\s?%s(?![A-Za-z0-9])" % _ticker_regex(tag.upper()), re.IGNORECASE),
                             "$" + placeholder))
        for name in sorted(set(n for n in names if n.strip()), key=len, reverse=True):
            if has_cjk(name):
                patterns.append((re.compile(re.escape(name), re.IGNORECASE), placeholder))
            else:
                patterns.append((re.compile(_latin_alias_regex(name), re.IGNORECASE), placeholder))
        if ticker and len(ticker.replace("-", "")) >= 2:
            patterns.append((re.compile(r"(?<![%s$])%s(?![%s])" % (_LATIN_WORD, _ticker_regex(ticker), _LATIN_WORD)),
                             placeholder))
        patterns.append((re.compile(re.escape(placeholder) + r"\s*[（(]\s*\d{6}(?:\.(?:SZ|SH|BJ))?\s*[)）]",
                                    re.IGNORECASE), placeholder))
        self._patterns[stock] = patterns
        return patterns

    def anonymize(self, text, stock):
        if not text:
            return text
        out = text
        if self.mask_entities:
            for pattern, replacement in self.entity_patterns(stock):
                out = pattern.sub(replacement, out)
        if self.mask_dates:
            out = mask_dates(out)
        return out
