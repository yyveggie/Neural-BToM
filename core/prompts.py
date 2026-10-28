from __future__ import annotations

import os
import re
from functools import lru_cache

from core.domains import PROJECT_ROOT

TEMPLATE_DIR = os.path.join(PROJECT_ROOT, "templates")
_PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


class PromptTemplate:
    def __init__(self, name, text):
        self.name = name
        self.text = text

    def placeholders(self):
        return set(_PLACEHOLDER.findall(self.text))

    def render(self, values):
        missing = self.placeholders() - set(values)
        if missing:
            raise KeyError("template '%s' is missing values for %s" % (self.name, sorted(missing)))
        return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), self.text)


@lru_cache(maxsize=None)
def load_template(name, template_dir=TEMPLATE_DIR):
    path = os.path.join(template_dir, name + ".xml")
    with open(path, "r", encoding="utf-8") as f:
        return PromptTemplate(name, f.read().strip() + "\n")
