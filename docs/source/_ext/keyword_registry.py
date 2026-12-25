"""Sphinx directive that shows the words of the recipe language."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

from nirs4all import get_keyword_registry, robustness_summary_schema_json, tuning_summary_schema_json


def _row(texts: list[str], *, literal_first: bool = True) -> nodes.row:
    row = nodes.row()
    for index, text in enumerate(texts):
        paragraph = nodes.paragraph()
        paragraph += nodes.literal(text=text) if literal_first and index == 0 else nodes.Text(text.replace("`", ""))
        row += nodes.entry("", paragraph)
    return row


class KeywordEffectsDirective(SphinxDirective):
    """Show every word that a recipe can hold, as a table."""

    has_content = False

    def run(self) -> list[nodes.Node]:
        table = nodes.table(classes=["keyword-effects", "colwidths-auto"])
        tgroup = nodes.tgroup(cols=4)
        table += tgroup
        for width in (20, 15, 10, 55):
            tgroup += nodes.colspec(colwidth=width)
        tgroup += nodes.thead("", _row(["Word", "Place", "Status", "Meaning"], literal_first=False))
        rows = [_row([word["name"], word["place"], word["status"], word["text"]]) for word in get_keyword_registry()]
        tgroup += nodes.tbody("", *rows)
        return [table]


def write_keyword_registry_static_artifact(app: Sphinx, exception: Exception | None) -> None:
    """Publish the words of a recipe and the two summary schemas as static files."""

    if exception is not None:
        return
    static_dir = Path(app.outdir) / "_static"
    static_dir.mkdir(parents=True, exist_ok=True)
    words = json.dumps(get_keyword_registry(), ensure_ascii=False, indent=2) + "\n"
    (static_dir / "keyword-registry.json").write_text(words, encoding="utf-8")
    (static_dir / "robustness-summary.schema.json").write_text(robustness_summary_schema_json(indent=2), encoding="utf-8")
    (static_dir / "tuning-summary.schema.json").write_text(tuning_summary_schema_json(indent=2), encoding="utf-8")


def setup(app: Sphinx) -> dict[str, Any]:
    """Register the directive with Sphinx."""

    app.add_directive("keyword-effects", KeywordEffectsDirective)
    app.connect("build-finished", write_keyword_registry_static_artifact)
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
