"""CLI export of the words that a recipe can hold."""

from __future__ import annotations

import json
from pathlib import Path

from nirs4all.api import get_keyword_registry


def keyword_registry_export(args) -> None:
    """Write the words of the recipe language as JSON."""
    payload = json.dumps(get_keyword_registry(), ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        print(payload, end="")
        return
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(payload, encoding="utf-8")


def add_keyword_registry_command(subparsers) -> None:
    """Register the command ``keyword-registry``."""
    parser = subparsers.add_parser("keyword-registry", help="List the words that a recipe can hold, as JSON")
    parser.add_argument("--output", "-o", help="Write the list to this file instead of stdout")
    parser.set_defaults(func=keyword_registry_export)
