"""Write the page that compares the SDKs, from the declarations of this folder.

    python conformance/tools/generate_sdk_comparison.py            # rewrite
    python conformance/tools/generate_sdk_comparison.py --check    # fail when stale

Sources: ``api.yaml``, ``scenarios/*.yaml``, ``batteries/nodes.v0.json`` and
``batteries/hosts/*.json``. Outputs: ``docs/_static/sdk-comparison.json`` and
``docs/SDK_COMPARISON.md`` and ``docs/SDK_API_PARITY.md``.

A status is what a host must show. The conformance run fails when a host shows
something else. The few facts that the declarations leave out are in ``NOTES``,
``FORM_HOSTS`` and ``MISSING_ENTRIES``, each with the file that shows it.
Standard library only.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = "docs/_static/sdk-comparison.json"
PAGE = "docs/SDK_COMPARISON.md"
SOURCE_URL = "https://github.com/GBeurier/nirs4all/blob/main/core/"

LABELS = {"python": "Python", "r": "R", "octave": "Octave", "node": "Node/WASM", "rust": "Rust"}
CHECKS = ("direct", "pipeline", "archive")
# The stage names of the host files. "json" is the pipeline package, which is not one of the three checks.
STAGES = {"direct": "direct", "pipeline": "pipeline", "export": "archive", "replay": "archive", "n4a": "archive", "n4a-replay": "archive", "json": "package", "json-replay": "package"}
KINDS = ("defect", "pending", "owner limit", "scope", "valid difference")

# hosts/node.json counts the archives that Node refuses and does not name them. A message names one missing fit input.
ARCHIVE_INPUTS = {"missing target domain": "target_domain", "missing metadata weight": "sample_weight", "missing feature assignment": "feature_groups"}
# Forms of a case (README of the batteries) that only these hosts run.
FORM_HOSTS = {"sources": ("python",), "batch": ("python",)}
# A refusal that a battery prints without a failure, so its host file has no entry.
MISSING_ENTRIES: dict[tuple[str, str], dict[str, str]] = {}
# How a battery is written can change what its host declares. Each note goes with the differences that contain `about`.
NOTES = [
    {"host": "node", "about": "no separate operands", "source": "bindings/wasm/tests/node-battery-cases.mjs",
     "text": "The R and Octave batteries write the same inputs in the recipe or in the record, and their archives work. The Node battery does not test that form, so this can be a limit of the test and not of the SDK."},
    {"host": "python", "about": "@", "source": "nirs4all/tests/batteries/test_methods_nodes.py",
     "text": "Only the Python battery runs this form of the case. No entry for another host means that it was not run there."},
]

# The keywords of the steps, and the options that change what a step does.
STEP_KEYWORDS: dict[str, tuple[str, ...]] = {
    "branch": ("by_source", "by_metadata", "by_tag", "by_filter"), "merge": ("features", "predictions", "sources", "concat"),
    **dict.fromkeys(("split", "exclude", "tag", "y_processing", "sample_augmentation", "feature_augmentation", "concat_transform",
                     "rep_to_sources", "rep_to_pp", "model", "tuning", "finetune_params", "residual", "_or_", "_range_", "_log_range_", "_grid_",
                     "_zip_", "_cartesian_", "_chain_", "_sample_", "pick", "arrange", "count"), ()),
}


# Scenario files -------------------------------------------------------------


def _flow(text: str, at: int, plain_end: str) -> tuple[Any, int]:
    """One YAML value on one line: a quoted or plain scalar, ``[...]`` or ``{...}``."""
    while text[at : at + 1] == " ":
        at += 1
    opening = text[at : at + 1]
    if opening == '"':
        return json.JSONDecoder().raw_decode(text, at)
    if opening == "'":
        match = re.compile(r"'((?:[^']|'')*)'").match(text, at)
        if not match:
            raise ValueError(f"unterminated string: {text}")
        return match[1].replace("''", "'"), match.end()
    if opening and opening in "[{":
        closing, items = "]" if opening == "[" else "}", []
        at += 1
        while True:
            while text[at : at + 1] in (" ", ","):
                at += 1
            if text[at : at + 1] == closing:
                return (items if opening == "[" else dict(items)), at + 1
            if at >= len(text):
                raise ValueError(f"a value over several lines is not read: {text}")
            if opening == "[":
                item, at = _flow(text, at, r"[,\]]")
            else:
                key, at = _flow(text, at, r":(?: |$)")
                if text[at : at + 1] != ":":
                    raise ValueError(f"no value after a key: {text}")
                value, at = _flow(text, at + 1, r"[,}]")
                item = (key, value)
            items.append(item)
    if opening and opening in "|>&*!":
        raise ValueError(f"YAML form that this reader does not know: {text}")
    end = re.compile(rf"{plain_end}| #|$").search(text, at)
    return text[at : end.start()].strip(), end.start()


def _items(lines: list[tuple[int, str]]) -> list[Any]:
    """The values of a list written with one ``-`` for each item."""
    result, at = [], 0
    while at < len(lines):
        indent, text = lines[at]
        end = at + 1
        while end < len(lines) and lines[end][0] > indent:
            end += 1
        if indent != lines[0][0] or not text.startswith("- "):
            raise ValueError(f"YAML form that this reader does not know: {text}")
        item = text[2:].lstrip()
        if end > at + 1 or re.match(r"[\w.]+:(?: |$)|- ", item):
            result.append(_nested([(indent + len(text) - len(item), item), *lines[at + 1 : end]]))
        else:
            result.append(_flow(item, 0, "$")[0])
        at = end
    return result


def _nested(lines: list[tuple[int, str]]) -> Any:
    return _items(lines) if lines and lines[0][1].startswith("- ") else _block(lines)


def _block(lines: list[tuple[int, str]]) -> dict[str, Any]:
    result, at = {}, 0
    while at < len(lines):
        indent, text = lines[at]
        match = re.match(r"([\w.]+):(?: +(.*))?$", text)
        if indent != lines[0][0] or not match:
            raise ValueError(f"YAML form that this reader does not know: {text}")
        end = at + 1
        while end < len(lines) and lines[end][0] > indent:
            end += 1
        rest = match[2] if match[2] and not match[2].startswith("#") else None
        if rest is None:
            result[match[1]] = _nested(lines[at + 1 : end])
        else:
            result[match[1]], stop = _flow(rest, 0, "$")
            if end > at + 1 or rest[stop:].strip()[:1] not in ("", "#"):
                raise ValueError(f"YAML form that this reader does not know: {text}")
        at = end
    return result


def read_scenario(text: str) -> dict[str, Any]:
    """The fields of a scenario that the comparison needs. Scalars stay text."""
    kept: list[tuple[int, str]] = []
    keep = False
    for line in text.splitlines():
        content = line.strip()
        if not content or content.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if indent == 0:
            keep = content.partition(":")[0] in ("id", "title", "families", "route", "recipe", "expect", "hosts")
        if keep:
            kept.append((indent, content))
    return _block(kept)


def recipe_keywords(node: Any) -> set[str]:
    """The step keywords of a recipe: ``tag``, ``branch.by_filter`` (an option), ``merge=features`` (a value)."""
    if isinstance(node, list):
        return set().union(*map(recipe_keywords, node))
    if not isinstance(node, dict):
        return set()
    found = set()
    for key, value in node.items():
        if key == "params":
            continue
        found |= recipe_keywords(value)
        if key in STEP_KEYWORDS:
            found.add(key)
            options = value if isinstance(value, dict) else {}
            found |= {f"{key}.{name}" for name in options if name in STEP_KEYWORDS[key]}
            if key == "merge" and isinstance(value, str):
                found.add(f"merge={value}")
            found |= {f"merge.sources={options['sources']}"} if key == "merge" and isinstance(options.get("sources"), str) else set()
        if key == "group_by":
            found.add("split.group_by")
        if key == "mode" and value in ("any", "all"):
            found.add(f"exclude.mode={value}")
    return found


def scenario_rows(folder: Path, hosts: list[str]) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(folder.glob("*.yaml")):
        scenario = read_scenario(path.read_text(encoding="utf-8"))
        name = scenario["id"]
        if path.name != f"{name}.yaml":
            raise ValueError(f"{path.name} holds the scenario {name}")
        outcome, own = scenario["expect"]["outcome"], scenario.get("hosts", {})
        # `browser` is the second route of the JavaScript SDK; the page has one column for each SDK.
        if unknown := own.keys() - {*hosts, "browser"}:
            raise ValueError(f"{name}: unknown hosts {sorted(unknown)}")
        everywhere = outcome.get("pending") if isinstance(outcome, dict) else None
        statuses = {}
        for host in hosts:
            entry = own.get(host, {})
            if pending := entry.get("pending") or everywhere:
                symptom = pending.get("refused")
                if isinstance(symptom, dict):
                    symptom = symptom.get(host, symptom["default"])
                statuses[host] = {"status": "pending", "reason": pending["gap"], **({"refuses_with": symptom} if symptom else {"failing_checks": pending["failing"]})}
            elif "difference" in entry:
                statuses[host] = {"status": "pass", "difference": entry["difference"]["reason"]}
            else:
                statuses[host] = {"status": "pass"}
        parts = name.split(".")
        rows.append({
            "id": name, "family": ".".join(parts[: 2 if len(parts) > 2 else 1]), "title": scenario["title"], "themes": scenario["families"], "route": scenario["route"],
            "keywords": sorted(recipe_keywords(scenario.get("recipe"))),
            "expects": "refusal" if isinstance(outcome, dict) and "refused" in outcome else "run", "hosts": statuses,
        })
    return rows


# Batteries ------------------------------------------------------------------


def _entries(host: str, declared: dict[str, Any], cases: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Every declared refusal of a host as ``{case or case@form: [entry]}``."""
    found = {key: list(value) if isinstance(value, list) else [value] for key, value in declared["refusals"].items()}
    for key, reason in declared.get("defects", {}).items():
        found.setdefault(key, []).append({"stage": "pipeline", "kind": "defect", "message": None, "reason": reason})
    for (owner, key), entry in MISSING_ENTRIES.items():
        if owner == host:
            if key in found:
                raise ValueError(f"hosts/{host}.json now declares {key}: remove it from MISSING_ENTRIES")
            if key in cases:
                found[key] = [entry]
    return found


def _archive_cases(refusal: dict[str, Any], cases: dict[str, dict[str, Any]], named: dict[str, str]) -> list[str]:
    """The cases behind one counted archive refusal of ``hosts/node.json``."""
    if refusal["message"] in ARCHIVE_INPUTS:
        return [key for key, case in cases.items() if ARCHIVE_INPUTS[refusal["message"]] in case["inputs"]]
    if refusal["message"] in named:  # another host declares the same message for a named case
        return [named[refusal["message"]]]
    raise ValueError(f"no rule names the cases of the archive refusal {refusal['message']!r}")


def battery_rows(nodes: list[dict[str, Any]], declared: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """The cases with their three checks per host, the entries without a case, and the counted entries that do not match."""
    cases = {case["id"]: case for node in nodes for case in node["cases"]}
    method = {case["id"]: node["id"] for node in nodes for case in node["cases"]}
    entries = {host: _entries(host, value, cases) for host, value in declared.items()}
    named = {entry["message"]: key.partition("@")[0] for found in entries.values() for key, items in found.items() for entry in items if STAGES[entry["stage"]] == "archive"}
    unmatched = []
    for host, value in declared.items():
        for refusal in value.get("archive_refusals", []):
            keys = _archive_cases(refusal, cases, named)
            if len(keys) != refusal["cases"]:
                unmatched.append({"host": host, "message": refusal["message"], "declared_cases": refusal["cases"], "listed_cases": len(keys)})
            for key in keys:
                entries[host].setdefault(key, []).append({**refusal, "stage": "n4a"})

    missing: dict[str, dict[str, Any]] = {}
    forms = set()
    for host, found in entries.items():
        for key, items in found.items():
            if key.partition("@")[0] not in cases:
                missing.setdefault(key, {})[host] = {"kind": items[0]["kind"], "reason": items[0]["reason"]}
            elif "@" in key:
                forms.add(key)

    rows = []
    for key in sorted([*cases, *forms], key=lambda key: (method[key.partition("@")[0]], key)):
        name, _, form = key.partition("@")
        case, statuses = cases[name], {}
        for host, value in declared.items():
            if form and host not in FORM_HOSTS.get(form, declared):
                statuses[host] = {check: {"status": "not run"} for check in CHECKS}
                continue
            tolerance = value.get("tolerances", {}).get(key) or value.get("tolerances", {}).get(f"role:{case['role']}")
            checks: dict[str, Any] = {check: {"status": "equal"} for check in CHECKS}
            if tolerance:
                checks["pipeline"] = checks["archive"] = {"status": "equal within tolerance", "reason": tolerance["reason"]}
            own = entries[host].get(key, [])
            if case["direct"]["outcome"] == "refused":
                checks = {check: {"status": "refused by Methods"} for check in CHECKS}
                own = []
            for entry in own:
                status = "defect" if entry["kind"] == "defect" else "refused"
                checks[STAGES[entry["stage"]]] = {"status": status, "kind": entry["kind"], "reason": entry["reason"], "shows": entry["message"]}
            if checks["pipeline"]["status"] in ("refused", "defect"):
                checks["archive"] = {"status": "not reached"}
            statuses[host] = checks
        rows.append({"id": key, "method": method[name], "role": case["role"], "hosts": statuses})
    return rows, [{"id": key, "hosts": hosts} for key, hosts in sorted(missing.items())], unmatched


# Differences ----------------------------------------------------------------


def _is_open(check: dict[str, Any]) -> bool:
    return check["status"] in ("refused", "defect")


def differences(scenarios: list[dict[str, Any]], batteries: list[dict[str, Any]], missing: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What at least one host has and another does not, by cause. Defects first, then the most affected cells."""
    found = []
    families: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for row in scenarios:
        states = {value["status"] for value in row["hosts"].values()}
        if len(states) > 1:
            families["pending", row["family"]].append(row)
        if any("difference" in value for value in row["hosts"].values()):
            families["valid difference", row["family"]].append(row)
    for (kind, family), rows in families.items():
        field = "reason" if kind == "pending" else "difference"
        hosts: dict[str, dict[str, list[str]]] = {}
        for row in rows:
            for host, value in row["hosts"].items():
                if field in value:
                    hosts.setdefault(host, {}).setdefault(value[field], []).append(row["id"])
        found.append({"source": "scenarios", "kind": kind, "name": family, "hosts": hosts})

    # One group holds the cases that share a reason, and the reasons that share a case.
    groups: list[dict[str, Any]] = []
    for row in batteries:
        texts = {(host, check, value["kind"], value["reason"]) for host, checks in row["hosts"].items() for check, value in checks.items() if _is_open(value)}
        if not texts:
            continue
        same = [group for group in groups if {t[3] for t in texts} & {t[3] for t in group["texts"]} or row["id"].partition("@")[0] in group["cases"]]
        merged = {"cases": [row["id"]], "texts": set(texts), "items": [(row, texts)]}
        for group in same:
            groups.remove(group)
            merged = {"cases": group["cases"] + merged["cases"], "texts": group["texts"] | merged["texts"], "items": group["items"] + merged["items"]}
        groups.append(merged)
    for group in groups:
        hosts = {}
        for row, texts in group["items"]:
            for host, check, kind, reason in sorted(texts):
                hosts.setdefault(host, {}).setdefault(f"{check}: {reason}", []).append(row["id"])
        reasons = {text[3] for text in group["texts"]}
        late = [entry["id"] for entry in missing if any(value["reason"] in reasons for value in entry["hosts"].values())]
        methods = sorted({row["method"] for row, _ in group["items"]})
        found.append({
            "source": "batteries", "kind": min((text[2] for text in group["texts"]), key=KINDS.index), "name": ", ".join(methods), "hosts": hosts,
            **({"cases_not_in_nodes_file": late} if late else {}),
        })
    size = {id(item): sum(len(names) for reasons in item["hosts"].values() for names in reasons.values()) for item in found}
    return sorted(found, key=lambda item: (KINDS.index(item["kind"]), -size[id(item)], item["name"]))


# Data -----------------------------------------------------------------------


def build(conformance: Path) -> dict[str, Any]:
    batteries = conformance / "batteries"
    declared = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in batteries.glob("hosts/*.json")}
    hosts = sorted(declared, key=lambda host: (list(LABELS).index(host) if host in LABELS else len(LABELS), host))
    declared = {host: declared[host] for host in hosts}
    pack = json.loads((batteries / "nodes.v0.json").read_text(encoding="utf-8"))
    scenarios = scenario_rows(conformance / "scenarios", hosts)
    rows, missing, unmatched = battery_rows(pack["nodes"], declared)
    base = [row for row in rows if "@" not in row["id"]]
    totals = {}
    for host in hosts:
        states = collections.Counter(row["hosts"][host]["status"] for row in scenarios)
        open_cases = [row for row in base if any(_is_open(check) for check in row["hosts"][host].values())]
        totals[host] = {
            "scenarios": {"pass": states["pass"], "pending": states["pending"]},
            "cases": {"without_refusal": len(base) - len(open_cases), "with_refusal": len(open_cases)},
            "checks": {check: dict(sorted(collections.Counter(row["hosts"][host][check]["status"] for row in base).items())) for check in CHECKS},
            "declared_entries": len(declared[host]["refusals"]),
            "declared_archive_refusals": sum(entry["cases"] for entry in declared[host].get("archive_refusals", [])),
        }
    return {
        "schema": "nirs4all.sdk-comparison.v0",
        "generated_by": "conformance/tools/generate_sdk_comparison.py",
        "methods": {key: pack["methods"][key] for key in ("package", "abi")},
        "hosts": {host: LABELS.get(host, host) for host in hosts},
        "counts": {"scenarios": len(scenarios), "methods": len(pack["nodes"]), "cases": len(base), "forms": len(rows) - len(base)},
        "totals": totals,
        "differences": differences(scenarios, rows, missing),
        "notes": NOTES,
        "cases_not_in_nodes_file": missing,
        "archive_counts_that_differ": unmatched,
        "scenarios": scenarios,
        "batteries": rows,
    }


def render_data(data: dict[str, Any]) -> str:
    """JSON with one line per scenario and per case, so that a change is easy to read."""
    parts = []
    for key, value in data.items():
        if isinstance(value, list) and value:
            body = "[\n  " + ",\n  ".join(json.dumps(item, ensure_ascii=False) for item in value) + "\n ]"
        else:
            body = json.dumps(value, ensure_ascii=False)
        parts.append(f" {json.dumps(key)}: {body}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


# Page -----------------------------------------------------------------------


def text(value: str) -> str:
    return re.sub(r"`([^`]*)`", r"<code>\1</code>", html.escape(value, quote=False))


def badge(label: str, tone: str) -> str:
    # The orange of the theme is too light for text, so a warning has a filled badge.
    classes = f"sd-bg-{tone} sd-bg-text-{tone}" if tone == "warning" else f"sd-outline-{tone} sd-text-{tone}"
    return f'<span class="sd-badge {classes}">{text(label)}</span>'


def table(head: list[str], rows: list[list[str]]) -> str:
    """An HTML table with the classes of the site. No blank line: Markdown would end the HTML there."""
    top = "".join(f'<th class="head">{cell}</th>' for cell in head)
    body = "\n".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="table-wrapper docutils container">\n<table class="docutils align-default">\n<thead><tr>{top}</tr></thead>\n<tbody>\n{body}\n</tbody>\n</table>\n</div>'


def details(anchor: str, summary: str, body: str) -> str:
    # The anchor is inside, so that a link to it opens the block.
    return f'<details>\n<summary>{summary}</summary>\n<div id="{anchor}">\n{body}\n</div>\n</details>'


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower())


def share(good: int, total: int) -> str:
    return badge(f"{good}/{total}", "success" if good == total else "warning" if good else "danger")


def scenario_cell(value: dict[str, Any]) -> str:
    if value["status"] == "pending":
        return badge("pending", "warning")
    return badge("passes", "success") + ("<br><small>declared difference</small>" if "difference" in value else "")


def battery_cell(row: dict[str, Any], host: str) -> str:
    checks = row["hosts"][host]
    states = [value["status"] for value in checks.values()]
    if states[0] == "not run":
        return "form not run"
    if states[0] == "refused by Methods":
        return "refused by Methods"
    shown = [badge(f"{check}: {'defect' if checks[check]['status'] == 'defect' else 'refused'}", "danger" if checks[check]["status"] == "defect" else "warning") for check in checks if _is_open(checks[check])]
    if not shown and any(note["host"] == host and row["method"].startswith(note["about"]) for note in NOTES):
        return badge("equal", "success") + "<br><small>see the note above</small>"
    return "<br>".join(shown) or badge("equal", "success") + ("<br><small>within tolerance</small>" if "equal within tolerance" in states else "")


def difference_block(item: dict[str, Any], hosts: dict[str, str]) -> str:
    title = {"pending": "Shared scenarios", "valid difference": "Other valid result"}.get(item["kind"], "Methods")
    said: dict[str, list[str]] = {}
    for host in hosts:
        for reason, names in item["hosts"].get(host, {}).items():
            if item["kind"] == "pending":
                words = "Pending: "
            elif item["kind"] == "valid difference":
                words = "Passes, with a declared difference: "
            else:
                check, _, reason = reason.partition(": ")
                # A defect can also be a wrong result, so the page does not call it a refusal.
                words = f"{ {'direct': 'Direct call', 'pipeline': 'Pipeline', 'archive': 'Archive', 'package': 'Pipeline package'}[check] }, {'defect' if item['kind'] == 'defect' and check != 'package' else 'refused by this host'}: "
            said.setdefault(words + text(reason), []).append(f"{hosts[host]} ({len(names)})")
    rows = [["<br>".join(who), reason] for reason, who in said.items()]
    affected = sorted({name for reasons in item["hosts"].values() for names in reasons.values() for name in names})
    links = affected if item["source"] == "batteries" else [f'<a href="{SOURCE_URL}conformance/scenarios/{name}.yaml">{name}</a>' for name in affected]
    listed = f"<p>Affected: {', '.join(f'<code>{name}</code>' if item['source'] == 'batteries' else name for name in links)}</p>"
    if late := item.get("cases_not_in_nodes_file"):
        listed += f"\n<p>The host files also name {', '.join(f'<code>{name}</code>' for name in late)}. <code>nodes.v0.json</code> does not list these cases yet, so the totals leave them out.</p>"
    for note in NOTES:
        if note["about"] in json.dumps(item):
            listed += f"\n<p><strong>Note on {hosts.get(note['host'], note['host'])}.</strong> {text(note['text'])} Source: <code>{note['source']}</code>.</p>"
    parts = item["name"].split(", ")
    name = ", ".join(f"`{part}`" for part in parts) if len(parts) < 5 else f"{len(parts)} methods"
    same = [hosts[host] for host in hosts if host not in item["hosts"]]
    return f"### {title}: {name}\n\n{badge(item['kind'], 'danger' if item['kind'] == 'defect' else 'warning')} {'No entry for: ' + ', '.join(same) if same else 'Every SDK is affected'}.\n\n{table(['SDK (cases)', 'Status and declared reason'], rows)}\n\n{listed}"


def render_page(data: dict[str, Any]) -> str:
    hosts, counts, totals = data["hosts"], data["counts"], data["totals"]
    names = list(hosts.values())
    scenarios, cases = data["scenarios"], data["batteries"]
    checked = lambda host, check: sum(number for status, number in totals[host]["checks"][check].items() if status.startswith("equal"))  # noqa: E731
    by_methods = totals[next(iter(hosts))]["checks"]["direct"].get("refused by Methods", 0)
    summary = table(["", *names], [
        ["Passes the shared scenario", *(f"<strong>{totals[h]['scenarios']['pass']}</strong> of {counts['scenarios']}" for h in hosts)],
        ["Pending scenario", *(str(totals[h]["scenarios"]["pending"]) for h in hosts)],
        ["Method cases without a refusal or defect of the SDK", *(f"<strong>{totals[h]['cases']['without_refusal']}</strong> of {counts['cases']}" for h in hosts)],
        ["Pipeline equals the direct call", *(str(checked(h, "pipeline")) for h in hosts)],
        ["Archive equals the direct call", *(str(checked(h, "archive")) for h in hosts)],
    ])

    everywhere = [row for row in scenarios if all(value["status"] == "pending" for value in row["hosts"].values())]
    gaps: dict[str, list[str]] = {}
    for row in everywhere:
        gaps.setdefault(next(iter(row["hosts"].values()))["reason"], []).append(row["id"])
    common = "\n".join(f"<p><strong>{text(reason)}</strong> ({len(ids)}): " + ", ".join(f'<a href="{SOURCE_URL}conformance/scenarios/{name}.yaml">{name}</a>' for name in ids) + ".</p>" for reason, ids in sorted(gaps.items(), key=lambda gap: -len(gap[1])))

    families: dict[str, list[dict[str, Any]]] = {}
    for row in scenarios:
        families.setdefault(row["family"], []).append(row)
    scenario_matrix = table(["Family", *names], [
        [f'<a href="#scenarios-{slug(family)}">{family}</a>', *(share(sum(row["hosts"][h]["status"] == "pass" for row in rows), len(rows)) for h in hosts)] for family, rows in families.items()])
    scenario_lists = []
    for family, rows in families.items():
        lines = []
        for row in rows:
            reasons: dict[str, list[str]] = {}
            for host, value in row["hosts"].items():
                if value["status"] == "pending":
                    reasons.setdefault("Pending: " + value["reason"], []).append(hosts[host])
                elif "difference" in value:
                    reasons.setdefault("Declared difference: " + value["difference"], []).append(hosts[host])
            notes = "".join(f"<br><small>{', '.join(who) if len(who) < len(hosts) else 'All hosts'}. {text(reason)}</small>" for reason, who in reasons.items())
            expected = "<br><small>The expected result is a refusal.</small>" if row["expects"] == "refusal" else ""
            lines.append([f'<a href="{SOURCE_URL}conformance/scenarios/{row["id"]}.yaml">{row["id"]}</a><br>{text(row["title"])}{expected}{notes}', *(scenario_cell(row["hosts"][h]) for h in hosts)])
        scenario_lists.append(details(f"scenarios-{slug(family)}", f"{family}: {len(rows)} scenario{'s' * (len(rows) > 1)}", table(["Scenario", *names], lines)))

    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in cases:
        groups.setdefault(row["method"].partition(".")[0], {}).setdefault(row["method"], []).append(row)
    clean = lambda row, host: not any(_is_open(check) for check in row["hosts"][host].values())  # noqa: E731
    battery_matrix = table(["Method family", *names], [
        [f'<a href="#methods-{slug(group)}">{group}</a><br><small>{len(methods)} methods</small>',
         *(share(sum(clean(row, h) for rows in methods.values() for row in rows if "@" not in row["id"]), sum("@" not in row["id"] for rows in methods.values() for row in rows)) for h in hosts)]
        for group, methods in groups.items()])
    battery_lists = []
    for group, methods in groups.items():
        lines = []
        for method, rows in methods.items():
            cells = [battery_cell(row, h) for row in rows for h in hosts]
            if len(set(cells)) == 1:
                lines.append([f"<code>{method.partition('.')[2]}</code><br><small>{len(rows)} case{'s' * (len(rows) > 1)}</small>", *cells[: len(hosts)]])
            else:
                lines += [[f"<code>{method.partition('.')[2]}</code><br><small>{row['id'].partition('#')[2]}</small>", *(battery_cell(row, h) for h in hosts)] for row in rows]
        battery_lists.append(details(f"methods-{slug(group)}", f"{group}: {len(methods)} methods", table(["Method", *names], lines)))

    ahead = ""
    if data["cases_not_in_nodes_file"] or data["archive_counts_that_differ"]:
        late = [f"`{entry['id']}`" for entry in data["cases_not_in_nodes_file"]]
        differ = [f"{hosts[entry['host']]} declares {entry['declared_cases']} archives refused with \"{entry['message']}\" and the list has {entry['listed_cases']}" for entry in data["archive_counts_that_differ"]]
        ahead = ("\n- **The host files are ahead of the case list.** They name cases that `nodes.v0.json` does not hold yet" + (f": {', '.join(late)}" if late else "") + "." + (f" {'; '.join(differ)}." if differ else "") + " The totals count the listed cases only.")
    blocks = "\n\n".join(difference_block(item, hosts) for item in data["differences"])
    nl = "\n\n"
    return f"""# How the SDKs compare

<!-- Generated by conformance/tools/generate_sdk_comparison.py. Do not edit. -->

The goal is that the {len(hosts)} SDKs give the same result for the same analysis. They are not there
yet. This page shows where they are equal and where they differ. A program writes it from the
[shared conformance files]({SOURCE_URL}conformance/README.md). [What each language can do](SDK_API_PARITY.md)
lists the public functions.

## Summary

{summary}

- A **scenario** is one analysis with an expected result or an expected refusal. One program judges every host.
- A **method case** runs one Methods node three times: called directly, in a pipeline, and from its
  saved `.n4a` archive. The three results must be equal. Methods itself refuses {by_methods} cases on every host.
  They are not counted as equal, nor as a refusal of the SDK.
- The method cases are the same for every host, but each SDK has its own test program. A note below says where a
  test program, and not the SDK, can explain a difference in these counts.
- **Pending** means that the host does not pass the scenario yet. The scenario was run, and the host refused it or
  returned an incomplete result, as declared. Pending is never a pass.
- **Defect** means that the case should work, or that its result is wrong. **Scope** means that the SDK states that it does
  not do this. **Owner limit** means that the refusal comes from a library below the SDK.

## What is not identical yet

Defects come first, then pending scenarios, limits and valid differences. In each kind, the entry that affects the
most cases comes first. The reasons are those of the conformance files.

{blocks}

## Pending on every host

These {len(everywhere)} scenarios are the same everywhere: no host passes them yet.

{common}

## Shared scenarios by family

The number of scenarios that each host passes. A family is the first part of the scenario name. Select one to open its list.

{scenario_matrix}

{nl.join(scenario_lists)}

## Methods by family

The number of cases without a refusal or defect of the SDK, for {counts['methods']} methods. Select a family to open its list.
"Equal" means that the direct call, the pipeline and the archive agree in every bit. "Within tolerance" means
that the host file declares a tolerance and its cause.

{battery_matrix}

{nl.join(battery_lists)}

## What this comparison does not cover

- **Models of each language.** Controllers and operators from other libraries (scikit-learn, PyTorch, mlr3, JavaScript
  libraries) differ by design. They are tested in their own SDK.
- **Speed and memory.** Nothing here measures them.
- **Other systems.** The conformance runs use Linux, and Octave, not a licensed MATLAB. The Node/WASM results come from
  Node.js, not from a browser.
- **Archives between languages.** Each host reads its own archive here. [Parity](PARITY.md) describes the exchange tests.
- **A published release.** The data describe the conformance files of this version of the source code, with Methods
  {data['methods']['package']} (ABI {data['methods']['abi']}) as the source of the case list. They say what each host must show. A
  conformance run fails when a host shows something else. This page is not the log of a run.{ahead}

## Data

<p><a href="_static/sdk-comparison.json">sdk-comparison.json</a> holds every status and reason of this page.</p>

To write the page again after a change in `conformance/`, run
`python conformance/tools/generate_sdk_comparison.py`. With `--check`, the program fails when the page is stale.
"""


def render_objects(objects: dict[str, Any], labels: dict[str, str]) -> list[str]:
    """The properties and the methods of each object that a function gives."""
    lines: list[str] = []
    for name, spec in objects.items():
        lines += [f"### {name}", "", spec["help"], *([spec["notes"]] if "notes" in spec else []), ""]
        if spec["properties"]:
            lines += ["| Property | Type | What it is |", "| --- | --- | --- |"]
            lines += [f"| `{key}` | {kind} | {text} |" for key, (kind, text) in spec["properties"].items()] + [""]
        lines += ["| Method | Ordered arguments | Result | What it does |", "| --- | --- | --- | --- |"]
        for key, method in spec["methods"].items():
            args = ", ".join(f"`{arg}`" for arg in method["arguments"])
            only = f" Only in {', '.join(labels.get(one, one) for one in method['languages'])}." if "languages" in method else ""
            lines.append(f"| `{key}` | {args} | {method['result']} | {method['help']}{only} |")
        lines.append("")
    return lines[:-1]


def render_api() -> str:
    """One row per shared operation, including the dataset methods of Python, then the objects."""
    api = json.loads((ROOT / "conformance/api.yaml").read_text(encoding="utf-8"))
    labels = {**LABELS, "javascript": "JavaScript"}
    lines = [
        "# Public functions across languages", "",
        "Generated from [Core’s API table](../conformance/api.yaml). See [conformance](SDK_COMPARISON.md) for tested scenarios and limits.", "",
        *[f"- **{labels.get(key, key.capitalize())}** — {text}" for key, text in api["calling"].items()], "",
        "| Task | Python | R | MATLAB/Octave | JavaScript | Rust | Command |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, spec in api["functions"].items():
        python = "data" if "method" in spec else "nirs4all"
        rust = f"`nirs4all::{name}`" if "command" in spec or name == "command" else "—"
        command = f"`nirs4all {name}`" if "command" in spec else "—"
        lines.append(f"| {spec['help']} | `{python}.{name}` | `nirs4all_{name}` | `nirs4all.{name}` | `{name}` | {rust} | {command} |")
    lines += ["", "## Arguments and defaults", "", "| Function | Ordered arguments | Result and fields | Refusals |", "| --- | --- | --- | --- |"]
    for name, spec in api["functions"].items():
        args = ", ".join(f"`{arg}`" for arg in spec["arguments"])
        fields = ", ".join(f"`{field}`" for field in spec["fields"])
        result = spec["result"] + (f" ({fields})" if fields else "")
        lines.append(f"| `{name}` | {args} | {result} | {spec['refuses']} |")
    lines += ["", "## Objects", "", "The names and the arguments are the same in every language.", "", *render_objects(api["objects"], labels)]
    lines += ["", "## Choices shared by the hosts", "", *["- " + text for text in api["decisions"]]]
    lines += ["", "## Host facilities", "", *["- " + text for text in api["local"].values()]]
    lines += ["", "## Internal commands", "", ", ".join(f"`{name}`" for name in api["internal_commands"])]
    return "\n".join(lines) + "\n"


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when a committed output is stale")
    check = parser.parse_args(arguments).check
    data = build(ROOT / "conformance")
    stale = []
    for name, content in ((DATA, render_data(data)), (PAGE, render_page(data)), ("docs/SDK_API_PARITY.md", render_api())):
        path = ROOT / name
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                stale.append(name)
        else:
            path.write_text(content, encoding="utf-8")
    if stale:
        print(f"stale: {', '.join(stale)}; run {data['generated_by']}", file=sys.stderr)
        return 1
    for host, total in data["totals"].items():
        print(f"{host}: {total['scenarios']['pass']} scenarios pass, {total['scenarios']['pending']} pending; {total['cases']['without_refusal']} of {data['counts']['cases']} cases without a refusal")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
