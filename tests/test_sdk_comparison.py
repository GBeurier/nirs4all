"""The SDK comparison page says what the conformance files declare."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sdk_comparison", ROOT / "conformance/tools/generate_sdk_comparison.py")
assert _spec is not None and _spec.loader is not None
comparison = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(comparison)


class SdkComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = comparison.build(ROOT / "conformance")

    def test_committed_outputs_are_current(self):
        self.assertEqual(comparison.main(["--check"]), 0)

    def test_every_battery_host_appears_in_every_row(self):
        hosts = {path.stem for path in (ROOT / "conformance/batteries/hosts").glob("*.json")}
        self.assertEqual(set(self.data["hosts"]), hosts)
        for row in self.data["scenarios"] + self.data["batteries"]:
            self.assertEqual(set(row["hosts"]), hosts, row["id"])

    def test_totals_are_the_sums_of_the_rows(self):
        self.assertEqual(self.data["counts"]["scenarios"], len(list((ROOT / "conformance/scenarios").glob("*.yaml"))))
        pack = json.loads((ROOT / "conformance/batteries/nodes.v0.json").read_text(encoding="utf-8"))
        self.assertEqual(self.data["counts"]["cases"], pack["counts"]["cases"])
        cases = [row for row in self.data["batteries"] if "@" not in row["id"]]
        for host, total in self.data["totals"].items():
            states = [row["hosts"][host]["status"] for row in self.data["scenarios"]]
            self.assertEqual(total["scenarios"], {"pass": states.count("pass"), "pending": states.count("pending")})
            self.assertEqual(sum(total["scenarios"].values()), len(states))
            self.assertEqual(sum(total["cases"].values()), len(cases))
            for check in comparison.CHECKS:
                self.assertEqual(sum(total["checks"][check].values()), len(cases))

    def test_every_declared_refusal_is_shown_or_reported_without_a_case(self):
        rows = {row["id"]: row["hosts"] for row in self.data["batteries"]}
        missing = {row["id"]: row["hosts"] for row in self.data["cases_not_in_nodes_file"]}
        for host in self.data["hosts"]:
            declared = json.loads((ROOT / f"conformance/batteries/hosts/{host}.json").read_text(encoding="utf-8"))["refusals"]
            for key in declared:
                if key in missing:
                    self.assertIn(host, missing[key])
                else:
                    self.assertTrue({"refused", "defect", "refused by Methods"} & {check["status"] for check in rows[key][host].values()}, (host, key))

    def test_statuses_of_a_small_declaration(self):
        case = {"id": "a.b#regressor", "role": "regressor", "inputs": {}, "direct": {"outcome": "run"}}
        refusal = {"stage": "pipeline", "kind": "scope", "message": "no", "reason": "not here"}
        declared = {"python": {"refusals": {}}, "r": {"refusals": {case["id"]: refusal, "a.c#regressor": refusal}}}
        rows, missing, unmatched = comparison.battery_rows([{"id": "a.b", "cases": [case]}], declared)
        states = {host: [check["status"] for check in checks.values()] for host, checks in rows[0]["hosts"].items()}
        self.assertEqual(states, {"python": ["equal"] * 3, "r": ["equal", "refused", "not reached"]})
        self.assertEqual([row["id"] for row in missing], ["a.c#regressor"])
        self.assertEqual(unmatched, [])

    def test_the_scenario_reader_agrees_with_yaml(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("PyYAML is not installed")
        for path in (ROOT / "conformance/scenarios").glob("*.yaml"):
            source = path.read_text(encoding="utf-8")
            ours, theirs = comparison.read_scenario(source), yaml.load(source, Loader=yaml.BaseLoader)
            self.assertEqual(ours, {key: theirs[key] for key in ours}, path.name)

    def test_the_keywords_of_a_scenario_come_from_its_recipe(self):
        rows = {row["id"]: row["keywords"] for row in self.data["scenarios"]}
        self.assertEqual(rows["native.pending.merge_predictions"], ["branch", "merge", "merge=predictions", "model", "split"])
        self.assertLessEqual({"branch.by_filter", "merge=features"}, set(rows["native.pending.by_filter"]))
        self.assertIn("exclude.mode=any", rows["native.pending.exclude_any"])
        parameter = {"model": {"class": "a.B", "params": {"count": 3, "tag": 1}}}
        self.assertEqual(comparison.recipe_keywords([parameter]), {"model"})

    def test_an_unknown_yaml_form_is_refused(self):
        for source in ("title: |\n  text", "title: [a,\n  b]", "families:\n  - T01\n  b: 1"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                comparison.read_scenario(source)


if __name__ == "__main__":
    unittest.main()
