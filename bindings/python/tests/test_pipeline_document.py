"""Document retention at the public loader boundary; no model fitting."""

import json
import re
import tempfile
import unittest
from copy import deepcopy
from datetime import date
from pathlib import Path

import nirs4all_core as n4core


class PipelineDocumentTests(unittest.TestCase):
    def test_duplicate_split_keys_are_refused_before_owner_dispatch(self):
        documents = {
            ".json": r'{"pipeline":[{"class":"n4m.KennardStone","params":{"test_size":0,"test_\u0073ize":0.25}}]}',
            ".yaml": "pipeline:\n  - class: n4m.KennardStone\n    params: {test_size: 0, test_size: 0.25}",
        }
        with tempfile.TemporaryDirectory() as directory:
            for suffix, text in documents.items():
                path = Path(directory) / ("recipe" + suffix)
                path.write_text(text, encoding="utf-8")
                for source in (text, path):
                    with self.subTest(source=source), self.assertRaisesRegex(ValueError, "Duplicate pipeline key 'test_size'"):
                        n4core.parse_execution_plan(source)

    def test_yaml_numbers_with_two_readings_are_refused(self):
        for text in ("010", "-010", "+07", "08", "1_000", "1_0.5", "1.0_5", "1:30", "1:30:45", "1:30.5"):
            for form in ("{}", "[1, {}]", "{{{}: 1}}"):
                with self.subTest(text=text, form=form), self.assertRaisesRegex(ValueError, f"ambiguous YAML value '{re.escape(text)}'"):
                    n4core.load_pipeline_definition(f"value: {form.format(text)}\npipeline: []")
            for quoted in (f"'{text}'", f'"{text}"', f"!!str {text}"):
                definition = n4core.load_pipeline_definition(f"value: {quoted}\npipeline: []")
                self.assertEqual(definition.as_dict()["value"], text)

    def test_yaml_texts_dates_and_boolean_words_keep_their_reading(self):
        definition = n4core.load_pipeline_definition(
            "day: 2026-12-24\nratio: 10:75\nversion: 1.2.3_4\nwords: [yes, no, on, off]\nnumbers: [0, 10, 0.5]\npipeline: []"
        ).as_dict()
        self.assertEqual(definition.pop("pipeline"), [])
        self.assertEqual(definition, {
            "day": date(2026, 12, 24), "ratio": "10:75", "version": "1.2.3_4",
            "words": [True, False, True, False], "numbers": [0, 10, 0.5],
        })

    def test_yaml_explicit_override_of_inherited_default_is_unambiguous(self):
        definition = n4core.load_pipeline_definition(
            "defaults: &defaults {test_size: 0.5}\n"
            "pipeline:\n  - class: n4m.KennardStone\n    params: {<<: *defaults, test_size: 0.25}"
        )
        self.assertEqual(definition.pipeline[0]["params"], {"test_size": 0.25})

    def test_root_controls_comments_and_params_survive_the_display_view(self):
        recipe = {
            "steps": [
                {"_comment": "Keep this source position."},
                {"class": "n4m.SNV", "params": {"with_std": False, "ddof": 3}},
                {
                    "model": {
                        "class": "sklearn.cross_decomposition.PLSRegression",
                        "params": {"scale": False, "n_components": 5},
                    },
                    "param": "n_components",
                    "_range_": [1, 3, 1],
                },
            ],
            "target": {"name": "response", "grain": "sample"},
            "selection": {"metric": "rmse"},
            "provenance": {"source": "example.v1.2"},
            "_comment": "This is a readable document, not an execution grant.",
        }
        original = deepcopy(recipe)
        definition = n4core.load_pipeline_definition(recipe)
        self.assertEqual(definition.as_dict(), original)
        self.assertNotIn("_comment", definition.pipeline[0])
        self.assertEqual(len(definition.pipeline), 2)
        recipe["target"]["name"] = "changed caller value"
        detached = definition.as_dict()
        detached["steps"][1]["params"]["with_std"] = True
        self.assertEqual(definition.as_dict(), original)

    def test_direct_list_keeps_comments_without_synthesizing_an_envelope(self):
        recipe = [{"_comment": "Keep me."}, {"class": "n4m.SNV"}]
        definition = n4core.load_pipeline_definition(recipe)
        self.assertEqual(definition.as_dict(), recipe)
        self.assertEqual(definition.pipeline, [{"class": "n4m.SNV"}])

    def test_exact_json_and_yaml_text_survive_inline_and_file_loading(self):
        json_text = '{"pipeline": [{"class": "n4m.SNV"}], "search": {"seed": 17}}\n'
        yaml_text = (
            "# Retain the original YAML comment.\n"
            "pipeline:\n"
            "  - class: n4m.SNV\n"
            "target:\n"
            "  name: response\n"
            "  grain: sample\n"
        )
        for suffix, text, control in ((".json", json_text, "search"), (".yaml", yaml_text, "target")):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / ("recipe" + suffix)
                path.write_text(text, encoding="utf-8")
                inline = n4core.load_pipeline_definition(text)
                file_definition = n4core.load_pipeline_definition(path)
                self.assertEqual(inline.source_text, text)
                self.assertEqual(file_definition.source_text, text)
                self.assertEqual(inline.as_dict(), file_definition.as_dict())
                self.assertIn(control, inline.as_dict())
                if suffix == ".json":
                    self.assertEqual(inline.as_dict(), json.loads(text))

    def test_manual_definition_keeps_the_existing_serialized_shape(self):
        definition = n4core.PipelineDefinition("manual", "", 17, [{"class": "n4m.SNV"}])
        self.assertEqual(
            definition.as_dict(),
            {"name": "manual", "description": "", "random_state": 17, "pipeline": [{"class": "n4m.SNV"}]},
        )


if __name__ == "__main__":
    unittest.main()
