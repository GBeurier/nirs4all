"""Real native generator tests for the public facade."""
from __future__ import annotations

import os
import unittest

from nirs4all_core import generate


@unittest.skipUnless(os.environ.get("NIRS4ALL_CORE_CLI"), "requires the native Core CLI")
class GenerationTest(unittest.TestCase):
    def test_native_constraints_shapes_and_seeded_subset(self) -> None:
        choices = {"shape": [[2, 3], [4, 5]], "selection": ["one", "two"]}
        constraints = {"exclude": [[{"dimension": "shape", "label": "choice:1"},
                                    {"dimension": "selection", "label": "choice:1"}]]}
        all_variants = generate(choices, constraints=constraints, random_state=17)
        self.assertEqual(len(all_variants), 3)
        sampled = generate(choices, strategy="random", count=2, constraints=constraints, random_state=17)
        self.assertEqual(sampled, generate(choices, strategy="random", count=2, constraints=constraints, random_state=17))
        self.assertTrue(all(variant in all_variants for variant in sampled))
        self.assertEqual(len({variant["variant_id"] for variant in sampled}), 2)
        with self.assertRaises(RuntimeError):
            generate(choices, strategy="random", count=4, constraints=constraints)
