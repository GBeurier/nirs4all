"""Regression checks for installed native transport."""
from __future__ import annotations

import importlib.util
import os
import unittest
from unittest.mock import patch

from nirs4all_core._native_pipeline import generate


@unittest.skipUnless(importlib.util.find_spec('nirs4all_core._native'), 'installed native extension required')
class InstalledNativeTest(unittest.TestCase):
    def test_generate_uses_shipped_extension_without_cli(self):
        with patch.dict(os.environ, {'PATH': ''}):
            os.environ.pop('NIRS4ALL_CORE_CLI', None)
            variants = generate({'components': [1, 2]})
        self.assertEqual(len(variants), 2)
