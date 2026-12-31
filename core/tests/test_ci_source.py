"""The CI source guard accepts current branches without weakening tag repair."""
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_ci_source as MODULE

ROOT = Path(__file__).resolve().parents[1]


class SourceGuardTests(unittest.TestCase):
    def test_branch_qualification_does_not_require_historical_tag(self):
        with patch.object(MODULE.subprocess, "run") as run:
            MODULE.validate_source(ROOT, methods_ref="a" * 40)
            run.assert_not_called()

    def test_mutable_or_malformed_methods_ref_is_refused(self):
        for value in ["main", "v1.0.16", "A" * 40, "$(false)"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                MODULE.validate_source(ROOT, methods_ref=value)

    def test_tag_repair_requires_matching_version_and_ancestry(self):
        versions = {"rust": "0.3.28", "python": "0.3.29", "npm": "0.3.30", "matlab": "0.3.31"}
        with patch.object(MODULE, "manifests", return_value=versions):
            for tag in ("core-v0.3.28", "core-python-v0.3.29", "npm-v0.3.30", "matlab-v0.3.31"):
                with self.subTest(tag=tag), patch.object(MODULE.subprocess, "run") as run:
                    MODULE.validate_source(ROOT, repair_tag=tag)
                    run.assert_called_once_with(
                        ["git", "merge-base", "--is-ancestor", f"refs/tags/{tag}", "HEAD"],
                        cwd=ROOT, check=True,
                    )
            with self.assertRaisesRegex(ValueError, "version do not match"):
                MODULE.validate_source(ROOT, repair_tag="npm-v0.3.28")

    def test_malformed_tag_is_refused_before_git(self):
        for value in ("--help", "v0.3.28", "0.3.28", "r-v0.3.28"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Core release tag"):
                MODULE.validate_source(ROOT, repair_tag=value)


if __name__ == "__main__":
    unittest.main()
