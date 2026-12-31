"""Release channels must remain independently patchable."""
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts.versions import CRATES, ROOT, changes, check_history, manifests


class ChannelTests(unittest.TestCase):
    def test_patch_one_language_at_a_time(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            files = ["Cargo.lock", "bindings/python/pyproject.toml", "bindings/python/src/nirs4all_core/__init__.py",
                     "bindings/wasm/package.json", "bindings/wasm/package-lock.json", "bindings/matlab/VERSION"]
            for name in files + [f"bindings/{crate}/Cargo.toml" for crate in CRATES.values()]:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
            expected = manifests(root)
            for index, target in enumerate(expected):
                with self.subTest(target=target):
                    expected[target] = f"9.8.{index}"
                    edits = changes(root, {target: expected[target]})
                    if target in {"npm", "matlab"}:
                        self.assertTrue(all(path.is_relative_to(root / ("bindings/wasm" if target == "npm" else "bindings/matlab")) for path in edits))
                    for path, content in edits.items():
                        path.write_text(content)
                    self.assertEqual(manifests(root), expected)
                    self.assertEqual(changes(root, expected), {})

    def test_history_is_specific_to_the_package(self):
        tags = ["1.11.0", "r-v0.12.0", "core-v0.11.2", "npm-v0.11.6", "npm-v0.12.0-rc.1"]
        check_history({"rust": "0.11.3", "npm": "0.11.7"}, tags)
        with self.assertRaises(ValueError):
            check_history({"rust": "0.11.7"}, tags)
        with self.assertRaises(ValueError):
            check_history({"npm": "0.11.3"}, tags)
