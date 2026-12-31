"""Registry gates stay independent when npm publication is deferred."""

import json
import shutil
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_upstream_locks as locks


class UpstreamLockTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for path in ("compat/upstreams.toml", "Cargo.lock", "bindings/wasm/package.json", "bindings/wasm/package-lock.json"):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(locks.ROOT / path, root / path)
        self.enterContext(patch.object(locks, "ROOT", root))
        self.lock = root / "bindings/wasm/package-lock.json"
        lock = json.loads(self.lock.read_text())
        methods = lock["packages"]["node_modules/@nirs4all/methods"]
        methods.pop("resolved", None)
        methods.pop("integrity", None)
        self.lock.write_text(json.dumps(lock))
        refs = root / "compat/upstreams.toml"
        # Exercise the state after Cargo publication, even while the checkout
        # uses local candidate crates. Only this temporary fixture gets registry
        # metadata. The real release job checks the unmodified lock separately.
        cargo = root / "Cargo.lock"
        sections = cargo.read_text().split("[[package]]")
        for index, section in enumerate(sections[1:], 1):
            if "source =" not in section:
                sections[index] = '\nsource = "registry+https://registry.invalid"\nchecksum = "fixture"\n' + section
        cargo.write_text("[[package]]".join(sections))
        # Another owner can already be waiting for npm independently of Methods.
        text = refs.read_text().replace('status = "candidate"', 'status = "npm-pending"')
        methods_ref = next(row for row in tomllib.loads(text)["upstream"] if row["key"] == "methods")
        if "status" not in methods_ref:
            text = text.replace('key = "methods"', 'key = "methods"\nstatus = "npm-pending"')
        refs.write_text(text)

    def test_missing_npm_records_block_full_publication_only(self):
        self.assertFalse(locks.check(False, published_cargo=True))
        with self.assertRaisesRegex(ValueError, "@nirs4all/methods"):
            locks.check(True)
        cargo = locks.ROOT / "Cargo.lock"
        cargo.write_text(cargo.read_text().replace("checksum =", "missing_checksum ="))
        with self.assertRaisesRegex(ValueError, "registry checksum"):
            locks.check(False, published_cargo=True)

    def test_resolution_requires_public_integrity_before_writing(self):
        before = self.lock.read_bytes()
        with patch.object(locks, "resolve_dist", return_value={"resolved": "file:local", "integrity": "sha512-test"}):
            with self.assertRaises(ValueError):
                locks.check(True, resolve_npm=True)
        self.assertEqual(self.lock.read_bytes(), before)
        with patch.object(locks, "resolve_dist", return_value={"resolved": "https://registry.npmjs.org/test.tgz", "integrity": "sha512-test"}):
            self.assertTrue(locks.check(True, resolve_npm=True))
        self.assertTrue(locks.check(True))
