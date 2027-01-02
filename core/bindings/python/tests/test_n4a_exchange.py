"""Owner-neutral ``.n4a`` exchange through the Python native handles.

Same five steps as the Rust, WASM, CLI, R and Octave tests over the shared
fixture ``bindings/rust/nirs4all/tests/parity/fixtures/n4a_host_opaque_v1``:
write, open once, read every member byte-exact, immutable update, refusals.
The storage cases use no Methods runtime and never deserialize host payloads.

The tests need the ``nirs4all_core._native`` wheel. Without it they are skipped
with an explicit reason, unless ``NIRS4ALL_REQUIRE_CORE_N4A=1`` turns the skip
into a failure. The create and update goldens in ``expected.json`` are mandatory:
a ``null`` (pending) value fails until the real CLI output has been recorded.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nirs4all_core as core
from nirs4all_core import _n4a

FIXTURE = Path(__file__).resolve().parents[3] / "bindings/rust/nirs4all/tests/parity/fixtures/n4a_host_opaque_v1"

try:
    from nirs4all_core import _native  # noqa: F401

    NATIVE = True
except ImportError:  # pragma: no cover - depends on the wheel build
    NATIVE = False

if not NATIVE and os.environ.get("NIRS4ALL_REQUIRE_CORE_N4A") == "1":  # pragma: no cover
    raise ImportError("NIRS4ALL_REQUIRE_CORE_N4A=1 but nirs4all_core._native is not installed")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _members(listing: Path) -> list[tuple[str, bytes]]:
    entries = json.loads(listing.read_text(encoding="utf-8"))
    return [(entry["path"], (listing.parent / entry["file"]).read_bytes()) for entry in entries]


def _member_paths(listing: Path) -> list[tuple[str, Path]]:
    entries = json.loads(listing.read_text(encoding="utf-8"))
    return [(entry["path"], listing.parent / entry["file"]) for entry in entries]


class FacadeContractTests(unittest.TestCase):
    def test_new_names_are_exported_once_from_the_facade(self) -> None:
        for name in ("open_n4a_file", "write_n4a_file"):
            with self.subTest(name=name):
                self.assertIn(name, core.__all__)
                self.assertIs(getattr(core, name), getattr(_n4a, name))


class N4aFileTests(unittest.TestCase):
    """File-backed handle, streams, mutation, budget and the streaming writer."""

    MODEL = "host/model.bin"

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = (FIXTURE / "manifest.json").read_bytes()
        cls.files = _members(FIXTURE / "members.json")
        cls.paths = _member_paths(FIXTURE / "members.json")
        cls.originals = dict(cls.files)
        cls.expected = json.loads((FIXTURE / "expected.json").read_text(encoding="utf-8"))
        cls.update_manifest = (FIXTURE / "update/manifest.json").read_bytes()
        cls.replacement_paths = _member_paths(FIXTURE / "update/members.json")

    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)
        self.path = self.dir / "host.n4a"
        self.receipt = core.write_n4a_file(self.path, self.manifest, self.files)

    def open(self, path: Path | None = None, **kwargs: object):
        handle = core.open_n4a_file(path or self.path, **kwargs)  # type: ignore[arg-type]
        self.addCleanup(handle.close)
        return handle

    # -- writer -----------------------------------------------------------------

    def test_host_payloads_are_inert_bytes(self) -> None:
        archive = core.write_n4a_container(self.manifest.decode("utf-8"), self.files)
        self.assertIsInstance(archive, bytes)
        self.assertEqual(archive, self.path.read_bytes())
        with self.assertRaises(TypeError):
            core.write_n4a_container(123, self.files)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            core.write_n4a_container(self.manifest, [(self.MODEL, "text")])  # type: ignore[list-item]
        with mock.patch("pickle.loads", side_effect=AssertionError("loaded a host model")), self.open() as handle:
            model = handle.member(self.MODEL)
            self.assertEqual(model[:2], b"\x80\x04")
            self.assertEqual(model, self.originals[self.MODEL])
            with self.assertRaises(TypeError):
                type(handle)()
            with self.assertRaises(AttributeError):
                handle.member = lambda path: b""  # type: ignore[misc]
        source = Path(_n4a.__file__).read_text(encoding="utf-8").lower()
        for name in ("pickle", "joblib", "dill", "cloudpickle"):
            self.assertNotIn(name, source)

    def test_file_writer_matches_the_byte_writer_and_reports_what_it_wrote(self) -> None:
        expected = core.write_n4a_container(self.manifest, self.files)
        written = self.path.read_bytes()
        self.assertEqual(written, expected)
        readability = self.expected["container"]
        self.assertEqual(
            self.receipt,
            {
                "container_sha256": _sha(expected),
                "manifest_sha256": readability["manifest_sha256"],
                "byte_length": len(expected),
                "members": self.receipt["members"],
            },
        )
        # The receipt members are Core's own final inventory: no recomputation by the facade.
        self.assertEqual(
            {entry["path"]: (entry["byte_length"], entry["sha256"]) for entry in self.receipt["members"]},
            {path: (len(data), _sha(data)) for path, data in self.files},
        )
        self.assertEqual(len(self.receipt["members"]), len(self.files))
        self.assertTrue(all(set(entry) == {"path", "byte_length", "sha256"} for entry in self.receipt["members"]))
        self.assertEqual(_sha(written), readability["container_sha256"])

    def test_path_and_mixed_members_are_streamed_by_core(self) -> None:
        expected = self.path.read_bytes()
        by_path = self.dir / "by-path.n4a"
        core.write_n4a_file(by_path, self.manifest, [(path, source) for path, source in self.paths])
        self.assertEqual(by_path.read_bytes(), expected)
        mixed = self.dir / "mixed.n4a"
        core.write_n4a_file(
            mixed,
            self.manifest.decode("utf-8"),
            [(path, source if index % 2 else self.originals[path]) for index, (path, source) in enumerate(self.paths)],
        )
        self.assertEqual(mixed.read_bytes(), expected)

    def test_update_from_a_file_never_touches_the_base(self) -> None:
        before = self.path.read_bytes()
        destination = self.dir / "updated.n4a"
        with self.open() as base:
            core.write_n4a_file(destination, self.update_manifest, self.replacement_paths, base=base)
        self.assertEqual(_sha(destination.read_bytes()), self.expected["update"]["container"]["container_sha256"])
        self.assertEqual(self.path.read_bytes(), before)

    def test_writer_never_replaces_and_refuses_before_publishing(self) -> None:
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            core.write_n4a_file(self.path, self.manifest, self.files)
        self.assertEqual(self.path.read_bytes(), before)
        listing = sorted(os.listdir(self.dir))
        base = self.open()
        refused = self.dir / "refused.n4a"
        bad_cases = {
            "undeclared": (self.update_manifest, self.replacement_paths + [("host/undeclared.bin", b"\x01")], base),
            "duplicate": (self.update_manifest, self.replacement_paths * 2, base),
            "uncovered": (self.manifest, self.files[:-1], None),
            "missing source": (self.update_manifest, [(self.MODEL, self.dir / "absent.bin")], base),
        }
        for label, (manifest, members, base_handle) in bad_cases.items():
            with self.subTest(label=label), self.assertRaises((ValueError, OSError)):
                core.write_n4a_file(refused, manifest, members, base=base_handle)
        self.assertFalse(refused.exists())
        self.assertEqual(sorted(os.listdir(self.dir)), listing, "no staged file may remain")
        with self.assertRaises(TypeError):
            core.write_n4a_file(refused, self.manifest, [("host/recipe.json", "a str is ambiguous")])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            core.write_n4a_file(refused, self.manifest, self.files, base=object())  # type: ignore[arg-type]

    # -- handle -----------------------------------------------------------------

    def test_file_handle_reads_the_exact_members(self) -> None:
        archive = self.path.read_bytes()
        handle = self.open()
        self.assertEqual(_sha(handle.manifest_bytes()), self.receipt["manifest_sha256"])
        view = handle.view()
        self.assertEqual(view["executability"], "not_evaluated")
        for key in ("container_sha256", "manifest_sha256", "byte_length"):
            self.assertEqual(view["readability"][key], self.receipt[key], key)
        for path, original in self.files:
            self.assertEqual(handle.member(path), original, path)
        self.assertEqual(handle.artifact_member_paths("model"), [self.MODEL])
        self.assertEqual(handle.artifact_member_paths("dataset-ref"), [])
        with self.assertRaises(KeyError):
            handle.member("host/absent.bin")
        with self.assertRaises(KeyError):
            handle.open_member("host/absent.bin")
        with self.assertRaises(KeyError):
            handle.artifact_member_paths("absent")
        sink = io.BytesIO()
        self.assertEqual(handle.copy_archive_to(sink), len(archive))
        self.assertEqual(sink.getvalue(), archive)
        sink = io.BytesIO()
        self.assertEqual(handle.copy_member_to(self.MODEL, sink), len(self.originals[self.MODEL]))
        self.assertEqual(sink.getvalue(), self.originals[self.MODEL])
        with self.assertRaises(KeyError):
            handle.copy_member_to("host/absent.bin", io.BytesIO())

    def test_copy_destinations_keep_their_own_errors_and_partial_writes(self) -> None:
        handle = self.open()

        class Failing:
            def write(self, data: bytes) -> int:
                raise OSError("disk full")

        class Short:
            def __init__(self) -> None:
                self.chunks: list[bytes] = []

            def write(self, data: bytes) -> int:
                taken = max(1, len(data) // 2)
                self.chunks.append(bytes(data[:taken]))
                return taken

        with self.assertRaisesRegex(OSError, "disk full"):
            handle.copy_archive_to(Failing())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            handle.copy_archive_to(object())  # type: ignore[arg-type]
        short = Short()
        handle.copy_archive_to(short)  # type: ignore[arg-type]
        self.assertEqual(b"".join(short.chunks), self.path.read_bytes())

    def test_handle_lifecycle(self) -> None:
        handle = self.open()
        stream = handle.open_member(self.MODEL)
        self.assertFalse(handle.closed)
        handle.close()
        self.assertTrue(handle.closed)
        for call in (handle.view, handle.manifest_bytes, lambda: handle.member(self.MODEL), lambda: handle.open_member(self.MODEL)):
            with self.assertRaises(ValueError):
                call()
        # A stream opened earlier owns its reference and still verifies.
        self.assertEqual(stream.read(), self.originals[self.MODEL])
        self.assertTrue(stream.verified)
        with core.open_n4a_file(self.path) as scoped:
            self.assertFalse(scoped.closed)
        self.assertTrue(scoped.closed)

    # -- streams ------------------------------------------------------------------

    def test_stream_is_unverified_until_its_last_byte_and_works_with_io(self) -> None:
        model = self.originals[self.MODEL]
        handle = self.open()
        with handle.open_member(self.MODEL) as stream:
            self.assertEqual((stream.byte_length, stream.remaining, stream.verified), (len(model), len(model), False))
            self.assertTrue(stream.readable() and not stream.seekable())
            head = stream.read(5)
            self.assertEqual(head, model[:5])
            self.assertEqual((stream.tell(), stream.remaining, stream.verified), (5, len(model) - 5, False))
            rest = stream.read()
            self.assertEqual(head + rest, model)
            self.assertTrue(stream.verified)
            self.assertEqual(stream.read(), b"")
            self.assertEqual(stream.readinto(bytearray(8)), 0)
        self.assertTrue(stream.closed)
        with self.assertRaises(ValueError):
            stream.read()
        collected = bytearray()
        reader = handle.open_member(self.MODEL)
        buffer = bytearray(7)
        while count := reader.readinto(buffer):
            collected += buffer[:count]
        self.assertEqual(bytes(collected), model)
        self.assertTrue(reader.verified)
        raw = handle.open_member(self.MODEL)
        with io.BufferedReader(raw) as buffered:
            self.assertEqual(buffered.read(), model)
            self.assertTrue(raw.verified)
            self.assertIsNone(raw.flush())
        self.assertTrue(buffered.closed)
        self.assertTrue(raw.closed)
        with self.assertRaises(ValueError):
            raw.flush()
        with self.assertRaises(TypeError):
            handle.open_member(self.MODEL).readinto(b"\x00" * 8)  # type: ignore[arg-type]

    def test_a_file_changed_after_open_is_refused_at_the_last_byte(self) -> None:
        handle = self.open()
        data = self.path.read_bytes()
        offset = data.index(b"HOST-OPAQUE-MODEL")
        with self.path.open("r+b") as changed:
            changed.seek(offset)
            changed.write(bytes([data[offset] ^ 0xFF]))
        # Per-member verification: members that were not touched still read.
        self.assertEqual(handle.member("host/recipe.json"), self.originals["host/recipe.json"])
        with self.assertRaises(ValueError):
            handle.member(self.MODEL)
        stream = handle.open_member(self.MODEL)
        stream.read(10)  # unverified bytes may be delivered before the end
        self.assertFalse(stream.verified)
        with self.assertRaises(ValueError):
            stream.read()  # the final bytes are withheld
        self.assertFalse(stream.verified)
        buffer = bytearray(64)
        with self.assertRaises(ValueError):
            handle.open_member(self.MODEL).readinto(buffer)
        self.assertEqual(bytes(buffer), bytes(64), "withheld bytes must not reach the caller's buffer")
        with self.assertRaises(ValueError):
            handle.copy_member_to(self.MODEL, io.BytesIO())
        with self.assertRaises(ValueError):
            handle.copy_archive_to(io.BytesIO())
        with self.assertRaises(ValueError):
            core.open_n4a_file(self.path)

    def test_a_truncated_file_is_refused(self) -> None:
        handle = self.open()
        reader = handle.open_member(self.MODEL)
        os.truncate(self.path, 10)
        with self.assertRaises(ValueError):
            reader.read()
        with self.assertRaises(ValueError):
            reader.read(0)
        with self.assertRaises(ValueError):
            handle.member("host/recipe.json")
        with self.assertRaises(ValueError):
            handle.copy_archive_to(io.BytesIO())
        with self.assertRaises(ValueError):
            core.open_n4a_file(self.path)

    # -- memory budget ------------------------------------------------------------

    def large_archive(self) -> tuple[Path, bytes]:
        big = bytes((index * 7) % 256 for index in range(40_000))
        manifest = json.loads(self.manifest)
        next(a for a in manifest["artifacts"] if a["id"] == "dataset")["identity"]["fingerprint"] = _sha(big)
        members = [(path, big if path == "host/data.csv" else data) for path, data in self.files]
        destination = self.dir / "large.n4a"
        core.write_n4a_file(destination, json.dumps(manifest), members)
        return destination, big

    def test_explicit_budget_refuses_materialization_but_not_streaming(self) -> None:
        destination, big = self.large_archive()
        handle = self.open(destination, memory_budget_bytes=65_536)
        with self.assertRaises(ValueError):
            handle.member("host/data.csv", memory_budget_bytes=4096)
        self.assertEqual(handle.member("host/data.csv", memory_budget_bytes=1 << 30), big)
        self.assertEqual(handle.member("host/data.csv"), big)
        # The same member streams in bounded chunks whatever the content size.
        stream = handle.open_member("host/data.csv")
        buffer = bytearray(100_000)
        first = stream.readinto(buffer)
        self.assertTrue(0 < first < len(big), "one readinto is bounded by the streaming chunk")
        collected = bytes(buffer[:first])
        while piece := stream.read(1000):
            collected += piece
        self.assertEqual(collected, big)
        self.assertTrue(stream.verified)
        sink = io.BytesIO()
        self.assertEqual(handle.copy_member_to("host/data.csv", sink), len(big))
        self.assertEqual(sink.getvalue(), big)
        self.assertEqual(self.open(destination, memory_budget_bytes=None).member("host/data.csv"), big)

    def test_a_budget_below_the_streaming_chunk_is_refused_and_bad_values_are_typed(self) -> None:
        with self.assertRaises(ValueError):
            core.open_n4a_file(self.path, memory_budget_bytes=1)
        with self.assertRaises(ValueError):
            core.open_n4a_file(self.path, memory_budget_bytes=-1)
        with self.assertRaises(TypeError):
            core.open_n4a_file(self.path, memory_budget_bytes=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            core.open_n4a_file(self.dir / "absent.n4a")
        with self.assertRaises(ValueError):
            core.open_n4a_file(self.dir)

    def test_a_generous_budget_changes_no_byte_of_the_in_memory_routes(self) -> None:
        archive = self.path.read_bytes()
        budget = 1 << 30
        self.assertEqual(core.write_n4a_container(self.manifest, self.files, memory_budget_bytes=budget), archive)

    def test_in_memory_copies_admit_the_resident_archive_and_destination(self) -> None:
        destination, big = self.large_archive()
        archive = destination.read_bytes()
        # One archive fits; the owned Rust archive plus each requested copy
        # exceeds this budget. File reads fill Python memory directly instead.
        budget = 65_536
        self.assertLess(len(archive), budget)
        self.assertGreater(len(archive) + len(big), budget)
        with self.open(destination) as handle:
            members = [(path, handle.member(path)) for path, _ in self.files]
            with self.assertRaisesRegex(ValueError, "authorized"):
                core.write_n4a_container(handle.manifest_bytes(), members, memory_budget_bytes=budget)
            self.assertEqual(core.write_n4a_container(handle.manifest_bytes(), members), archive)


if __name__ == "__main__":
    unittest.main()
