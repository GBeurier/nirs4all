"""Verify the public sealed-signal facade and native lease lifecycle."""

from __future__ import annotations

import errno
import gc
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import nirs4all_core
from nirs4all_core import shared_signal


class SharedSignalAvailabilityTests(unittest.TestCase):
    def test_refuses_unavailable_platform(self) -> None:
        with patch.object(shared_signal.sys, "platform", "darwin"), self.assertRaisesRegex(RuntimeError, "little-endian Linux"):
            shared_signal.map_signal("unused", source_id="nir", sample_ids=["a"], wavelengths=[1200.0])

    def test_refuses_unavailable_native_extension_capability(self) -> None:
        with (
            patch.object(shared_signal.sys, "platform", "linux"),
            patch.object(shared_signal.sys, "byteorder", "little"),
            patch.object(nirs4all_core, "_native", ModuleType("_native"), create=True),
            self.assertRaisesRegex(RuntimeError, "unavailable in this Core native extension"),
        ):
            shared_signal.map_signal("unused", source_id="nir", sample_ids=["a"], wavelengths=[1200.0])


@unittest.skipUnless(sys.platform == "linux" and sys.byteorder == "little", "requires little-endian Linux")
class SharedSignalTests(unittest.TestCase):
    def setUp(self) -> None:
        import numpy as np

        self.np = np
        self.values = np.array([[-0.0, 0.125], [1.5, 2.0]], dtype="<f8")
        self.axes = {"source_id": "nir", "sample_ids": ["leaf-b", "leaf-a"], "wavelengths": [1300.0, 1200.0]}

    def test_seals_and_retains_bit_exact_view_after_coordinator_closes(self) -> None:
        import fcntl
        import mmap

        with shared_signal.publish_signal(self.values, **self.axes) as published:
            self.assertIsInstance(published.descriptor, str)
            self.assertFalse(os.get_inheritable(published.fd))
            # Some Python Linux builds omit these UAPI constants from fcntl.
            seals = fcntl.fcntl(published.fd, getattr(fcntl, "F_GET_SEALS", 1034))
            required = 0x0001 | 0x0002 | 0x0004 | 0x0008  # SEAL, SHRINK, GROW, WRITE
            self.assertEqual(seals & required, required)
            with self.assertRaises(OSError) as write_error:
                os.pwrite(published.fd, b"\0", 0)
            self.assertEqual(write_error.exception.errno, errno.EPERM)
            with self.assertRaises(OSError):
                mmap.mmap(published.fd, 0, access=mmap.ACCESS_WRITE)
            mapped = shared_signal.map_signal(published.descriptor, **self.axes)
            with self.assertRaisesRegex(ValueError, "WRITEABLE"):
                mapped.setflags(write=True)
            with self.assertRaisesRegex(ValueError, "read-only"):
                mapped[0, 0] = 3.0
            self.assertFalse(mapped.flags.owndata)
            self.assertEqual(mapped.dtype, self.np.dtype("<f8"))

        with self.assertRaises(OSError) as closed:
            os.fstat(published.fd)
        self.assertEqual(closed.exception.errno, errno.EBADF)
        self.np.testing.assert_array_equal(mapped.view("<u8"), self.values.view("<u8"))

    def test_map_does_not_close_the_original_fd(self) -> None:
        with shared_signal.publish_signal(self.values, **self.axes) as published:
            mapped = shared_signal.map_signal(published.descriptor, **self.axes)
            del mapped
            gc.collect()
            self.assertEqual(os.fstat(published.fd).st_size, self.values.nbytes)

    def test_worker_can_close_inherited_fd_after_mapping(self) -> None:
        child = """
import os
import sys
sys.path.insert(0, sys.argv[1])
from nirs4all_core.shared_signal import map_signal

view = map_signal(sys.argv[3], source_id="nir",
                  sample_ids=["leaf-b", "leaf-a"], wavelengths=[1300.0, 1200.0])
os.close(int(sys.argv[2]))
assert not view.flags.writeable
assert view.shape == (2, 2)
assert view.view("<u8")[0, 0] == 0x8000000000000000
assert view[1, 0] == 1.5
"""
        root = str(Path(shared_signal.__file__).resolve().parents[1])
        with shared_signal.publish_signal(self.values, **self.axes) as published:
            result = subprocess.run(
                [sys.executable, "-IB", "-c", child, root, str(published.fd), published.descriptor],
                check=False, pass_fds=(published.fd,), capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(os.fstat(published.fd).st_size, self.values.nbytes)

    def test_publisher_closes_fd_when_the_body_raises(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "body failed"), shared_signal.publish_signal(self.values, **self.axes) as published:
            raise RuntimeError("body failed")
        with self.assertRaises(OSError) as closed:
            os.fstat(published.fd)
        self.assertEqual(closed.exception.errno, errno.EBADF)

    def test_refuses_numpy_layout_or_type_mismatch(self) -> None:
        np = self.np
        unaligned = np.ndarray(self.values.shape, dtype="<f8", buffer=bytearray(33), offset=1)
        for value, message in (
            (self.values.tolist(), "unmasked NumPy array"),
            (np.ma.array(self.values, mask=True), "unmasked NumPy array"),
            (self.values.astype("<f4"), "float64 dtype"),
            (self.values.astype(">f8"), "float64 dtype"),
            (self.values.reshape(1, 4), "shape"),
            (self.values[:, ::-1], "C-contiguous"),
            (np.asfortranarray(self.values), "C-contiguous"),
            (unaligned, "aligned"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message), shared_signal.publish_signal(value, **self.axes):
                self.fail("unsupported buffer was published")

    def test_refuses_descriptor_or_declared_identity_mismatch(self) -> None:
        with shared_signal.publish_signal(self.values, **self.axes) as published:
            with self.assertRaises(ValueError):
                shared_signal.map_signal("{}", **self.axes)
            for change in (
                {"source_id": "other"},
                {"sample_ids": self.axes["sample_ids"][::-1]},
                {"wavelengths": self.axes["wavelengths"][::-1]},
            ):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    shared_signal.map_signal(published.descriptor, **(self.axes | change))
