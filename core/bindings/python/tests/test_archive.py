"""The Python Archive V2 facade only delegates to the native aggregate."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from nirs4all_core import predict_methods_archive_v2_matrix


# These paths are mock inputs; use the host OS representation in exact assertions.
MODEL_PATH = str(Path("/tmp/model.n4a"))
METHODS_LIBRARY_PATH = str(Path("/opt/lib/libn4m.so"))


@contextmanager
def _mock_native_bridge(module: object) -> Iterator[None]:
    """Isolate both Python caches without unloading an existing native bridge."""
    package = sys.modules["nirs4all_core"]
    absent = object()
    original = package.__dict__.pop("_native", absent)
    try:
        with patch.dict(sys.modules, {"nirs4all_core._native": module}):
            yield
    finally:
        package.__dict__.pop("_native", None)
        if original is not absent:
            package.__dict__["_native"] = original


class ArchiveFacadeTests(unittest.TestCase):
    def test_v2_matrix_prediction_delegates_one_closed_native_contract(self) -> None:
        observed: list[object] = []

        def predict(*args: object, **kwargs: object) -> str:
            self.assertEqual(kwargs, {"entrypoint": None, "memory_budget_bytes": None})
            observed.extend(args)
            return '{"outcome_id":"outcome:matrix","schema_version":3}'

        module = types.SimpleNamespace(predict_methods_archive_v2_matrix_json=predict)
        with _mock_native_bridge(module):
            outcome = predict_methods_archive_v2_matrix(
                MODEL_PATH,
                ["sample:1", "sample:2"],
                [[1.0, 2.0], [3.0, 4.0]],
                ["protein", "moisture"],
                methods_library_path=METHODS_LIBRARY_PATH,
                methods_library_sha256="a" * 64,
                request_id="request:matrix",
                outcome_id="outcome:matrix",
                run_id="run:matrix",
                diagnostics={"source": "test"},
            )

        self.assertEqual(outcome["outcome_id"], "outcome:matrix")
        self.assertEqual(len(observed), 2)  # One call.
        self.assertEqual(observed[0], MODEL_PATH)
        self.assertEqual(
            json.loads(str(observed[1])),
            {
                "sample_ids": ["sample:1", "sample:2"],
                "x": [[1.0, 2.0], [3.0, 4.0]],
                "expected_target_names": ["protein", "moisture"],
                "methods_library_path": METHODS_LIBRARY_PATH,
                "methods_library_sha256": "a" * 64,
                "request_id": "request:matrix",
                "outcome_id": "outcome:matrix",
                "run_id": "run:matrix",
                "warnings": [],
                "diagnostics": {"source": "test"},
            },
        )

    def test_v2_matrix_prediction_refuses_non_finite_x_before_native_call(self) -> None:
        called = False

        def predict(*_: object, **__: object) -> str:
            nonlocal called
            called = True
            return "{}"

        module = types.SimpleNamespace(predict_methods_archive_v2_matrix_json=predict)
        with _mock_native_bridge(module):
            with self.assertRaises(TypeError):
                predict_methods_archive_v2_matrix(
                    MODEL_PATH,
                    ["sample:1"],
                    [[float("nan")]],
                    ["protein"],
                    methods_library_path=METHODS_LIBRARY_PATH,
                    methods_library_sha256="a" * 64,
                    request_id="request:matrix",
                    outcome_id="outcome:matrix",
                    run_id="run:matrix",
                )
        self.assertFalse(called)
