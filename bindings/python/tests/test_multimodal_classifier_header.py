"""N4MC wrapper preflight follows the Methods wire/ABI header contract."""

from __future__ import annotations

import struct
import sys
from types import ModuleType
from unittest.mock import patch

import pytest
from nirs4all_core.methods.classification import METHOD, SCHEMA, validate_classification, validate_wrapper


def test_a_vocabulary_has_a_limit_of_classes_and_of_bytes_in_a_name() -> None:
    def vocabulary(names: list[str]) -> dict[str, object]:
        return {"schema_version": 1, "class_labels": list(range(len(names))), "label_names": names}

    many = [f"{number:05}" for number in range(65_537)]
    validate_classification(vocabulary(many[:-1]))
    validate_classification(vocabulary(["a", "é" * 524_288]))  # Two bytes each: 1 MiB.
    for names in (many, ["a", "é" * 524_288 + "b"]):
        with pytest.raises(ValueError, match="class"):
            validate_classification(vocabulary(names))


def test_n4mc_header_accepts_abi_220_and_refuses_incompatible_headers(monkeypatch) -> None:
    # Header preflight reads only the installed ABI tuple. No numerical runtime is needed here.
    monkeypatch.setitem(sys.modules, "n4m", ModuleType("n4m"))
    # Header-only witness matching classifier_save's ABI 2.20 output. This is
    # not fitted state: Methods import still owns checksum and body validation.
    state = list(struct.pack("<4sIIII", b"N4MC", 1, 2, 20, 0) + bytes(8))
    saved = {
        "schema": SCHEMA,
        "node_id": "model:header",
        "params_fingerprint": "a" * 64,
        "target_names": ["y"],
        "classification": {
            "schema_version": 1,
            "class_labels": [0, 1],
            "label_names": ["a", "b"],
        },
        "recipe": {
            "schema_version": 1,
            "fusion": "early",
            "source_order": ["nir"],
            "encoders": {
                "nir": {"kind": "standard_scaler", "with_mean": True, "with_std": True},
            },
            "source_weights": {"nir": 1.0},
            "model": {
                "method_id": METHOD,
                "params": {"n_components": 1, "max_iter": 1000},
            },
        },
        "source_schemas": {
            name: {
                "representation_id": representation,
                "input_shape": [2],
                "dtype": "float64",
                "identity": "{}",
            }
            for name, representation in (
                ("nir", "signal_1d"),
                ("image", "rgb_image"),
                ("series", "series_mv"),
                ("metadata", "tabular_mixed"),
            )
        },
        "state": state,
    }
    with patch("n4m.abi_version", return_value=(2, 20, 0), create=True):
        validate_wrapper(saved)
        # Supported older writer minor and nonzero patch are owner-compatible.
        validate_wrapper({**saved, "state": list(struct.pack("<4sIIII", b"N4MC", 1, 2, 17, 9) + bytes(8))})
        for magic, wire, major, minor in (
            (b"N4MF", 1, 2, 20),
            (b"N4MC", 2, 2, 20),
            (b"N4MC", 1, 3, 20),
            (b"N4MC", 1, 2, 16),
            (b"N4MC", 1, 2, 21),
        ):
            incompatible = list(struct.pack("<4sIIII", magic, wire, major, minor, 0) + bytes(8))
            with pytest.raises(ValueError, match="N4MC classifier state"):
                validate_wrapper({**saved, "state": incompatible})
        with pytest.raises(ValueError, match="Bounded N4MC classifier state"):
            validate_wrapper({**saved, "state": state[:19]})
    # The upper bound follows the actual loaded runtime, not a hardcoded 20.
    with (
        patch("n4m.abi_version", return_value=(2, 17, 0), create=True),
        pytest.raises(ValueError, match="Unsupported N4MC classifier state ABI"),
    ):
        validate_wrapper(saved)
