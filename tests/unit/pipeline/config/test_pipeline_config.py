"""Tests for PipelineConfigs reproducibility and hash contracts."""

from __future__ import annotations

import subprocess
import sys

from nirs4all.pipeline.config.pipeline_config import PipelineConfigs


def _make_seeded_definition(seed: int) -> dict:
    """Return a minimal pipeline definition with seed-aware generator syntax."""
    return {
        "random_state": seed,
        "pipeline": [
            {
                "model": {
                    "class": "sklearn.linear_model.Ridge",
                    "params": {
                        "alpha": {
                            "_sample_": {
                                "distribution": "uniform",
                                "from": 0.01,
                                "to": 1.0,
                                "num": 8,
                            },
                            "count": 3,
                        }
                    },
                }
            }
        ],
    }

class TestPipelineConfig:
    """Test suite for PipelineConfigs."""

    def test_generator_expansion_is_seeded_via_random_state(self):
        """PipelineConfigs forwards random_state to expand_spec_with_choices()."""
        cfg1 = PipelineConfigs(_make_seeded_definition(42), name="seeded")
        cfg2 = PipelineConfigs(_make_seeded_definition(42), name="seeded")
        cfg3 = PipelineConfigs(_make_seeded_definition(43), name="seeded")

        assert cfg1.steps == cfg2.steps
        assert cfg1.generator_choices == cfg2.generator_choices
        assert cfg1.steps != cfg3.steps

    def test_identity_and_display_hash_are_separate(self):
        """Identity hash is long; display hash is short and name-facing."""
        steps = [{"model": {"class": "sklearn.linear_model.Ridge", "params": {"alpha": 1.0}}}]

        identity_hash = PipelineConfigs.get_hash(steps)
        display_hash = PipelineConfigs.get_display_hash(steps)
        config = PipelineConfigs({"pipeline": steps}, name="ridge_cfg")
        config_display_hash = PipelineConfigs.get_display_hash(config.steps[0])

        assert len(identity_hash) == PipelineConfigs.IDENTITY_HASH_LENGTH
        assert len(display_hash) == PipelineConfigs.DISPLAY_HASH_LENGTH
        assert identity_hash.startswith(display_hash)
        assert config.names[0].endswith(config_display_hash)

    def test_import_has_no_root_logger_side_effects(self):
        """The first import must not change the handlers or the level of the root logger."""
        # In a new process: a reload here would leave two PipelineConfigs classes for the next tests.
        code = (
            "import logging; root = logging.getLogger(); before = (root.handlers[:], root.level); "
            "import nirs4all.pipeline.config.pipeline_config; assert (root.handlers[:], root.level) == before"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=300)
