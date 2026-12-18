"""Trusted entry point selected by the local launcher."""

import json
import sys
from importlib.resources import files
from pathlib import Path

from nirs4all.pipeline.dagml._model_process import run_model

from . import NirRidge

if __name__ == "__main__":
    declaration = json.loads(files("n4a_example_nir").joinpath("controller.json").read_text(encoding="utf-8"))
    run_model(Path(sys.argv[1]), sys.argv[2], declaration=declaration, factory=NirRidge)
