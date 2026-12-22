"""Add the Python-trained envelopes to tests/fixtures/trained_pipelines.json.

R tests only read that file; they never start Python. Run this script by hand
when the envelope format changes, after make_r_trained_pipelines.R:

    python tests/helpers/make_python_trained_pipelines.py tests/fixtures/trained_pipelines.json
"""
import json
import sys
from pathlib import Path

import n4m
import numpy as np
import pandas as pd

import nirs4all
from nirs4all.pipeline.portable_n4m_trained import PortableN4MTrainedPipeline

path = Path(sys.argv[1])
document = json.loads(path.read_text(encoding="utf-8"))
document["written_by"]["python"] = {"nirs4all": nirs4all.__version__, "n4m": n4m.__version__}
for case in document["cases"].values():
    data = document["datasets"][case["dataset"]]
    train, held = np.array(data["train"]), np.array(data["held"])
    if data["feature_names"]:
        train = pd.DataFrame(train, columns=data["feature_names"])
        held = pd.DataFrame(held, columns=data["feature_names"])
    with PortableN4MTrainedPipeline.fit_recipe(
        case["recipe"], train, np.array(data["y"]), preprocessing=case["preprocessing"]
    ) as fitted:
        case["python"] = {"envelope": json.loads(fitted.to_json()), "predictions": fitted.predict(held).tolist()}
path.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
