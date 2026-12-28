"""Bidirectional portable package replay through the public host APIs."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from exchange_wasm import compare, exchanges
from operations import execute


def exchange(host, root, case, probe):
    import numpy as np

    names = probe["dataset"]["sample_ids"]
    x = probe["dataset"]["sources"][0]["array"]["values"]
    np.asarray(x, dtype="<f8").tofile(root / "probe.bin")
    for key, value in (("names", names), *case.items()):
        (root / key).write_text(json.dumps(value))
    if host == "r":
        import nirs4all
        from nirs4all.api.catalog import CatalogResult

        left = "python"
        model = nirs4all.run(engine="native", **case).record
        command = ["Rscript", "--vanilla", Path(__file__).with_name("exchange.R")]

        def predict(record):
            fitted = CatalogResult(
                record,
                os.environ["NIRS4ALL_METHODS_LIB"],
                case["pipeline"],
                "spectra",
                None,
            )
            return fitted.predict(x, sample_ids=names)
    else:
        left = "rust"
        model = execute("run", case)
        command = ["octave-cli", "-qH", Path(__file__).with_name("exchange.m")]

        def predict(record):
            return execute(
                "predict", {"model": record, "sample_ids": names, "x": x}
            )

    (root / "incoming").write_text(json.dumps(model))
    subprocess.run([*command, root], check=True)

    def read(name):
        return json.loads((root / name).read_text())

    print(left, "to", host, compare(predict(model), read("received")))
    print(host, "to", left, compare(read("local"), predict(read("outgoing"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("host", choices=("r", "octave"))
    args = parser.parse_args()
    for method, case, probe in exchanges():
        print(method, flush=True)
        with TemporaryDirectory() as work:
            exchange(args.host, Path(work), case, probe)
