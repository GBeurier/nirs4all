"""Driver for the installed Octave SDK and its direct n4m peer."""

import atexit
import json
import struct
import subprocess
import tempfile
import threading
from pathlib import Path


def project(case, record, cold, probabilities, runner):
    if "operation" in case:
        (result,) = json.loads(record["record_json"])["procedure_results"]
        return [{k: result[k] for k in ("sample_ids", "outputs")}]
    if "numerical" in case:
        return [record]
    if "stack" in case:
        return dag_projection(runner, {"stack": record, "replay": cold})
    if "blocks" in record:
        blocks = record["blocks"]
        if not blocks:
            return record["split"]["fold_set"]["folds"]
        if "prediction_names" not in case:
            return blocks
        blocks = [blocks[-1], *blocks[:-1]]
        for block in blocks:
            if block["prediction_names"] != case["prediction_names"]:
                raise ValueError("prediction names changed")
            for key in ["fitted", "phase", "fold_id", "prediction_names"]:
                block.pop(key, None)
        if cold and cold["values"] != blocks[0]["values"]:
            raise ValueError("cold role predictions changed")
        if probabilities:
            blocks[0].update(
                {k: probabilities[k] for k in ("classes", "probabilities")}
            )
        return blocks
    outcome = record["training_outcome"]
    final = outcome["outputs"][0]["predictions"][0]
    if (
        final["partition"] != "final"
        or final["target_names"] != case["dataset"]["dataset"]["target_names"]
    ):
        raise ValueError("missing refit or incorrect targets")
    if cold:
        deployed = cold["outputs"][0]["predictions"][0]
        if any(
            deployed[k] != final[k] for k in ("sample_ids", "values", "target_names")
        ):
            raise ValueError("cold replay differs from full refit")
    oof = outcome["oof_averages"][0]["predictions"]
    return [
        {k: final[k] for k in ("sample_ids", "values")},
        {"sample_ids": [v["id"] for v in oof["unit_ids"]], "values": oof["values"]},
    ]


def dag_projection(runner, data):
    return json.loads(
        subprocess.check_output(
            [runner, "--project"], input=json.dumps(data), text=True
        )
    )


def normalize_direct(case, fits, result, runner):
    if not fits:
        return []
    if "stack" in case:
        return result
    if "numerical" in case:
        (out,) = result
        if "pair_effects" in out:
            out["pair_effects"] = [
                [None if v == "NaN" else v for v in pair]
                for pair in out["pair_effects"]
            ]
        for key in ("predictions", "expected", "distances", "covariance"):
            if key in out:
                m = out[key]
                out[key] = {
                    "rows": len(m),
                    "cols": len(m[0]),
                    "data": [v for row in m for v in row],
                }
        if "diagnostics" in out:
            out["diagnostics"].pop("validation_r2", None)
        for key in ("state", "domain_measure", "uncertainty_kind"):
            out.pop(key, None)
        return [{"sample_ids": fits[0]["train_ids"], "outputs": out}]
    role = case["pipeline"]["steps"][-1]["role"]
    if role == "procedure":
        (entries,) = result
        for e in entries:
            if e["kind"] != "scalar":
                e["values"] = e.pop("value")
            if e["kind"] == "double_matrix" and (
                len(e["values"]) != e["rows"]
                or any(len(row) != e["cols"] for row in e["values"])
            ):
                raise ValueError("matrix dimensions disagree")
            if e["kind"] == "int64_vector":
                e["values"] = [int(v) for v in e["values"]]
        return [{"sample_ids": fits[0]["train_ids"], "outputs": entries}]
    if role == "augmenter":
        for block, fit in zip(result, fits, strict=True):
            block.update(parents=fit["train_ids"], mixing=None)
            if "partner_indices" in block:
                block["mixing"] = [
                    {"partner": fit["train_ids"][int(i)], "primary_weight": w}
                    for i, w in zip(
                        block.pop("partner_indices"),
                        block.pop("primary_weights"),
                        strict=True,
                    )
                ]
            else:
                block["targets"] = [[v] for v in fit["y"]]
        return dag_projection(runner, result)
    return result


class Worker:
    """One persistent interpreter per driver thread, with private request files."""

    def __init__(self, command):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        atexit.register(self.close)

    def close(self):
        self.process.stdin.close()
        self.process.wait()
        self.temp.cleanup()

    def call(self, request):
        (self.root / "request").write_text(json.dumps(request))
        print(self.root, file=self.process.stdin, flush=True)
        while line := self.process.stdout.readline():
            if line.startswith("CATALOG "):
                return json.loads(line[8:])
        raise ValueError(f"interpreter exited with {self.process.wait()}")


class Host:
    def __init__(self, sdk, runner, entry, manifest):
        self.dual = {
            m["method_id"]
            for m in manifest["methods"]
            if "regressor" in m["roles"] and "transformer" in m["roles"]
        }
        self.sdk = sdk
        self.runner = runner
        self.local = threading.local()
        self.command = [
            "octave-cli",
            "-qH",
            "--eval",
            f"warning('off','Octave:shadowed-function'); addpath('{entry.parent}'); {entry.stem}()",
        ]

    def __call__(self, message):
        if not hasattr(self.local, "worker"):
            self.local.worker = Worker(self.command)
        worker = self.local.worker
        case = message["request"]
        fits = message["direct"]
        data = {"direct": fits, "replay": message.get("replay", False)}
        # Keep exact object keys, singleton shapes and 64-bit tokens intact.
        for key in ("dataset", "operands", "pipeline", "stack", "operation"):
            if key in case:
                data[key] = json.dumps(case[key])
        if "numerical" in case:
            data["numerical"] = json.dumps(
                {
                    "source": case["source"],
                    "sample_ids": case["sample_ids"],
                    "operation": case["numerical"],
                }
            )
            data["op"] = case["numerical"]
            if case["numerical"]["method_id"] == "model_selection.mixed_effects":
                data["direct"] = [
                    dict(
                        f,
                        group_offsets=[
                            v - 2**53 if i % 2 == 0 else v
                            for i, v in enumerate(f["groups"])
                        ],
                    )
                    for f in fits
                ]
        if "operation" in case:
            data["source"] = case["source"]
        if "prediction_names" in case:
            data["prediction_names"] = case["prediction_names"]
        if "stack" in case:
            data["bases"] = case["stack"]["bases"]
        if "pipeline" in case:
            data["steps"] = case["pipeline"]["steps"]
        if self.sdk == "octave":
            # Octave jsondecode rounds some decimals on input. Read the actual
            # binary64 arguments and replay probes without a decimal round trip.
            data["dual"] = bool(
                data.get("steps") and data["steps"][0]["method_id"] in self.dual
            )
            with (worker.root / "arrays").open("wb") as stream:

                def write(values):
                    for row in values:
                        cells = row if isinstance(row, list) else [row]
                        stream.write(struct.pack(f"<{len(cells)}d", *cells))

                for fit in fits:
                    for key in ("x", "probe", "y", "target_domain"):
                        write(fit.get(key, []))
                if "source" in data:
                    write(data["source"]["x"])
                if data["replay"] or "stack" in case:
                    write(case["dataset"]["dataset"]["sources"][0]["array"]["values"])
        reply = worker.call(data)

        def read(name):
            return json.loads((worker.root / name).read_text())

        for key in ("cli", "n4a"):
            cell = reply[key]
            if cell["status"] != "pass":
                continue
            try:
                if key == "cli":
                    cell["output"] = normalize_direct(
                        case, fits, read(key), self.runner
                    )
                else:
                    cell["output"] = project(
                        case,
                        read(key),
                        read("cold") if reply["cold"] else None,
                        read("prob") if reply["prob"] else None,
                        self.runner,
                    )
            except (
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                subprocess.CalledProcessError,
            ) as error:
                cell.update(status="fail", reason=str(error))
        return {
            "schema_version": 1,
            "fixture": message["fixture"],
            "cli": reply["cli"],
            "n4a": reply["n4a"],
        }
