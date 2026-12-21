"""workspace-reopen: exercise installed clients on one shared ragged case."""

import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from unittest import TestCase

import classification
import fit_scope
import numpy as np
import observations as observation_checks
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "bindings/python/tests"))

from test_native_multimodal import predict_record, ragged_fixture

HOSTS = ("python", "r", "octave", "node")
CASES = (("original", ""), ("fresh", "-fresh"))
SCHEMA = "nirs4all.native-workspace.v1"
OPAQUE = b"unavailable host state\x00\xff"
STATE = {"codec": "future.v3", "sha256": hashlib.sha256(OPAQUE).hexdigest()}
LOCKS = [
    {"node": "encoder", "runtime": "python", "lock_sha256": "a" * 64},
    {"node": "learner", "runtime": "r", "lock_sha256": "b" * 64},
]


def fresh_record(data):
    """Reuse the source schemas with unseen spectra and irregular kinetics."""
    record = predict_record(data)
    ds = record["dataset"]
    ids = ["fresh-9", "fresh-1", "fresh-6", "fresh-3"]
    record["origin_ids"] = ["origin-" + key for key in ids]
    record["fold_ids"] = [None] * len(ids)
    ds["sample_ids"] = ids
    ds["partitions"].update(shape=[len(ids)], values=["predict"] * len(ids))
    spectra, kinetics = ds["sources"]
    spectra["sample_ids"] = kinetics["sample_ids"] = ids

    def fill(array, values):
        array.update(shape=list(values.shape), values=values.tolist())

    positions = np.arange(len(ids) * 7).reshape(len(ids), 7)
    fill(spectra["array"], np.cos(positions * 0.21))
    lengths = np.array([5, 0, 1, 3])
    fill(kinetics["presence_mask"], lengths > 0)
    fill(kinetics["offsets"], np.r_[0, lengths.cumsum()])
    times = np.array([0, 0.1, 0.3, 0.6, 1.2, 0, 0, 0.2, 0.8])
    fill(kinetics["time_coordinates"], times)
    steps = np.arange(len(times))
    fill(kinetics["array"], np.column_stack([1.7 - 0.1 * steps, np.cos(steps)]))
    return record


def create(root, classifier):
    from nirs4all_core import native_workspace, run_multimodal

    path = root / "history"
    data, policies, pipeline, _, _, masks = ragged_fixture()
    if classifier:
        classification.configure(data, pipeline, masks)
    data["origin_ids"] = ["origin-" + name for name in data["origin_ids"]]
    for name, value in [
        ("train", data),
        ("policies", policies),
        ("pipeline", pipeline),
        ("predict", predict_record(data)),
        ("predict-fresh", fresh_record(data)),
    ]:
        (root / f"{name}.json").write_text(json.dumps(value, allow_nan=False))
    created = native_workspace(path, "create", project_id="fruit")
    assert created["revision"] == 0
    (root / "workspace.id").write_text(created["workspace_id"])
    native_workspace(
        path,
        "save_recipe",
        recipe_id="recipe.1",
        pipeline=pipeline,
        source_policies=policies,
    )
    native_workspace(
        path,
        "register_dataset",
        dataset_id="train.1",
        artifact=str(root / "train.json"),
        retain=True,
    )
    state = root / "host.bin"
    state.write_bytes(OPAQUE)
    native_workspace(
        path,
        "register",
        artifact_id="custom",
        controller="lab.regressor",
        requirements=LOCKS,
        state={**STATE, "artifact": str(state)},
    )
    state.unlink()
    model = run_multimodal(data, pipeline, policies, run_id="run:python")
    model.export(root / "model.json")
    receipt = native_workspace(
        path,
        "append",
        recipe_id="recipe.1",
        dataset_id="train.1",
        run_id="run:python",
        artifact=str(root / "model.json"),
    )
    assert receipt["revision"] == 4


def encode(data):
    """Reconstruct the synthetic encoder at full precision independently."""
    spectra, kinetics = data["dataset"]["sources"]
    rows = np.array(kinetics["array"]["values"])
    offsets = kinetics["offsets"]["values"]
    times = kinetics["time_coordinates"]["values"]
    summary = []
    for start, stop in itertools.pairwise(offsets):
        v = rows[start:stop]
        if len(v):
            stats = np.stack([v.mean(0), v.std(0), v.min(0), v.max(0)], axis=1)
            summary.append(
                np.r_[stats.ravel(), len(v), times[stop - 1] - times[start], 1]
            )
        else:
            summary.append(np.zeros(11))
    return np.column_stack([spectra["array"]["values"], summary])


def features():
    data, _, _, rounded, y, mask = ragged_fixture()
    x = encode(data)
    np.testing.assert_array_equal(x.astype(np.float32).astype(float), rounded)
    return x, y, mask


def compare(result, run_id):
    x, y, mask = features()
    ids = [f"s{i}" for i in range(12)]
    assert result["projection"]["sample_ids"] == ids
    presence = result["projection"]["source_projections"][1]["input_presence_mask"]
    assert presence["values"] == [i not in (2, 7) for i in range(12)]
    assert [t["target_name"] for t in result["targets"]] == ["protein", "moisture"]
    for t, target in enumerate(result["targets"]):
        assert target["run_id"] == f"{run_id}:target:{t}"
        assert target["score_set"]["selection_metric"] == "rmse"
        average, weighted = target["oof_averages"]
        assert average["predictions"]["fold_id"] == "avg"
        assert weighted["predictions"]["fold_id"] == "w_avg"
        block, truth = average["predictions"], average["y_true"]
        assert block["target_names"] == truth["target_names"] == [target["target_name"]]
        assert block["unit_ids"] == truth["unit_ids"]
        ordered = [unit["id"] for unit in block["unit_ids"]]
        assert ordered == sorted(ids[::2]) + sorted(ids[1::2])
        indices = [ids.index(key) for key in ordered]
        observed = mask[indices, t]
        np.testing.assert_array_equal(np.array(truth["validity_masks"])[:, 0], observed)
        np.testing.assert_array_equal(
            np.array(truth["values"])[observed, 0], y[indices, t][observed]
        )
        predictions = np.empty(len(ids))
        folds = target["fold_set"]["folds"]
        assert len(folds) == 2
        for f, fold in enumerate(folds):
            train = np.arange(1 - f, 12, 2)
            valid = np.arange(f, 12, 2)
            assert fold["train_sample_ids"] == sorted(ids[1 - f :: 2])
            assert fold["validation_sample_ids"] == sorted(ids[f::2])
            influence = target["training_influence"]["entries"]
            records = [
                r for r in influence if r["scope_id"] == "fit_cv:" + fold["fold_id"]
            ]
            assert {r["kind"] for r in records} >= {"model_fit", "transform_fit"}
            for record in records:
                if record["kind"] in ("model_fit", "transform_fit"):
                    assert record["physical_sample_ids"] == fold["train_sample_ids"]
                    assert record["group_ids"] == [
                        "origin-" + key for key in fold["train_sample_ids"]
                    ]
            z = StandardScaler().fit(x[train]).transform(x)
            fit = train[mask[train, t]]
            predictions[valid] = Ridge(1.0).fit(z[fit], y[fit, t]).predict(z[valid])
            (score,) = [
                r
                for r in target["score_set"]["reports"]
                if r["fold_id"] == fold["fold_id"]
                and r["partition"] == "validation"
                and r["variant_id"] == target["selected_variant_id"]
            ]
            assert score["target_names"] == [target["target_name"]]
            assert score["producer_node"] == block["producer_node"]
            scored = valid[mask[valid, t]]
            expected = np.sqrt(np.mean((predictions[scored] - y[scored, t]) ** 2))
            np.testing.assert_allclose(
                score["metrics"]["rmse"], expected, rtol=2e-8, atol=2e-8
            )
        np.testing.assert_allclose(
            block["values"], predictions[indices, None], rtol=2e-8, atol=2e-8
        )


def client_environment(root):
    # POSIX test harness. Expose only shell utilities needed by R and Octave.
    tools = root / "bin"
    tools.mkdir()
    for name in [
        "sh",
        "bash",
        "sed",
        "uname",
        "dirname",
        "basename",
        "rm",
        "mktemp",
        "tr",
        "cat",
        "ls",
        "grep",
        "cut",
        "sort",
        "head",
        "tail",
        "which",
        "id",
        "env",
    ]:
        if path := shutil.which(name):
            (tools / name).symlink_to(path)
    env = {
        k: os.environ[k]
        for k in (
            "R_LIBS_USER",
            "OCTAVE_HOME",
            "NIRS4ALL_CORE_CLI",
            "NIRS4ALL_MATLAB",
            "N4M_EXPECTED_LIBRARY_SHA256",
        )
        if k in os.environ
    }
    env.update(HOME=str(root), PATH=str(tools), WORKSPACE_TEST_PATH=str(tools))
    return env


def portable_clients(root, script, recipe_name=None, *, client=None):
    """Run matching R, Octave and Node adapters with Python absent from PATH."""
    env = client_environment(root)
    lib = os.environ["N4M_LIBRARY_PATH"]
    for host, exe, args in (
        (
            "r",
            os.environ.get("RSCRIPT", "Rscript"),
            ["--vanilla", HERE / f"{script}.R"],
        ),
        (
            "octave",
            os.environ.get("OCTAVE", "octave-cli"),
            ["-qf", HERE / f"{script}.m"],
        ),
        ("js", "node", [HERE / f"{script}.mjs"]),
    ):
        if client is not None and client != host:
            continue
        executable = shutil.which(exe)
        assert executable, exe
        paths = dict(env, N4M_LIBRARY_PATH=lib, N4M_LIB_PATH=lib)
        if host == "js":
            for key in (
                "NIRS4ALL_RAGGED_NODE",
                "NIRS4ALL_METHODS_JS",
            ):
                paths[key] = os.environ[key]
        if recipe_name is not None:
            args.append(recipe_name)
        subprocess.run([executable, *args], cwd=root, env=paths, check=True)
        yield host, json.loads((root / f"{host}.json").read_bytes())


def consumers(root, include_go):
    env = client_environment(root)
    rscript = shutil.which(os.environ.get("RSCRIPT", "Rscript"))
    octave = shutil.which(os.environ.get("OCTAVE", "octave-cli"))
    node = shutil.which("node")
    assert rscript and octave and node
    lib = os.environ["N4M_LIBRARY_PATH"]
    subprocess.run(
        [rscript, "--vanilla", HERE / "append.R"],
        cwd=root,
        check=True,
        env=dict(env, N4M_LIBRARY_PATH=lib, N4M_LIB_PATH=lib),
    )
    (root / "history").rename(root / "offline")
    (root / "snapshot").rename(root / "moved")
    for host, filename in [("python", "model.json"), ("r", "r.json")]:
        artifact = root / filename
        (root / (host + ".sha256")).write_text(
            hashlib.sha256(artifact.read_bytes()).hexdigest()
        )
        artifact.unlink()
    source = (root / "train.json").read_bytes()
    (root / "train.json").unlink()
    subprocess.run([octave, "-qf", HERE / "inspect.m"], cwd=root, check=True, env=env)

    assert (root / "train.json").read_bytes() == source

    # A new language needs only the public command and contract. The reader
    # receives no SDK paths, interpreter selection or Methods library.
    examples = HERE.parents[2] / "examples/adapters"
    readers = {"node": [node, examples / "read-workspace.mjs"]}
    if include_go:
        binary = root / "read-workspace"
        subprocess.run(
            ["go", "build", "-trimpath", "-o", binary, examples / "read-workspace.go"],
            check=True,
        )
        readers["go"] = [binary]
    isolated = {
        "PATH": env["PATH"],
        "HOME": str(root),
        "NIRS4ALL_CORE_CLI": env["NIRS4ALL_CORE_CLI"],
    }
    observed = {}
    for host, reader in readers.items():
        observed[host] = verify_reader(root, reader, isolated)
    if len(readers) == 2:
        print("Go read both runs and rejected an unknown ID")
    return observed, env


def run_direction_clients(root, env, action):
    """Run each installed adapter in a fresh process with no Python on PATH."""
    paths = dict(
        env,
        N4M_LIBRARY_PATH=os.environ["N4M_LIBRARY_PATH"],
        N4M_LIB_PATH=os.environ["N4M_LIBRARY_PATH"],
        NIRS4ALL_RAGGED_ACTION=action,
    )
    octave = shutil.which(os.environ.get("OCTAVE", "octave-cli"))
    node = shutil.which("node")
    # Octave may need auxiliary tools during startup. The script resets PATH.
    assert octave and node
    subprocess.run([octave, "-qf", HERE / "ragged.m"], cwd=root, check=True, env=paths)
    node_env = dict(paths, NIRS4ALL_IO_JS=os.environ["NIRS4ALL_IO_JS"])
    if "NIRS4ALL_RAGGED_NODE" in os.environ:
        node_env["NIRS4ALL_RAGGED_NODE"] = os.environ["NIRS4ALL_RAGGED_NODE"]
    subprocess.run([node, HERE / "replay.mjs"], cwd=root, check=True, env=node_env)
    if action == "reopen":
        rscript = shutil.which(os.environ.get("RSCRIPT", "Rscript"))
        assert rscript
        subprocess.run(
            [rscript, "--vanilla", HERE / "replay.R"], cwd=root, check=True, env=paths
        )
        subprocess.run(
            [sys.executable, Path(__file__).resolve(), "reopen"], cwd=root, check=True
        )


def reopen_python(root):
    from nirs4all_core import NativeMultimodal

    models = {
        producer: NativeMultimodal.load(root / f"selected-{producer}.json")
        for producer in HOSTS
    }
    for producer, model in models.items():
        for label, suffix in CASES:
            data = json.loads((root / f"predict{suffix}.json").read_bytes())
            with (root / f"python-from-{producer}-{label}.json").open("x") as stream:
                json.dump(model.predict(data), stream, allow_nan=False)
    training = json.loads((root / "train.json").read_bytes())
    for producer, model in models.items():
        retrained = model.retrain(
            training, run_id=f"run:retrain:python:from:{producer}"
        )
        retrained.export(root / f"retrained-python-from-{producer}.json")
    fit_scope.fit_python(root)


def append_and_check(path, host, operation, artifact, observations, *, producer=None):
    from nirs4all_core import native_workspace

    run_id = (
        f"run:{host}" if producer is None else f"run:retrain:{host}:from:{producer}"
    )
    native_workspace(
        path,
        "append",
        recipe_id="recipe.1",
        dataset_id="train.1",
        run_id=run_id,
        artifact=str(artifact),
    )
    result = native_workspace(path, "query", run_id=run_id, read_only=True)["result"]
    observations.append(
        {
            "host": host,
            "operation": operation,
            "case": host if producer is None else producer,
            "outcome": "passed",
            "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "evidence": result,
        }
    )


def exercise_directions(root, env, observations):
    from nirs4all_core import native_workspace

    path = root / "moved"
    run_direction_clients(root, env, "fit")
    for host in ("octave", "node"):
        original = root / f"{host}.json"
        append_and_check(path, host, "fit", original, observations)
        original.unlink()
    sources = {}
    for producer in HOSTS:
        destination = root / f"selected-{producer}.json"
        if producer == "r":
            (root / "selected.json").rename(destination)
        else:
            native_workspace(
                path,
                "export_run",
                run_id=f"run:{producer}",
                destination=str(destination),
                read_only=True,
            )
        (proof,) = [
            e for e in observations if e["operation"] == "fit" and e["host"] == producer
        ]
        assert (
            hashlib.sha256(destination.read_bytes()).hexdigest()
            == proof["artifact_sha256"]
        )
        sources[producer] = [
            target["model"]["package"]["training_outcome"]
            for target in json.loads(destination.read_bytes())["target_models"]
        ]
    fit_scope.prepare(root)
    run_direction_clients(root, env, "reopen")
    observations.extend(fit_scope.verify(root, HOSTS, features, check_refit))
    if "target_refit" in fit_scope.read(root, "scope-cases"):
        observations.append(fit_scope.verify_sdk_refit(root, features, check_refit))
    for host, producer in itertools.product(HOSTS, repeat=2):
        append_and_check(
            path,
            host,
            "retrain",
            root / f"retrained-{host}-from-{producer}.json",
            observations,
            producer=producer,
        )
    return sources


def verify_reader(root, reader, isolated):
    results = {}
    for filename, args in [
        ("list", []),
        ("python-query", ["run:python"]),
        ("r-query", ["run:r"]),
    ]:
        result = subprocess.run(
            [*reader, "moved", *args],
            cwd=root,
            check=True,
            env=isolated,
            stdout=subprocess.PIPE,
        )
        assert json.loads(result.stdout) == json.loads(
            (root / f"{filename}.json").read_bytes()
        )
        if args:
            results[args[0]] = hashlib.sha256(result.stdout).hexdigest()
    for args, reason in [
        (["unknown"], b"unknown_entry"),
        (["run:r", "--plan"], b"unsupported_runtime_profile"),
    ]:
        refused = subprocess.run(
            [*reader, "moved", *args],
            cwd=root,
            env=isolated,
            check=False,
            capture_output=True,
        )
        assert refused.returncode and reason in refused.stderr and not refused.stdout

    return results


def verify_fit(root, observation, dataset, classifier, x):
    host = observation["host"]
    fitted = observation["operation"] == "fit"
    producer = observation["case"]
    run_id = f"run:{host}" if fitted else f"run:retrain:{host}:from:{producer}"
    if classifier:
        artifact = root / (
            f"selected-{host}.json"
            if fitted
            else f"retrained-{host}-from-{producer}.json"
        )
        model = json.loads(artifact.read_bytes())

    def check(result):
        assert [t["run_id"] for t in result["targets"]] == [
            f"{run_id}:target:0",
            f"{run_id}:target:1",
        ]
        if classifier:
            classification.verify_model(model, result, dataset, x)
        else:
            compare(result, run_id)

    evidence = observation["evidence"]
    check(evidence)
    if run_id == "run:r":
        broken = deepcopy(evidence)
        broken["targets"][0]["oof_averages"][0]["predictions"]["values"][0][0] += 1
        with TestCase().assertRaises(AssertionError):
            check(broken)
        if classifier:
            # A matching projection and export could both carry a wrong label.
            altered = deepcopy(model)
            outcome = altered["target_models"][0]["model"]["training_outcome"]
            outcome["oof_averages"] = broken["targets"][0]["oof_averages"]
            with TestCase().assertRaises(AssertionError):
                classification.verify_model(altered, broken, dataset, x)
        missing = deepcopy(evidence)
        missing["targets"].pop()
        with TestCase().assertRaises(AssertionError):
            check(missing)


def verify(root, readers, env):
    from nirs4all_core import native_workspace, native_workspace_capabilities

    observations = []

    capabilities = native_workspace_capabilities()
    assert capabilities["schema"] == "nirs4all.native-workspace-capabilities.v1"
    assert capabilities["request_schema"] == SCHEMA
    assert capabilities["operations"]["verify_sdk_v5"]["read_only"] is True
    assert capabilities["operations"]["create"]["read_only"] is False
    for host in ("octave", "r"):
        assert (
            json.loads((root / f"{host}-capabilities.json").read_bytes())
            == capabilities
        )

    path = root / "moved"
    view = json.loads((root / "list.json").read_text())
    assert view == native_workspace(path, "list", read_only=True)
    assert capabilities["operations"]["identity"]["read_only"] is True
    assert native_workspace(path, "identity", read_only=True) == {
        **view,
        "result": None,
    }
    assert (root / "extracted.bin").read_bytes() == OPAQUE
    assert view["schema"] == SCHEMA and view["project_id"] == "fruit"
    assert view["workspace_id"] == (root / "workspace.id").read_text()
    assert view["result"]["unavailable"] == [
        {
            "artifact_id": "custom",
            "controller": "lab.regressor",
            "operation": "predict",
            "missing": LOCKS,
            "state": STATE,
        }
    ]
    assert [r["run_id"] for r in view["result"]["runs"]] == ["run:python", "run:r"]
    for host, receipt in zip(["python", "r"], view["result"]["runs"], strict=True):
        assert receipt["sha256"] == (root / (host + ".sha256")).read_text()
        assert receipt["recipe_id"] == "recipe.1"
        assert receipt["dataset_id"] == "train.1"
        (dataset,) = view["result"]["datasets"]
        assert (
            receipt["input_content_fingerprint"] == dataset["input_content_fingerprint"]
        )
        query = json.loads((root / f"{host}-query.json").read_text())
        assert query == native_workspace(path, "query", run_id=receipt["run_id"])
        observations.append(
            {
                "host": host,
                "operation": "fit",
                "case": host,
                "outcome": "passed",
                "artifact_sha256": receipt["sha256"],
                "evidence": query["result"],
            }
        )
        observations.append(
            {
                "host": "octave",
                "operation": "query",
                "case": host,
                "outcome": "passed",
                "response_sha256": hashlib.sha256(
                    (root / f"{host}-query.json").read_bytes()
                ).hexdigest(),
            }
        )
        for client, results in readers.items():
            observations.append(
                {
                    "host": client,
                    "operation": "query",
                    "case": host,
                    "outcome": "passed",
                    "response_sha256": results[receipt["run_id"]],
                }
            )
    # Cold prediction from the moved project, after deleting the original exports.
    sources = exercise_directions(root, env, observations)
    train = json.loads((root / "train.json").read_bytes())
    dataset = train["dataset"]
    classifier = dataset.get("task_type") == "classification"
    x = encode(train)
    for observation in observations:
        if observation["operation"] in ("fit", "retrain"):
            verify_fit(root, observation, dataset, classifier, x)
    observations.extend(observation_checks.run(root, env))
    training_ids = dataset["sample_ids"]
    for label, suffix in CASES:
        record = json.loads((root / f"predict{suffix}.json").read_text())
        ds = record["dataset"]
        assert ds["y"] is None and ds["target_mask"] is None
        assert ds["partitions"]["values"] == ["predict"] * len(ds["sample_ids"])
        if not suffix:
            assert ds["sample_ids"] == training_ids
        else:
            assert len(ds["sample_ids"]) == 4
            assert set(ds["sample_ids"]).isdisjoint(training_ids)
        prediction = native_workspace(
            path,
            "predict",
            artifact_id="run:r",
            prediction_id="cold" + suffix,
            dataset=record,
            methods_library_path=os.environ["N4M_LIBRARY_PATH"],
        )["result"]
        expected = (
            classification.replay_oracle(dataset, x, encode(record))
            if classifier
            else replay_oracle(record if suffix else None)
        )
        check_replay(prediction, ds, dataset["target_names"], expected, sources["r"])
        results = [("workspace", "r", prediction)]
        for producer, host in itertools.product(HOSTS, repeat=2):
            raw = (root / f"{host}-from-{producer}-{label}.json").read_bytes()
            result = json.loads(raw)
            check_replay(
                result, ds, dataset["target_names"], expected, sources[producer]
            )
            results.append((host, producer, result))
        for host, producer, result in results:
            observations.append(
                {
                    "host": host,
                    "operation": "predict",
                    "case": f"{producer}:{label}",
                    "source_training_outcomes": sources[producer],
                    "outcome": "passed",
                    "input_sha256": hashlib.sha256(
                        (root / f"predict{suffix}.json").read_bytes()
                    ).hexdigest(),
                    "predictions": [
                        entry["replay"]["outputs"][0]["predictions"][0]
                        for entry in result["target_results"]
                    ],
                }
            )

        # The four fits yield equal predictions, yet they represent distinct runs.
        with TestCase().assertRaises(AssertionError):
            check_replay(
                prediction, ds, dataset["target_names"], expected, sources["python"]
            )
        # Reordered identities or a single changed prediction must break replay.
        for field in ("sample_ids", "values"):
            broken = deepcopy(prediction)
            replay = broken["target_results"][1]["replay"]
            block = replay["outputs"][0]["predictions"][0]
            if field == "sample_ids":
                block[field].reverse()
            else:
                block[field][0][0] += 1
            with TestCase().assertRaises(AssertionError):
                check_replay(
                    broken, ds, dataset["target_names"], expected, sources["r"]
                )
    print("workspace-reopen passed for Python, R, Octave and Node")
    return observations


def replay_oracle(record, training=None, alphas=(1.0, 1.0)):
    x, y, mask = features() if training is None else training
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    query = z if record is None else scaler.transform(encode(record))
    return [
        Ridge(alphas[t]).fit(z[fit], y[fit, t]).predict(query)
        for t, fit in enumerate(mask.T)
    ]


def check_refit(root, host, training, winners):
    """Compare each reloaded export with a full fit of each target's CV winner."""
    model = fit_scope.read(root, f"scope-{host}-target_refit")
    sources = [
        target["model"]["package"]["training_outcome"]
        for target in model["target_models"]
    ]
    query = fit_scope.read(root, "predict-fresh")
    check_replay(
        fit_scope.read(root, f"refit-{host}"),
        query["dataset"],
        ["protein", "moisture"],
        replay_oracle(query, training, winners),
        sources,
    )


def check_replay(prediction, ds, names, expected, sources):
    projection = prediction["prediction_projection_provenance"]
    assert projection["sample_ids"] == ds["sample_ids"]
    presence = projection["source_projections"][1]["input_presence_mask"]
    assert presence == ds["sources"][1]["presence_mask"]
    assert len(prediction["target_results"]) == 2
    for t, entry in enumerate(prediction["target_results"]):
        assert entry["replay"]["source_training_outcome"] == sources[t]
        assert {r["phase"] for r in entry["replay"]["lineage"]} == {"PREDICT"}
        block = entry["replay"]["outputs"][0]["predictions"][0]
        assert block["sample_ids"] == ds["sample_ids"]
        assert entry["target_name"] == names[t]
        assert block["target_names"] == [entry["target_name"]]
        if ds.get("task_type") == "classification":
            np.testing.assert_array_equal(block["values"], expected[t][:, None])
        else:
            np.testing.assert_allclose(
                block["values"], expected[t][:, None], rtol=2e-8, atol=2e-8
            )


def run(*, include_go, classifier=False):
    with tempfile.TemporaryDirectory(prefix="workspace é ") as folder:
        root = Path(folder)
        subprocess.run(
            [
                sys.executable,
                Path(__file__).resolve(),
                "classify" if classifier else "create",
            ],
            cwd=root,
            check=True,
        )
        return verify(root, *consumers(root, include_go))


if __name__ == "__main__":
    if sys.argv[1:] in (["create"], ["classify"]):
        create(Path.cwd(), sys.argv[1] == "classify")
    elif sys.argv[1:] == ["reopen"]:
        reopen_python(Path.cwd())
    elif sys.argv[1:] not in ([], ["--go"]):
        raise SystemExit("usage: workspace.py [--go]")
    else:
        run(include_go=sys.argv[1:] == ["--go"])
