"""Public legacy/DAG-ML parity for transfer-guided preprocessing."""

import gzip
import json
import shutil
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import FunctionTransformer

import nirs4all
from nirs4all.analysis import TransferPreprocessingSelector, get_base_preprocessings
from nirs4all.data.config import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning
from nirs4all.pipeline.dagml.identity import mint_identity

from ._dagml_cli import dagml_cli_path
from ._datasets import dataset_path


@pytest.fixture(scope="module")
def transfer_data(tmp_path_factory):
    """Keep all rows and sources on a common 44-channel grid per instrument.

    Methods 1.10 diagonalizes three feature covariance matrices per candidate.
    These tests exercise selection, source-local replay and ordering. Use
    every fiftieth channel across the full spectral range for both domains.
    """
    root = tmp_path_factory.mktemp("transfer")
    for key in ("regression", "multi"):
        destination = root / key
        destination.mkdir()
        for file in Path(dataset_path(key)).glob("*.gz"):
            if file.name.startswith("X"):
                with gzip.open(file, "rt") as source, gzip.open(destination / file.name, "wt") as output:
                    for line in source:
                        output.write(";".join(line.rstrip().split(";")[::50]) + "\n")
            else:
                shutil.copyfile(file, destination / file.name)
    return root


def _test_prediction(result) -> np.ndarray:
    rows = [row for row in result.predictions.filter_predictions(load_arrays=True) if row["partition"] == "test"]
    final = [row for row in rows if row.get("fold_id") == "final"]
    rows = final or rows
    assert len(rows) == 1
    return np.asarray(rows[0]["y_pred"]).ravel()


def _direct_transfer_oracles(dataset, *, apply_recommendation=True, top_k=1, use_augmentation=False):
    """Fit independent train-only models under each backend's transform batch contract."""
    ids = list(dataset.index_column("sample", {}))
    train_ids = list(dataset.index_column("sample", {"partition": "train"}))
    test_ids = list(dataset.index_column("sample", {"partition": "test"}))
    assert set(train_ids).isdisjoint(test_ids)
    rows = {sample: row for row, sample in enumerate(ids)}
    train_rows = [rows[sample] for sample in train_ids]
    test_rows = [rows[sample] for sample in test_ids]
    raw = np.asarray(dataset.x({}, layout="2d", include_augmented=False))
    train, test = raw[train_rows], raw[test_rows]
    y_train = np.asarray(dataset.y({"partition": "train"}))
    y_test = np.asarray(dataset.y({"partition": "test"}))
    spec = None
    if apply_recommendation:
        selected = TransferPreprocessingSelector(preset="fast", verbose=0).fit(train, test, y_train, y_test)
        spec = selected.to_pipeline_spec(top_k=top_k, use_augmentation=use_augmentation)
    augment = isinstance(spec, dict)
    names = spec["feature_augmentation"] if augment else [spec] if isinstance(spec, str) else spec or []
    replay_cohort = SpectroDataset("transfer_replay_oracle")
    replay_cohort.add_samples(test, {"partition": "test"})
    replay_ids = mint_identity(replay_cohort).observation_ids()
    replay_order = np.array(sorted(range(len(test)), key=lambda row: replay_ids[row]))
    predictions, feature_blocks = {}, {}
    for backend in ("legacy", "native", "native_replay", "native_rowwise"):
        # SDK 1.10.0 stored spectra as float32 before and after each transform.
        predict_input = raw.astype(np.float32) if backend == "legacy" else test[replay_order] if backend == "native_replay" else test
        fit_input = predict_input[train_rows] if backend == "legacy" else train
        current_train, current_predict = fit_input, predict_input
        train_outputs, predict_outputs = [current_train], [current_predict]
        for name in names:
            if augment:
                current_train, current_predict = fit_input, predict_input
            for component in name.split(">"):
                # The recommendation is joint. Fit each instrument on its
                # own 44-channel block, as in the two execution paths.
                fitted, projected = [], []
                for block, probe in zip(np.split(current_train, dataset.n_sources, axis=1), np.split(current_predict, dataset.n_sources, axis=1), strict=True):
                    transform = deepcopy(get_base_preprocessings()[component])
                    transform.fit(block)
                    fitted.append(transform.transform(block))
                    projected.append(
                        np.vstack([transform.transform(row[None, :]) for row in probe])
                        if backend == "native_rowwise" else transform.transform(probe)
                    )
                current_train, current_predict = np.hstack(fitted), np.hstack(projected)
            if backend == "legacy":
                current_predict = current_predict.astype(np.float32)
                current_train = current_predict[train_rows]
            if augment:
                train_outputs.append(current_train)
                predict_outputs.append(current_predict)
        if augment:
            current_train, current_predict = np.hstack(train_outputs), np.hstack(predict_outputs)
        test_features = current_predict[test_rows] if backend == "legacy" else current_predict
        if backend == "native_replay":
            # PREDICT resolves its declared wire identities in lexical order;
            # restore original caller row order before comparing predictions.
            test_features = test_features[np.argsort(replay_order)]
        feature_blocks[backend] = (current_train, test_features)
        predictions[backend] = np.asarray(PLSRegression(3).fit(current_train, y_train).predict(test_features)).ravel()
    # Batch-size-dependent float32 rounding is bounded before model amplification.
    feature_bound = 64 * np.finfo(np.float32).eps * max(1., float(np.max(np.abs(raw))))
    for backend in ("legacy", "native_replay", "native_rowwise"):
        for left, right in zip(feature_blocks[backend], feature_blocks["native"], strict=True):
            assert left.shape == right.shape
            assert np.max(np.abs(left - right)) <= feature_bound
    return predictions, test_ids


def _historical_transfer(case):
    path = Path(__file__).with_name("fixtures") / "historical-transfer-points.json"
    return json.loads(path.read_text(encoding="utf-8"))[case]


def _assert_transfer_sample_order(native, historical):
    rows = native.predictions.filter_predictions(partition="test", load_arrays=True)
    assert rows and all(list(row["sample_indices"]) == historical["sample_indices"] for row in rows)


def _check_transfer_predictions(historical, native, direct):
    """Check each prediction against its independent storage-precision oracle."""
    _assert_transfer_sample_order(native, historical)
    legacy_pred, native_pred = np.asarray(historical["y_pred"]), _test_prediction(native)
    np.testing.assert_allclose(legacy_pred, direct["legacy"], atol=1e-6)
    np.testing.assert_allclose(native_pred, direct["native"], atol=1e-6)
    # Preserve strict backend-to-oracle checks, then allow only independently
    # measured model amplification of the bounded float32 feature difference.
    precision_envelope = np.abs(direct["native"] - direct["legacy"]) + 2e-6
    assert np.all(np.abs(native_pred - legacy_pred) <= precision_envelope)
    return precision_envelope


@pytest.mark.parity
@pytest.mark.parametrize("apply_recommendation", [False, True])
def test_auto_transfer_preproc_no_cv_matches_legacy_direct_model_and_archive(
    tmp_path, transfer_data, monkeypatch, apply_recommendation: bool,
) -> None:
    cli = dagml_cli_path()
    if not cli.exists():
        pytest.skip(f"dag-ml-cli binary not built at {cli}")
    path = str(transfer_data / "regression")
    dataset = DatasetConfigs(path).get_dataset_at(0)
    test_x = np.asarray(dataset.x({"partition": "test"}, layout="2d"))
    test_y = np.asarray(dataset.y({"partition": "test"})).ravel()
    pipeline = [
        {"auto_transfer_preproc": {
            "preset": "fast", "apply_recommendation": apply_recommendation, "verbose": 0,
        }},
        PLSRegression(3),
    ]
    historical = _historical_transfer(f"test_auto_transfer_preproc_no_cv_matches_legacy_direct_model_and_archive[{apply_recommendation}]")
    legacy_pred = np.asarray(historical["y_pred"])
    direct, test_ids = _direct_transfer_oracles(dataset, apply_recommendation=apply_recommendation)
    np.testing.assert_allclose(legacy_pred, direct["legacy"], atol=1e-6)
    assert historical["sample_indices"] == test_ids

    for mode in ("1", "0"):
        monkeypatch.setenv("N4A_DAGML_INPROCESS", mode)
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
        with pytest.warns(NoSplitEvaluationWarning, match="No splitter"):
            native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
        _assert_transfer_sample_order(native, historical)
        np.testing.assert_allclose(_test_prediction(native), direct["native"], atol=1e-6)
        assert native.best_rmse == pytest.approx(float(np.sqrt(np.mean((direct["native"] - test_y) ** 2))), abs=1e-6)
        assert any(
            "allow_fit_cv_all_observations_view" in frame["lineage"]["unsafe_flags"]
            for frame in native._dagml_node_results
        )
        archive = native.export(tmp_path / f"auto_transfer_{apply_recommendation}_{mode}.n4a")
        np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, test_x).y_pred).ravel(), direct["native_replay"], atol=1e-6)


@pytest.mark.parity
def test_auto_transfer_preproc_cv_matches_legacy_inprocess_and_cli(tmp_path, transfer_data, monkeypatch) -> None:
    cli = dagml_cli_path()
    if not cli.exists():
        pytest.skip(f"dag-ml-cli binary not built at {cli}")
    path = str(transfer_data / "regression")
    pipeline = [
        {"auto_transfer_preproc": {"preset": "fast", "apply_recommendation": True, "verbose": 0}},
        KFold(2),
        PLSRegression(3),
    ]
    dataset = DatasetConfigs(path).get_dataset_at(0)
    direct, _ = _direct_transfer_oracles(dataset)
    historical = _historical_transfer('test_auto_transfer_preproc_cv_matches_legacy_inprocess_and_cli')
    for mode in ("1", "0"):
        monkeypatch.setenv("N4A_DAGML_INPROCESS", mode)
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
        native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
        assert native.cv_best_score == pytest.approx(22.736263809217363, abs=1e-6)
        _check_transfer_predictions(historical, native, direct)
        archive = native.export(tmp_path / f"auto_transfer_cv_{mode}.n4a")
        x_test = dataset.x({"partition": "test"}, layout="2d")
        np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel(), direct["native_replay"], atol=1e-6)


@pytest.mark.parity
@pytest.mark.parametrize("use_augmentation", [False, True])
def test_auto_transfer_top_k_replays_legacy_selection_and_archive(tmp_path, transfer_data, monkeypatch, record_property, use_augmentation: bool) -> None:
    cli = dagml_cli_path()
    if not cli.exists():
        pytest.skip(f"dag-ml-cli binary not built at {cli}")
    path = str(transfer_data / "regression")
    pipeline = [
        {"auto_transfer_preproc": {
            "preset": "fast", "top_k": 2, "use_augmentation": use_augmentation,
            "apply_recommendation": True, "verbose": 0,
        }},
        PLSRegression(3),
    ]
    historical = _historical_transfer(f"test_auto_transfer_top_k_replays_legacy_selection_and_archive[{use_augmentation}]")
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0")
    monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    with pytest.warns(NoSplitEvaluationWarning, match="No splitter"):
        native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    dataset = DatasetConfigs(path).get_dataset_at(0)
    direct, _ = _direct_transfer_oracles(dataset, top_k=2, use_augmentation=use_augmentation)
    precision_envelope = _check_transfer_predictions(historical, native, direct)
    record_property("independent_float32_prediction_envelope_max", float(precision_envelope.max()))
    record_property("independent_rowwise_to_replay_max", float(np.max(np.abs(direct["native_rowwise"] - direct["native_replay"]))))
    archive = native.export(tmp_path / f"auto_transfer_top_k_{use_augmentation}.n4a")
    x_test = DatasetConfigs(path).get_dataset_at(0).x({"partition": "test"}, layout="2d")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel(), direct["native_replay"], atol=1e-6)


@pytest.mark.parity
def test_auto_transfer_multi_source_selects_jointly_and_replays_source_local_transforms(tmp_path, transfer_data, monkeypatch) -> None:
    cli = dagml_cli_path()
    if not cli.exists():
        pytest.skip(f"dag-ml-cli binary not built at {cli}")
    path = str(transfer_data / "multi")
    pipeline = [
        {"auto_transfer_preproc": {"preset": "fast", "apply_recommendation": True, "verbose": 0}},
        PLSRegression(3),
    ]
    dataset = DatasetConfigs(path).get_dataset_at(0)
    direct, _ = _direct_transfer_oracles(dataset)
    historical = _historical_transfer('test_auto_transfer_multi_source_selects_jointly_and_replays_source_local_transforms')
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0")
    monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    with pytest.warns(NoSplitEvaluationWarning, match="No splitter"):
        native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    _check_transfer_predictions(historical, native, direct)
    archive = native.export(tmp_path / "auto_transfer_multi_source.n4a")
    x_test = dataset.x({"partition": "test"}, layout="2d")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel(), direct["native_replay"], atol=1e-6)


@pytest.mark.parametrize("prefix", [[], [roles.MSC()]], ids=["first-step", "after-a-methods-step"])
def test_auto_transfer_fits_each_channel_of_a_methods_feature_augmentation(tmp_path, prefix) -> None:
    """The choice reads all channels together. The chosen steps are then fitted on each channel of the training rows."""
    rng = np.random.default_rng(3)
    x = (np.cumsum(rng.normal(size=(60, 30)), axis=1) / 5 + 2).astype(np.float32)
    y = x[:, 5] - 0.5 * x[:, 20] + rng.normal(scale=0.1, size=60)
    train, test = x[:48].astype(np.float64), x[48:].astype(np.float64)
    for step in prefix:
        fitted = deepcopy(step).fit(train)
        train, test = fitted.transform(train), fitted.transform(test)
    channels = [(train, test), (roles.SNV().fit_transform(train), roles.SNV().fit_transform(test))]
    selected = TransferPreprocessingSelector(preset="fast", verbose=0).fit(
        np.hstack([rows for rows, _ in channels]), np.hstack([rows for _, rows in channels]), y[:48], None)
    outputs = []
    for fit_rows, test_rows in channels:
        for component in selected.to_pipeline_spec(top_k=1).split(">"):
            transform = deepcopy(get_base_preprocessings()[component]).fit(fit_rows)
            fit_rows, test_rows = transform.transform(fit_rows), transform.transform(test_rows)
        outputs.append((fit_rows, test_rows))
    model = PLSRegression(3).fit(np.hstack([rows for rows, _ in outputs]), y[:48])
    expected = np.ravel(model.predict(np.hstack([rows for _, rows in outputs])))

    pipeline = [*prefix, {"feature_augmentation": [roles.SNV()]},
                {"auto_transfer_preproc": {"preset": "fast", "apply_recommendation": True, "top_k": 1, "verbose": 0}}, PLSRegression(3)]
    with pytest.warns(NoSplitEvaluationWarning, match="No splitter"):
        result = nirs4all.run(pipeline, (x, y, {"train": 48}), engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0)
    np.testing.assert_allclose(_test_prediction(result), expected, atol=1e-6)
    archive = result.export(tmp_path / "transfer.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[48:]).y_pred), expected, atol=1e-6)


def _numpy_transfer_prediction(folder: Path, top_k: int, stored: type = np.float64) -> np.ndarray:
    """Compute the prediction in float64 with NumPy and scikit-learn only, from the files read as ``stored``.

    The values stored from the old engine agree to 1.4e-5: its SNV rounded each row to float32.
    The transfer selection of these files is a second Savitzky-Golay derivative (11 channels, cubic),
    then a second Gaussian derivative (sigma 2, 17 channels).
    """
    def rows(name: str) -> np.ndarray:
        # The reader takes the first row, which holds only numbers, as the header.
        return np.loadtxt(folder / name, delimiter=";", skiprows=1, ndmin=2)

    def snv(x: np.ndarray) -> np.ndarray:
        return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)

    def savgol(x: np.ndarray) -> np.ndarray:
        columns = []
        for channel in range(x.shape[1]):
            start = min(max(channel - 5, 0), x.shape[1] - 11)  # The first and last windows also give the edges.
            design = np.vander(np.arange(start, start + 11) - channel, 4, increasing=True).astype(float)
            columns.append(2 * np.linalg.lstsq(design, x[:, start:start + 11].T, rcond=None)[0][2])
        return np.stack(columns, axis=1)

    def gaussian(x: np.ndarray) -> np.ndarray:
        offsets = np.arange(-8, 9)
        kernel = np.exp(-offsets ** 2 / 8)
        kernel = kernel / kernel.sum() * (offsets ** 2 / 16 - 1 / 4)
        padded = np.pad(x, ((0, 0), (8, 8)), mode="symmetric")
        return np.stack([padded[:, channel:channel + 17] @ kernel for channel in range(x.shape[1])], axis=1)

    def features(name: str) -> np.ndarray:
        x = rows(name).astype(stored).astype(np.float64)
        # One choice is applied to each channel. Two choices are added to the channels, from the measured one.
        return np.hstack([savgol(x), savgol(snv(x))] if top_k == 1 else [x, snv(x), savgol(x), gaussian(x)])

    return np.ravel(PLSRegression(3).fit(features("Xcal.csv.gz"), rows("Ycal.csv.gz")).predict(features("Xval.csv.gz")))


@pytest.mark.parity
@pytest.mark.parametrize("top_k", [1, 2])
def test_feature_augmentation_before_auto_transfer_preserves_processing_lanes(tmp_path, transfer_data, monkeypatch, top_k: int) -> None:
    cli = dagml_cli_path()
    if not cli.exists():
        pytest.skip(f"dag-ml-cli binary not built at {cli}")
    path = str(transfer_data / "regression")
    pipeline = [
        {"feature_augmentation": [roles.SNV()]},
        {"auto_transfer_preproc": {
            "preset": "fast", "apply_recommendation": True, "top_k": top_k,
            "use_augmentation": top_k > 1, "verbose": 0,
        }},
        PLSRegression(3),
    ]
    historical = _historical_transfer(f"test_feature_augmentation_before_auto_transfer_preserves_processing_lanes[{top_k}]")
    expected = _numpy_transfer_prediction(Path(path), top_k)
    np.testing.assert_allclose(_numpy_transfer_prediction(Path(path), top_k, np.float32), historical["y_pred"], atol=2e-5, rtol=0)
    test_x = DatasetConfigs(path).get_dataset_at(0).x({"partition": "test"}, layout="2d")
    for mode in ("1", "0"):
        monkeypatch.setenv("N4A_DAGML_INPROCESS", mode)
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
        with pytest.warns(NoSplitEvaluationWarning, match="No splitter"):
            native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
        _assert_transfer_sample_order(native, historical)
        np.testing.assert_allclose(_test_prediction(native), expected, atol=1e-6)
        archive = native.export(tmp_path / f"transfer_after_feature_augmentation_{top_k}_{mode}.n4a")
        np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, test_x).y_pred).ravel(), expected, atol=1e-6)


def test_equal_scores_are_ranked_in_the_order_of_the_candidates():
    """The candidates are the same transform, and the first ones take longer, so their threads finish last."""
    def after(seconds):
        def unchanged(X):
            time.sleep(seconds)
            return X
        return FunctionTransformer(unchanged)

    candidates = {f"candidate_{index}": after(0.1 * (3 - index)) for index in range(4)}
    X = np.random.default_rng(0).normal(size=(30, 6))
    settings = {"preset": None, "preprocessings": candidates, "run_stage2": False, "run_stage3": False, "run_stage4": False, "verbose": 0}
    for jobs in (1, 4):
        ranking = TransferPreprocessingSelector(**settings, n_jobs=jobs).fit(X, X[::-1] + 0.1).ranking
        assert len({result.transfer_score for result in ranking}) == 1
        assert [result.name for result in ranking] == list(candidates)
