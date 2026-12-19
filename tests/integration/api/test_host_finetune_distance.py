"""Distance-based inner folds must use only the current outer training scope."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.api.result import RunResult
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.transforms import StandardNormalVariate
from nirs4all.pipeline.dagml.identity import mint_identity


def test_grouped_search_recomputes_kennard_stone_geometry_per_scope(tmp_path: Path) -> None:
    """Only scaling precedes the split. Every trial fits both transforms on inner train."""
    rng = np.random.default_rng(413)
    x = (rng.normal(size=(49, 8)) * np.arange(1.0, 9.0)).astype(np.float32)
    y = (x @ np.arange(1.0, 9.0) + rng.normal(size=49)).astype(np.float32)
    x[40:] *= 30  # A held-out test block would change the distance calculation.
    dataset = SpectroDataset("inner-ks")
    dataset.add_samples(x[:40], indexes={"partition": "train"})
    dataset.add_samples(x[40:], indexes={"partition": "test"})
    dataset.add_targets(y)
    identity = mint_identity(dataset)
    controls = {
        "engine": "optuna", "approach": "grouped", "sampler": "grid", "seed": 42,
        "n_trials": 2, "model_params": {"n_components": [1, 2]}, "eval_mode": "mean",
    }
    result = nirs4all.run(
        [{"preprocessing": StandardScaler()}, roles.KennardStone(test_size=0.25), StandardNormalVariate(),
         {"model": PLSRegression(), "finetune_params": controls}],
        dataset, workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    )
    assert isinstance(result, RunResult)
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history
    result.close()

    splitter = roles.KennardStone(test_size=0.25)
    calibration = StandardScaler().fit_transform(x[:40])
    outer_train, _ = next(splitter.split(calibration))
    assert [study["scope"]["phase"] for study in history] == ["FIT_CV", "REFIT"]
    for study, pool in zip(history, (outer_train, np.arange(40)), strict=True):
        wire = [identity.to_wire(int(sample)) for sample in pool]
        assert study["scope"]["training_sample_ids"] == wire
        geometry = StandardScaler().fit_transform(x[pool])
        train, valid = next(splitter.split(geometry))
        # The fixture distinguishes raw, post-split, and reused outer distances.
        assert set(valid) != set(next(splitter.split(x[pool]))[1])
        assert set(valid) != set(next(splitter.split(StandardNormalVariate().transform(geometry)))[1])
        if study["scope"]["phase"] == "FIT_CV":
            assert set(valid) != set(next(splitter.split(calibration[pool]))[1])
        assert study["inner_cv"]["source_fold_rows"] == [{
            "train": [wire[i] for i in train], "validation": [wire[i] for i in valid],
        }]
        scores = {}
        for trial in study["trials"]:
            model = make_pipeline(StandardScaler(), StandardNormalVariate(), PLSRegression(**trial["params"]))
            model.fit(x[pool[train]], y[pool[train]].astype(float))
            predicted = model.predict(x[pool[valid]]).ravel()
            score = np.sqrt(np.mean((predicted - y[pool[valid]]) ** 2))
            assert trial["score"] == pytest.approx(score, rel=1e-7, abs=1e-7)
            scores[trial["params"]["n_components"]] = score
        assert set(scores) == {1, 2}
        assert study["selected_params"] == {"n_components": min(scores, key=scores.__getitem__)}
