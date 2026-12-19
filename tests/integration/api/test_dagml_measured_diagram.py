"""The measured diagram uses the same branched REFIT that produced the scores."""

import numpy as np
from n4m.roles import FirstDerivative
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
from nirs4all.visualization.pipeline_diagram import PipelineDiagram, capture_dag_trace


def test_measured_stacking_diagram_preserves_scores_and_observes_refit_once(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    from nirs4all.pipeline.dagml.methods_operands import PreprocessingPipeline

    rng = np.random.default_rng(411)
    spectra = rng.normal(size=(45, 20)).astype(np.float32)
    targets = spectra[:, 3] - spectra[:, 8]
    wavelengths = [str(9000 - 20 * index) for index in range(spectra.shape[1])]
    dataset = SpectroDataset("measured_diagram")
    for partition, rows in (("train", slice(0, 36)), ("test", slice(36, None))):
        dataset.add_samples(spectra[rows], headers=wavelengths, header_unit="cm-1", indexes={"partition": partition})
        dataset.add_targets(targets[rows])

    def run(name):
        pipeline = [
            StandardNormalVariate(),
            KFold(n_splits=3, shuffle=True, random_state=42),
            {"branch": [
                [FirstDerivative(), PLSRegression(n_components=3)],
                [SavitzkyGolay(), PLSRegression(n_components=4)],
            ]},
            {"merge": "predictions"},
            {"model": RandomForestRegressor(n_estimators=5, random_state=42)},
        ]
        return nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path / name,
                            save_artifacts=False, save_charts=False, verbose=0)

    calls = []

    def count(owner, method):
        execute = getattr(owner, method)

        def observed(self, x, *args, **kwargs):
            calls.append((owner.__name__, method, x.shape))
            return execute(self, x, *args, **kwargs)

        monkeypatch.setattr(owner, method, observed)

    count(StandardNormalVariate, "transform")
    count(SavitzkyGolay, "transform")
    count(PreprocessingPipeline, "transform")
    count(PLSRegression, "fit")
    count(PLSRegression, "predict")
    count(RandomForestRegressor, "fit")
    count(RandomForestRegressor, "predict")

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    baseline = run("baseline")
    baseline_calls = calls.copy()
    calls.clear()
    with capture_dag_trace() as trace:
        result = run("traced")
    assert calls == baseline_calls
    assert result.cv_best_score == baseline.cv_best_score
    np.testing.assert_array_equal(result.best["y_pred"], baseline.best["y_pred"])

    assert len(trace.nodes) == 7
    assert trace.fold_count == 3
    assert set(trace.source_axes_cm1) == {"src0"}
    assert list(map(float, trace.source_axes_cm1["src0"])) == list(map(float, wavelengths))
    for node in ("branch:0.node:0", "branch:0.node:1", "branch:1.node:0", "branch:1.node:1"):
        assert trace.shapes[node, "fit"] == ((36, 20), (36, 20))
        assert trace.shapes[node, "test"] == ((9, 20), (9, 20))
    assert trace.shapes["branch:0.node:2", "test"] == ((9, 20), (9,))
    assert trace.shapes["merge:stack", "fit"] == ((36, 2), None)
    assert trace.shapes["merge:stack", "test"] == ((9, 2), (9, 1))
    assert trace.prediction_axes["merge:stack", "fit"] == (
        ("branch:0.node:2", "oof", "y"), ("branch:1.node:2", "oof", "y"),
    )
    assert {(edge.source, edge.target_port) for edge in trace.edges if edge.requires_oof} == {
        ("branch:0.node:2", "branch_0_oof"), ("branch:1.node:2", "branch_1_oof"),
    }

    for artifact in result._dagml_refit_artifacts:
        assert all(not name.startswith("n4a_trace_") for name, _ in getattr(artifact["estimator"], "steps", []))
    diagram = PipelineDiagram.from_dag_trace(trace)
    assert set(diagram.nodes) == {node.node_id for node in trace.nodes}
    assert set(diagram.edges) == {(edge.source, edge.target) for edge in trace.edges}
    figure = diagram.render()
    try:
        labels = {text.get_text() for axis in figure.axes for text in axis.texts}
        assert "OOF fusion: 2 prediction columns" in labels
        assert "Test: (9, 2) → (9, 1)" in labels
        assert "src0: 20 source wavelengths (cm⁻¹)" in labels
    finally:
        plt.close(figure)
