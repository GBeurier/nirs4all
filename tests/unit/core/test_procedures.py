"""An analysis of n4m on matrices of the user."""

import numpy as np
import pytest
from n4m import roles
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness

from nirs4all.core.procedures import procedure_outputs


def test_paired_samples_are_joined_by_their_names():
    rng = np.random.default_rng(3)
    source = rng.normal(size=(40, 8))
    target = source * np.linspace(0.5, 2, 8) + 0.3 * rng.normal(size=(40, 8))
    names = [f"s{row}" for row in range(40)]
    role = roles.TransferMetrics(n_components=4, k_neighbors=5, paired=True)
    found = procedure_outputs(role, source, sample_ids=names, target=target, target_ids=names)
    assert procedure_outputs(role, source, sample_ids=names, target=target[::-1], target_ids=names[::-1]) == found
    planes = [PCA(4, svd_solver="full").fit_transform(x) for x in (source, target)]
    assert found["trustworthiness"] == pytest.approx(trustworthiness(*planes, n_neighbors=5), abs=1e-12)
    other = trustworthiness(planes[0], planes[1][::-1], n_neighbors=5)
    assert found["trustworthiness"] > other + 0.1
    with pytest.raises(ValueError, match="target_ids"):
        procedure_outputs(role, source, target=target)


def test_core_accepts_unnamed_independent_matrices():
    import json

    import n4m
    from nirs4all_core._native import run_procedure_json

    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(2, 40, 8))
    role = roles.TransferMetrics(n_components=4, k_neighbors=5, paired=False)
    source = {"x": x.ravel().tolist(), "cols": 8}
    target = {"x": y.ravel().tolist(), "cols": 8}
    operation = {"method_id": role._method_id, "params": {"n_components": 4, "k_neighbors": 5, "paired": False}, "target": target}
    answer = run_procedure_json(json.dumps(source), json.dumps(operation), str(n4m.library_path()), "procedure:independent")
    record, = json.loads(answer)["procedure_results"]
    assert record["sample_ids"] == [f"source:{i}" for i in range(len(x))]
    assert record["outputs"]
    named = procedure_outputs(
        role, x, sample_ids=record["sample_ids"], target=y, target_ids=[f"target:{i}" for i in range(len(y))]
    )
    np.testing.assert_equal(procedure_outputs(role, x, target=y), named)
    operation["params"]["paired"] = True
    with pytest.raises(ValueError, match="target_ids"):
        run_procedure_json(json.dumps(source), json.dumps(operation), str(n4m.library_path()), "procedure:paired")
