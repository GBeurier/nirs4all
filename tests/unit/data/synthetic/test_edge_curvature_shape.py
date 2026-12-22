"""The documented curvature types of ``EdgeArtifactsConfig`` bend the edges in their direction."""

import numpy as np
import pytest

from nirs4all.synthesis import EdgeArtifactsConfig, SyntheticNIRSGenerator


def _spectra(curvature_type: str | None = None, severity: float = 0.5) -> np.ndarray:
    shape = {} if curvature_type is None else {"curvature_type": curvature_type}
    config = EdgeArtifactsConfig(enable_edge_curvature=True, left_curvature_severity=severity, right_curvature_severity=severity, **shape)
    generator = SyntheticNIRSGenerator(complexity="simple", edge_artifacts_config=config, random_state=42)
    return generator.generate(n_samples=5, include_edge_artifacts=True)[0]


@pytest.mark.parametrize(("curvature_type", "direction"), [("concave", -1), ("convex", 1), (None, -1)], ids=["concave", "convex", "default"])
def test_edges_bend_as_the_name_says(curvature_type: str | None, direction: int) -> None:
    """The added baseline has the second derivative that the word means in mathematics."""
    added = np.mean(_spectra(curvature_type) - _spectra(curvature_type, severity=0.0), axis=0)
    axis = np.linspace(-1, 1, added.size)
    assert direction * np.polyfit(axis, added, 2)[0] > 1e-3
    assert direction * (added[[0, -1]] - added[added.size // 2]).min() > 1e-3
