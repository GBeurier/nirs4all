"""Replay a retained Python REFIT from a pinned native workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore


def replay_chain(
    store: WorkspaceStore,
    chain_id: str,
    X: np.ndarray,
    wavelengths: np.ndarray | None = None,
    *,
    trust_host_state: bool = False,
    expected_workspace_id: str,
    expected_revision: int,
) -> np.ndarray:
    """Predict new rows with the chain's retained Python REFIT.

    Args:
        store: Open native workspace store at the selected revision.
        chain_id: Retained chain identifier from this project.
        X: Input feature matrix in the fitted feature order.
        wavelengths: Legacy raw wavelength override. Native replay requires
            the captured input contract and refuses this override.
        trust_host_state: Explicit permission to load the fitted Python state.
        expected_workspace_id: Core project identity observed during selection.
        expected_revision: Core catalog revision observed during selection.

    Returns:
        Predicted values in input row order, preserving the model's target axes.

    Raises:
        KeyError: If the chain is absent.
        ValueError: If trust is missing, wavelengths are overridden, or the
            chain has no retained Python REFIT.
        RuntimeError: If the workspace identity or revision has changed.
    """
    from nirs4all.pipeline.dagml.host_workspace import predict_host_refit
    from nirs4all.workspace._project import project_pin

    if trust_host_state is not True:
        raise ValueError("Chain replay requires trust_host_state=True")
    if wavelengths is not None:
        raise ValueError("Retained chain replay does not accept a raw wavelength override")
    pin = project_pin(expected_workspace_id, expected_revision)
    if not pin:
        raise ValueError("Chain replay requires a workspace identity and catalog revision")

    store.check_identity(expected_workspace_id, expected_revision)
    chain = store.get_chain(chain_id)
    if chain is None:
        raise KeyError(f"Chain not found: {chain_id}")
    if not chain["fold_artifacts"].get("final"):
        raise ValueError(f"Chain has no retained Python host REFIT: {chain_id}")
    prediction, _ = predict_host_refit(store.workspace_path, chain_id, X, trust_host_state=True, **pin)
    return prediction.y_pred
