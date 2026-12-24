"""D02 - Custom controllers and scikit-learn transformers.

Run from the examples directory with the default in-process Python runtime.
The public run uses fit and transform. A separate example shows how the
internal controller registry selects a handler for a parsed step.

For a controller that runs in its own process, see the two installable
examples next to this directory. Both use the provisional SDK worker API.

* ../packaged_regressor/README.md uses Methods Ridge and its fitted state.
* ../packaged_sgd/README.md uses scikit-learn partial_fit and a JSON codec.
"""

import argparse
from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import check_is_fitted

import nirs4all
from nirs4all.controllers import TransformerMixinController, register_controller
from nirs4all.pipeline.steps.parser import StepParser
from nirs4all.pipeline.steps.router import ControllerRouter


class PrintDatasetInfo(TransformerMixin, BaseEstimator):
    """Report the assigned training rows and check feature width on reuse."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> Self:
        """Learn the input width from this fit's training matrix."""
        self.n_features_in_ = X.shape[1]
        print(f"  Fitting on {len(X)} spectra with {self.n_features_in_} features")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Pass features through unchanged, without requiring targets."""
        check_is_fitted(self)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        return X


def inspect_registry() -> None:
    """Compare the internal router's choices before and after registration."""
    router = ControllerRouter()
    step = StepParser().parse(PrintDatasetInfo())
    default = router.route(step)

    @register_controller
    class PrintDatasetInfoController(TransformerMixinController):
        """Specialize matching while retaining the standard transformer handler."""

        priority = TransformerMixinController.priority - 1

        @classmethod
        def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
            """Only claim the example transformer."""
            return isinstance(operator, PrintDatasetInfo)

    # Lower numbers win. The router breaks priority ties by class name.
    selected = router.route(step)
    print(f"  Before registration: {type(default).__name__} (priority {default.priority})")
    print(f"  After registration:  {type(selected).__name__} (priority {selected.priority})")
    assert isinstance(selected, PrintDatasetInfoController)


def main() -> None:
    """Run a public pipeline before making any change to the registry."""
    parser = argparse.ArgumentParser(description="D02 Custom Controllers Example")
    parser.add_argument("--plots", action="store_true", help="Generate plots")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    args = parser.parse_args()

    print("D02 - A custom transformer in nirs4all.run")
    # ShuffleSplit uses row indices, so it can also precede MinMaxScaler.
    # The scaler and our transformer are fitted separately on each training
    # fold, then once on all calibration rows for the final model.
    pipeline = [
        MinMaxScaler(),
        ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
        PrintDatasetInfo(),
        PLSRegression(n_components=5),
    ]
    with nirs4all.run(
        pipeline=pipeline,
        dataset="sample_data/regression.yaml",
        engine="dag-ml",
        save_charts=args.plots or args.show,
        plots_visible=args.show,
        verbose=0,
    ) as result:
        print(f"  {result.num_predictions} prediction records")
        print(f"  Test RMSE: {result.best_rmse:.4f}")

    # Registration affects the local router. It does not add a new keyword
    # to the DAG recipe language. For replay in another process, put custom
    # transformer classes in an importable module available to that process.
    print("\nInspecting internal controller selection")
    inspect_registry()


if __name__ == "__main__":
    main()
