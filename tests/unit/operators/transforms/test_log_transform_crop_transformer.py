"""Regression tests for LogTransform (fitted-offset) and CropTransformer (state integrity).

These tests lock in the corrected behavior after critical bug fixes:
- LogTransform: fitted offset must be computed from training data, not test data.
- CropTransformer: transform() must not mutate the `end` parameter on the instance.
"""

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone

# ---------------------------------------------------------------------------
# LogTransform regression tests (O-01)
# ---------------------------------------------------------------------------

class TestLogTransformFittedOffset:
    """Regression tests for LogTransform fitted-offset correctness."""

    @pytest.mark.parametrize("base", [np.e, 2, 10])
    @pytest.mark.parametrize("offset,auto", [(0, True), (6, False)])
    def test_log_uses_training_offset_on_every_probe(self, base, offset, auto):
        training = np.array([[-5., 0., 5.], [2., 4., 8.]])
        probe = np.array([[1., 2., 3.]])
        role = roles.LogTransform(base=base, offset=offset, auto_offset=auto)
        fitted = clone(role).fit(training)
        expected = np.log(probe + (5 + 1e-8 if auto else offset)) / np.log(base)
        np.testing.assert_allclose(fitted.transform(probe), expected)
        fitted.transform(probe + 100)
        np.testing.assert_allclose(fitted.transform(probe), expected)
        np.testing.assert_allclose(clone(fitted).fit_transform(probe), np.log(probe + offset) / np.log(base))


class TestCropTransformerStateIntegrity:
    """Regression tests for CropTransformer state integrity after transform()."""

    def test_end_attribute_not_mutated_when_clamped(self):
        """transform() must not modify self.end even if the requested end > n_features."""
        from nirs4all.operators.transforms import CropTransformer

        X = np.ones((5, 10))  # 10 features
        t = CropTransformer(start=0, end=50)  # end beyond n_features

        original_end = t.end
        t.transform(X)
        assert t.end == original_end, (
            f"CropTransformer.end changed from {original_end} to {t.end} "
            "after transform(). State must not be mutated."
        )

    def test_end_attribute_unchanged_on_repeated_transforms(self):
        """Repeated calls to transform() on arrays of different widths must not change self.end."""
        from nirs4all.operators.transforms import CropTransformer

        t = CropTransformer(start=2, end=8)
        original_end = t.end

        for n_features in (6, 10, 15, 5):
            X = np.ones((3, n_features))
            t.transform(X)
            assert t.end == original_end

    def test_transform_output_shape_correct(self):
        """Output has the right number of columns for various end values."""
        from nirs4all.operators.transforms import CropTransformer

        X = np.arange(30).reshape(3, 10)

        # Normal crop within range
        t = CropTransformer(start=2, end=6)
        out = t.transform(X)
        assert out.shape == (3, 4)

        # end beyond range: should clip to n_features
        t = CropTransformer(start=0, end=100)
        out = t.transform(X)
        assert out.shape == (3, 10)

    def test_start_zero_end_none(self):
        """Default start=0, end=None returns the full array."""
        from nirs4all.operators.transforms import CropTransformer

        X = np.arange(20).reshape(4, 5)
        t = CropTransformer()
        out = t.transform(X)
        np.testing.assert_array_equal(out, X)

    def test_non_array_input_raises(self):
        """transform() raises ValueError for non-ndarray input."""
        from nirs4all.operators.transforms import CropTransformer

        t = CropTransformer(start=0, end=3)
        with pytest.raises(ValueError, match="numpy array"):
            t.transform([[1, 2, 3, 4]])

    def test_fit_returns_self(self):
        """fit() is a no-op that returns self."""
        from nirs4all.operators.transforms import CropTransformer

        t = CropTransformer(start=1, end=4)
        X = np.ones((5, 10))
        result = t.fit(X)
        assert result is t

    def test_clone_produces_equivalent_transformer(self):
        """clone() produces an unfitted copy with the same hyperparameters."""
        from nirs4all.operators.transforms import CropTransformer

        t = CropTransformer(start=3, end=7)
        t2 = clone(t)
        assert t2.start == 3
        assert t2.end == 7

    def test_fit_transform_matches_transform(self):
        """fit_transform() and transform() produce identical output."""
        from nirs4all.operators.transforms import CropTransformer

        X = np.random.default_rng(0).random((8, 20))
        t = CropTransformer(start=2, end=10)
        out1 = t.fit_transform(X)
        out2 = t.transform(X)
        np.testing.assert_array_equal(out1, out2)
