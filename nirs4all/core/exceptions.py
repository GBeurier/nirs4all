class NAError(Exception):
    """Raised when NA/NaN values cause a policy violation."""

    pass


class RunRefusal(ValueError):
    """A refusal written for the user. The runner raises it alone, without the traceback that DAG-ML adds to other errors."""


class FailedVariantWarning(UserWarning):
    """Some variants of a comparison failed in cross-validation. The best one is chosen among the others."""


class MethodsFitInputError(ValueError):
    """A required Methods fit input cannot be resolved for the training rows."""
