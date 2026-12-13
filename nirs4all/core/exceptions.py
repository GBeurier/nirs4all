class NAError(Exception):
    """Raised when NA/NaN values cause a policy violation."""

    pass


class MethodsFitInputError(ValueError):
    """A required Methods fit input cannot be resolved for the training rows."""
