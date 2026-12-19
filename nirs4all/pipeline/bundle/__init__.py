"""
Bundle module for nirs4all pipeline exports.

This module provides functionality for exporting trained pipelines as standalone
prediction bundles that can be used for deployment, sharing, or archival.

SDK bundles use a Core V1 container. Inspect the declared profile before
choosing the operation. Native trained archives have separate owners.

Example for a pipeline that captures an exportable model:

    >>> import nirs4all
    >>> result = nirs4all.run(pipeline, dataset)
    >>> path = result.export("exports/wheat_model.n4a")
    >>> prediction = nirs4all.predict(model=path, data=X_new)
    >>> y_pred = prediction.y_pred
"""

from nirs4all.pipeline.bundle.generator import (
    BundleFormat,
    BundleGenerator,
    write_single_model_bundle,
)
from nirs4all.pipeline.bundle.loader import (
    BundleLoader,
    BundleMetadata,
)

__all__ = [
    "BundleGenerator",
    "BundleFormat",
    "BundleLoader",
    "BundleMetadata",
    "write_single_model_bundle",
]
