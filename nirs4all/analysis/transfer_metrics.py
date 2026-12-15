"""Host result and ranking policy for Methods transfer diagnostics."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class TransferMetrics:
    """Container for transfer metrics between two datasets."""

    centroid_distance: float
    cka_similarity: float
    grassmann_distance: float
    rv_coefficient: float
    procrustes_disparity: float
    trustworthiness: float
    spread_distance: float
    evr_source: float
    evr_target: float
    covariance_similarity: float = np.nan

    def to_dict(self) -> dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)


def compute_transfer_score(
    metrics: TransferMetrics,
    raw_metrics: TransferMetrics | None = None,
    weights: dict[str, float] | None = None,
) -> float:
    """
    Compute a composite transfer score from metrics.

    Higher scores indicate better transfer potential.

    Args:
        metrics: TransferMetrics from preprocessed data.
        raw_metrics: Optional baseline metrics for computing improvements.
        weights: Optional custom weights for metric combination.

    Returns:
        Composite transfer score (0-1 scale, higher is better).
        Returns NaN if critical metrics are invalid.
    """
    if weights is None:
        # Default weights prioritizing centroid distance and covariance similarity
        weights = {
            "centroid": 0.40,
            "cka": 0.30,
            "spread": 0.20,
            "evr": 0.10,
        }

    # Check for invalid critical metrics
    critical_metrics = [metrics.centroid_distance, metrics.spread_distance, metrics.evr_source]
    if any(np.isnan(m) or np.isinf(m) for m in critical_metrics):
        return float('nan')

    score = 0.0
    eps = 1e-10

    # The historical "cka" weight measures covariance alignment between
    # independent domains. Linear CKA requires explicitly paired observations.
    similarity = metrics.covariance_similarity
    if np.isnan(similarity):
        similarity = 0.0

    if raw_metrics is not None:
        # Use improvement-based scoring

        # Centroid improvement (reduction is good)
        # Handle case where raw centroid is very small (already well-aligned)
        raw_centroid = raw_metrics.centroid_distance
        if raw_centroid < eps:
            # Baseline already optimal, penalize any increase
            centroid_improv = -abs(metrics.centroid_distance) if metrics.centroid_distance > eps else 0.0
        else:
            centroid_improv = (raw_centroid - metrics.centroid_distance) / (raw_centroid + eps)
        score += weights.get("centroid", 0.4) * np.clip(centroid_improv, -1, 1)

        score += weights.get("cka", 0.3) * similarity

        # Spread improvement (reduction is good)
        raw_spread = raw_metrics.spread_distance
        spread_improv = (-abs(metrics.spread_distance) if metrics.spread_distance > eps else 0.0) if raw_spread < eps else (raw_spread - metrics.spread_distance) / (raw_spread + eps)
        score += weights.get("spread", 0.2) * np.clip(spread_improv, -1, 1)

        # EVR preservation
        raw_evr = raw_metrics.evr_source
        evr_ratio = (1.0 if metrics.evr_source < eps else 0.0) if raw_evr < eps else metrics.evr_source / (raw_evr + eps)
        score += weights.get("evr", 0.1) * min(evr_ratio, 1.0)

    else:
        # Use absolute values (normalize to 0-1)
        # Lower distances and higher similarities are better
        rv_score = metrics.rv_coefficient if not np.isnan(metrics.rv_coefficient) else 0

        score = 0.5 * similarity + 0.3 * rv_score + 0.2 * metrics.evr_source

    return float(score)
