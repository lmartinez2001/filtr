"""Pure geometry and persistent-homology primitives (NumPy/SciPy/Gudhi only)."""

from .diagrams import (
    compute_alpha_diagrams,
    compute_rips_diagrams,
    filter_persistence_quantile,
    rescale_diagrams_dataset_wise,
    save_persistence_diagrams,
)
from .metrics import (
    bottleneck_distance,
    compute_persistence_image_bounds,
    evaluate_diagram_pair,
    persistence_image,
    persistence_image_error,
    wasserstein1_l2_distance,
    wasserstein2_distance,
)
from .point_cloud import (
    normalize_point_cloud,
    sample_seed_for_id,
    subsample_point_cloud,
    validate_point_cloud,
)

__all__ = [
    "bottleneck_distance",
    "compute_alpha_diagrams",
    "compute_persistence_image_bounds",
    "compute_rips_diagrams",
    "evaluate_diagram_pair",
    "filter_persistence_quantile",
    "normalize_point_cloud",
    "persistence_image",
    "persistence_image_error",
    "rescale_diagrams_dataset_wise",
    "sample_seed_for_id",
    "save_persistence_diagrams",
    "subsample_point_cloud",
    "validate_point_cloud",
    "wasserstein1_l2_distance",
    "wasserstein2_distance",
]
