# -*- coding: utf-8 -*-
"""Neural Weight Fields (NWF) - Core library."""

from nwf.calibration import AgreementRatio, Calibrator, PlattScaler
from nwf.charge import Charge
from nwf.consolidation import (
    adaptive_threshold,
    consolidate,
    field_temperature,
    kmedoids_consensus,
    merge,
    should_consolidate,
    similarity_sq,
)
from nwf.field import Field
from nwf.graph import build_adjacency, decay, mean_centered_cosine, reinforce, support
from nwf.index import BruteForceIndex, Index
from nwf.metric import cosine, euclidean, mahalanobis_symmetric
from nwf.potential import potential, potential_batch
from nwf.recall import dense_scores, fused_recall

__version__ = "0.4.0"
__all__ = [
    "Charge",
    "Field",
    "Index",
    "BruteForceIndex",
    "mahalanobis_symmetric",
    "euclidean",
    "cosine",
    "potential",
    "potential_batch",
    "merge",
    "consolidate",
    "similarity_sq",
    "field_temperature",
    "should_consolidate",
    "kmedoids_consensus",
    "adaptive_threshold",
    "build_adjacency",
    "mean_centered_cosine",
    "reinforce",
    "decay",
    "support",
    "fused_recall",
    "dense_scores",
    "AgreementRatio",
    "PlattScaler",
    "Calibrator",
]

try:
    from nwf.index_faiss import FAISSIndex  # noqa: F401

    __all__.append("FAISSIndex")
except ImportError:
    pass

try:
    from nwf.encoders import VAEEncoder  # noqa: F401

    __all__.append("VAEEncoder")
except ImportError:
    pass
