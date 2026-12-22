"""Budget-aware hybrid graph compression.

Reference implementation for the thesis. Import order matters only in that
:mod:`hgc.propagate` fixes the conventions everything else assumes.
"""

import warnings as _warnings

# Both are informational and fire on every sparse tensor we build. Neither
# indicates a problem: we construct CSR through a coalesced COO, so the
# invariants hold by construction.
_warnings.filterwarnings("ignore", message=".*Sparse invariant checks.*")
_warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")

from . import cost, graphs, memory, metrics, models, profiling, reduce
from .propagate import Graph, lift, normalised_adjacency, propagate

__all__ = ["Graph", "propagate", "normalised_adjacency", "lift",
           "cost", "graphs", "memory", "metrics", "models", "profiling", "reduce"]
