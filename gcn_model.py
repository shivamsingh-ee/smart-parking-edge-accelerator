"""Sparse GCN skeleton for availability prediction.

Design intent (to be validated by experiments, not assumed):
- Nodes: parking slots (or zones, if only zone-level data exists).
- Edges: physical adjacency between slots, supplied by Shivam from the
  target lot layout. No adjacency = no graph claim.
- Input per node: recent occupancy history window plus time features.
- Output: predicted free slots (or occupancy probability) at +15/+30/+60 min.
- "Sparse": message passing only over adjacency edges, with event-driven
  updates - only nodes whose state changed since the last step trigger
  recomputation. The sparsity mechanism must be implemented and measured
  (fraction of active nodes/edges per step) before any efficiency claim.

Torch is optional. Without it, graph helpers still work and model
construction raises a clear error.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on environment
    torch = None
    nn = None
    F = None
    HAS_TORCH = False


def build_adjacency(num_slots, edges, add_self_loops=True):
    """Build a binary adjacency matrix from a slot adjacency edge list.

    num_slots: number of slot nodes.
    edges: iterable of (i, j) slot index pairs that are physical neighbors.
           Treated as undirected.
    Returns numpy array shape (num_slots, num_slots), float32, 0/1.

    TODO (Shivam): supply the real edge list for the target lot layout.
    A grid assumption is fine for a smoke test only and must not be
    presented as a real lot topology.
    """
    if num_slots <= 0:
        raise ValueError("num_slots must be positive")
    adj = np.zeros((num_slots, num_slots), dtype=np.float32)
    for i, j in edges:
        i, j = int(i), int(j)
        if not (0 <= i < num_slots and 0 <= j < num_slots):
            raise ValueError(f"edge ({i}, {j}) out of range for {num_slots} slots")
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    if add_self_loops:
        np.fill_diagonal(adj, 1.0)
    return adj


def normalize_adjacency(adj):
    """Symmetric normalization D^-0.5 A D^-0.5 (standard GCN). Numpy only."""
    adj = np.asarray(adj, dtype=np.float64)
    degree = adj.sum(axis=1)
    if np.any(degree == 0):
        raise ValueError(
            "isolated node with degree 0 - add self-loops or fix the edge list"
        )
    d_inv_sqrt = 1.0 / np.sqrt(degree)
    d_mat = np.diag(d_inv_sqrt)
    return (d_mat @ adj @ d_mat).astype(np.float32)


def grid_edges(rows, cols):
    """Edge list for a rows x cols grid of slots. Smoke tests / layout
    placeholder ONLY - not a claim about any real parking lot."""
    edges = []
    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if c + 1 < cols:
                edges.append((idx, idx + 1))
            if r + 1 < rows:
                edges.append((idx, idx + cols))
    return edges


if HAS_TORCH:

    class SparseGCNLayer(nn.Module):
        """One graph convolution layer over a fixed normalized adjacency.

        TODO: replace dense adjacency multiplication with sparse tensor ops
        (torch.sparse) and event-driven active-node masking. Until that is
        implemented and profiled, do not claim sparsity speedups - this
        layer is a correctness skeleton, not the accelerator design.
        """

        def __init__(self, in_features, out_features):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(in_features, out_features))
            nn.init.xavier_uniform_(self.weight)
            self.bias = nn.Parameter(torch.zeros(out_features))

        def forward(self, x, adj_norm):
            # x: (num_slots, in_features), adj_norm: (num_slots, num_slots)
            support = x @ self.weight
            return adj_norm @ support + self.bias

    class AvailabilityGCN(nn.Module):
        """Two-layer GCN predicting free slots at multiple horizons.

        in_features: per-slot input width (history window + time features).
        horizons_minutes: e.g. (15, 30, 60) - one output head value each,
        interpreted as predicted free-slot contribution per slot, summed
        over slots by the caller. TODO: decide per-slot probability vs
        count regression and document the loss accordingly.
        """

        def __init__(self, in_features, hidden_features=32,
                     horizons_minutes=(15, 30, 60), dropout=0.0):
            super().__init__()
            self.horizons_minutes = tuple(int(h) for h in horizons_minutes)
            self.layer1 = SparseGCNLayer(in_features, hidden_features)
            self.layer2 = SparseGCNLayer(hidden_features, len(self.horizons_minutes))
            self.dropout = float(dropout)

        def forward(self, x, adj_norm):
            h = F.relu(self.layer1(x, adj_norm))
            if self.dropout > 0:
                h = F.dropout(h, p=self.dropout, training=self.training)
            return self.layer2(h, adj_norm)  # (num_slots, num_horizons)

else:

    class SparseGCNLayer:  # placeholder so imports never break
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "torch is not installed - install it (see requirements.txt) "
                "to use the GCN model. Graph helpers in this module work "
                "without torch."
            )

    class AvailabilityGCN:  # placeholder so imports never break
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "torch is not installed - install it (see requirements.txt) "
                "to use the GCN model. Graph helpers in this module work "
                "without torch."
            )
