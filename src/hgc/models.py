"""Downstream models.

Deliberately implemented here rather than pulled from a graph-learning library.
The budget is calibrated against one specific operator, ``S = D^-1/2 (A+I)
D^-1/2`` applied transform-first, and a library whose normalisation, self-loop
handling or execution order differs by any amount would leave every matched-cost
claim measuring something other than what was calibrated. These are short enough
that reimplementing removes that risk entirely.

Both models consume a prebuilt sparse operator so that the graph is normalised
once per configuration rather than once per forward pass, and so the operator
used for training is literally the object the cost model was fitted to.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .propagate import Graph, normalised_adjacency

__all__ = ["GCN", "GraphSAGE", "build", "mean_aggregate", "operator",
           "self_looped_adjacency", "spmm"]


def self_looped_adjacency(g: Graph) -> Tensor:
    """``A + I`` as sparse CSR, edge and self-loop weights included: GraphSAGE's operator.

    GraphSAGE averages over a neighbourhood, ``D^-1 (A + I)``, rather than
    applying the symmetric normalisation. That operator is asymmetric, so its
    backward needs its transpose, and building one is a second copy of the
    operator resident through the backward pass -- on ogbn-arxiv it put
    GraphSAGE at 64 bytes of peak memory per edge against GCN's 24. Storing the
    symmetric ``A + I`` instead and dividing by the degree in
    :func:`mean_aggregate` needs no transpose at all. The sparsity pattern is
    that of :func:`normalised_adjacency`, which is what lets one budget cover
    both architectures.
    """
    n = g.num_nodes
    device, dtype = g.x.device, g.x.dtype
    w = (torch.ones(g.num_edges, device=device, dtype=dtype)
         if g.edge_weight is None else g.edge_weight.to(device=device, dtype=dtype))
    row, col = g.edge_index[0].to(device), g.edge_index[1].to(device)
    loop = torch.arange(n, device=device)
    loop_w = (torch.ones(n, device=device, dtype=dtype) if g.self_loop is None
              else g.self_loop.to(device=device, dtype=dtype))

    src = torch.cat([row, col, loop])
    dst = torch.cat([col, row, loop])
    val = torch.cat([w, w, loop_w])

    return torch.sparse_coo_tensor(
        torch.stack([src, dst]), val, (n, n), device=device, dtype=dtype
    ).coalesce().to_sparse_csr()


class _SpMM(torch.autograd.Function):
    """``S @ H`` whose backward reuses ``S`` instead of transposing it.

    The default backward for a sparse-dense product forms ``S^T`` to get the
    gradient with respect to the dense operand. For a CSR operator that means
    materialising a transposed index structure and sorting it: on Reddit's
    coarse graph, 79 million non-zeros, the transient cost is about 5 GB and it
    is what makes full-batch training there impossible on an 8 GB card --
    measured peak 6497 MB against 1594 MB actually resident.

    ``S = D^-1/2 (A+I) D^-1/2`` is symmetric by construction, so ``S^T = S`` and
    the transpose never needs to exist. The mean aggregator is asymmetric and
    has its own function, :class:`_MeanSpMM`, for the same reason.

    The operator carries no gradient, so nothing is lost by keeping it off the
    tape.
    """

    @staticmethod
    def forward(ctx, s, h):                           # noqa: ANN001
        ctx.s = s
        return torch.sparse.mm(s, h)

    @staticmethod
    def backward(ctx, grad):                          # noqa: ANN001
        return None, torch.sparse.mm(ctx.s, grad.contiguous())


def spmm(s: Tensor, h: Tensor) -> Tensor:
    """``S @ H`` for a symmetric sparse ``S``, with a backward that reuses ``S``."""
    return _SpMM.apply(s, h)


class _MeanSpMM(torch.autograd.Function):
    """``D^-1 (A+I) @ H`` from the symmetric ``A + I``, never its transpose.

    With ``P = D^-1 (A+I)`` the gradient needs ``P^T = (A+I) D^-1``, so the
    backward scales the incoming gradient by ``1/deg`` and multiplies by the
    same symmetric operator the forward used.
    """

    @staticmethod
    def forward(ctx, a_hat, inv_deg, h):              # noqa: ANN001
        ctx.a_hat, ctx.inv_deg = a_hat, inv_deg
        return torch.sparse.mm(a_hat, h).mul_(inv_deg.unsqueeze(1))

    @staticmethod
    def backward(ctx, grad):                          # noqa: ANN001
        return None, None, torch.sparse.mm(ctx.a_hat, grad * ctx.inv_deg.unsqueeze(1))


def inverse_degree(a_hat: Tensor) -> Tensor:
    """``1 / deg`` from the row sums of ``A + I``, clamped as the GCN operator is."""
    ones = torch.ones(a_hat.size(0), 1, device=a_hat.device, dtype=a_hat.dtype)
    deg = torch.sparse.mm(a_hat, ones).squeeze(1)
    return deg.clamp_min(torch.finfo(deg.dtype).tiny).reciprocal()


def mean_aggregate(a_hat: Tensor, h: Tensor, inv_deg: Tensor | None = None) -> Tensor:
    """The neighbourhood mean ``D^-1 (A+I) H`` from :func:`self_looped_adjacency`.

    Pass ``inv_deg`` to reuse it across layers.
    """
    return _MeanSpMM.apply(a_hat, inverse_degree(a_hat) if inv_deg is None else inv_deg, h)


def _widths(d_in: int, hidden: int, n_classes: int, depth: int) -> list[tuple[int, int]]:
    """Per-layer ``(d_in, d_out)``. First and last are asymmetric on purpose."""
    if depth < 2:
        raise ValueError("depth must be at least 2")
    return ([(d_in, hidden)]
            + [(hidden, hidden)] * (depth - 2)
            + [(hidden, n_classes)])


class GCN(nn.Module):
    """Transform-first graph convolution: ``H <- S (H W)``.

    The order matters and is not cosmetic. The cost model's edge term carries
    ``d_out`` precisely because the transform runs first, so applying the
    operator before the weight would make the calibrated coefficients wrong for
    every layer whose widths differ.
    """

    def __init__(self, d_in: int, hidden: int, n_classes: int, depth: int = 2,
                 dropout: float = 0.5) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(a, b, bias=True) for a, b in _widths(d_in, hidden, n_classes, depth)
        )
        self.norms = nn.ModuleList(
            nn.LayerNorm(b) for _, b in _widths(d_in, hidden, n_classes, depth)[:-1]
        )
        self.dropout = dropout

    def forward(self, s: Tensor, x: Tensor) -> Tensor:
        h = x
        for i, layer in enumerate(self.layers):
            h = spmm(s, layer(h))                     # transform, then propagate
            if i < len(self.layers) - 1:
                h = torch.relu(self.norms[i](h))
                h = torch.nn.functional.dropout(h, self.dropout, self.training)
        return h


class GraphSAGE(nn.Module):
    """Mean aggregation with a separate root weight.

    Included for architecture transfer: it uses a different operator from the
    one the compression was designed against, so agreement between the two is
    evidence that a compressed graph is reusable rather than tuned to one model.
    """

    def __init__(self, d_in: int, hidden: int, n_classes: int, depth: int = 2,
                 dropout: float = 0.5) -> None:
        super().__init__()
        widths = _widths(d_in, hidden, n_classes, depth)
        self.root = nn.ModuleList(nn.Linear(a, b, bias=True) for a, b in widths)
        self.neigh = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in widths)
        self.norms = nn.ModuleList(nn.LayerNorm(b) for _, b in widths[:-1])
        self.dropout = dropout

    def forward(self, a_hat: Tensor, x: Tensor) -> Tensor:
        # ``a_hat`` is ``A + I`` from :func:`self_looped_adjacency`, not the
        # GCN operator; the degree is read off it once per forward
        inv_deg = inverse_degree(a_hat)
        h = x
        for i, (root, neigh) in enumerate(zip(self.root, self.neigh)):
            h = root(h) + mean_aggregate(a_hat, neigh(h), inv_deg)
            if i < len(self.root) - 1:
                h = torch.relu(self.norms[i](h))
                h = torch.nn.functional.dropout(h, self.dropout, self.training)
        return h


ARCHITECTURES = {"gcn": GCN, "sage": GraphSAGE}


def build(name: str, d_in: int, hidden: int, n_classes: int, depth: int,
          dropout: float = 0.5) -> nn.Module:
    if name not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {name!r}; have {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[name](d_in, hidden, n_classes, depth, dropout)


def operator(name: str, g: Graph) -> Tensor:
    """The sparse operator architecture ``name`` consumes on graph ``g``."""
    if name not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {name!r}; have {sorted(ARCHITECTURES)}")
    return normalised_adjacency(g) if name == "gcn" else self_looped_adjacency(g)
