"""Synthetic graph generators.

Deliberately structural rather than random: each family isolates one failure
mode the compressor has to be judged against. Real datasets are loaded
separately; these exist so metric screening can use graphs whose ground truth
is known by construction.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .propagate import Graph

__all__ = ["stochastic_block", "ring_of_cliques", "barbell", "lattice", "GENERATORS"]


def _finish(keys: Tensor, n: int, blocks: Tensor, d: int,
            generator: torch.Generator, heterophilic: bool = False) -> Graph:
    """Decode packed edge keys, guarantee no isolated nodes, attach features.

    Fully vectorised: a Python-set implementation is unusable past a few
    hundred thousand edges, and the calibration grid needs millions.
    """
    keys = torch.unique(keys)
    row, col = keys // n, keys % n

    deg = torch.bincount(torch.cat([row, col]), minlength=n)
    lonely = (deg == 0).nonzero().flatten()
    if lonely.numel():
        partner = torch.randint(0, n, (lonely.numel(),), generator=generator)
        clash = partner == lonely
        partner[clash] = (partner[clash] + 1) % n
        lo = torch.minimum(lonely, partner)
        hi = torch.maximum(lonely, partner)
        keys = torch.unique(torch.cat([keys, lo * n + hi]))
        row, col = keys // n, keys % n

    edge_index = torch.stack([row, col]).contiguous()

    n_blocks = int(blocks.max()) + 1
    centres = torch.randn(n_blocks, d, generator=generator)
    idx = (blocks * 2 + 1) % n_blocks if heterophilic else blocks
    x = centres[idx] + 0.42 * torch.randn(n, d, generator=generator)

    return Graph(edge_index, x, n)


def _pack(pairs: list[tuple[int, int]], n: int) -> Tensor:
    """Pack an explicit edge list into ``lo * n + hi`` keys."""
    if not pairs:
        return torch.zeros(0, dtype=torch.int64)
    t = torch.tensor(pairs, dtype=torch.int64)
    lo = torch.minimum(t[:, 0], t[:, 1])
    hi = torch.maximum(t[:, 0], t[:, 1])
    return lo * n + hi


def _sample_pairs(members: Tensor, other: Tensor | None, p: float, n_total: int,
                  generator: torch.Generator) -> Tensor:
    """Sample edges between two vertex groups as packed ``lo * n + hi`` keys.

    A dense Bernoulli mask costs ``O(n^2)`` memory -- 1.6 GB at n = 20000 and
    impossible at the sizes needed to saturate a GPU. This draws the expected
    number of edges and samples endpoints directly, so cost scales with EDGES.
    """
    same = other is None
    a = members
    b = members if same else other
    na, nb = a.numel(), b.numel()
    n_pairs = na * (na - 1) // 2 if same else na * nb
    target = int(round(p * n_pairs))
    if target <= 0:
        return torch.zeros(0, dtype=torch.int64)

    keys = torch.zeros(0, dtype=torch.int64)
    for _ in range(8):
        need = target - keys.numel()
        if need <= 0:
            break
        draw = int(need * 1.4) + 32
        u = a[torch.randint(0, na, (draw,), generator=generator)]
        v = b[torch.randint(0, nb, (draw,), generator=generator)]
        keep = u != v
        u, v = u[keep], v[keep]
        packed = torch.minimum(u, v) * n_total + torch.maximum(u, v)
        keys = torch.unique(torch.cat([keys, packed]))
    return keys[:target]


def stochastic_block(n: int = 300, d: int = 16, n_blocks: int = 4,
                     p_in: float = 0.10, p_out: float = 0.01,
                     seed: int = 0, heterophilic: bool = False) -> Graph:
    """Planted communities. The baseline case."""
    g = torch.Generator().manual_seed(seed)
    blocks = torch.arange(n) * n_blocks // n
    groups = [(blocks == b).nonzero().flatten() for b in range(n_blocks)]

    parts = []
    for a in range(n_blocks):
        parts.append(_sample_pairs(groups[a], None, p_in, n, g))
        for b in range(a + 1, n_blocks):
            parts.append(_sample_pairs(groups[a], groups[b], p_out, n, g))
    return _finish(torch.cat(parts), n, blocks, d, g, heterophilic)


def ring_of_cliques(n: int = 300, d: int = 16, clique: int = 10, seed: int = 0) -> Graph:
    """Dense clusters joined in a cycle by single edges.

    Every joining edge is a bridge, so a redundancy-based sparsifier that gets
    its sign wrong destroys the ring immediately.
    """
    g = torch.Generator().manual_seed(seed)
    n_cl = max(2, n // clique)
    blocks = (torch.arange(n) // clique).clamp(max=n_cl - 1)
    pairs: list[tuple[int, int]] = []
    for c in range(n_cl):
        lo, hi = c * clique, min((c + 1) * clique, n)
        pairs += [(i, j) for i in range(lo, hi) for j in range(i + 1, hi)]
        nxt = ((c + 1) % n_cl) * clique
        if nxt < n and lo < n:
            pairs.append((lo, nxt))
    return _finish(_pack(pairs, n), n, blocks, d, g)


def barbell(n: int = 300, d: int = 16, bridge: int = 6, seed: int = 0) -> Graph:
    """Two dense blobs joined by a thin path. The bottleneck case.

    The path is the entire connection between halves. Any method that deletes
    it fragments the graph, and the propagation error alone may not notice.
    """
    g = torch.Generator().manual_seed(seed)
    half = (n - bridge) // 2
    blocks = torch.zeros(n, dtype=torch.int64)
    blocks[half:half + bridge] = 1
    blocks[half + bridge:] = 2

    parts = [_sample_pairs(torch.arange(lo, hi), None, 0.45, n, g)
             for lo, hi in ((0, half), (half + bridge, n))]
    chain = list(range(half - 1, half + bridge + 1))
    parts.append(_pack(list(zip(chain, chain[1:])), n))
    return _finish(torch.cat(parts), n, blocks, d, g)


def lattice(n: int = 300, d: int = 16, seed: int = 0) -> Graph:
    """A grid: uniform low degree, no redundancy, no community structure."""
    g = torch.Generator().manual_seed(seed)
    w = max(3, int(n**0.5))
    rows = -(-n // w)
    blocks = (torch.arange(n) // w * 4 // max(1, rows)).clamp(max=3)
    pairs: list[tuple[int, int]] = []
    for i in range(n):
        if i % w != w - 1 and i + 1 < n:
            pairs.append((i, i + 1))
        if i + w < n:
            pairs.append((i, i + w))
    return _finish(_pack(pairs, n), n, blocks, d, g)


GENERATORS = {
    "sbm": stochastic_block,
    "heterophilic": lambda **kw: stochastic_block(heterophilic=True, **kw),
    "ring": ring_of_cliques,
    "barbell": barbell,
    "lattice": lattice,
}
