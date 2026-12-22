"""The edge-set fingerprint every run row carries.

Two compression draws of one cell agree on every count and, for a mixture, on
every connectivity column, so the redraw gate needs a column that tells two
graphs apart. These pin what it must do: ignore edge order and chunking, see a
single changed edge or weight, and agree with itself across calls.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gnn import edge_fingerprint  # noqa: E402


def _graph(m: int = 5000, n: int = 2000, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    row = torch.randint(0, n - 1, (m,), generator=g)
    col = row + 1 + torch.randint(0, n - 1, (m,), generator=g) % (n - 1 - row).clamp(min=1)
    w = torch.rand(m, generator=g, dtype=torch.float64) * 50
    return torch.stack([row, col]), w.float()


def test_order_and_chunking_do_not_matter() -> None:
    ei, w = _graph()
    perm = torch.randperm(ei.shape[1], generator=torch.Generator().manual_seed(1))
    base = edge_fingerprint(ei, w)
    assert edge_fingerprint(ei[:, perm], w[perm]) == base
    assert edge_fingerprint(ei, w, chunk=97) == base
    assert edge_fingerprint(ei, w) == base


def test_one_changed_edge_or_weight_changes_it() -> None:
    ei, w = _graph()
    base = edge_fingerprint(ei, w)
    moved = ei.clone()
    moved[1, 17] += 1
    assert edge_fingerprint(moved, w) != base
    heavier = w.clone()
    heavier[17] += 0.01
    assert edge_fingerprint(ei, heavier) != base
    assert edge_fingerprint(ei[:, 1:], w[1:]) != base


def test_unit_weights_match_missing_weights() -> None:
    ei, _ = _graph()
    assert edge_fingerprint(ei, None) == edge_fingerprint(ei, torch.ones(ei.shape[1]))


def test_large_node_ids_stay_exact() -> None:
    ei = torch.tensor([[0, 232_964, 4_000_000_000], [5, 232_965, 4_000_000_001]])
    a = edge_fingerprint(ei, None)
    b = edge_fingerprint(ei[:, [2, 0, 1]], None)
    assert a == b
    assert a.startswith("3-")
