"""The analytic price: floating-point operations of one GCN training step.

The small graphs (Cora, CiteSeer, PubMed, Coauthor, Amazon, the heterophily
set) are compressed against an ANALYTIC budget, because they sit below the
measured models' validity domain: a step is launch-bound and the memory floor is
0.94 to 0.997. The price is a count, not a fit, so the tests check the count
against the model that actually trains -- the dense products against PyTorch's
own FLOP counter, the sparse products against a record of every call made in the
forward and backward pass.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from hgc import cost
from hgc.graphs import stochastic_block
from hgc.models import GCN
from hgc.propagate import normalised_adjacency


def _measured_step_flops(depth: int, monkeypatch) -> tuple[float, float, int, int]:
    """Dense FLOPs by PyTorch's counter, sparse FLOPs by recording each call."""
    g = stochastic_block(n=60, d=12, seed=1)
    s = normalised_adjacency(g)
    model = GCN(12, 16, 5, depth)
    sparse = []
    real_mm = torch.sparse.mm

    def recording_mm(a, b):
        sparse.append(2 * a._nnz() * b.size(1))
        return real_mm(a, b)

    monkeypatch.setattr(torch.sparse, "mm", recording_mm)
    with FlopCounterMode(display=False) as counter:
        model(s, g.x).sum().backward()
    return float(counter.get_total_flops()), float(sum(sparse)), g.num_nodes, g.num_edges


@pytest.mark.parametrize("depth", [2, 3])
def test_the_dense_count_is_pytorchs_on_the_real_model(depth, monkeypatch) -> None:
    """Forward 2 V a b per layer; backward 2 V a b for the weight and, except in
    the first layer, whose input needs no gradient, 2 V a b for the input."""
    dense, _, n, _ = _measured_step_flops(depth, monkeypatch)
    widths = cost.layer_widths(12, 16, 5, depth)

    expected = sum((4 if i == 0 else 6) * n * a * b for i, (a, b) in enumerate(widths))

    assert dense == expected


@pytest.mark.parametrize("depth", [2, 3])
def test_the_whole_count_is_what_the_model_executes(depth, monkeypatch) -> None:
    """Dense plus every sparse product, forward and backward, nnz = 2|E| + |V|."""
    dense, sparse, n, m = _measured_step_flops(depth, monkeypatch)

    predicted = cost.gcn_training_flops(n, m, d_in=12, hidden=16, n_classes=5,
                                        depth=depth)

    assert predicted == dense + sparse


def test_the_price_is_linear_in_nodes_and_edges_with_no_constant() -> None:
    """The budget solver recovers per-node and per-edge costs by unit
    differences, so the price must be affine; a count has no constant term,
    because elementwise work and the optimiser update are not counted."""
    price = cost.analytic_price_fn(d_in=128, hidden=256, n_classes=7, depth=2)

    assert price(0, 0, 128) == 0.0
    per_node = price(1, 0, 128)
    per_edge = price(0, 1, 128)
    assert price(2708, 5278, 128) == pytest.approx(2708 * per_node + 5278 * per_edge)


def test_the_price_is_in_gigaflops() -> None:
    price = cost.analytic_price_fn(d_in=128, hidden=256, n_classes=7, depth=2)

    assert price(2708, 5278, 128) == pytest.approx(
        cost.gcn_training_flops(2708, 5278, d_in=128, hidden=256, n_classes=7,
                                depth=2) / 1e9)


def test_deleting_every_edge_leaves_the_node_terms() -> None:
    """The analytic floor, the same object as the floors of the measured budgets."""
    price = cost.analytic_price_fn(d_in=1433, hidden=256, n_classes=7, depth=2)
    n, m = 2708, 5278

    floor = price(n, 0, 1433) / price(n, m, 1433)
    dense = 4 * n * 1433 * 256 + 6 * n * 256 * 7
    sparse_at_floor = 4 * n * (256 + 7)
    sparse_full = 4 * (2 * m + n) * (256 + 7)

    assert floor == pytest.approx((dense + sparse_at_floor) / (dense + sparse_full))
    assert 0.97 < floor < 1.0


def test_the_analytic_price_counts_gcn_only() -> None:
    with pytest.raises(ValueError, match="GCN"):
        cost.analytic_price_fn(d_in=128, hidden=256, n_classes=7, depth=2,
                               arch="sage")


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data/flickr/adj_full.npz").exists(),
                    reason="Flickr data not present")
def test_a_dry_run_on_the_analytic_front_reaches_its_budget(tmp_path) -> None:
    """`gnn.py --budget-on analytic` end to end: no calibration file is read,
    both families reach the target, and every row names its budget resource."""
    import json
    import subprocess
    import sys

    journal = tmp_path / "a.jsonl"
    done = subprocess.run(
        [sys.executable, "scripts/gnn.py", "--device", "cpu", "--dataset", "flickr",
         "--budget-on", "analytic", "--budgets", "0.99", "--mixes", "0.0", "1.0",
         "--matchings", "random_matching", "--deletions", "random",
         "--reweights", "none", "--seeds", "0", "--dry-run",
         "--contention-interval", "0", "--memory-calibration", str(tmp_path / "none.json"),
         "--layer-calibration", str(tmp_path / "none.json"),
         "--out", str(tmp_path / "a.json"), "--journal", str(journal)],
        cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]

    rows = [json.loads(line) for line in
            journal.with_suffix(".dryrun.jsonl").read_text().splitlines()]
    assert {r["mix"] for r in rows} == {0.0, 1.0}
    for r in rows:
        assert r["budget_on"] == "analytic"
        assert r["reached"] and abs(r["achieved_ratio"] - 0.99) < 1e-3
    assert 0.97 < rows[0]["floor"] < 0.99
