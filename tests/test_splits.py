"""Datasets that ship several fixed splits: split ``i`` trains with seed ``i``.

The heterophilous graphs come with ten fixed splits, and the literature
averages over them. No operator in the core set reads a label while
compressing, so a cell's compressed graph is built once and only what the split
decides is recomputed per seed: the coarse training targets, the supervised
share and both label ceilings. The tests pin that the extracted computation is
exactly what `build_configuration` records, and that the rows say which split
each run used.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from hgc import cost  # noqa: E402
from hgc.graphs import stochastic_block  # noqa: E402
from hgc.propagate import degrees  # noqa: E402
from hgc.reduce import compress  # noqa: E402


def _masks(n: int, train: slice, valid: slice, test: slice) -> dict[str, torch.Tensor]:
    out = {k: torch.zeros(n, dtype=torch.bool) for k in ("train", "valid", "test")}
    out["train"][train], out["valid"][valid], out["test"][test] = True, True, True
    return out


def _configuration(masks):
    from gnn import build_configuration

    g = stochastic_block(n=120, d=8, seed=3)
    y = torch.arange(120) % 3
    price = cost.analytic_price_fn(d_in=g.dim, hidden=16, n_classes=3, depth=2)
    c0 = price(120, g.num_edges)
    reduction = compress(g, budget_ratio=0.7, mix=1.0, cost_fn=price,
                         generator=torch.Generator().manual_seed(0),
                         matching="random")
    conf = build_configuration(
        g=g, reduction=reduction, price=price, arch="gcn", d=g.dim, c0=c0,
        floor=price(120, 0) / c0, x_dev=g.x, deg_dev=degrees(g), y_dev=y,
        masks_dev=masks, n_classes=3, device=torch.device("cpu"))
    return conf, y


def test_the_per_split_targets_are_what_build_configuration_records() -> None:
    from gnn import split_targets

    masks = _masks(120, slice(0, 60), slice(60, 90), slice(90, 120))
    conf, y = _configuration(masks)

    got = split_targets(conf["asg"], conf["fields"]["n_nodes"], y, masks, 3,
                        torch.device("cpu"))

    assert torch.equal(got["soft"], conf["soft"])
    assert torch.equal(got["sup"], conf["sup"])
    for field in ("ceiling_train", "ceiling_test", "supervised_share"):
        assert got[field] == conf["fields"][field]


def test_a_different_split_moves_only_the_split_dependent_fields() -> None:
    from gnn import split_targets

    first = _masks(120, slice(0, 60), slice(60, 90), slice(90, 120))
    second = _masks(120, slice(60, 120), slice(0, 30), slice(30, 60))
    conf, y = _configuration(first)

    other = split_targets(conf["asg"], conf["fields"]["n_nodes"], y, second, 3,
                          torch.device("cpu"))

    assert other["ceiling_train"] != conf["fields"]["ceiling_train"]
    assert not torch.equal(other["sup"], conf["sup"])


def test_split_i_goes_with_seed_i() -> None:
    from gnn import split_for_seed

    splits = [{"id": i} for i in range(10)]

    assert split_for_seed(splits, 3) == (3, {"id": 3})
    assert split_for_seed(splits, 13) == (3, {"id": 3})
    assert split_for_seed([{"id": 0}], 7) == (0, {"id": 0})


HAVE_TOLOKERS = (ROOT / "data/heterophilous/tolokers.npz").exists()
needs_tolokers = pytest.mark.skipif(not HAVE_TOLOKERS, reason="tolokers data not present")


def _gnn(tmp_path, *extra):
    return subprocess.run(
        [sys.executable, "scripts/gnn.py", "--device", "cpu", "--dataset", "tolokers",
         "--budget-on", "analytic", "--matchings", "random_matching",
         "--deletions", "random", "--reweights", "none", "--contention-interval", "0",
         "--out", str(tmp_path / "t.json"), "--journal", str(tmp_path / "t.jsonl"),
         *extra],
        cwd=ROOT, capture_output=True, text=True, timeout=900)


@needs_tolokers
def test_each_seed_trains_on_its_own_split_of_tolokers(tmp_path) -> None:
    done = _gnn(tmp_path, "--budgets", "0.6", "--mixes", "1.0", "--seeds", "0", "1",
                "--epochs", "3", "--patience", "3", "--select-on", "roc_auc")
    assert done.returncode == 0, done.stderr[-2000:]

    rows = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert [r["split"] for r in rows] == [0, 1]
    assert rows[0]["n_nodes"] == rows[1]["n_nodes"]            # one compressed graph
    assert rows[0]["ceiling_train"] != rows[1]["ceiling_train"]  # two splits
    assert all(r["test_roc_auc"] is not None and r["select_on"] == "roc_auc"
               for r in rows)


@needs_tolokers
def test_label_guided_compression_is_refused_on_a_multi_split_dataset(tmp_path) -> None:
    """Its partition would be built from one split's labels and trained on ten."""
    done = _gnn(tmp_path, "--budgets", "0.6", "--mixes", "1.0", "--seeds", "0",
                "--impurity-weight", "1.0", "--dry-run")

    assert done.returncode == 2
    assert "split" in done.stderr
