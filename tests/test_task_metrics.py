"""Task metrics beyond accuracy, and choosing the epoch on a dataset's own metric.

The protocol for the graphs beyond Reddit and ogbn-arxiv fixes what each
records, so that no graph has to be trained twice for a metric: macro-F1 on
every row, ROC-AUC on binary tasks, the epoch selected on the metric the
dataset is reported in (ROC-AUC for questions and tolokers, after Platonov et
al.), and the test-split class probabilities kept for small graphs. Selecting
on accuracy stays the default, so no recorded journal changes meaning.
"""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from hgc import cost  # noqa: E402
from hgc.graphs import stochastic_block  # noqa: E402
from hgc.propagate import degrees, normalised_adjacency  # noqa: E402
from hgc.reduce import edgeless  # noqa: E402


def _binary_logits(score: torch.Tensor) -> torch.Tensor:
    """Two-class logits whose positive-class margin is exactly ``score``."""
    return torch.stack([torch.zeros_like(score), score], 1)


def test_roc_auc_equals_the_mann_whitney_statistic_with_ties() -> None:
    """AUC is U / (n1 n0), ties counting one half; scores on a coarse grid tie often."""
    from gnn import roc_auc

    g = torch.Generator().manual_seed(0)
    n = 400
    y = (torch.rand(n, generator=g) < 0.3).long()
    score = torch.round((torch.rand(n, generator=g) + 0.4 * y) * 10) / 10
    u = mannwhitneyu(score[y == 1].numpy(), score[y == 0].numpy()).statistic
    expected = u / (int((y == 1).sum()) * int((y == 0).sum()))

    got = roc_auc(_binary_logits(score), y, torch.ones(n, dtype=torch.bool))

    assert got == pytest.approx(expected, abs=1e-12)
    assert 0.5 < got < 1.0


def test_roc_auc_ranks_the_margin_not_a_saturated_probability() -> None:
    """Large logits saturate softmax to exactly 1.0 in float32 and invent ties.

    Ranking the logit margin keeps 30 and 40 apart; ranking the probability
    would score these perfectly separated nodes as a coin toss between them.
    """
    from gnn import roc_auc

    y = torch.tensor([0, 1])
    score = torch.tensor([30.0, 40.0])
    assert torch.softmax(_binary_logits(score), 1)[:, 1].unique().numel() == 1
    assert roc_auc(_binary_logits(score), y, torch.ones(2, dtype=torch.bool)) == 1.0


def test_roc_auc_reads_only_the_masked_nodes() -> None:
    from gnn import roc_auc

    y = torch.tensor([0, 1, 0, 1, 1, 0])
    score = torch.tensor([0.1, 0.9, 0.2, 0.8, 0.0, 1.0])     # last two inverted
    mask = torch.tensor([True, True, True, True, False, False])

    assert roc_auc(_binary_logits(score), y, mask) == 1.0
    assert roc_auc(_binary_logits(score), y, torch.ones(6, dtype=torch.bool)) < 1.0


def test_roc_auc_refuses_a_task_that_is_not_binary() -> None:
    from gnn import roc_auc

    with pytest.raises(ValueError, match="binary"):
        roc_auc(torch.zeros(4, 3), torch.tensor([0, 1, 2, 0]),
                torch.ones(4, dtype=torch.bool))


def test_macro_f1_matches_a_hand_computed_value() -> None:
    """Per-class F1 0.5, 0.8 and 2/3, averaged unweighted."""
    from gnn import macro_f1

    y = torch.tensor([0, 0, 1, 1, 2, 2])
    pred = torch.tensor([0, 1, 1, 1, 2, 0])
    logits = torch.nn.functional.one_hot(pred, 3).float()

    got = macro_f1(logits, y, torch.ones(6, dtype=torch.bool))

    assert got == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)


def test_macro_f1_averages_over_classes_seen_in_truth_or_prediction() -> None:
    """A class that neither occurs nor is predicted inside the mask is not a zero.

    The logits carry five classes; only three appear. Averaging over all five
    would report 0.39 for the same predictions, and a split that happens to hold
    no node of a rare class would read as a worse model.
    """
    from gnn import macro_f1

    y = torch.tensor([0, 0, 1, 1, 2, 2])
    pred = torch.tensor([0, 1, 1, 1, 2, 0])
    logits = torch.nn.functional.one_hot(pred, 5).float()

    assert macro_f1(logits, y, torch.ones(6, dtype=torch.bool)) == pytest.approx(
        (0.5 + 0.8 + 2 / 3) / 3)


def test_macro_f1_charges_a_class_that_is_predicted_but_never_true() -> None:
    from gnn import macro_f1

    y = torch.tensor([0, 0, 1, 1])
    pred = torch.tensor([0, 2, 1, 1])                       # class 2 is a false alarm
    logits = torch.nn.functional.one_hot(pred, 3).float()

    # class 0: P 1, R 0.5 -> 2/3; class 1: 1; class 2: 0
    assert macro_f1(logits, y, torch.ones(4, dtype=torch.bool)) == pytest.approx(
        (2 / 3 + 1.0 + 0.0) / 3)


def test_the_selection_score_is_the_named_metric() -> None:
    from gnn import accuracy, roc_auc, selection_score

    y = torch.tensor([0, 1, 0, 1, 1, 0])
    logits = _binary_logits(torch.tensor([0.1, 0.9, 0.6, 0.8, -0.2, 0.3]))
    mask = torch.ones(6, dtype=torch.bool)

    assert selection_score(logits, y, mask, "accuracy") == accuracy(logits, y, mask)
    assert selection_score(logits, y, mask, "roc_auc") == roc_auc(logits, y, mask)
    with pytest.raises(ValueError):
        selection_score(logits, y, mask, "f1")


def test_selecting_on_roc_auc_is_refused_for_a_multiclass_task() -> None:
    from gnn import check_select_on

    assert check_select_on("accuracy", 41) is None
    assert check_select_on("roc_auc", 2) is None
    assert "binary" in check_select_on("roc_auc", 41)


def test_the_selection_metric_is_checked_when_a_journal_is_resumed() -> None:
    """A row that names a different metric is a conflict like any other setting."""
    from gnn import _EXPERIMENT_FIELDS, check_journal_compatible

    assert "select_on" in _EXPERIMENT_FIELDS
    current = {field: None for field in _EXPERIMENT_FIELDS}
    current["select_on"] = "roc_auc"

    conflicts = check_journal_compatible([{"select_on": "accuracy"}], current)

    assert any(c.startswith("select_on") for c in conflicts)


def test_a_pre_field_journal_is_refused_under_a_non_default_selection() -> None:
    """A journal written before the field existed chose its epoch on accuracy.

    It carries no ``select_on``, which the generic check reads as no conflict,
    so resuming it with ``--select-on roc_auc`` would interleave two model
    selection rules with nothing on disk to tell them apart.
    """
    from gnn import check_select_on_resume

    old = [{"seed": 0}]
    assert check_select_on_resume(old, Namespace(select_on="accuracy")) is None
    assert "select_on" in check_select_on_resume(old, Namespace(select_on="roc_auc"))
    new = [{"seed": 0, "select_on": "roc_auc"}]
    assert check_select_on_resume(new, Namespace(select_on="roc_auc")) is None


def _tiny_run(n_classes: int, **kwargs) -> dict:
    """One real CPU training run on a small planted-partition graph."""
    from gnn import build_configuration, train_once

    g = stochastic_block(n=120, d=8, seed=3)
    n = g.num_nodes
    y = torch.arange(n) % n_classes
    masks = {k: torch.zeros(n, dtype=torch.bool) for k in ("train", "valid", "test")}
    masks["train"][:60] = True
    masks["valid"][60:90] = True
    masks["test"][90:] = True
    price = cost.model_cost_fn(cost.M1_PROPOSAL, d_in=g.dim, hidden=16,
                               n_classes=n_classes, depth=2)
    c0 = price(n, g.num_edges, g.dim)
    conf = build_configuration(
        g=g, reduction=edgeless(g), price=price, arch="gcn", d=g.dim, c0=c0,
        floor=price(n, 0, g.dim) / c0, x_dev=g.x, deg_dev=degrees(g), y_dev=y,
        masks_dev=masks, n_classes=n_classes, device=torch.device("cpu"))
    return train_once(
        arch="gcn", depth=2, hidden=16, dropout=0.5, lr=0.01, weight_decay=0.0,
        epochs=20, patience=10, s_coarse=conf["s_c"], x_coarse=conf["xc"],
        soft=conf["soft"], supervised=conf["sup"], assignment=conf["asg"],
        s_full=normalised_adjacency(g), x_full=g.x, y=y, masks=masks,
        n_classes=n_classes, device=torch.device("cpu"), seed=0, **kwargs)


def test_a_binary_run_records_macro_f1_and_roc_auc() -> None:
    r = _tiny_run(2, select_on="roc_auc")

    assert 0.0 <= r["test_macro_f1"] <= 1.0
    assert 0.0 <= r["test_roc_auc"] <= 1.0
    assert 0.0 <= r["valid_roc_auc"] <= 1.0
    assert "test_probs" not in r


def test_a_multiclass_run_records_macro_f1_and_no_roc_auc() -> None:
    r = _tiny_run(4)

    assert 0.0 <= r["test_macro_f1"] <= 1.0
    assert r["test_roc_auc"] is None
    assert r["valid_roc_auc"] is None


def test_a_run_can_hand_back_its_test_probabilities() -> None:
    r = _tiny_run(4, keep_test_probs=True)

    probs = r["test_probs"]
    assert probs.shape == (30, 4)
    assert probs.dtype == torch.float16
    assert torch.allclose(probs.float().sum(1), torch.ones(30), atol=1e-2)


def test_saved_probabilities_are_named_by_the_run_and_never_collide(tmp_path) -> None:
    from gnn import save_test_probs

    row = dict(dataset="tolokers", arch="gcn", depth=2, matching="algebraic_jc",
               budget_ratio=0.9, mix=0.5, seed=0, deletion="resistance",
               reweight="inverse_prob")
    probs = torch.rand(7, 2).half()

    name = save_test_probs(tmp_path, row, probs)
    again = save_test_probs(tmp_path, row, probs)
    other = save_test_probs(tmp_path, {**row, "seed": 1}, probs)

    assert name == again and name != other
    stored = np.load(tmp_path / name)
    assert stored.dtype == np.float16 and stored.shape == (7, 2)
    assert np.array_equal(stored, probs.numpy())
