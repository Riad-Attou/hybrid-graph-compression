"""Downstream node classification under a matched compute budget.

The experiment that decides the thesis's second contribution, in short:

Under the linear propagation proxy pure contraction is optimal everywhere, and
the crossover algebra says that is structural. But the proxy cannot see that
merging is IRREVERSIBLE at the node level -- a merged cluster carries one
prediction for all its members, which caps accuracy before any model is trained.
That ceiling is the only measured quantity favouring a mixture.

Every configuration trains one model and reads it twice:

    deployed     forward on the compressed graph, predictions lifted to original
                 nodes, scored on the original test mask. The ceiling binds.
    accelerant   forward on the ORIGINAL graph with the same weights. No
                 ceiling; compression was only a training speedup.

The gap between them isolates the cost of irreversibility.

    python scripts/gnn.py --device cuda --dry-run     # enumerate and validate
    python scripts/gnn.py --device cuda               # run it
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hgc import contention, cost, env, memory as memory_model, models  # noqa: E402
from hgc.metrics import connectivity  # noqa: E402
from hgc.propagate import Graph, degrees, normalised_adjacency  # noqa: E402
from hgc.reduce import (  # noqa: E402
    DELETION_SCORES, WARD_WEIGHTS, Reduction, certificate_weights, compress,
    contraction_schedule, edgeless,
)
from datasets import DATASETS, feature_width, load, load_splits  # noqa: E402
from phase1 import budget_model  # noqa: E402


# ── coarse task data ────────────────────────────────────────────────────────


def coarse_features(x: torch.Tensor, assignment: torch.Tensor, deg: torch.Tensor,
                    n_c: int) -> torch.Tensor:
    """Degree-weighted mean of member features.

    Not ``P^T X``. Both are degree-aware, but ``P^T X`` scales as
    ``sqrt(D_c)``, which would put a train/test distribution shift between the
    deployed and accelerant readings and confound the exact comparison being
    made. A weighted mean is scale-consistent with the original features and
    reduces to ``x_i`` on singleton clusters.
    """
    mass = torch.zeros(n_c, device=x.device, dtype=x.dtype).index_add_(0, assignment, deg)
    num = torch.zeros(n_c, x.size(1), device=x.device, dtype=x.dtype).index_add_(
        0, assignment, x * deg.unsqueeze(1))
    return num / mass.clamp_min(torch.finfo(x.dtype).tiny).unsqueeze(1)


def coarse_targets(y: torch.Tensor, train_mask: torch.Tensor, assignment: torch.Tensor,
                   n_c: int, n_classes: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft label distribution per supernode, over TRAINING members only.

    Supernodes with no training member are excluded from the loss entirely --
    returned as the second value. Soft targets rather than a majority vote:
    the majority is the accuracy CEILING, not the best available training
    signal, and collapsing to it would confound the ceiling with the method.

    No test or validation label is ever read. A test node inheriting its
    supernode's prediction is the ceiling under measurement, not leakage.
    """
    idx = train_mask.nonzero().flatten()
    counts = torch.zeros(n_c, n_classes, device=y.device, dtype=torch.float32)
    counts.index_put_((assignment[idx], y[idx]),
                      torch.ones(idx.numel(), device=y.device), accumulate=True)
    total = counts.sum(1)
    supervised = total > 0
    return counts / total.clamp_min(1.0).unsqueeze(1), supervised


def accuracy(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    if not bool(mask.any()):
        return float("nan")
    return float((logits[mask].argmax(1) == y[mask]).float().mean())


#: What a run's epoch is chosen on. Validation accuracy is the default, and
#: every journal without a ``select_on`` field used it; ROC-AUC is selected
#: where a dataset is reported in it (questions, tolokers).
SELECT_ON = ("accuracy", "roc_auc")


def roc_auc(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    """Area under the ROC curve of a binary task, ties counting one half.

    The Mann--Whitney form: average ranks of the positive class's score. The
    score is the logit MARGIN, not the softmax probability, because in float32
    the probability saturates to exactly 1.0 for large margins and would tie
    nodes the model separates.
    """
    if logits.size(1) != 2:
        raise ValueError(f"ROC-AUC is defined here for binary tasks only; "
                         f"these logits have {logits.size(1)} classes")
    if not bool(mask.any()):
        return float("nan")
    out = logits[mask]
    score = (out[:, 1] - out[:, 0]).double()
    positive = y[mask] == 1
    n_pos = int(positive.sum())
    n_neg = positive.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(score)
    _, counts = torch.unique_consecutive(score[order], return_counts=True)
    ends = torch.cumsum(counts, 0).double()
    ranks = torch.empty_like(score)
    ranks[order] = torch.repeat_interleave(ends - (counts.double() - 1) / 2, counts)
    u = ranks[positive].sum() - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def macro_f1(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    """Unweighted mean of per-class F1 over the classes seen in the mask.

    A class counts when it occurs in the truth or in the predictions there, as
    in scikit-learn's default, so a split holding no node of a rare class does
    not read as a worse model. ``F1 = 2 TP / (n_predicted + n_true)``.
    """
    if not bool(mask.any()):
        return float("nan")
    pred, true = logits[mask].argmax(1), y[mask]
    k = logits.size(1)
    tp = torch.bincount(true[pred == true], minlength=k).double()
    n_pred = torch.bincount(pred, minlength=k).double()
    n_true = torch.bincount(true, minlength=k).double()
    seen = (n_pred + n_true) > 0
    return float((2 * tp[seen] / (n_pred + n_true)[seen]).mean())


def selection_score(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor,
                    select_on: str) -> float:
    """The validation reading an epoch is kept or discarded on."""
    if select_on == "accuracy":
        return accuracy(logits, y, mask)
    if select_on == "roc_auc":
        return roc_auc(logits, y, mask)
    raise ValueError(f"unknown selection metric {select_on!r}; choose from {SELECT_ON}")


def check_select_on(select_on: str, n_classes: int) -> str | None:
    """Why this dataset cannot select on that metric, or ``None``."""
    if select_on == "roc_auc" and n_classes != 2:
        return (f"--select-on roc_auc needs a binary task; this dataset has "
                f"{n_classes} classes")
    return None


# ── one training run ────────────────────────────────────────────────────────


def train_once(*, arch: str, depth: int, hidden: int, dropout: float, lr: float,
               weight_decay: float, epochs: int, patience: int,
               s_coarse, x_coarse, soft, supervised, assignment,
               s_full, x_full, y, masks, n_classes: int, device, seed: int,
               select_on: str = "accuracy", keep_test_probs: bool = False) -> dict:
    """Train on the compressed graph; report both readings of the same weights.

    The epoch is kept on ``select_on`` over the validation split. Macro-F1 is
    recorded on every run and ROC-AUC on binary tasks, so no dataset has to be
    trained again for a metric; ``keep_test_probs`` also hands
    back the deployed test-split class probabilities, in float16, under
    ``test_probs`` for the caller to store and remove.
    """
    torch.manual_seed(seed)
    model = models.build(arch, x_coarse.size(1), hidden, n_classes, depth,
                         dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val, best_state, best_epoch, since = -1.0, None, 0, 0
    step_times: list[float] = []

    for epoch in range(epochs):
        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(s_coarse, x_coarse)
        loss = -(soft[supervised] * torch.log_softmax(out[supervised], dim=1)).sum(1).mean()
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_times.append((time.perf_counter() - t0) * 1e3)

        model.eval()
        with torch.no_grad():
            val = selection_score(
                model(s_coarse, x_coarse).index_select(0, assignment),
                y, masks["valid"], select_on)
        if val > best_val:
            best_val, best_epoch, since = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    train_peak = (torch.cuda.max_memory_allocated(device) / 1e6
                  if device.type == "cuda" else float("nan"))
    with torch.no_grad():
        # deployed: compressed graph, predictions lifted into the original space
        deployed = model(s_coarse, x_coarse).index_select(0, assignment)
        acc_deployed = accuracy(deployed, y, masks["test"])
        acc_valid = accuracy(deployed, y, masks["valid"])
        f1_deployed = macro_f1(deployed, y, masks["test"])
        binary = n_classes == 2
        auc_deployed = roc_auc(deployed, y, masks["test"]) if binary else None
        auc_valid = roc_auc(deployed, y, masks["valid"]) if binary else None
        test_probs = (torch.softmax(deployed[masks["test"]], 1).half().cpu()
                      if keep_test_probs else None)
        del deployed

        # accelerant: same weights, original graph, no ceiling. The original
        # operator is held in HOST memory during training and moved across only
        # for this one pass -- on Reddit it is 1.4 GB of accelerator that
        # training never touches, and keeping it resident is the difference
        # between fitting and not.
        s_full_dev = s_full.to(device) if s_full.device != device else s_full
        accelerant = model(s_full_dev, x_full)
        acc_accelerant = accuracy(accelerant, y, masks["test"])
        del accelerant
        if s_full_dev is not s_full:
            del s_full_dev
            if device.type == "cuda":
                torch.cuda.empty_cache()
        out = {
            "test_deployed": acc_deployed,
            "test_accelerant": acc_accelerant,
            "valid_deployed": acc_valid,
            "test_macro_f1": f1_deployed,
            "test_roc_auc": auc_deployed,
            "valid_roc_auc": auc_valid,
            "best_epoch": best_epoch,
            "epochs_run": len(step_times),
            # steady state: the first steps include allocator growth and autotuning
            "step_ms": statistics.median(step_times[5:] or step_times),
            "wallclock_to_best_s": sum(step_times[: best_epoch + 1]) / 1e3,
            "peak_mb": (torch.cuda.max_memory_allocated(device) / 1e6
                        if device.type == "cuda" else float("nan")),
            "train_peak_mb": train_peak,
        }
        if keep_test_probs:
            out["test_probs"] = test_probs
    del model, opt, best_state
    return out


def teacher_posterior(arch, depth, hidden, dropout, lr, weight_decay, epochs,
                      patience, s_full, x, y, masks, n_classes, device, seed=0):
    """Per-node label posterior for the steered variant. Never reads a TEST label.

    Training nodes carry their observed label as a one-hot row. Every other node
    carries the calibrated softmax of a teacher fitted on the training split.
    The oracle ceiling computed from test labels is analysis only; an algorithm
    that consulted it would be reading the answer.

    ONE HELD-OUT DEPENDENCE, AND IT MUST BE DISCLOSED. The teacher's loss reads
    training labels only, but its epoch is chosen by validation accuracy on the
    lines below, exactly as every other arm in this study chooses its epoch. So
    the posterior -- and therefore the partition of any run with
    ``--impurity-weight`` above zero -- depends on validation labels through
    model selection. That is ordinary practice and it is not test leakage, but
    it is not "no held-out label" either.

    Consequences, so nobody has to re-derive them:

    *   the TASK-AGNOSTIC arms are unaffected. They never call this function;
        the ward, cost, feature and random matchings read no label of any kind.
    *   the measured effect of steering is unaffected. Steered and unsteered
        arms sit at the same mix and budget, so whatever the teacher cost is
        common to both; the two differ by at most 0.105 budget points of
        measured resource against accuracy gaps of 0.24 to 2.62 points.
    *   what must change is the SENTENCE. "Task-agnostic compression reads no
        labels; the steered variant reads training labels, and validation
        labels only through its teacher's early stopping."

    To remove the dependence rather than disclose it, give the teacher a fixed
    epoch budget or early-stop it on a slice held out of the training split.
    Either changes the teacher, hence the partition, hence every purity number
    already recorded -- so it is a re-run, not an edit, and it is not worth
    doing for a dependence that standard practice accepts.
    """
    torch.manual_seed(seed)
    model = models.build(arch, x.size(1), hidden, n_classes, depth, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, since = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(s_full, x)
        torch.nn.functional.cross_entropy(out[masks["train"]], y[masks["train"]]).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            val = accuracy(model(s_full, x), y, masks["valid"])
        if val > best:
            best, since = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        post = torch.softmax(model(s_full, x), dim=1)
    post[masks["train"]] = 0.0
    post[masks["train"], y[masks["train"]]] = 1.0     # observed labels are certain
    del model, opt, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return post.cpu(), best


# ── crash-resilient journalling ─────────────────────────────────────────────


#: Fields appended to a run key only when they differ from these values, so
#: that keys recorded before the baselines existed stay byte-identical and the
#: earliest journals keep resuming correctly.
_KEY_DEFAULTS = (("deletion", "redundancy"), ("reweight", "none"),
                 ("compression_seed", 0))


def compression_generators(compression_seed: int) -> dict:
    """Seeds of the three random draws that build one compressed graph.

    Every recorded run used compression seed 0: the deletion sample and the
    other draws inside ``compress`` at 0, every contraction schedule (Ward's tie
    order, the random matching, heavy-edge's ties, algebraic distance's test
    vectors) at 1000, and the Ward signal's random projection at 0. Each cell's
    graph is built once and its training seeds vary training only, so a paired
    t statistic measures training randomness on ONE draw. Repeating a cell at
    other compression seeds is how the draw's own variance is measured; seed 0
    reproduces the recorded graphs exactly. Loukas's schedule draws nothing and
    is identical at every seed.
    """
    s = int(compression_seed)
    return {"compress": s, "schedule": 1000 + s, "projection": s}


#: Two primes below 2**31 and per-hash constants for :func:`edge_fingerprint`.
#: Every product stays under 2**62, so the arithmetic is exact int64 on any
#: machine and two hosts agree on a graph's fingerprint bit for bit.
_FP_PRIMES = (2147483629, 2147483587)
_FP_CONSTS = ((1103515245, 12345, 2654435761 % 2147483629),
              (69069, 1013904223, 40503))


def edge_fingerprint(edge_index: torch.Tensor, edge_weight: torch.Tensor | None,
                     chunk: int = 1 << 22) -> str:
    """Order-invariant fingerprint of an edge set and its weights.

    Two draws of one cell (``--compression-seed``) build graphs that agree on
    every count, and a mixture keeps one component in every draw, so no other
    recorded column can tell them apart. This one can: two independent
    polynomial hashes of each ``(row, col)`` pair modulo a prime below 2**31,
    squared and summed over edges, plus the sum of the weights quantised to
    2**-20. Integer arithmetic only, on the host, in chunks, so it is exact,
    independent of edge order and of the device, and bounded in memory on
    Reddit's 57.3 million edges. Diagnostic: nothing in the sweep reads it.
    """
    m = int(edge_index.shape[1])
    sums = [0, 0]
    wsum = 0
    for start in range(0, m, chunk):
        e = edge_index[:, start:start + chunk].to("cpu", torch.int64)
        for i, (p, (a, b, c)) in enumerate(zip(_FP_PRIMES, _FP_CONSTS)):
            h = (a * (e[0] % p) + b * (e[1] % p) + c) % p
            h = (h * h + c) % p
            sums[i] = (sums[i] + int(h.sum())) % p
        if edge_weight is not None:
            w = edge_weight[start:start + chunk].to("cpu", torch.float64)
            wsum += int(torch.round(w * 1048576.0).to(torch.int64).sum())
    if edge_weight is None:
        wsum = m * 1048576
    return f"{m:x}-{sums[0]:08x}{sums[1]:08x}-{wsum:x}"


def run_key(row: dict) -> str:
    """Identity of a single (configuration, seed) run."""
    parts = [str(row[k]) for k in (
        "dataset", "arch", "depth", "matching", "budget_ratio", "mix", "seed")]
    parts += [f"{k}={row[k]}" for k, default in _KEY_DEFAULTS
              if row.get(k, default) != default]
    return "|".join(parts)


def edgeless_identity(*, dataset: str, arch: str, depth: int, seed: int) -> dict:
    """Journal identity of an edgeless run: the one arm that asked for nothing.

    ``budget_ratio`` is ``None`` on purpose. Every other row in a journal names
    a target the solver was asked to hit, and this one names none: the arm is
    constructed below every floor rather than solved for. Writing the floor
    there instead would make it indistinguishable from a budgeted rung that
    happened to land on the floor, and those are different experiments.

    ``matching="edgeless"`` and ``deletion="all"`` keep the key self-describing
    and outside the space any sweep can generate, so a resume can never report
    one as done on the strength of the other.
    """
    return dict(dataset=dataset, arch=arch, depth=depth, matching="edgeless",
                budget_ratio=None, mix=0.0, deletion="all", reweight="none",
                seed=seed)


#: Settings that change what a run MEANS without changing its `run_key`. The
#: key deliberately omits them -- adding them would rewrite every key on disk
#: and orphan 805 recorded runs -- so instead each is stamped on every row and
#: checked on resume. Without that, a runtime-budget row and a memory-budget row
#: at the same budget and seed are indistinguishable both to the resume logic
#: and to any later analysis that merges journals, and `--budget-on memory`
#: resumed against a runtime journal skips runs it never performed.
_EXPERIMENT_FIELDS = ("budget_on", "quotient", "hidden", "dim", "ward_dim",
                      "ward_weights", "size_cap", "loukas_k", "loukas_levels",
                      "epochs", "patience", "lr", "weight_decay", "dropout",
                      "impurity_weight", "runtime_price", "budget_map",
                      "select_on")


def experiment_fields(args, d: int, session: str = "") -> dict:
    return {"session": session, "budget_on": args.budget_on,
            "quotient": args.quotient,
            "hidden": args.hidden, "dim": d, "ward_dim": args.ward_dim,
            "ward_weights": args.ward_weights,
            "size_cap": args.size_cap, "loukas_k": args.loukas_k,
            "loukas_levels": args.loukas_levels,
            "epochs": args.epochs, "patience": args.patience, "lr": args.lr,
            "weight_decay": args.weight_decay, "dropout": args.dropout,
            "impurity_weight": args.impurity_weight,
            "runtime_price": args.runtime_price,
            "budget_map": str(args.budget_map) if args.budget_map else None,
            "select_on": args.select_on}


def check_runtime_price_resume(rows: list[dict], args) -> str | None:
    """Refuse to resume a journal without ``runtime_price`` under the measured price.

    The usual rule in :func:`check_journal_compatible` -- a field absent from a
    row is not a conflict -- is safe for settings that were added without
    changing what a run means. This one is not that. Every journal written
    before the field existed was priced by the forward-layer model, carries no
    ``runtime_price``, and would therefore resume silently under a price that
    puts a DIFFERENT graph at the same budget. The resulting file would
    interleave two definitions of the budget with nothing on disk to tell them
    apart, which is precisely the failure `--force-resume` exists to make
    deliberate rather than accidental.

    Only the runtime budget is affected; the memory price is the same under both.
    """
    if args.budget_on != "runtime" or args.runtime_price != "measured":
        return None
    if not any("runtime_price" not in row for row in rows):
        return None
    return ("runtime_price: this journal predates the field, so its runs were "
            "priced by the forward-layer model; this run uses the measured "
            "step model and the same budget means a different graph")


def check_ward_weights_resume(rows: list[dict], args) -> str | None:
    """Refuse to resume a journal without ``ward_weights`` under the tight bound.

    Same shape as :func:`check_runtime_price_resume` and for the same reason.
    Every journal written before the field existed built its ward signal from the
    looser depth weights and carries no ``ward_weights``, so under the default
    it would resume with a DIFFERENT partition at the same budget, seed and
    matching. The rows would be indistinguishable on disk.

    Only the ``ward`` matching reads the weights; nothing else in a sweep does.
    """
    if "ward" not in args.matchings:
        return None
    if args.ward_weights != "tight":
        return None
    if not any("ward_weights" not in row for row in rows):
        return None
    return ("ward_weights: this journal predates the field, so its ward arms "
            "used the looser depth weights; this run uses the tight ones and "
            "the same budget means a different partition")


def check_select_on_resume(rows: list[dict], args) -> str | None:
    """Refuse to resume a journal without ``select_on`` under another selection.

    Same shape as :func:`check_runtime_price_resume`. Every journal written
    before the field existed kept its epoch on validation accuracy and carries no
    ``select_on``, which the generic check reads as no conflict; resumed under
    ``--select-on roc_auc`` it would interleave two model-selection rules with
    nothing on disk to tell them apart.
    """
    if args.select_on == "accuracy":
        return None
    if not any("select_on" not in row for row in rows):
        return None
    return ("select_on: this journal predates the field, so its runs chose "
            "their epoch on validation accuracy; this run selects on "
            f"{args.select_on}")


def save_test_probs(directory: Path, row: dict, probs: torch.Tensor) -> str:
    """Store one run's test-split class probabilities; return the file name.

    Named by a hash of :func:`run_key`, so two runs never share a file and a
    run repeated after an error overwrites its own. float16 keeps a ten-seed
    ladder on a small graph to megabytes.
    """
    name = hashlib.sha1(run_key(row).encode()).hexdigest()[:16] + ".npy"
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / name, probs.detach().cpu().to(torch.float16).numpy())
    return name


def check_calibration_usable(cal: dict) -> str | None:
    """Why this calibration refused to be a budget, or ``None``.

    ``calibrate.py`` writes ``usable_as_budget``. Absent means usable, on the
    same convention as the environment stamp: every file written before the
    field existed has no such key and must keep working on the machine that
    wrote it.
    """
    if cal.get("usable_as_budget") is False:
        return cal.get("refusal") or "the fit refused itself, with no reason recorded"
    if "usable_as_budget" in cal:
        return None

    # Older files carry no verdict but do carry their readings, so the same
    # test can be applied to them here rather than by editing an artefact.
    cvs = sorted(r["layer_cv"] for r in cal.get("measurements", [])
                 if "layer_cv" in r)
    if not cvs:
        return None
    median_cv = cvs[len(cvs) // 2] if len(cvs) % 2 else (
        cvs[len(cvs) // 2 - 1] + cvs[len(cvs) // 2]) / 2
    if median_cv > 0.10:
        return (f"its median reading has CV {median_cv:.1%}; the fit predates "
                f"the acceptance test and fails it")
    return None


def check_calibration_platform(cal: dict, current: dict) -> str | None:
    """Refuse a budget model fitted on a DIFFERENT accelerator.

    The missing-key path below is already fatal; this is the more dangerous
    case, because the sweep proceeds. Every budget here is a model fitted to one
    GPU -- ``hgc.cost``, ``hgc.memory`` and the step model are all per (machine,
    dataset, architecture, width, depth) -- so the same nominal budget selects a
    different graph on different hardware, and every ``achieved_ratio`` the run
    reports would belong to a machine that did not run it.

    Silent when either side names no device: calibration files written before
    the environment stamp existed carry no environment, and refusing on them
    would stop the machine that produced them.
    """
    return env.mismatch(cal.get("environment"), current)


def check_journal_compatible(rows: list[dict], current: dict) -> list[str]:
    """Settings on which the journal and this invocation disagree.

    Rows written before a field existed simply do not carry it, and that is
    not a conflict -- it is the normal state of the earliest recorded journals.
    Only a recorded value that DIFFERS is reported.
    """
    conflicts = []
    for field in _EXPERIMENT_FIELDS:
        seen = {row[field] for row in rows if field in row}
        wrong = sorted(v for v in seen if v != current[field])
        if wrong:
            conflicts.append(
                f"{field}: journal has {wrong}, this run uses {current[field]!r}")
    return conflicts


def load_journal(path: Path) -> tuple[list[dict], set[str]]:
    """Recover completed runs from a previous attempt.

    One JSON object per line, appended and fsynced as each run finishes, so an
    interrupted sweep loses at most the run that was in flight. A three-hour
    sweep that has to restart from zero because of one out-of-memory error in
    the last configuration is a waste of a GPU-afternoon.
    """
    if not path.exists():
        return [], set()
    rows, done = [], set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue                    # a torn final line from a hard kill
        rows.append(row)
        if not row.get("error"):
            done.add(run_key(row))
    return rows, done


def append_journal(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


# ── one configuration, built once for all its seeds ─────────────────────────


# Cluster-constant ceiling, recorded on BOTH splits because they are
# different quantities with different standing:
#
#   ceiling_test  -- the oracle majority share on the held-out split. A
#     genuine hard bound on what any cluster-constant predictor can score,
#     but it reads test labels, so it is a HINDSIGHT diagnostic. An
#     algorithm consulting it would be reading the answer.
#   ceiling_train -- the same statistic over the training split only. Not a
#     bound on test accuracy, but it is available before any model is
#     trained, so it is the quantity a PROSPECTIVE claim has to be built on.
#
# Both are also the check that a purity setting actually reached the
# scorer: a no-op would otherwise look exactly like a genuine null result.
def _ceiling(asg, y_dev, mask, n_c: int, n_classes: int, device) -> float:
    idx = mask.nonzero().flatten()
    cnt = torch.zeros(n_c, n_classes, device=device)
    cnt.index_put_((asg[idx], y_dev[idx]),
                   torch.ones(idx.numel(), device=device), accumulate=True)
    out = float(cnt.max(1).values.sum()) / idx.numel()
    del cnt, idx
    return out


def split_targets(asg, n_c: int, y_dev, masks_dev, n_classes: int, device) -> dict:
    """Everything about a compressed cell that depends on the SPLIT.

    The coarse training targets and which supernodes carry any, the supervised
    share, and both label ceilings. Nothing else in a cell reads a label, so a
    dataset with several fixed splits builds its compressed graph once and
    calls this once per seed.

    Supernodes with no training member are dropped from the loss entirely.
    How many there are differs between coarseners at the same budget -- an
    uncapped Loukas partition and a hub-concentrating Ward partition put very
    different numbers of training labels together -- so a difference in
    accuracy that is really a difference in how much supervision survived
    would be invisible without ``supervised_share``.
    """
    soft, sup = coarse_targets(y_dev, masks_dev["train"], asg, n_c, n_classes)
    return {"soft": soft, "sup": sup,
            "supervised_share": float(sup.double().mean()),
            "ceiling_test": _ceiling(asg, y_dev, masks_dev["test"], n_c, n_classes, device),
            "ceiling_train": _ceiling(asg, y_dev, masks_dev["train"], n_c, n_classes,
                                      device)}


def split_for_seed(splits: list, seed: int):
    """``(index, masks)`` of the split training seed ``seed`` uses: split ``i``
    with seed ``i`` (wrapping), and the only split for everything else."""
    index = seed % len(splits)
    return index, splits[index]


def build_configuration(*, g: Graph, price, arch: str, d: int, c0: float,
                        floor: float, x_dev, deg_dev, y_dev, masks_dev,
                        n_classes: int, device,
                        budget: float | None = None, mix: float | None = None,
                        matching: str | None = None, deletion: str | None = None,
                        reweight: str = "none", schedule=None,
                        quotient: str = "mass",
                        deletion_options: dict | None = None,
                        reduction: Reduction | None = None,
                        compression_seed: int = 0) -> dict:
    """Compress once, and derive everything the seeds of this cell share.

    ``reduction`` supplies a reduction that was BUILT rather than solved for,
    and is how the edgeless arm reaches this function: it asks for no budget,
    so there is nothing for :func:`compress` to search. Everything after the
    reduction -- the coarse features, the ceilings, the cluster-size
    distribution, the connectivity columns -- is the same work either way, and
    the edgeless row has to carry all of it to sit beside the budgeted ones.

    Lifted out of the sweep loop so that a failure here can be CAUGHT. This is
    the expensive and fragile half of a configuration: the
    effective-resistance conjugate-gradient solve and the Loukas eigensolves
    both run inside ``compress``, both in float64 and both on the accelerator,
    and the resistance solve alone peaks at 3549 MiB on Reddit's 57.3 million
    edges. Inline, any one of those raising took the whole sweep down with it
    -- the seed loop has always been guarded, but nothing above it was, so an
    out-of-memory error while BUILDING a configuration ended a run with hours
    of finished work behind it and hundreds of untouched configurations ahead.
    The journal meant none of the finished work was lost, but the machine then
    sat idle until somebody noticed.

    Returns the device tensors the seed loop trains on together with the
    per-configuration fields that go into every one of its journal rows. The
    caller owns the tensors and must drop them when the cell is done.
    """
    started = time.perf_counter()
    red = reduction if reduction is not None else compress(
        g, budget_ratio=budget, mix=mix, cost_fn=price,
        generator=torch.Generator().manual_seed(
            compression_generators(compression_seed)["compress"]),
        matching=matching, deletion=deletion, reweight=reweight,
        score_device=device, quotient=quotient, schedule=schedule,
        deletion_options=deletion_options)
    compress_seconds = time.perf_counter() - started
    n_c = red.graph.num_nodes
    achieved = price(n_c, red.graph.num_edges, d) / c0
    asg = red.assignment.to(device)
    # The size-cap asymmetry between the study's own arms (capped at |V|/12 by
    # default) and the uncapped Loukas arm is a disclosed methodological
    # difference, and the design note asks for the size DISTRIBUTION beside the
    # accuracy numbers, not just its largest value. The maximum alone already
    # separates the two coarseners by three orders of magnitude, but it cannot
    # say whether that is one runaway supernode or a uniformly coarser
    # partition -- and the answer decides whether the asymmetry is a threat to
    # the comparison or a finding about the operators. All four come off one
    # `bincount` that was being computed anyway.
    sizes = torch.bincount(asg).double()
    cluster_max = int(sizes.max())
    cluster_p99 = float(sizes.quantile(0.99))
    cluster_mean = float(sizes.mean())
    singleton_share = float((sizes == 1).double().mean())
    del sizes
    xc = coarse_features(x_dev, asg, deg_dev, n_c)
    targets = split_targets(asg, n_c, y_dev, masks_dev, n_classes, device)
    soft, sup = targets["soft"], targets["sup"]
    s_c = models.operator(arch, red.graph).to(device)

    # Connectivity, which the baselines chapter cannot be written without.
    # The redundancy-scored deletion sampler fragments ogbn-arxiv into 88 868
    # components at budget 0.60, and the whole reason for reproducing
    # effective-resistance sampling is that it is a STRONG sparsifier that
    # should not do that. Comparing the two on fragmentation is a headline of
    # this experiment and it would otherwise need the entire sweep run again to
    # answer. Label propagation by pointer jumping, so it is whole-tensor rather
    # than one Python step per edge.
    #
    # Run on the ACCELERATOR. Whole-tensor is not the same as fast: on the
    # host, Reddit's 39.5 million surviving edges at budget 0.70 make each
    # scatter pass a second or more and there are several, times thirty
    # configurations. The edge list is 632 MB on the device and freed
    # immediately, and this happens before the seed loop resets the peak
    # memory counters, so it cannot contaminate the memory-budget readings the
    # budget is matched on.
    edges_dev = red.graph.edge_index.to(device)
    conn = connectivity(edges_dev, n_c)
    del edges_dev

    # Diagnostics the compressor produced about its own operations. The
    # reweighting report is what tells a reader whether the degree repair was
    # feasible at all -- `degree_preserving_weights` isolates most of
    # ogbn-arxiv at budget 0.60 -- and the deletion report carries the
    # resistance solve's residual and its Foster ratio. Both were computed and
    # then dropped on the floor before; an ablation ABOUT the repair step that
    # records nothing about how the repair went cannot be written up.
    report = {f"reweight_{k}": v for k, v in (red.reweight or {}).items()}
    report |= {f"deletion_{k}": v for k, v in (red.deletion_report or {}).items()}

    return {
        "s_c": s_c, "xc": xc, "soft": soft, "sup": sup, "asg": asg,
        "fields": dict(
            achieved_ratio=achieved, reached=red.reached, n_nodes=n_c,
            n_edges=red.graph.num_edges, cluster_max=cluster_max,
            cluster_p99=cluster_p99, cluster_mean=cluster_mean,
            singleton_share=singleton_share,
            # The cap this configuration ACTUALLY ran under, which the
            # `size_cap` field cannot say: that field is the flag, and the flag
            # journals `None` whenever the default was taken. `None` then means
            # whatever `default_size_cap` returned on the day -- a different
            # number per dataset, and a number that will change -- so every row
            # written before this field existed is only interpretable by
            # knowing which default was in the tree at the time. It also
            # differs per arm within one sweep: the same `--size-cap` flag
            # leaves the Loukas schedule uncapped at its own default of |V|,
            # deliberately, so one journal can carry two effective caps.
            size_cap_effective=getattr(schedule, "size_cap", None),
            components=int(conn["components"]),
            isolated=int(conn["isolated"]),
            largest_fraction=float(conn["largest_fraction"]),
            edge_fingerprint=edge_fingerprint(red.graph.edge_index,
                                              red.graph.edge_weight),
            supervised_share=targets["supervised_share"],
            compress_seconds=compress_seconds,
            # Enough to reprice this configuration without the cost model in
            # hand: the uncompressed price, the sparsification floor at this
            # arch, depth and budgeted resource, and the graph it started
            # from. The floor in particular is a headline number of the study
            # and is otherwise only ever printed to a log.
            cost_uncompressed=c0, floor=floor,
            n_original=g.num_nodes, m_original=g.num_edges,
            feature_shift=float(xc.std() / x_dev.std()),
            num_contractions=red.num_contractions,
            num_deletions=red.num_deletions,
            ceiling_test=targets["ceiling_test"],
            ceiling_train=targets["ceiling_train"],
            **report),
    }


# ── the sweep ───────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """The sweep's command-line options."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dataset", default="ogbn-arxiv", choices=sorted(DATASETS))
    p.add_argument("--dim", type=int, default=None,
                   help="leading feature columns to keep. Default per dataset "
                        "(datasets.feature_width): at most 128 for Reddit, "
                        "Reddit2, ogbn-arxiv and ogbn-products, the full width "
                        "for every other dataset")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--archs", nargs="+", default=["gcn"])
    p.add_argument("--depths", type=int, nargs="+", default=[2])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.8, 0.7, 0.6])
    p.add_argument("--mixes", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    p.add_argument("--no-edges", action="store_true",
                   help="train on the graph with every edge removed and "
                        "nothing merged, skipping the budget solver entirely. "
                        "No budget can ask for this graph -- it sits below "
                        "every minimum reachable budget -- but it is the lower "
                        "asymptote of the fidelity branch, and the saturating "
                        "candidate for that branch cannot be compared against "
                        "the logarithm until it is measured. Overrides "
                        "--budgets, --mixes, --matchings, --deletions and "
                        "--reweights; the row is journalled with a "
                        "budget_ratio of null.")
    p.add_argument("--matchings", nargs="+", default=["ward", "random"],
                   help="merge orders to sweep, e.g. 'ward', 'random', "
                        "'feature', or 'loukas' -- the reproduced Loukas "
                        "local-variation multilevel baseline (--loukas-k). "
                        "'random_matching' is the contraction-side CONTROL: "
                        "a uniformly random matching per level, so the "
                        "cluster-size profile matches a level-structured arm "
                        "by construction where flat 'random' does not. "
                        "'heavy_edge' and 'algebraic_jc' are the proximity "
                        "matchings of Loukas's library behind Huang et al. "
                        "(KDD 2021); like 'loukas' they are uncapped unless "
                        "--size-cap is passed, and --loukas-levels bounds "
                        "their depth")
    p.add_argument("--size-cap", type=int, default=None,
                   help="max cluster size; default 4, measured on both "
                        "datasets (see hgc.reduce.default_size_cap). The "
                        "untuned |V|/12 costs up to 10.07 points on Reddit and "
                        "1.86 on ogbn-arxiv; a sweep extending a table recorded "
                        "under |V|/12 must pass it explicitly. It "
                        "binds at tight budgets, so it is exposed rather than "
                        "buried, and every row records the cap it ran as "
                        "`size_cap_effective`. Passed through unchanged to the "
                        "Loukas arm too, but Loukas has no size cap of its "
                        "own, so leaving this at its default keeps that arm "
                        "uncapped -- imposing |V|/12 there would make it "
                        "not-Loukas")
    p.add_argument("--deletions", nargs="+", default=["redundancy"],
                   help="edge-deletion strategies to sweep. 'resistance' is "
                        "fixed-size effective-resistance PPSWOR: Spielman-"
                        "Srivastava's keep weight w_e R_eff(e), drawn without "
                        "replacement so the edge count matches the budget "
                        "exactly, which their with-replacement design cannot")
    p.add_argument("--reweights", nargs="+", default=["none"],
                   choices=("none", "degree", "inverse_prob"),
                   help="post-deletion reweighting. 'inverse_prob' is the "
                        "Horvitz-Thompson repair effective-resistance "
                        "sparsification is published with; running it against "
                        "'none' separates the scoring rule from the repair")
    p.add_argument("--loukas-k", type=int, default=40,
                   help="preserved eigenvectors for the Loukas baseline")
    p.add_argument("--loukas-levels", type=int, default=None,
                   help="cap the Loukas multilevel depth. Unbounded by "
                        "default, which is faithful to the published method. "
                        "Measured on Reddit's runtime budget: levels 1-5 buy "
                        "210k of 231k merges in 535s, then the coarse graph "
                        "degenerates to hub-and-spoke (average degree 34 -> "
                        "2.6) and an EDGE-based matching can take one spoke "
                        "per hub per level -- levels 20 through 387 each cost "
                        "a full eigensolve for tens of merges. Capping near 8 "
                        "keeps every productive level. It changes the arm's "
                        "definition, so it is a disclosed choice, never a "
                        "silent default")
    p.add_argument("--resistance-dim", type=int, default=50,
                   help="Johnson-Lindenstrauss width for the effective-"
                        "resistance solve")
    p.add_argument("--resistance-iters", type=int, default=500,
                   help="conjugate-gradient iteration cap for that solve. It "
                        "converged in 147 iterations on ogbn-arxiv and 43 on "
                        "Reddit; raise it if a run journals a "
                        "deletion_foster_ratio away from 1")
    p.add_argument("--resistance-tol", type=float, default=1e-6,
                   help="relative residual the same solve stops at")
    p.add_argument("--exhaustive", action="store_true",
                   help="run every combination of matching, deletion and "
                        "reweight even where the compressor provably ignores "
                        "one of them. Off by default because it retrains "
                        "identical configurations; on, it is how the claim "
                        "that they ARE identical gets tested")
    p.add_argument("--impurity-weight", type=float, default=0.0,
                   help="Lagrange multiplier on the exact ceiling loss of a "
                        "merge. Scaled by the median propagation damage, so 1 "
                        "means a fully cross-label merge costs about as much as "
                        "a typical merge already does in fidelity")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--select-on", default="accuracy", choices=SELECT_ON,
                   help="validation metric the kept epoch is chosen on. "
                        "'accuracy' reproduces every recorded run; 'roc_auc' "
                        "is for binary datasets reported in it (questions, "
                        "tolokers). Changes what a run means, "
                        "so it is stamped on every row and checked on resume")
    p.add_argument("--save-probs", type=Path, default=None,
                   help="directory for each run's deployed test-split class "
                        "probabilities (float16 .npy, named in the row's "
                        "`probs_file`), so a later metric needs no retraining. "
                        "Kept for graphs under 100k nodes")
    p.add_argument("--compression-seed", type=int, default=0,
                   help="seed of the draws that BUILD the compressed graph -- "
                        "the deletion sample, the schedules' random draws and "
                        "the Ward projection (see compression_generators). 0, "
                        "the default, reproduces every recorded run; any other "
                        "value is a different draw of the same cell and gets "
                        "its own journal key, so draws can share a journal. "
                        "The --seeds vary training only.")
    p.add_argument("--quotient", default="mass", choices=("unit", "mass"))
    p.add_argument("--budget-on", default="runtime",
                   choices=("runtime", "memory", "analytic"),
                   help="which resource the budget is matched on. Peak memory "
                        "is a budget parallel to runtime; the minimum reachable "
                        "budget inverts between the two. 'analytic' prices a "
                        "graph by the FLOPs of one GCN training step (hgc.cost."
                        "gcn_training_flops): a hardware-free PROXY for graphs "
                        "below the measured models' validity domain, read from "
                        "no calibration file")
    p.add_argument("--layer-calibration", type=Path,
                   default=Path("results/calibration.json"),
                   help="forward-layer cost model, used when --runtime-price "
                        "is `layer` and to size every dry run. Subject to the "
                        "same platform refusal as the other two")
    p.add_argument("--memory-calibration", type=Path,
                   default=Path("results/memory_calibration.json"),
                   help="coefficients from scripts/calibrate_memory.py")
    p.add_argument("--runtime-price", default="layer",
                   choices=("layer", "measured"),
                   help="which model prices the runtime budget. 'layer' is the "
                        "forward-only microbenchmark fit the earliest runtime "
                        "journals were produced under, kept as the "
                        "default so those journals stay resumable and "
                        "comparable. 'measured' prices the training step "
                        "itself, from scripts/calibrate_runtime.py, and is the "
                        "correct one: the layer fit prices no constant and "
                        "undervalues node removal about twofold (9.23 against "
                        "a measured 19.7 edge removals per node), so the "
                        "contraction arm runs under its target. The "
                        "two are NOT interchangeable within one study -- a "
                        "budget means a different graph under each")
    p.add_argument("--runtime-calibration", type=Path,
                   default=Path("results/runtime_calibration.json"),
                   help="coefficients from scripts/calibrate_runtime.py")
    p.add_argument("--budget-map", type=Path, default=None,
                   help="per-arm map from scripts/budget_map.py: each arm is "
                        "built at the NOMINAL budget whose graph measured the "
                        "target runtime on the timing ladder, and the target "
                        "is what `budget_ratio` records (the nominal goes in "
                        "`budget_nominal`). The measured price is affine in "
                        "(|V|, |E|) and misprices pair-merged graphs by ~5%%, "
                        "so without this the families are not matched on "
                        "measured runtime. Runtime budget and "
                        "measured price only; an arm missing from the map is "
                        "refused before any work starts")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--ward-dim", type=int, default=256)
    p.add_argument("--ward-weights", default="tight", choices=WARD_WEIGHTS,
                   help="depth-weight scheme for the multi-depth certificate. "
                        "'tight' uses the sharpened bound; 'loose' reproduces "
                        "the earliest recorded runs. Changing it changes the "
                        "partition, so a "
                        "journal written under one is not resumable under the "
                        "other")
    p.add_argument("--allow-contended-calibration", action="store_true",
                   help="price this sweep with a calibration that refused "
                        "itself as a budget -- a grid timed on a shared or "
                        "throttled device, or one whose readings are noise")
    p.add_argument("--allow-foreign-calibration", action="store_true",
                   help="price this sweep with a calibration fitted on another "
                        "GPU. Refused by default. It is a deliberate choice "
                        "and not a silly one -- keeping one machine's fitted "
                        "model as the budget DEFINITION and letting a second "
                        "one only train keeps the compressed graphs, and so "
                        "the accuracies, paired across hardware -- but then "
                        "the achieved ratios and peak memories describe the "
                        "machine that was fitted, not the one that ran, and "
                        "must be labelled that way")
    p.add_argument("--contention-interval", type=float, default=2.0,
                   help="seconds between machine-state samples taken during "
                        "each run, or 0 to record nothing. On a shared box "
                        "the arms of one ladder can be timed hours apart "
                        "against different neighbour load, which leaves every "
                        "step time incomparable with no sign in the journal. "
                        "Sampling is CPU-side NVML and never touches the "
                        "accelerator")
    p.add_argument("--dry-run", action="store_true",
                   help="enumerate configurations, build one compression per "
                        "budget and check the budget binds, but train nothing")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--journal", type=Path, default=None,
                   help="append-only record of finished runs; used to resume")
    p.add_argument("--fresh", action="store_true",
                   help="ignore an existing journal instead of resuming from it")
    p.add_argument("--force-resume", action="store_true",
                   help="resume a journal whose recorded settings disagree "
                        "with this invocation. Refused by default: the run key "
                        "cannot include those settings without orphaning every "
                        "journal on disk, so this check is what stands between "
                        "you and a sweep that silently skips runs it never did")
    return p


def main() -> int:
    p = build_parser()
    args = p.parse_args()
    if args.out is None:
        args.out = Path(f"results/gnn_{args.dataset.replace('-', '_')}.json")
    if args.journal is None:
        args.journal = args.out.with_suffix(".jsonl")

    # Reject an unknown strategy HERE. Left to `compress`, the same typo
    # surfaces after the dataset load and the ward signal -- eleven minutes on
    # Reddit -- and only for whichever arm happens to be swept first, so a
    # misspelt second arm can wait out an entire sweep before it raises.
    known_matchings = ("ward", "random", "feature", "cost", "loukas",
                       "random_matching", "heavy_edge", "algebraic_jc")
    for name in args.matchings:
        if name not in known_matchings:
            p.error(f"unknown matching {name!r}; choose from {known_matchings}")
    for name in args.deletions:
        if name not in DELETION_SCORES:
            p.error(f"unknown deletion strategy {name!r}; "
                    f"choose from {tuple(sorted(DELETION_SCORES))}")

    # The budget map: resolved and checked for EVERY cell before any work, so a
    # missing arm or an out-of-range target fails in a second rather than after
    # a Reddit load or an hour of finished configurations.
    budget_map = None
    if args.budget_map is not None:
        import budget_map as bmap
        if args.budget_on != "runtime" or args.runtime_price != "measured":
            p.error("--budget-map is built on the measured runtime price; pass "
                    "--budget-on runtime --runtime-price measured")
        budget_map = json.loads(args.budget_map.read_text())["arms"]
        problems = []
        for arch in args.archs:
            for depth in args.depths:
                for matching in args.matchings:
                    for deletion in args.deletions:
                        for reweight in args.reweights:
                            for mix in args.mixes:
                                if mix <= 0.0 and matching != args.matchings[0]:
                                    continue
                                key = bmap.arm_key(
                                    dataset=args.dataset, arch=arch, depth=depth,
                                    matching=matching, mix=mix, deletion=deletion,
                                    reweight=reweight, size_cap=args.size_cap)
                                if key not in budget_map:
                                    problems.append(f"no map entry for {key}")
                                    continue
                                for b in args.budgets:
                                    if b is None:
                                        continue
                                    try:
                                        bmap.nominal_for(budget_map[key]["points"], b)
                                    except ValueError as exc:
                                        problems.append(f"{key} at {b}: {exc}")
        if problems:
            p.error("budget map cannot serve this sweep:\n  " + "\n  ".join(problems))

    def nominal_budget(arch, depth, matching, mix, deletion, reweight, budget):
        """The budget to BUILD at: the target itself unless a map is given."""
        if budget_map is None or budget is None:
            return budget
        import budget_map as bmap
        key = bmap.arm_key(dataset=args.dataset, arch=arch, depth=depth,
                           matching=matching, mix=mix, deletion=deletion,
                           reweight=reweight, size_cap=args.size_cap)
        return bmap.nominal_for(budget_map[key]["points"], budget)[0]

    if args.no_edges:
        # One configuration, whatever else was asked for. The arm names no
        # budget, so every list the sweep multiplies out collapses to the
        # single sentinel cell that `edgeless_identity` describes -- overridden
        # here rather than guarded at each loop so there is exactly one place
        # where the arm's identity is decided.
        ignored = [f"--{n}" for n, v in (("budgets", args.budgets != p.get_default("budgets")),
                                         ("mixes", args.mixes != p.get_default("mixes")),
                                         ("matchings", args.matchings != p.get_default("matchings")),
                                         ("deletions", args.deletions != p.get_default("deletions")),
                                         ("reweights", args.reweights != p.get_default("reweights")))
                   if v]
        if ignored:
            print(f"  --no-edges ignores {', '.join(ignored)}: the arm deletes "
                  f"every edge and merges nothing, so there is nothing to "
                  f"schedule and no budget to solve")
        # Derived from `edgeless_identity` rather than repeated, so the arm's
        # journal key and the cell the sweep actually runs cannot drift apart.
        spec = edgeless_identity(dataset="", arch="", depth=0, seed=0)
        args.matchings = [spec["matching"]]
        args.budgets = [spec["budget_ratio"]]
        args.mixes = [spec["mix"]]
        args.deletions = [spec["deletion"]]
        args.reweights = [spec["reweight"]]

    #: The arm a provably-inert (deletion, reweight) pair collapses onto.
    first_arm = (args.deletions[0], args.reweights[0])
    deletion_options = {"dim": args.resistance_dim, "iters": args.resistance_iters,
                        "tol": args.resistance_tol}

    #: Where a rehearsal's per-configuration rows go. Never read back as
    #: completed work -- they have no seed and no accuracy -- but they are the
    #: full compression-side record of the sweep, and on the Loukas arm they
    #: cost minutes per configuration to produce.
    dry_journal = args.journal.with_suffix(".dryrun.jsonl")

    device = torch.device(args.device)
    edge_index, n, x_full_raw = load(args.dataset)
    m = int(edge_index.size(1))
    d = feature_width(args.dataset, x_full_raw.size(1), args.dim)
    x = x_full_raw[:, :d].contiguous()
    g = Graph(edge_index, x, n)
    y, splits = load_splits(args.dataset, n)
    masks = splits[0]
    if len(splits) > 1:
        print(f"  {len(splits)} fixed splits: seed i trains on split i; "
              f"the counts below are split 0's")
        if args.impurity_weight > 0:
            print("FATAL: --impurity-weight builds the partition from one "
                  "split's training labels, and this dataset trains each seed on "
                  "a different split. Run it on a single-split dataset.",
                  file=sys.stderr)
            return 2
    n_classes = int(y.max()) + 1
    print(f"{args.dataset}: |V|={n} |E|={m} d={d} classes={n_classes}  "
          f"train/valid/test = {int(masks['train'].sum())}/"
          f"{int(masks['valid'].sum())}/{int(masks['test'].sum())}")
    unselectable = check_select_on(args.select_on, n_classes)
    if unselectable:
        print(f"FATAL: {unselectable}.", file=sys.stderr)
        return 2

    # The layer price sizes every dry run and prices the `layer` branch, so it
    # is checked against the running device like the other two calibrations.
    # Read from a hardcoded path and unchecked, it would silently price the
    # budget on a second machine with whichever file happened to be in
    # `results/`, which is the whole failure the other two refusals exist to
    # prevent.
    if args.budget_on == "analytic":
        # A count reads no calibration, and must not: the layer fit refuses any
        # graph without eight calibration points within 1.7x of its |V|, which
        # is every small graph the analytic budget exists for.
        base, meta = None, {"analytic": "hgc.cost.gcn_training_flops, GFLOP "
                                        "per full-batch training step"}
    else:
        layer_cal = json.loads(args.layer_calibration.read_text())
        unusable = check_calibration_usable(layer_cal)
        if unusable and not args.allow_contended_calibration:
            print(f"FATAL: layer calibration {args.layer_calibration} is not a "
                  f"budget: {unusable}. It sizes every graph this sweep builds. "
                  f"Re-run scripts/calibrate.py on a free device, or pass "
                  f"--allow-contended-calibration to price with it knowingly.",
                  file=sys.stderr)
            return 2
        if unusable:
            print(f"  WARNING: layer calibration is not a budget ({unusable}); "
                  f"the graphs this sweep builds are sized by a fit its own "
                  f"script refused.")
        foreign = check_calibration_platform(layer_cal, env.capture())
        if foreign and not args.allow_foreign_calibration:
            print(f"FATAL: layer calibration {foreign}. It sizes every dry run and "
                  f"prices the `layer` runtime branch, so this one describes a "
                  f"different graph at the same ratio. Refit with "
                  f"scripts/calibrate.py, or pass --allow-foreign-calibration and "
                  f"label the achieved ratios with the machine they describe.",
                  file=sys.stderr)
            return 2
        if foreign:
            print(f"  WARNING: layer calibration {foreign}; the graphs this sweep "
                  f"builds are the fitted machine's, which is the point when the "
                  f"quantity being measured is memory, and is not when it is time")
        base, meta = budget_model(layer_cal, n, 1.7)
    deg = degrees(g)
    y_dev = y.to(device)
    splits_dev = [{k: v.to(device) for k, v in m.items()} for m in splits]
    masks_dev = splits_dev[0]
    x_dev = x.to(device)
    # Moved once. The old inline `deg.to(device)` shipped the degree vector
    # across for every configuration of the sweep.
    deg_dev = deg.to(device)

    rows, done = ([], set()) if args.fresh else load_journal(args.journal)

    # Provenance, per PROCESS rather than per sweep. `--out` carries one
    # `env.capture()` and is rewritten every configuration, so a sweep chunked
    # across several days -- which a 25-to-40-hour one has to be -- ends up
    # claiming the environment of whichever session happened to finish last,
    # and no row says which session produced it. That matters here because the
    # numbers being reported ARE timings and memory readings of one machine.
    # So: one appended line per process start with the full environment and
    # the exact argv, and a `session` stamp on every row pointing at it. The
    # journal itself cannot carry a header -- `load_journal` would try to read
    # it as a run -- so this is a sibling file.
    environment = env.capture()
    session = environment["timestamp_utc"]
    # A fixed reference workload, timed now and again when the sweep ends. The
    # per-run samples say what the driver REPORTED; this says what the machine
    # DELIVERED, and it is the only reading that catches a slowdown the driver
    # never announces. If the two anchors disagree, every step time recorded
    # between them was measured on a moving machine.
    anchor_start = (contention.anchor_ms(device)
                    if device.type == "cuda" and not args.dry_run
                    and args.contention_interval > 0 else None)
    if anchor_start and not anchor_start.get("error"):
        print(f"anchor: {anchor_start['median_ms']:.2f} ms "
              f"({anchor_start['tflops']:.1f} TFLOP/s, cv "
              f"{100 * anchor_start['cv']:.1f}%)")
    append_journal(args.journal.with_suffix(".env.jsonl"),
                   {"session": session, "argv": sys.argv[1:],
                    "environment": environment, "anchor_start": anchor_start})
    experiment = experiment_fields(args, d, session)
    if rows:
        print(f"resuming: {len(done)} runs already recorded in {args.journal}")
        conflicts = check_journal_compatible(rows, experiment)
        for stale in (check_runtime_price_resume(rows, args),
                      check_ward_weights_resume(rows, args),
                      check_select_on_resume(rows, args)):
            if stale:
                conflicts.append(stale)
        if conflicts and not args.force_resume:
            print("\nFATAL: this journal was written under different settings, "
                  "so resuming it would mix incomparable runs and skip runs "
                  "that were never performed:", file=sys.stderr)
            for line in conflicts:
                print(f"  {line}", file=sys.stderr)
            print("\nUse a different --journal, or --fresh to ignore it, or "
                  "--force-resume if the difference is genuinely harmless.",
                  file=sys.stderr)
            return 2

    def snapshot() -> None:
        """Rewrite the summary from the journal, so figures can be made at any
        point during the sweep rather than only at the end."""
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(
            {"environment": env.capture(), "dataset": args.dataset, "nodes": n,
             "edges": m, "dim": d, "hidden": args.hidden, "classes": n_classes,
             "budget_model": meta, "quotient": args.quotient,
             "budget_on": args.budget_on,
             "hyperparameters": {"lr": args.lr, "weight_decay": args.weight_decay,
                                 "dropout": args.dropout, "epochs": args.epochs,
                                 "patience": args.patience},
             "complete": len([r for r in rows if not r.get("error")]),
             "failed": len([r for r in rows if r.get("error")]),
             "rows": rows}, indent=2))

    skipped = []
    for arch in args.archs:
        for depth in args.depths:
            if args.budget_on == "analytic":
                try:
                    price = cost.analytic_price_fn(d_in=d, hidden=args.hidden,
                                                   n_classes=n_classes,
                                                   depth=depth, arch=arch)
                except ValueError as exc:
                    print(f"FATAL: {exc}.", file=sys.stderr)
                    return 2
                unit = "GFLOP"
            elif args.budget_on == "memory":
                # Peak memory is a budget beside runtime. The price is
                # affine in (n_nodes, n_edges) exactly as the runtime price is,
                # so the closed-loop solver and the merge score bisect against
                # it unchanged. Coefficients are per (dataset, arch, width,
                # depth); a pooled fit has residuals structured by architecture.
                key = f"{args.dataset} {arch} hidden{args.hidden} depth{depth}"
                cal = json.loads(Path(args.memory_calibration).read_text())
                if key not in cal["datasets"]:
                    print(f"FATAL: no memory calibration for {key!r}. "
                          f"Have: {sorted(cal['datasets'])}. "
                          f"Run scripts/calibrate_memory.py first.", file=sys.stderr)
                    return 2
                foreign = check_calibration_platform(cal, environment)
                if foreign and not args.allow_foreign_calibration:
                    print(f"FATAL: memory calibration {foreign}. The budget is "
                          f"a model of one machine, so this one prices a "
                          f"different graph at the same ratio. Refit with "
                          f"scripts/calibrate_memory.py, or pass "
                          f"--allow-foreign-calibration and label the achieved "
                          f"ratios with the machine they describe.",
                          file=sys.stderr)
                    return 2
                if foreign:
                    print(f"  WARNING: memory calibration {foreign}; achieved "
                          f"ratios and peak memories describe the fitted "
                          f"machine, not this one")
                co = cal["datasets"][key]["coefficients"]
                mem_model = memory_model.MemoryModel(
                    per_node=co["per_node_mb"], per_edge=co["per_edge_mb"],
                    const=co["const_mb"])
                price = memory_model.model_memory_fn(mem_model)
                unit = "MB"
            elif args.runtime_price == "measured":
                # The layer price below is fitted to a FORWARD-ONLY
                # microbenchmark and prices no constant, so it undervalues node
                # removal relative to edge removal -- 9.23 against a measured
                # 19.7 on ogbn-arxiv GCN depth 2. Contraction removes nodes and
                # deletion removes edges, so that error is systematic: the
                # contraction arm overshoots its saving and runs under its
                # target at nominally equal budget. This branch prices the
                # quantity actually reported instead. See `hgc.cost` and
                # `scripts/calibrate_runtime.py`.
                key = f"{args.dataset} {arch} hidden{args.hidden} depth{depth}"
                cal = json.loads(Path(args.runtime_calibration).read_text())
                if key not in cal["datasets"]:
                    print(f"FATAL: no runtime calibration for {key!r}. "
                          f"Have: {sorted(cal['datasets'])}. "
                          f"Run scripts/calibrate_runtime.py first.",
                          file=sys.stderr)
                    return 2
                foreign = check_calibration_platform(cal, environment)
                if foreign and not args.allow_foreign_calibration:
                    print(f"FATAL: runtime calibration {foreign}. Absolute step "
                          f"times are not comparable across sessions on the "
                          f"RTX 4060 Laptop GPU, let alone across GPUs. Refit with "
                          f"scripts/calibrate_runtime.py, or pass "
                          f"--allow-foreign-calibration and label the achieved "
                          f"ratios with the machine they describe.",
                          file=sys.stderr)
                    return 2
                if foreign:
                    print(f"  WARNING: runtime calibration {foreign}; achieved "
                          f"ratios describe the fitted machine, not this one")
                entry = cal["datasets"][key]
                co = entry["coefficients"]
                price = cost.step_time_fn(cost.StepTimeModel(
                    per_node=co["per_node"], per_edge=co["per_edge"],
                    const=co["const"]))
                unit = "ms"
                print(f"  runtime price: measured step model from "
                      f"{entry['source']} "
                      f"(median {100 * entry['median_ape']:.2f}%)")
                if entry.get("weakly_identified"):
                    print("  WARNING: that fit could not separate the per-node "
                          "and per-edge terms; its predictions are usable but "
                          "the split between families it implies is not.")
            else:
                price = cost.model_cost_fn(base, d_in=d, hidden=args.hidden,
                                           n_classes=n_classes, depth=depth)
                unit = "ms"
            c0 = price(n, m, d)
            floor = price(n, 0, d) / c0
            print(f"\n{arch} depth {depth}: whole-model {args.budget_on} "
                  f"{c0:.2f} {unit}, sparsification floor {floor:.3f}")

            # built once, kept on the HOST; moved to the accelerator only for
            # the accelerant evaluation at the end of each run
            s_full = models.operator(arch, g)

            posterior = None
            if args.impurity_weight > 0:
                s_dev = s_full.to(device)
                posterior, tacc = teacher_posterior(
                    arch, depth, args.hidden, args.dropout, args.lr,
                    args.weight_decay, args.epochs, args.patience, s_dev,
                    x_dev, y_dev, masks_dev, n_classes, device)
                del s_dev
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  teacher for purity: validation {tacc:.4f} "
                      f"(training labels one-hot, held-out labels never read)")

            ward_signal = None
            if "ward" in args.matchings:
                ward_signal = _ward_signal(
                    g, device, depth=8, dim=args.ward_dim,
                    weights=args.ward_weights,
                    seed=compression_generators(args.compression_seed)["projection"])


            schedule_seed = compression_generators(args.compression_seed)["schedule"]
            for matching in args.matchings:
                # The schedule depends on no budget-related argument, and
                # ContractionSchedule's own docstring says one schedule is
                # meant to be reused across every budget and mix of a seed.
                # Building it per budget wasted a matching pass each time; with
                # the Loukas baseline it would repeat every eigensolve.
                # Guarded for the same reason the configuration build below is:
                # scoring a matching runs `_common_neighbours` over 57.3 million
                # edges on the accelerator. If one matching cannot be built,
                # every OTHER matching in this sweep still can, and losing all
                # of them to the first failure is the worst available outcome.
                try:
                    if matching == "edgeless":
                        # Nothing is merged, so there is no order to build and
                        # no signal to score it with.
                        schedule = None
                    elif matching == "loukas":
                        from hgc.baselines import LoukasSchedule

                        # No `size_cap` default is imposed here: Loukas's published
                        # method caps nothing, and silently handing it the study's
                        # own |V|/12 default would make the reproduction not-Loukas.
                        # `args.size_cap` still reaches it for a deliberate ablation.
                        schedule = LoukasSchedule(
                            g, k=args.loukas_k, quotient=args.quotient,
                            size_cap=args.size_cap, levels=args.loukas_levels,
                            device=device, verbose=True)
                        print(f"  loukas: preserved subspace k={args.loukas_k}, "
                              "cluster size uncapped by default, depth "
                              + (f"capped at {args.loukas_levels} levels"
                                 if args.loukas_levels else "unbounded"))
                    elif matching == "random_matching":
                        from hgc.baselines import RandomMatchingSchedule

                        # The control for the merge CRITERION, so it must
                        # differ from the arm it controls in the criterion
                        # alone: same level structure, same cap, same quotient,
                        # only the ordering within a level replaced by a
                        # uniform draw. `--size-cap` therefore DOES reach it,
                        # unlike the Loukas arm, whose published method caps
                        # nothing.
                        #
                        # Seeded at 1000 like the other schedules, so one draw
                        # is compared against ten training seeds. The spread it
                        # reports is therefore training-seed spread and not
                        # draw spread; measuring the latter needs the sweep run
                        # at several schedules, which --compression-seed does
                        # (compression_generators).
                        schedule = RandomMatchingSchedule(
                            g, generator=torch.Generator().manual_seed(schedule_seed),
                            size_cap=args.size_cap, quotient=args.quotient,
                            levels=args.loukas_levels)
                        print("  random_matching: uniform matching per level, "
                              "the contraction-side control, depth "
                              + (f"capped at {args.loukas_levels} levels"
                                 if args.loukas_levels else "unbounded"))
                    elif matching in ("heavy_edge", "algebraic_jc"):
                        from hgc.baselines import (AlgebraicJCSchedule,
                                                   HeavyEdgeSchedule)

                        # External baselines like the Loukas arm, so the same
                        # rule on the cap: the published methods cap nothing,
                        # and `--size-cap` reaches them only when passed.
                        # Seeded at 1000 like every other schedule; the seed
                        # breaks heavy-edge's ties (its whole first level on an
                        # unweighted graph) and draws algebraic distance's test
                        # vectors.
                        options = dict(
                            generator=torch.Generator().manual_seed(schedule_seed),
                            size_cap=args.size_cap, quotient=args.quotient,
                            levels=args.loukas_levels)
                        schedule = (HeavyEdgeSchedule(g, **options)
                                    if matching == "heavy_edge" else
                                    AlgebraicJCSchedule(g, device=device, **options))
                        print(f"  {matching}: proximity matching per level, "
                              "cluster size uncapped by default, depth "
                              + (f"capped at {args.loukas_levels} levels"
                                 if args.loukas_levels else "unbounded"))
                    else:
                        schedule = contraction_schedule(
                            g, generator=torch.Generator().manual_seed(schedule_seed),
                            matching=matching, cost_fn=price, score_device=device,
                            quotient=args.quotient, signal=ward_signal,
                            size_cap=args.size_cap, posterior=posterior,
                            impurity_weight=args.impurity_weight)
                    schedule_error = None
                except Exception as exc:                        # noqa: BLE001
                    schedule_error = repr(exc)
                if schedule_error is not None:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    print(f"  {matching}: SCHEDULE FAILED, skipping this "
                          f"matching entirely: {schedule_error[:110]}", flush=True)
                    continue
                for budget in args.budgets:
                    # `None` is the edgeless arm, which asked for no budget and
                    # so cannot be below one. It lands ON the floor by
                    # construction -- the floor is `price(n, 0, d) / c0`.
                    if budget is not None and budget < floor:
                        # Only the PURE DELETION arm is ineligible here; every
                        # mix above zero can still reach the target. Dropping
                        # the whole budget would discard exactly the tightest
                        # configurations, which is where the families are
                        # hardest to separate. Run them all and let `reached`
                        # mark what to exclude from the analysis.
                        skipped.append((arch, depth, matching, budget))
                        print(f"  budget {budget} is below the floor {floor:.3f}; "
                              "pure deletion cannot reach it and will be flagged")
                    for deletion in args.deletions:
                        for reweight in args.reweights:
                            for mix in args.mixes:
                                # At mix 0 the whole saving comes from deletion,
                                # `compress` short-circuits the merge search
                                # without probing the schedule, and the matching
                                # is therefore never consulted. Sweeping it
                                # anyway retrains an identical configuration once
                                # per matching -- a third of the Reddit memory
                                # sweep. This is provable from `compress`, not an
                                # observation about one dataset, but --exhaustive
                                # runs it both ways so the claim stays testable.
                                shown = "none" if budget is None else f"{budget:.4g}"
                                if mix <= 0.0 and not args.exhaustive \
                                        and matching != args.matchings[0]:
                                    print(f"  {matching:>7} b={shown} mix=0.00 "
                                          f"del={deletion} rw={reweight}  [skipped: "
                                          f"pure deletion, identical to "
                                          f"matching={args.matchings[0]}]", flush=True)
                                    continue

                                nominal = nominal_budget(arch, depth, matching, mix,
                                                         deletion, reweight, budget)
                                head = (f"  {matching:>8} b={shown} mix={mix:.2f} "
                                        f"del={deletion} rw={reweight}"
                                        + (f" nom={nominal:.4f}"
                                           if nominal != budget else ""))
                                conf, err, tb = None, None, None
                                try:
                                    conf = build_configuration(
                                        g=g,
                                        reduction=(edgeless(g)
                                                   if matching == "edgeless" else None),
                                        budget=nominal, mix=mix, matching=matching,
                                        deletion=deletion, reweight=reweight,
                                        schedule=schedule, price=price,
                                        quotient=args.quotient,
                                        deletion_options=deletion_options, arch=arch,
                                        d=d, c0=c0, floor=floor,
                                        x_dev=x_dev, deg_dev=deg_dev,
                                        y_dev=y_dev, masks_dev=masks_dev,
                                        n_classes=n_classes, device=device,
                                        compression_seed=args.compression_seed)
                                except torch.OutOfMemoryError:
                                    err, tb = "out_of_memory_building_configuration", None
                                except Exception as exc:                # noqa: BLE001
                                    err, tb = repr(exc), traceback.format_exc()

                                if err is not None:
                                    # Emptying the cache INSIDE the handler above
                                    # would free almost nothing: the live exception
                                    # still references the failed frame and every
                                    # tensor in it. Do it here, where that frame is
                                    # gone, so the next configuration starts clean.
                                    if device.type == "cuda":
                                        torch.cuda.empty_cache()
                                    print(head + f"  BUILD FAILED: {err[:110]}",
                                          flush=True)
                                    if not args.dry_run:
                                        # One row per seed, so a failed cell is
                                        # visible in the journal at the same
                                        # granularity as a successful one, is
                                        # counted by `failed`, and is retried by a
                                        # later resume rather than silently absent.
                                        for seed in args.seeds:
                                            ident = dict(
                                                dataset=args.dataset, arch=arch,
                                                depth=depth, matching=matching,
                                                budget_ratio=budget, mix=mix,
                                                deletion=deletion, reweight=reweight,
                                                seed=seed,
                                                compression_seed=args.compression_seed)
                                            if run_key(ident) in done:
                                                continue
                                            r = dict(ident, error=err,
                                                     **experiment)
                                            if tb:
                                                r["traceback"] = tb
                                            append_journal(args.journal, r)
                                            rows.append(r)
                                        snapshot()
                                    continue

                                try:
                                    fields = conf["fields"]
                                    # The budget this graph was BUILT at, beside
                                    # the target `budget_ratio` records. Equal
                                    # without a map; with one, the gap is the
                                    # arm's correction and `achieved_ratio` is
                                    # the price's reading of the nominal.
                                    fields["budget_nominal"] = nominal
                                    # Nothing was deleted, so `sparsify` returned
                                    # before consulting the strategy and the repair
                                    # step never ran: this cell is identical to the
                                    # first (deletion, reweight) pair, whatever they
                                    # are. Unlike the mix-0 skip above this cannot
                                    # be known in advance -- at mix 1 the merge
                                    # search usually but NOT always lands exactly on
                                    # the target, and where it undershoots the
                                    # residual really is closed by deletion (878 and
                                    # 3082 edges on the recorded Reddit memory
                                    # ladder). So it is detected, not assumed.
                                    if (fields["num_deletions"] == 0
                                            and not args.exhaustive
                                            and (deletion, reweight) != first_arm):
                                        print(head + "  [skipped: no deletion "
                                              "happened, identical to del="
                                              f"{first_arm[0]} rw={first_arm[1]}]",
                                              flush=True)
                                        continue

                                    # A subspace that failed to converge produces merge
                                    # costs that look entirely reasonable, so the residual
                                    # has to reach the journal rather than being printed
                                    # and lost. Copied now rather than referenced: the
                                    # schedule is shared across the whole matching sweep,
                                    # so `schedule.level_residuals` keeps growing after
                                    # this row is written, and a live reference would make
                                    # every already-journalled row report levels it never
                                    # used. What is captured is cumulative up to the
                                    # deepest level this matching has needed SO FAR in the
                                    # sweep, which can include levels a looser-budget row
                                    # visited after a tighter one already forced them.
                                    if matching == "loukas":
                                        fields["loukas_level_residuals"] = list(
                                            schedule.level_residuals)
                                        fields["loukas_level_seconds"] = list(
                                            schedule.level_seconds)
                                        fields["loukas_level_sizes"] = [
                                            list(s) for s in schedule.level_sizes]
                                    # The proximity schedules' own settings are
                                    # constructor defaults with no CLI flag, so a
                                    # row would otherwise not say what ran. Depth
                                    # is cumulative in the same sense as above.
                                    if matching in ("heavy_edge", "algebraic_jc",
                                                    "random_matching"):
                                        fields["levels_built"] = schedule.levels_built
                                    if matching == "algebraic_jc":
                                        fields["jc_vectors"] = schedule.vectors
                                        fields["jc_iterations"] = schedule.iterations
                                        fields["jc_floor"] = schedule.floor
                                    head += (
                                        f" |V|={fields['n_nodes']} "
                                        f"|E|={fields['n_edges']} "
                                        f"cmax={fields['cluster_max']} "
                                        f"cost={fields['achieved_ratio']:.3f} "
                                        f"ceil={fields['ceiling_test']:.4f} "
                                        f"ceilTr={fields['ceiling_train']:.4f}"
                                        + ("" if fields["reached"] else " UNREACHED"))
                                    if "deletion_foster_ratio" in fields:
                                        head += (" foster="
                                                 f"{fields['deletion_foster_ratio']:.4f}")
                                    if args.dry_run:
                                        # Journal the rehearsal too. A dry run
                                        # builds every compression in the sweep
                                        # and computes every per-configuration
                                        # diagnostic in it -- ceilings, cluster
                                        # sizes, connectivity, Foster ratios,
                                        # and on the Loukas arm an eigensolve
                                        # per level that can run for minutes --
                                        # and then printed the lot to stdout and
                                        # dropped it. Rehearsing a sweep is
                                        # expensive enough that throwing the
                                        # result away means paying twice.
                                        # A SEPARATE file: these rows carry no
                                        # seed, so they must never be mistaken
                                        # for completed runs by `load_journal`.
                                        append_journal(
                                            dry_journal,
                                            dict(dataset=args.dataset, arch=arch,
                                                 depth=depth, matching=matching,
                                                 budget_ratio=budget, mix=mix,
                                                 deletion=deletion,
                                                 reweight=reweight,
                                                 compression_seed=args.compression_seed,
                                                 dry_run=True,
                                                 **experiment, **fields))
                                        print(head + "  [dry run]", flush=True)
                                        continue

                                    fresh_rows = []
                                    for seed in args.seeds:
                                        ident = dict(dataset=args.dataset, arch=arch,
                                                     depth=depth, matching=matching,
                                                     budget_ratio=budget, mix=mix,
                                                     deletion=deletion, reweight=reweight,
                                                     seed=seed,
                                                     compression_seed=args.compression_seed)
                                        if run_key(ident) in done:
                                            continue
                                        # The split this seed trains on. Only
                                        # what reads a label is recomputed; the
                                        # compressed graph is the cell's.
                                        split_index, split_masks = split_for_seed(
                                            splits_dev, seed)
                                        if len(splits_dev) > 1:
                                            targets = split_targets(
                                                conf["asg"], fields["n_nodes"], y_dev,
                                                split_masks, n_classes, device)
                                            soft, sup = targets["soft"], targets["sup"]
                                            seed_fields = {**fields, **{
                                                k: targets[k] for k in (
                                                    "supervised_share", "ceiling_test",
                                                    "ceiling_train")}}
                                        else:
                                            soft, sup = conf["soft"], conf["sup"]
                                            seed_fields = fields
                                        if device.type == "cuda":
                                            torch.cuda.reset_peak_memory_stats(device)
                                        oom = False
                                        # What the machine was doing while this
                                        # run was timed. Accuracy and peak
                                        # memory do not care; `step_ms` does,
                                        # and a ladder whose arms were measured
                                        # under different neighbour load is not
                                        # a matched comparison however careful
                                        # the budget solver was.
                                        watcher = contention.Watcher(
                                            device, interval_s=args.contention_interval,
                                            enabled=(args.contention_interval > 0
                                                     and device.type == "cuda"))
                                        watcher.start()
                                        try:
                                            r = train_once(
                                                arch=arch, depth=depth, hidden=args.hidden,
                                                dropout=args.dropout, lr=args.lr,
                                                weight_decay=args.weight_decay,
                                                epochs=args.epochs, patience=args.patience,
                                                s_coarse=conf["s_c"], x_coarse=conf["xc"],
                                                soft=soft, supervised=sup,
                                                assignment=conf["asg"],
                                                s_full=s_full, x_full=x_dev, y=y_dev,
                                                masks=split_masks, n_classes=n_classes,
                                                device=device, seed=seed,
                                                select_on=args.select_on,
                                                keep_test_probs=args.save_probs is not None)
                                        except torch.OutOfMemoryError:
                                            # Record and carry on. One configuration running
                                            # out of memory must not cost the whole sweep.
                                            r, oom = {"error": "out_of_memory"}, True
                                        except Exception as exc:                # noqa: BLE001
                                            r = {"error": repr(exc),
                                                 "traceback": traceback.format_exc()}
                                        if oom and device.type == "cuda":
                                            # Outside the handler, for the reason
                                            # given above: inside it, the failed
                                            # train_once frame is still live and
                                            # holds the model, the optimiser and the
                                            # saved state, so the next seed inherits
                                            # the same exhausted allocator and fails
                                            # too. A whole configuration has been
                                            # lost this way before.
                                            torch.cuda.empty_cache()
                                        watcher.stop()
                                        r["contention"] = watcher.report
                                        r.update(ident, **experiment, **seed_fields,
                                                 split=split_index)
                                        if "test_probs" in r:
                                            r["probs_file"] = save_test_probs(
                                                args.save_probs, r, r.pop("test_probs"))
                                        append_journal(args.journal, r)
                                        rows.append(r)
                                        fresh_rows.append(r)
                                        if not r.get("error"):
                                            done.add(run_key(r))
                                    snapshot()

                                    ok = [x for x in fresh_rows if not x.get("error")]
                                    if not ok:
                                        print(head + ("  [already done]" if not fresh_rows
                                                      else "  ALL SEEDS FAILED"), flush=True)
                                    else:
                                        acc = [x["test_deployed"] for x in ok]
                                        gap = [x["test_accelerant"] - x["test_deployed"] for x in ok]
                                        bad = len(fresh_rows) - len(ok)
                                        print(head + f"  deployed={statistics.mean(acc):.4f}"
                                              f"+-{statistics.pstdev(acc):.4f}  "
                                              f"gap={statistics.mean(gap):+.4f}"
                                              f"  step={statistics.median([x['step_ms'] for x in ok]):.1f}ms"
                                              + (f"  ({bad} failed)" if bad else ""), flush=True)
                                finally:
                                    # Every exit from this cell frees its device
                                    # tensors, including the two `continue`s above.
                                    # `s_c` alone is 1.4 GB on an uncompressed
                                    # Reddit operator, and leaking one cell's worth
                                    # into the next is an out-of-memory error
                                    # attributed to the wrong configuration.
                                    conf.clear()
                                    if device.type == "cuda":
                                        torch.cuda.empty_cache()
            del s_full
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.dry_run:
        print(f"\ndry run: {len(args.seeds)} seeds x the configurations above. "
              f"{len(skipped)} budget(s) sit below the sparsification floor, "
              "where only the pure-deletion arm is unreachable.\n"
              f"compression-side record written to {dry_journal}")
        return 0

    snapshot()
    failed = [r for r in rows if r.get("error")]
    print(f"\n{len([r for r in rows if not r.get('error')])} runs recorded, "
          f"{len(failed)} failed -> {args.out}")
    for r in failed[:5]:
        print(f"  FAILED {run_key(r)}: {r['error'][:90]}")

    if anchor_start and not anchor_start.get("error"):
        anchor_end = contention.anchor_ms(device)
        drift = None
        if not anchor_end.get("error") and anchor_start["median_ms"] > 0:
            drift = 100 * (anchor_end["median_ms"] / anchor_start["median_ms"] - 1)
        append_journal(args.journal.with_suffix(".env.jsonl"),
                       {"session": session, "anchor_end": anchor_end,
                        "anchor_drift_pct": drift})
        if drift is not None:
            verdict = "stable" if abs(drift) <= 2.0 else "MOVED"
            print(f"anchor: {anchor_start['median_ms']:.2f} -> "
                  f"{anchor_end['median_ms']:.2f} ms over the sweep "
                  f"({drift:+.1f}%, {verdict})")
            if abs(drift) > 2.0:
                print("  the machine this sweep started on is not the machine "
                      "it ended on. Step times across it are not comparable "
                      "with each other; accuracy and peak memory are unaffected.")

    contended = [r for r in rows
                 if (r.get("contention") or {}).get("verdict")
                 not in (None, "clean", "unknown")]
    if contended:
        tally: dict[str, int] = {}
        for r in contended:
            tally[r["contention"]["verdict"]] = tally.get(
                r["contention"]["verdict"], 0) + 1
        print(f"contention: {len(contended)} of {len(rows)} runs not clean -- "
              + ", ".join(f"{v} {k}" for k, v in sorted(tally.items())))
    return 0


#: Above this size the stacked Ward signal is built a snapshot at a time
#: (`_ward_signal`). Every graph recorded on the stacked path is under it --
#: Reddit's stack is 1.07 GB, ogbn-arxiv's 0.78 GB -- and keeps that path, so
#: its partitions are reproduced bit for bit.
WARD_STREAM_BYTES = 2 * 1024 ** 3


def _ward_signal(g: Graph, device, depth: int, dim: int,
                 weights: str = "tight", seed: int = 0,
                 stream_above_bytes: int | None = WARD_STREAM_BYTES) -> torch.Tensor:
    """Stacked, weighted propagated snapshots, randomly projected.

    ``weights`` selects the depth-weight scheme; see
    :func:`hgc.reduce.certificate_weights`.

    The stack is ``depth + 1`` copies of the full feature matrix, which on a
    wide graph does not fit: Coauthor-Physics' is 10.4 GB and runs the 8 GB
    RTX 4060 Laptop GPU out of memory. The projection is linear, so above
    ``stream_above_bytes`` each snapshot is projected by its own block of the
    SAME random matrix and the weighted blocks are summed -- the same signal up
    to summation order, holding two snapshots at a time. ``None`` forces the
    stacked path.
    """
    from hgc.propagate import propagate

    n, d = g.x.shape
    width = d * (depth + 1)
    if (stream_above_bytes is not None and dim and dim < width
            and n * width * 4 > stream_above_bytes):
        s = normalised_adjacency(g).to(device)
        gen = torch.Generator(device=device).manual_seed(seed)
        proj = torch.randn(width, dim, device=device, generator=gen)
        h = g.x.to(device)
        blocks, norms = [], []
        for t in range(depth + 1):
            if t > 0:
                h = torch.sparse.mm(s, h)
                norms.append(float(torch.linalg.matrix_norm(h)) ** 2)
            blocks.append(h @ proj[t * d:(t + 1) * d])
        del s, h, proj
        eta = certificate_weights(norms, weights)
        out = sum(b * (e ** 0.5) for b, e in zip(blocks, eta)) / (dim ** 0.5)
        out = out.cpu()
        del blocks
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out

    s = normalised_adjacency(g).to(device)
    hs = propagate(s, g.x.to(device), depth)
    del s
    norms = [float(torch.linalg.matrix_norm(h)) ** 2 for h in hs[1:]]
    eta = certificate_weights(norms, weights)
    stacked = torch.cat([h * (e ** 0.5) for h, e in zip(hs, eta)], dim=1)
    del hs
    if dim and dim < stacked.size(1):
        gen = torch.Generator(device=device).manual_seed(seed)
        proj = torch.randn(stacked.size(1), dim, device=device, generator=gen)
        stacked = (stacked @ proj) / (dim ** 0.5)
    out = stacked.cpu()
    del stacked
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    raise SystemExit(main())
