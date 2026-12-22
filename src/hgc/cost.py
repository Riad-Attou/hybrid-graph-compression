"""The shared resource budget.

The thesis's first contribution. The budget is a LOCALLY FITTED cost model, not
an assumed formula: the uncalibrated two-term form ``alpha |E| d + beta |V| d^2``
is kept as one nested hypothesis among several and selected only if it survives
a held-out test.

Full model::

    T = t0
        + a_i * |E|
        + a_a * |E| * d_out
        + b   * |V| * d_in * d_out
        + c   * |V| * d_out

Convention: ``|E|`` counts UNDIRECTED edges, and the aggregation terms carry a
factor 2 because each edge passes a message in both directions. Execution order
is transform-first, so the edge term carries ``d_out``. Both conventions are
fixed here and must not drift.

Nothing in this module is calibrated. ``M1_PROPOSAL`` is that two-term form with
alpha = beta = 1, a placeholder so the pipeline runs end to end, and every number
it produces is meaningless until :func:`fit` has been run on the target machine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

__all__ = [
    "CostModel",
    "layer_widths",
    "model_cost",
    "model_cost_fn",
    "gcn_training_flops",
    "analytic_price_fn",
    "M1_PROPOSAL",
    "design_matrix",
    "fit",
    "FitResult",
    "sparsification_floor",
    "StepTimeModel",
    "StepFit",
    "fit_step",
    "step_time_fn",
    "step_floor",
]

# feature order for the full model
TERMS = ("t0", "E", "E_dout", "V_din_dout", "V_dout")


def design_matrix(
    n_nodes: Sequence[int], n_edges: Sequence[int],
    d_in: Sequence[int], d_out: Sequence[int],
    *, terms: Sequence[str] = TERMS,
) -> np.ndarray:
    """Build the regression design matrix for the requested nested variant."""
    v = np.asarray(n_nodes, dtype=float)
    e = np.asarray(n_edges, dtype=float)
    di = np.asarray(d_in, dtype=float)
    do = np.asarray(d_out, dtype=float)

    columns = {
        "t0": np.ones_like(v),
        "E": 2.0 * e,
        "E_dout": 2.0 * e * do,
        "V_din_dout": v * di * do,
        "V_dout": v * do,
    }
    unknown = set(terms) - columns.keys()
    if unknown:
        raise ValueError(f"unknown terms: {sorted(unknown)}")
    return np.column_stack([columns[t] for t in terms])


@dataclass(frozen=True)
class CostModel:
    """A cost model with fixed coefficients, usable as a budget."""

    coef: dict[str, float]
    calibrated: bool = False
    note: str = ""

    def __call__(self, n_nodes: int, n_edges: int, d: int, d_out: int | None = None) -> float:
        d_out = d if d_out is None else d_out
        c = self.coef
        return (
            c.get("t0", 0.0)
            + c.get("E", 0.0) * 2.0 * n_edges
            + c.get("E_dout", 0.0) * 2.0 * n_edges * d_out
            + c.get("V_din_dout", 0.0) * n_nodes * d * d_out
            + c.get("V_dout", 0.0) * n_nodes * d_out
        )


#: The uncalibrated two-term form ``alpha |E| d + beta |V| d^2``, alpha = beta = 1.
#: A PLACEHOLDER. Never report a number derived from it.
M1_PROPOSAL = CostModel(
    coef={"E_dout": 1.0, "V_din_dout": 1.0},
    calibrated=False,
    note="uncalibrated placeholder coefficients, alpha = beta = 1",
)


@dataclass
class FitResult:
    model: CostModel
    terms: tuple[str, ...]
    r2: float
    median_ape: float
    max_ape: float
    residuals: np.ndarray = field(repr=False)

    def summary(self) -> str:
        coefs = ", ".join(f"{k}={v:.4g}" for k, v in self.model.coef.items())
        return (
            f"terms={self.terms} R2={self.r2:.4f} "
            f"medAPE={self.median_ape:.2%} maxAPE={self.max_ape:.2%}\n  {coefs}"
        )


def fit(
    times: Sequence[float], n_nodes: Sequence[int], n_edges: Sequence[int],
    d_in: Sequence[int], d_out: Sequence[int],
    *, terms: Sequence[str] = TERMS, nonneg: bool = True,
    weights: str = "relative",
) -> FitResult:
    """Fit a nested variant by (weighted) least squares.

    ``weights='relative'`` divides each residual by its own observation, so the
    fit minimises RELATIVE error -- the same quantity the model is judged by.
    This matters more than it sounds: a calibration grid spans two orders of
    magnitude in runtime, and unweighted least squares then optimises almost
    exclusively for the largest graphs while the small ones, where fixed
    overhead dominates, are fitted arbitrarily badly. Fitting one loss and
    reporting another makes an adequate model look inadequate.

    ``nonneg`` constrains coefficients to be non-negative, which is physically
    required -- more edges cannot cost less time -- and stops the fit from
    hiding a misspecified model behind a negative term.

    Report held-out error, not ``R2``. In-sample ``R2`` is close to 1 for
    almost any variant here because the terms span several orders of magnitude.
    """
    y = np.asarray(times, dtype=float)
    a = design_matrix(n_nodes, n_edges, d_in, d_out, terms=terms)

    if weights == "relative":
        w = 1.0 / np.maximum(np.abs(y), 1e-30)
    elif weights == "uniform":
        w = np.ones_like(y)
    else:
        raise ValueError("weights must be 'relative' or 'uniform'")
    aw, yw = a * w[:, None], y * w

    if nonneg:
        from scipy.optimize import nnls

        beta, _ = nnls(aw, yw)
    else:
        beta, *_ = np.linalg.lstsq(aw, yw, rcond=None)

    pred = a @ beta
    resid = y - pred
    ss_res = float((resid**2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    ape = np.abs(resid) / np.maximum(np.abs(y), 1e-30)

    return FitResult(
        model=CostModel(dict(zip(terms, beta.tolist())), calibrated=True,
                        note="fitted; valid only for the recorded environment"),
        terms=tuple(terms),
        r2=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        median_ape=float(np.median(ape)),
        max_ape=float(ape.max()),
        residuals=resid,
    )


def layer_widths(d_in: int, hidden: int, n_classes: int, depth: int) -> list[tuple[int, int]]:
    """Per-layer ``(d_in, d_out)`` for a depth-``L`` model."""
    if depth < 2:
        raise ValueError("depth must be at least 2")
    return ([(d_in, hidden)] + [(hidden, hidden)] * (depth - 2) + [(hidden, n_classes)])


def model_cost(model: CostModel, n_nodes: int, n_edges: int, *, d_in: int,
               hidden: int, n_classes: int, depth: int) -> float:
    """Predicted cost of a WHOLE model, not one hidden layer.

    The calibrated model is a hidden-layer model, and the first and last layers
    have asymmetric dimensions: the first consumes ``d_in`` and the last emits
    ``n_classes``, which on ogbn-arxiv is 40 against a hidden width of 256. A
    budget set from a hidden layer alone therefore misprices both ends, and the
    mixing ratio that is optimal for a hidden layer need not be optimal for the
    total. Summing the true per-layer widths is the only correct way to budget a
    trained model.
    """
    return sum(model(n_nodes, n_edges, a, b)
               for a, b in layer_widths(d_in, hidden, n_classes, depth))


def model_cost_fn(model: CostModel, *, d_in: int, hidden: int, n_classes: int,
                  depth: int) -> Callable[[int, int, int], float]:
    """A ``cost_fn`` for :func:`hgc.reduce.compress` that prices a whole model.

    ``compress`` passes the feature width as its third argument; a whole-model
    price does not depend on it, since the widths are fixed by the architecture.
    The result stays affine in ``(n_nodes, n_edges)``, which is what lets the
    budget solver and the merge score recover per-node and per-edge coefficients
    by unit differences exactly as before.
    """
    def price(n_nodes: int, n_edges: int, _d: int, _d_out: int | None = None) -> float:
        return model_cost(model, n_nodes, n_edges, d_in=d_in, hidden=hidden,
                          n_classes=n_classes, depth=depth)
    return price


def gcn_training_flops(n_nodes: int, n_edges: int, *, d_in: int, hidden: int,
                       n_classes: int, depth: int) -> float:
    """Floating-point operations of one full-batch GCN training step, counted.

    The analytic price, for graphs below the measured models' validity
    domain. Per layer of widths ``(a, b)``, transform-first
    with ``S = D^-1/2 (A + I) D^-1/2`` of ``nnz = 2|E| + |V|`` entries:

    * forward: ``2|V|ab`` for the transform and ``2 nnz b`` for the product
      with ``S``;
    * backward: ``2 nnz b`` back through ``S``, ``2|V|ab`` for the weight
      gradient and, except in the first layer, whose input needs no gradient,
      ``2|V|ab`` for the input gradient.

    Matrix and sparse products only. Biases, normalisation, activations,
    dropout and the optimiser update are not counted; they are elementwise or
    proportional to the parameter count. ``tests/test_analytic_price`` checks
    the dense part against PyTorch's FLOP counter and the sparse part against
    every product the model actually executes.
    """
    nnz = 2 * n_edges + n_nodes
    total = 0
    for i, (a, b) in enumerate(layer_widths(d_in, hidden, n_classes, depth)):
        total += (4 if i == 0 else 6) * n_nodes * a * b + 4 * nnz * b
    return float(total)


def analytic_price_fn(*, d_in: int, hidden: int, n_classes: int, depth: int,
                      arch: str = "gcn") -> Callable[..., float]:
    """A ``cost_fn`` pricing a graph by :func:`gcn_training_flops`, in GFLOP.

    Linear in ``(n_nodes, n_edges)`` with no constant, so the budget solver's
    unit differences recover its per-node and per-edge costs exactly. A count
    describes no machine, so a budget set with it is a resource PROXY and every
    table that uses it must say so. GCN only: GraphSAGE's two
    weight matrices per layer would need their own count.
    """
    if arch != "gcn":
        raise ValueError(f"the analytic price counts a GCN step; {arch!r} has none")

    def price(n_nodes: int, n_edges: int, _d: int | None = None,
              _d_out: int | None = None) -> float:
        return gcn_training_flops(n_nodes, n_edges, d_in=d_in, hidden=hidden,
                                  n_classes=n_classes, depth=depth) / 1e9
    return price


def sparsification_floor(model: CostModel, n_nodes: int, n_edges: int, d: int) -> float:
    """The lowest budget ratio pure edge deletion can ever reach.

    Deleting EVERY edge still leaves the node-dependent cost, so sparsification
    has a hard floor. Below it, deletion is not losing the comparison -- it is
    ineligible, and any budget set there is coarsening-only by construction.

    Computing this per dataset is what decides the dataset ladder: the hybrid
    question is only non-trivial where the floor is well under 1.
    """
    full = model(n_nodes, n_edges, d)
    bare = model(n_nodes, 0, d)
    return bare / full if full > 0 else float("nan")


# ── the measured training-step model ────────────────────────────────────────
#
# WHY THIS EXISTS, AND WHY THE LAYER MODEL ABOVE IS NOT ENOUGH.
#
# Everything above this line is fitted by `scripts/calibrate.py` against a
# FORWARD-ONLY layer microbenchmark: `torch.sparse.mm(s, x @ w)`, no loss, no
# backward, no optimiser. The quantity the thesis matches on, and reports, is
# something else -- the median steady-state full-batch TRAINING step, which
# also carries the backward pass, the parameter-gradient computation and the
# optimiser update.
#
# Those extra pieces are not a constant multiple of the forward layer. They
# split into work that scales with the graph and work that does not, and the
# layer fit sees neither correctly:
#
#   1.  The selected layer variant carries `t0 = 0`, because above 0.3 ms a
#       bare layer really has no fixed overhead worth fitting. A training step
#       does: measured on ogbn-arxiv GCN depth 2, a graph-independent 8.82 ms
#       out of a 51.5 ms step, or 17.1%. Pricing that at zero overstates what
#       any reduction buys.
#   2.  The per-node to per-edge price ratio is 9.23 under the layer model at
#       depth 2 (10.84 at depth 4) and 19.7 measured against real training
#       steps (22.8 at depth 4). The layer model therefore UNDERVALUES removing
#       a node, relative to removing an edge, by about a factor of two.
#
# Consequence, which is the reason this module gained a second model rather
# than a footnote. Contraction removes nodes; deletion removes edges. Pricing
# both against a model that undervalues node removal makes contraction
# overshoot its required saving, so it runs UNDER budget: it is handicapped at
# nominally equal cost, not favoured. Measured on the ogbn-arxiv runtime
# budget, GCN depth 2, ward matching, with the symmetric sparse backward:
#
#   ====== ==============================================
#   budget contraction step time vs deletion, same budget
#   ====== ==============================================
#   0.80   -3.93%   (contraction cheaper)
#   0.70   -7.02%
#   0.60   -13.27%
#   ====== ==============================================
#
# Every arm sat inside the declared tolerance `epsilon = 0.10` taken as a
# distance from target, which is why nothing caught it. The tolerance bounds
# each arm against the target, not the two arms against each other, and it
# never bounded either against its OWN target: nominal 0.60 was achieved 0.761
# by deletion and 0.660 by contraction, a miss of up to 27 budget points.
# Re-ranked at equal MEASURED runtime the arxiv verdict does not move off pure
# contraction anywhere -- the margin WIDENS, from +6.07 to +9.16 points at
# budget 0.60 -- because contraction was the arm being short-changed.
#
# Step times recorded while the sparse backward pass materialised `S^T` cannot
# enter this fit. That transpose taxed the arm retaining more edges --
# contraction -- specifically, and read the ratio as 8.09 against 5.81, as if
# the layer price overvalued node removal and contraction were the more
# expensive arm. The two sweep files recorded that way are excluded from every
# calibration.
#
# The fix costs no GPU time. `scripts/gnn.py` has always journalled `step_ms`
# beside the node and edge counts, so the existing journals are already a
# calibration set for the quantity actually reported. This is `hgc.memory`'s
# discipline applied to runtime: fit the thing you report, per configuration,
# affine in the counts, with an intercept.
#
# SCOPE, which must travel with any use of this model. One (dataset,
# architecture, width, depth), one machine, one session-level thermal state.
# Absolute step times are NOT comparable across sessions on the
# RTX 4060 Laptop GPU: one ogbn-arxiv sweep implies a 51.5 ms uncompressed step
# where a spot measurement in another session recorded 38.0 ms, a 35%
# difference at identical configuration. Ratios within one session are what the budget needs and what
# this model is for.


@dataclass(frozen=True)
class StepTimeModel:
    """Median steady-state full-batch training-step time, in milliseconds.

    Affine in ``(n_nodes, n_edges)`` -- the same shape as
    :class:`hgc.memory.MemoryModel`, and for the same reason: it is what lets
    :func:`hgc.reduce.compress` recover per-node and per-edge prices by unit
    differences and bisect against the budget with no change to ``reduce``.

    ``const`` is the graph-independent remainder: the parameter-gradient
    computation, the optimiser update, the loss, and kernel-launch overhead.
    Pricing it explicitly is the whole point of this model. A model is valid
    for one (architecture, width, depth) on one machine; see the module
    comment above.
    """

    per_node: float
    per_edge: float
    const: float

    def __call__(self, n_nodes: int, n_edges: int) -> float:
        return self.per_node * n_nodes + self.per_edge * n_edges + self.const

    def summary(self) -> str:
        return (f"per_node={self.per_node * 1e6:.2f} ns  "
                f"per_edge={self.per_edge * 1e6:.2f} ns  "
                f"const={self.const:.2f} ms")


@dataclass(frozen=True)
class StepFit:
    model: StepTimeModel
    median_ape: float
    worst_ape: float
    n_points: int
    #: Condition number of the (relatively weighted) design. The node and edge
    #: counts of a compression ladder shrink TOGETHER, so on a graph whose cost
    #: one term dominates they are close to collinear and the split between
    #: ``per_node`` and ``per_edge`` is weakly identified even where the
    #: predictions are excellent. Measured on Reddit: an unconstrained fit
    #: returns a NEGATIVE per-node coefficient at 0.72% median error. The
    #: predictions are still usable; the individual coefficients are not, and
    #: nothing should quote them without reading this number.
    condition: float
    #: True when the design cannot separate the two terms. Predictions remain
    #: valid; per-term coefficients must not be reported.
    weakly_identified: bool

    def summary(self) -> str:
        flag = "  WEAKLY IDENTIFIED, do not quote per-term coefficients" \
            if self.weakly_identified else ""
        return (f"{self.model.summary()}\n"
                f"  median {100 * self.median_ape:.2f}%  "
                f"worst {100 * self.worst_ape:.2f}%  "
                f"n={self.n_points}  cond={self.condition:.3g}{flag}")


#: Above this condition number the (|V|, |E|) design is treated as unable to
#: separate the node and edge terms. Chosen from the two real designs: the
#: ogbn-arxiv ladder sits well below it and returns physical coefficients, the
#: Reddit ladder sits above it and returns a negative per-node term unless the
#: fit is constrained.
_CONDITION_LIMIT = 1e3


def fit_step(observed: Sequence[float],
             rows: Sequence[tuple[int, int]]) -> StepFit:
    """Fit the step-time model against ``rows`` of ``(n_nodes, n_edges)``.

    ONE configuration per fit. Pooling across architectures or depths is the
    mistake :mod:`hgc.memory` documents for peak memory and it applies here
    with more force, since depth multiplies the graph-dependent work while
    leaving much of the constant alone.

    Weighted so the minimised residual is the RELATIVE one, matching
    :func:`fit` and :func:`hgc.memory.fit`: a compression ladder spans an order
    of magnitude in step time and an unweighted fit would optimise the
    uncompressed end alone while the model is judged by relative error.

    Coefficients are constrained non-negative. This is physically required --
    more nodes cannot cost less time -- and it is not decorative: on Reddit the
    unconstrained fit returns a negative per-node coefficient because the
    ladder's node and edge counts are nearly collinear. Without the constraint
    that fit predicts well and means nothing, which is exactly the failure the
    surrounding module comment exists to stop recurring.
    """
    import numpy as np

    if len(observed) != len(rows):
        raise ValueError("observed and rows must have the same length")
    if len(rows) < 3:
        raise ValueError("need at least three points to fit three coefficients")

    design = np.array([[n, m, 1.0] for n, m in rows], dtype=float)
    y = np.asarray(observed, dtype=float)
    if (y <= 0).any():
        raise ValueError("step times must be positive")

    weight = 1.0 / y
    aw, yw = design * weight[:, None], y * weight

    from scipy.optimize import nnls

    coef, _ = nnls(aw, yw)
    ape = np.abs(design @ coef - y) / y

    # Conditioning is read on the weighted design, since that is what the fit
    # actually solves. Columns are rescaled to unit norm first: without that
    # the number reports the raw magnitude gap between |V|, |E| and 1 rather
    # than the collinearity that matters.
    norms = np.linalg.norm(aw, axis=0)
    scaled = aw / np.maximum(norms, 1e-300)
    condition = float(np.linalg.cond(scaled))

    return StepFit(
        model=StepTimeModel(*(float(c) for c in coef)),
        median_ape=float(np.median(ape)),
        worst_ape=float(ape.max()),
        n_points=len(rows),
        condition=condition,
        weakly_identified=bool(condition > _CONDITION_LIMIT),
    )


def step_time_fn(model: StepTimeModel) -> Callable[[int, int, int], float]:
    """A ``cost_fn`` for :func:`hgc.reduce.compress` that prices measured time.

    Same signature as :func:`model_cost_fn` and
    :func:`hgc.memory.model_memory_fn`, so the closed-loop budget solver and
    the merge score bisect against it unchanged. The feature width is accepted
    and ignored: width and depth are fixed by the configuration the model was
    fitted at.
    """
    def price(n_nodes: int, n_edges: int, _d: int | None = None,
              _d_out: int | None = None) -> float:
        return model(n_nodes, n_edges)
    return price


def step_floor(model: StepTimeModel, n_nodes: int, n_edges: int) -> float:
    """Fraction of the training step that survives deleting every edge.

    The MEASURED minimum reachable runtime budget, and the number that should
    be reported: :func:`sparsification_floor` computes the same quantity from the
    forward-layer model, which prices no constant and therefore places the
    floor too low. On ogbn-arxiv GCN depth 2 the layer model gives 0.574; the
    measured step model gives a materially higher value, because the optimiser
    update and the parameter gradients survive the deletion of every edge just
    as the node terms do.
    """
    full = model(n_nodes, n_edges)
    if full <= 0:
        raise ValueError("uncompressed step time must be positive")
    return model(n_nodes, 0) / full
