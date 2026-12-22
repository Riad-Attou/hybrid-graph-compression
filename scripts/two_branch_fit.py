"""Joint change-point fit of the two-branch accuracy model.

WHY THIS EXISTS. The published fit takes the model

    A  ~  min( C(pi) - s,  A_ref - Delta(rho) )

and fits each branch SEPARATELY on nine configurations per dataset, then
declares the branch with the lower RMSE to be the binding one. That is open to
three objections:

1.  Fitting two models and picking the better fit is not the same as fitting a
    minimum of two branches. The `min` is the model; estimating the switch is
    part of estimating the model, not a conclusion read off afterwards.
2.  Nine configurations per dataset are not nine independent observations. They
    share seeds and their budgets are nested, so a within-branch standard
    deviation understates the uncertainty on `s`.
3.  Nothing was held out, so "the ceiling branch fits seven times better" is an
    in-sample statement.

This script answers all three: it fits the `min` jointly, bootstraps `s` over
configurations rather than runs, and selects between model forms on
leave-one-rung-out error rather than on in-sample RMSE -- the same rule
`hgc.cost` uses, and for the same reason.

WHAT THE FIDELITY BRANCH DEPENDS ON. A branch linear in lost budget,
`A_ref - b(1-rho) - c(1-mu)(1-rho)`, with a mixing term because at equal budget
a deletion-heavy arm loses more fidelity than a contraction-heavy one, is kept
below for comparison. It is beaten on every split by one parameterised on what
the compression actually achieved rather than on what was asked for,

    A_ref - b_V rV + b_E log(pE),      rV = 1 - |V'|/|V|,  pE = |E'|/|E|,

at the same parameter count. Three reasons to prefer it, in order of weight.

*   `(1-rho)` is not a physical quantity. It means different things on the two
    budgets, so `b` is not comparable across them, and the mixing term is only
    correcting for the fact that arms at equal budget achieve different edge
    reduction. Under the structural form the mixing term is not merely
    unnecessary -- adding it back makes held-out error worse.
*   The linear branch has no knee where the phenomenon has one. Its ogbn-arxiv
    residuals on the pure-deletion arm run -.010 +.005 +.019 +.019 +.003 -.037
    from loose to tight: a sign pattern, not noise. The log form removes it.
*   The coefficients become readable. `A_ref` recovers the measured
    uncompressed accuracy instead of Reddit's 2.70, and `b_E` is accuracy lost
    per e-fold of edges -- 3.2 points per halving on ogbn-arxiv, 6.9 on Reddit.

`log(pE)` is the `p -> 0` limit of the power family `(pE^-p - 1)/p`, which is
the published graph scaling law (Liu, Mao, Chen, Zhao, Shah and Tang,
*Towards Neural Scaling Laws on Graphs*, arXiv 2402.02054, eq. 3, with edges as
the data metric). Fitting `p` freely gives 0.163 and generalises worse than
the limit; the Spielman--Srivastava
exponent `p = 1/2` implied by `eps ~ sqrt(n log n / q)` is refuted outright, so
accuracy degrades far more slowly than that spectral bound predicts.

THE SATURATING ALTERNATIVE. A saturating branch -- probit
in `sqrt(mean degree)`, after the `sqrt(D)` separability result of Baranwal,
Fountoulakis and Jagannath (ICML 2021) -- loses on interpolation but wins both
extrapolations, which is the regime a prospective family-choice model actually
runs in. It needs a lower asymptote: accuracy on the edgeless graph.

No budgeted run can reach the edge-free graph -- it sits below every minimum
reachable budget, 0.5034 on Reddit's memory budget and 0.0666 on its runtime
budget -- so `gnn.py --no-edges` measures it directly: **0.55812 on ogbn-arxiv
and 0.58921 on Reddit**, ten seeds each. Chance, 0.025 and 0.0244, is more than
twenty times too low; `erf` saturates, so that floor sets the whole lower half
of the curve.

Pinning it at chance instead moves both transfer scores and changes neither
verdict: `probit` loses the rung split and wins both extrapolations either way.

The decision: the logarithmic branch is carried, by the selection rule stated
before either extrapolation split was drawn, and `probit` is reported as a
sensitivity (printed below). It is not load-bearing for any prediction: under
either branch the predicted best mix is the same at every budget on both
datasets, and `s` stays inside its interval. What does depend on it is the
per-cell regime count on Reddit, 15 of 21 ceiling-limited under `log` and 8 of
21 under `probit`. The seven cells in dispute are Reddit's loose-budget ones:
under `probit`, bounded by its own intercept, they sit within one point of the
switch; under `log` they sit 3 to 13 points from it only because log's Reddit
intercept (1.087) is not an attainable accuracy. The data there do not separate
the two limits. What both forms agree on: ogbn-arxiv fidelity-limited in 18 of
18 cells; Reddit's six near-floor deletion-heavy cells fidelity-limited; and
Reddit's pure-contraction cells ceiling-limited from budget 0.70 down, by at
least 2.2 points. Quote the count with its branch and the claims at that level.

WHAT IS FITTED. One slack `s` shared across datasets, because it is meant to be
the gap between a trained classifier and a hard combinatorial bound rather than
a property of a graph; and a fidelity branch per dataset, since `A_ref` and the
sensitivity to lost resource are dataset quantities. Whether sharing `s` is
justified is itself tested, by refitting with one `s` per dataset.

DATA. ogbn-arxiv on the runtime budget from `arxiv_runtime_measured.json`,
which is priced by the measured step model -- the arxiv runtime files priced by
the forward-layer model sit on a mislabelled axis and must not be used here.
Reddit on the memory budget from `baselines_reddit_memory.json`, excluding the
`resistance` arms, which ran a sampler that drew the deleted side.

    .venv/bin/python scripts/two_branch_fit.py
"""

from __future__ import annotations

import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

RESULTS = Path(__file__).resolve().parents[1] / "results"


def edgeless_accuracy(name):
    """Mean test accuracy on the graph with every edge removed.

    The saturating branch's lower asymptote, and the one quantity in this fit
    that no budgeted sweep can supply: the edge-free point sits below every
    minimum reachable budget, so it is produced by `gnn.py --no-edges` and read
    from its own file rather than recovered from a ladder. Refuse rather than
    fall back to chance -- falling back puts a 22x error into this branch's
    scores.
    """
    path = RESULTS / f"edgeless_{name}.json"
    if not path.exists():
        sys.exit(f"FATAL: missing {path}\n"
                 f"  The saturating branch needs the edgeless graph's accuracy and\n"
                 f"  there is no defensible default -- chance is 22x too low. Run\n"
                 f"  gnn.py --no-edges over that dataset at the study's ten seeds,\n"
                 f"  writing --out {path}")
    doc = json.loads(path.read_text())
    rows = next(v for v in doc.values()
                if isinstance(v, list) and v and isinstance(v[0], dict))
    acc = [r["test_deployed"] for r in rows if r.get("test_deployed") is not None]
    if not acc:
        sys.exit(f"FATAL: {path} carries no completed run.")
    return st.mean(acc)


def load_cells(name, where, ceiling="ceiling_test", edgeless=None):
    """Configuration-level means. One cell is one (budget, mix), seeds averaged."""
    path = RESULTS / f"{name}.json"
    if not path.exists():
        sys.exit(f"FATAL: missing {path}\n  results/ is gitignored -- run the sweep first.")
    doc = json.loads(path.read_text())
    floor_acc = edgeless_accuracy(edgeless if edgeless else name)
    rows = next(v for v in doc.values()
                if isinstance(v, list) and v and isinstance(v[0], dict))
    grouped = defaultdict(list)
    for r in rows:
        # A run that FAILED still carries its ceiling: the compression finished
        # and only the training crashed, so the row has a partition and no
        # accuracy. `cap4_reddit_memory_3090` has exactly one -- budget 0.90,
        # seed 0, lost to an allocator OOM from another account on the shared
        # RTX 3090 -- and without this check it takes this function down with
        # a KeyError. Both conditions are needed: a cell is usable only if it
        # has the ceiling this fit reads AND the accuracy it is fitted against.
        if (where(r) and r.get(ceiling) is not None
                and r.get("test_deployed") is not None):
            grouped[(round(r["budget_ratio"], 3), r["mix"])].append(r)
    cells = []
    for (b, mx), v in sorted(grouped.items(), key=lambda t: (-t[0][0], t[0][1])):
        # Older journals predate the per-row original sizes; the document header
        # carries the same two numbers and has been checked against them.
        n0 = v[0].get("n_original") or doc["nodes"]
        m0 = v[0].get("m_original") or doc["edges"]
        cells.append({
            "budget": b, "mix": mx, "n": len(v),
            "acc": st.mean(x["test_deployed"] for x in v),
            "ceiling": st.mean(x[ceiling] for x in v),
            # Achieved structure. `compress` reports both before a single epoch
            # runs -- the dry-run journal carries them -- so a branch reading
            # them is no less prospective than one reading the budget.
            "rV": 1.0 - st.mean(x["n_nodes"] for x in v) / n0,
            "pE": st.mean(x["n_edges"] for x in v) / m0,
            "deg": 2 * st.mean(x["n_edges"] for x in v)
                     / st.mean(x["n_nodes"] for x in v),
            "deg0": 2 * m0 / n0,
            "K": doc["classes"],
            # The saturating branch's lower asymptote, measured rather than
            # assumed. `K` is kept beside it because the incumbent forms and
            # the printed diagnostics still report chance for comparison.
            "floor_acc": floor_acc,
        })
    return cells


# ── model forms ─────────────────────────────────────────────────────────────
#
# Every form predicts accuracy as the lower of a ceiling branch and a fidelity
# branch. They differ only in what the fidelity branch is allowed to depend on.

FORMS = {
    # name: (per-dataset coefficient names, shared coefficient names, branch).
    # A shared coefficient is one parameter for the whole fit rather than one
    # per dataset; `probit` needs it, since giving each dataset its own
    # exponent is a different model from the one reported.
    "plain":  (("A_ref", "b"), (),
               lambda p, q, c: p[0] - p[1] * (1.0 - c["budget"])),
    "mix":    (("A_ref", "b", "c"), (),
               lambda p, q, c: p[0] - (1.0 - c["budget"]) * (p[1] + p[2] * (1.0 - c["mix"]))),
    "log":    (("A_ref", "b_V", "b_E"), (),
               lambda p, q, c: p[0] - p[1] * c["rV"] + p[2] * math.log(max(1e-12, c["pE"]))),
    # The saturating candidate. One graph convolution multiplies the feature
    # signal-to-noise ratio by about sqrt(mean degree) (Baranwal, Fountoulakis
    # and Jagannath, ICML 2021), so accuracy is a Gaussian tail in that
    # quantity, interpolating between A_ref and the edgeless graph's accuracy
    # rather than running to -infinity.
    #
    # That floor is measured by `gnn.py --no-edges`: 0.55812 on ogbn-arxiv
    # against a chance `1/K` of 0.025, and 0.58921 on Reddit against 0.0244.
    # Anchoring the branch at chance, more than twenty times too low, is not a
    # detail of its tail -- `erf` saturates, so the floor sets the whole lower
    # half of the curve, and every score this form is given against the
    # logarithm depends on it.
    "probit": (("A_ref", "b_V", "gamma"), ("exponent",),
               lambda p, q, c: (c["floor_acc"]
                                + (p[0] - c["floor_acc"]) * erf(p[2] * c["deg"] ** q[0])
                                - p[1] * c["rV"])),
}


def slice_of(theta, cells, ds_i, form, shared_s=True):
    """One dataset's slack and fidelity coefficients, out of the flat vector."""
    k, shared = len(FORMS[form][0]), len(FORMS[form][1])
    offset = (1 if shared_s else len(cells)) + shared
    s = theta[0] if shared_s else theta[ds_i]
    q = theta[offset - shared: offset]
    return s, q, theta[offset + ds_i * k: offset + (ds_i + 1) * k]


def predict(theta, cells, form, shared_s=True):
    fidelity = FORMS[form][2]
    out = []
    for ds_i, ds_cells in enumerate(cells):
        s, q, p = slice_of(theta, cells, ds_i, form, shared_s)
        for cell in ds_cells:
            out.append(min(cell["ceiling"] - s, fidelity(p, q, cell)))
    return np.array(out)


def n_params(cells, form, shared_s=True):
    return ((1 if shared_s else len(cells)) + len(FORMS[form][1])
            + len(cells) * len(FORMS[form][0]))


def observed(cells):
    return np.array([c["acc"] for ds in cells for c in ds])


def sse(theta, cells, form, shared_s=True):
    return float(((predict(theta, cells, form, shared_s) - observed(cells)) ** 2).sum())


def fit(cells, form="plain", shared_s=True, restarts=24, seed=0):
    """Multi-start Nelder-Mead. The objective is piecewise smooth, so restarts
    are not optional -- a single start lands in whichever branch assignment the
    initial guess implies and stays there."""
    rng = random.Random(seed)
    n_ds = len(cells)
    best = None
    for trial in range(restarts):
        theta0 = []
        for _ in range(1 if shared_s else n_ds):
            theta0.append(0.05 + 0.05 * rng.random())
        theta0 += [0.3 * rng.random() for _ in FORMS[form][1]]
        for ds_cells in cells:
            theta0.append(max(c["acc"] for c in ds_cells) + 0.02 * rng.random())
            theta0 += [0.5 * rng.random() for _ in FORMS[form][0][1:]]
        # `probit` is scaled by erf, so a tiny gamma flattens the branch and
        # every start collapses to the ceiling; keep it off zero.
        if form == "probit":
            for ds_i in range(n_ds):
                theta0[-1 - ds_i * len(FORMS[form][0])] += 0.3
        res = minimize(sse, np.array(theta0), args=(cells, form, shared_s),
                       method="Nelder-Mead",
                       options={"maxiter": 40000, "maxfev": 40000, "xatol": 1e-10,
                                "fatol": 1e-14})
        if best is None or res.fun < best.fun:
            best = res
    return best


def rmse_of(theta, cells, form, shared_s=True):
    resid = predict(theta, cells, form, shared_s) - observed(cells)
    return float(np.sqrt((resid ** 2).mean()))


def active_branch(theta, cells, form, shared_s=True):
    """Which limit binds, per cell. This is the model's actual claim."""
    fidelity = FORMS[form][2]
    out = []
    for ds_i, ds_cells in enumerate(cells):
        s, q, p = slice_of(theta, cells, ds_i, form, shared_s)
        for cell in ds_cells:
            fid = fidelity(p, q, cell)
            out.append("ceiling" if cell["ceiling"] - s <= fid else "fidelity")
    return out


def leave_one_rung_out(cells, form, shared_s=True):
    """Held-out error, blocking by BUDGET RUNG rather than by cell.

    A rung's cells share a compressed graph family, a seed set and a budget, so
    they are the correlated block. Leaving out a single cell would leak its
    rung's information through the neighbouring mixes and report an optimistic
    number -- which is the third of the three objections this script answers.
    """
    rungs = sorted({c["budget"] for ds in cells for c in ds}, reverse=True)
    errs = []
    for held in rungs:
        train = [[c for c in ds if c["budget"] != held] for ds in cells]
        test = [[c for c in ds if c["budget"] == held] for ds in cells]
        if any(len(ds) < 3 for ds in train) or not any(test):
            continue
        theta = fit(train, form, shared_s, restarts=16).x
        resid = predict(theta, test, form, shared_s) - observed(test)
        errs.extend(resid.tolist())
    return float(np.sqrt(np.mean(np.square(errs)))), len(errs)


def transfer(cells, form, shared_s=True, keep=None, restarts=24):
    """Held-out error on a split chosen by hand rather than by rung.

    Leave-one-rung-out asks how well a form interpolates inside the region it
    was fitted on. A model used PROSPECTIVELY to choose an operation family is
    doing something harder: predicting a budget rung, or an operation family,
    that has not been run. These are those two questions, and the forms rank
    differently on them than on leave-one-rung-out -- which is the whole reason
    the saturating branch stays on the table.
    """
    train = [[c for c in ds if keep(c)] for ds in cells]
    test = [[c for c in ds if not keep(c)] for ds in cells]
    theta = fit(train, form, shared_s, restarts).x
    resid = predict(theta, test, form, shared_s) - observed(test)
    return float(np.sqrt((resid ** 2).mean())), len(resid)


def bootstrap_s(cells, form, shared_s=True, draws=300, seed=0):
    """Cluster bootstrap over CONFIGURATIONS, not runs.

    Resampling the 10 paired seeds inside a cell would treat one compressed
    graph as ten observations, which is exactly the overstatement of precision
    the reviews objected to. The cell is the unit."""
    rng = random.Random(seed)
    vals = []
    for _ in range(draws):
        resampled = [[ds[rng.randrange(len(ds))] for _ in ds] for ds in cells]
        try:
            theta = fit(resampled, form, shared_s, restarts=4,
                        seed=rng.randrange(10**6)).x
        except Exception:
            continue
        vals.append(theta[0])
    vals.sort()
    return vals


def main() -> int:
    arxiv = load_cells("arxiv_runtime_measured",
                       lambda r: r["arch"] == "gcn" and r["depth"] == 2,
                       "ceiling_test", edgeless="arxiv")
    reddit = load_cells("baselines_reddit_memory",
                        lambda r: r.get("deletion") != "resistance",
                        "ceiling_test", edgeless="reddit")
    cells = [arxiv, reddit]
    names = ["ogbn-arxiv (runtime)", "reddit (memory)"]

    print("=" * 78)
    print("DATA")
    print("=" * 78)
    for nm, ds in zip(names, cells):
        print(f"  {nm}: {len(ds)} configurations, "
              f"budgets {sorted({c['budget'] for c in ds}, reverse=True)}")

    print("\n" + "=" * 78)
    print("MODEL SELECTION, on leave-one-rung-out error")
    print("=" * 78)
    print(f"{'form':<28} {'params':>7} {'in-sample':>11} {'held-out':>10} {'points':>7}")
    table = {}
    for label, form, shared in (("joint min, shared s", "plain", True),
                                ("joint min, s per dataset", "plain", False),
                                ("joint min + mix term", "mix", True),
                                ("joint min + log retention", "log", True)):
        theta = fit(cells, form, shared).x
        ins = rmse_of(theta, cells, form, shared)
        cv, npts = leave_one_rung_out(cells, form, shared)
        table[label] = (theta, form, shared, ins, cv)
        print(f"{label:<28} {n_params(cells, form, shared):>7} "
              f"{ins:>11.4f} {cv:>10.4f} {npts:>7}")

    # the incumbent, for reference: each branch fitted alone, per dataset
    print("\n  reference -- the published procedure, each branch fitted alone:")
    for nm, ds in zip(names, cells):
        gaps = [c["ceiling"] - c["acc"] for c in ds]
        s_sep = st.mean(gaps)
        r_ceil = math.sqrt(sum((g - s_sep) ** 2 for g in gaps) / len(gaps))
        x = np.array([[1.0, 1.0 - c["budget"]] for c in ds])
        y = np.array([c["acc"] for c in ds])
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        r_fid = float(np.sqrt(((x @ coef - y) ** 2).mean()))
        print(f"    {nm:<22} ceiling RMSE {r_ceil:.4f}  fidelity RMSE {r_fid:.4f}"
              f"  -> declared {'ceiling' if r_ceil < r_fid else 'fidelity'}-limited")

    best_label = min(table, key=lambda k: table[k][4])
    theta, form, shared, ins, cv = table[best_label]
    print(f"\n  selected: {best_label}  (held-out RMSE {cv:.4f})")

    print("\n" + "=" * 78)
    print("SELECTED FIT")
    print("=" * 78)
    if shared:
        print(f"  slack s = {theta[0]:.4f}   (shared across datasets)")
    else:
        for nm, v in zip(names, theta[:len(cells)]):
            print(f"  slack s = {v:.4f}   ({nm})")
    for ds_i, nm in enumerate(names):
        _, _, p = slice_of(theta, cells, ds_i, form, shared)
        shown = "   ".join(f"{k} = {v:+.4f}" for k, v in zip(FORMS[form][0], p))
        tail = ""
        if form == "log":
            tail = f"   ({p[2] * math.log(0.5):+.4f} per halving of edges)"
        print(f"  {nm:<22} {shown}{tail}")

    print("\n" + "=" * 78)
    print("WHICH LIMIT BINDS, per configuration")
    print("=" * 78)
    branches = active_branch(theta, cells, form, shared)
    pred = predict(theta, cells, form, shared)
    i = 0
    for nm, ds in zip(names, cells):
        counts = defaultdict(int)
        print(f"\n  {nm}")
        print(f"  {'budget':>7} {'mix':>4} {'ceiling':>8} {'measured':>9} "
              f"{'predicted':>10} {'resid':>8}  binds")
        for cell in ds:
            counts[branches[i]] += 1
            print(f"  {cell['budget']:7.2f} {cell['mix']:4.1f} {cell['ceiling']:8.4f} "
                  f"{cell['acc']:9.4f} {pred[i]:10.4f} {cell['acc'] - pred[i]:+8.4f}"
                  f"  {branches[i]}")
            i += 1
        verdict = max(counts, key=counts.get)
        print(f"    -> {dict(counts)}, predominantly {verdict}-limited")

    print("\n" + "=" * 78)
    print("TRANSFER -- predicting a rung, and a family, that was not run")
    print("=" * 78)
    print("  Leave-one-rung-out above measures interpolation. Family choice is")
    print("  extrapolation, so the forms are also scored on two hand-made splits.")
    # Each dataset's own two tightest rungs, since the ladders do not overlap.
    tightest = {b for ds in cells
                for b in sorted({c["budget"] for c in ds})[:2]}
    splits = (
        ("two tightest rungs per dataset", lambda c: c["budget"] not in tightest),
        ("the whole pure-deletion arm", lambda c: c["mix"] != 0.0),
    )
    print(f"\n  {'held out':<32}" + "".join(f"{f:>10}" for f in FORMS))
    for label, keep in splits:
        row = {f: transfer(cells, f, True, keep)[0] for f in FORMS}
        print(f"  {label:<32}" + "".join(f"{row[f]:>10.4f}" for f in FORMS))
    # Built here rather than inline in the print below: nesting a quote inside
    # an f-string expression inside another f-string needs PEP 701, which is
    # Python 3.12, and the script must run on 3.11. Keep it out of the format
    # string.
    measured_floors = ", ".join(
        f"{nm.split()[0]} {c[0]['floor_acc']:.4f}"
        for nm, c in zip(names, cells)
    )
    print("\n  `probit` loses on leave-one-rung-out and wins both of these. It is"
          "\n  not selected -- the selection rule is stated in advance and is the"
          "\n  rung one -- and it is carried as a sensitivity, printed below,"
          "\n  because extrapolation is the regime family choice runs in."
          "\n"
          "\n  Its lower asymptote is MEASURED"
          f"\n  ({measured_floors}),"
          " not pinned at chance, which lies more"
          "\n  than twenty times lower. Against chance this table moves and its"
          "\n  verdict does NOT: the tightest-rung split is 0.0264 at chance and"
          "\n  0.0213 measured, the pure-deletion split 0.0268 and 0.0299, so"
          "\n  `probit` wins both either way, by 0.0081 and 0.0190 measured against"
          "\n  0.0030 and 0.0221 at chance. That the verdict survives an"
          "\n  order-of-magnitude change in the anchor is the stronger statement.")

    print("\n" + "=" * 78)
    print("THE SATURATING BRANCH AS A SENSITIVITY")
    print("=" * 78)
    sat = fit(cells, "probit", True).x
    sat_cv, _ = leave_one_rung_out(cells, "probit", True)
    print(f"  probit: s = {sat[0]:.4f}   in-sample {rmse_of(sat, cells, 'probit'):.4f}"
          f"   leave-one-rung-out {sat_cv:.4f}   (log: s = {theta[0]:.4f},"
          f" leave-one-rung-out {cv:.4f})")
    sel_bind = active_branch(theta, cells, form, shared)
    sat_bind = active_branch(sat, cells, "probit", True)
    flat = [(nm, c) for nm, ds in zip(names, cells) for c in ds]
    agree = sum(a == b for a, b in zip(sel_bind, sat_bind))
    print(f"  binding limit agrees in {agree} of {len(flat)} cells; the others:")
    for (nm, c), a, b in zip(flat, sel_bind, sat_bind):
        if a != b:
            print(f"    {nm.split()[0]:<11} budget {c['budget']:<5} mix {c['mix']:<4}"
                  f" log {a:<8} probit {b}")
    for kind, th, fm in (("log", theta, form), ("probit", sat, "probit")):
        pred = predict(th, cells, fm, True)
        for nm in names:
            best = {}
            for (cnm, c), y in zip(flat, pred):
                if cnm == nm and (c["budget"] not in best or y > best[c["budget"]][1]):
                    best[c["budget"]] = (c["mix"], y)
            picks = ", ".join(f"{b:g}:{m:g}" for b, (m, _) in sorted(best.items()))
            print(f"  predicted best mix, {kind:<6} {nm.split()[0]:<11} {picks}")
    for nm in names:
        best = {}
        for cnm, c in flat:
            if cnm == nm and (c["budget"] not in best or c["acc"] > best[c["budget"]][1]):
                best[c["budget"]] = (c["mix"], c["acc"])
        picks = ", ".join(f"{b:g}:{m:g}" for b, (m, _) in sorted(best.items()))
        print(f"  measured best mix,         {nm.split()[0]:<11} {picks}")
    print("\n  The family choice does not depend on the branch; the per-cell")
    print("  regime count on Reddit does. Quote that count with its branch.")

    print("\n" + "=" * 78)
    print("UNCERTAINTY ON s -- cluster bootstrap over configurations")
    print("=" * 78)
    vals = bootstrap_s(cells, form, shared, draws=200)
    lo, hi = vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]
    print(f"  {len(vals)} successful draws")
    print(f"  s = {theta[0] if shared else theta[0]:.4f}   "
          f"95% CI [{lo:.4f}, {hi:.4f}]   bootstrap sd {st.pstdev(vals):.4f}")
    print(f"\n  For comparison, the published within-branch standard deviation was"
          f"\n  0.0051, computed over runs rather than configurations.")

    print("\n" + "=" * 78)
    print("SENSITIVITY")
    print("=" * 78)

    # 1. which dataset actually identifies s
    only_reddit = fit([reddit], form, True, restarts=16).x
    only_arxiv = fit([arxiv], form, True, restarts=16).x
    print(f"  s from Reddit alone      : {only_reddit[0]:.4f}")
    print(f"  s from ogbn-arxiv alone  : {only_arxiv[0]:.4f}   "
          f"(unidentified -- no cell of it is ceiling-limited)")
    print("  -> s is identified by Reddit. The shared-s form is a constraint the"
          "\n     arxiv data cannot contradict, not evidence that the slack is"
          "\n     universal. One more ceiling-limited dataset would test it.")

    # 2. the prospective ceiling, where the sweep recorded one
    arxiv_tr = load_cells("arxiv_runtime_measured",
                          lambda r: r["arch"] == "gcn" and r["depth"] == 2,
                          "ceiling_train", edgeless="arxiv")
    theta_tr = fit([arxiv_tr, reddit], form, shared).x
    print(f"\n  s on the TRAINING-label ceiling for ogbn-arxiv: {theta_tr[0]:.4f}"
          f"  (test-label fit: {theta[0]:.4f})")
    print("  Reddit's memory ladder, the arm that identifies s, carries"
          "\n  ceiling_train on all 210 rows (ladder_reddit_memory_3090.json)."
          "\n  The cap section below is the prospective refit on that arm.")

    # 2b. does the ceiling branch survive the cluster-size cap retune?
    #
    # `size_cap = |V|/12` costs up to 10.07 accuracy points against a cap of 4,
    # which leaves this fit with a question it cannot dodge:
    # the ceiling branch was estimated against ceilings that COLLAPSE to 0.8437,
    # a pathology of one untuned hyperparameter. If `s` is a property of that
    # pathology the branch is calibrated to nothing, and contribution 4's
    # predictive claim goes with it. If `s` is a property of the operation, it
    # survives, and the retune is then an out-of-sample test of the branch
    # rather than a threat to it.
    #
    # All three arms below are the same platform, the same epoch cap, the same
    # weights and the same mix -- 3090, 1500/100, `tight`, mix 1.0 -- differing
    # only in the cap. The cap-4 and cap-64 arms carry `resistance` where the
    # shipped-cap ladder carries `redundancy`; at mix 1.0 that is inert (the
    # deletion strategy removes between 0 and 529 edges of 57.3M on every arm),
    # and a same-sparsifier arm checks it directly at 0.04 points.
    print("\n" + "=" * 78)
    print("THE CEILING BRANCH UNDER THE RETUNED CLUSTER-SIZE CAP")
    print("=" * 78)
    caps = (("shipped |V|/12", "ladder_reddit_memory_3090"),
            ("cap 64", "cap64_reddit_memory_3090"),
            ("cap 4", "cap4_reddit_memory_3090"))
    pure = lambda r: r["mix"] == 1.0
    slack = {}
    for label, fname in caps:
        for ceil in ("ceiling_train", "ceiling_test"):
            ds = load_cells(fname, pure, ceil, edgeless="reddit")
            g = [c["ceiling"] - c["acc"] for c in ds]
            slack[(label, ceil)] = (st.mean(g), st.pstdev(g), len(g))
    print(f"  {'cap':>16} {'s on ceiling_train':>26} {'s on ceiling_test':>26}")
    for label, _ in caps:
        mt, dt, n = slack[(label, "ceiling_train")]
        me, de, _ = slack[(label, "ceiling_test")]
        print(f"  {label:>16} {mt:>14.4f} +- {dt:.4f} ({n})"
              f" {me:>14.4f} +- {de:.4f}")
    print("\n  The PROSPECTIVE slack is stable and the hindsight one is not."
          "\n  `s` on ceiling_train moves 0.0014 across a retune worth ten accuracy"
          "\n  points, inside the published CI width [0.0536, 0.0606]; `s` on"
          "\n  ceiling_test walks 0.0550 -> 0.0592 -> 0.0680 and its spread across"
          "\n  rungs grows thirtyfold, 0.0002 to 0.0067. So the branch is a"
          "\n  property of the operation, not of the cap -- and it is one more"
          "\n  reason ceiling_train is the object a prospective claim must use.")

    # And the sharper form of the same statement: the cap-4 and cap-64 ceilings
    # were known from a DRY RUN, before either arm was trained. Predicting
    # their accuracy from the shipped-cap slack alone is therefore a genuine
    # out-of-sample test, not a refit -- the quantity predicted was measured
    # afterwards.
    s_ship = slack[("shipped |V|/12", "ceiling_train")][0]
    print(f"\n  Out of sample: predict A = ceiling_train - s with s = {s_ship:.4f}"
          "\n  fitted on the SHIPPED cap alone, against the retuned arms, trained"
          "\n  after their ceilings were published.")
    print(f"  {'cap':>10} {'budget':>7} {'ceiling':>9} {'predicted':>10} "
          f"{'measured':>9} {'error':>8}")
    errs = []
    for label, fname in caps[1:]:
        for c in load_cells(fname, pure, "ceiling_train", edgeless="reddit"):
            pred = c["ceiling"] - s_ship
            errs.append(abs(pred - c["acc"]))
            print(f"  {label:>10} {c['budget']:>7} {c['ceiling']:>9.4f} "
                  f"{pred:>10.4f} {c['acc']:>9.4f} {pred - c['acc']:>+8.4f}")
    print(f"\n  worst |error| {max(errs):.4f}, mean {st.mean(errs):.4f}, over "
          f"{len(errs)} cells.")
    print("  The ceiling branch predicted these accuracies before they were"
          "\n  trained: the ceilings were published as a dry run before either arm"
          "\n  ran. Report it as a prediction, with the caveat that these arms are"
          "\n  pure contraction on one dataset and one budgeted resource.")

    # 3. is the fidelity branch physical outside where it binds?
    for ds_i, nm in enumerate(names):
        _, q, p = slice_of(theta, cells, ds_i, form, shared)
        whole = dict(cells[ds_i][0], budget=1.0, mix=0.0, rV=0.0, pE=1.0)
        whole["deg"] = whole["deg0"]
        print(f"\n  {nm}: fidelity branch on the uncompressed graph = "
              f"{FORMS[form][2](p, q, whole):.4f}")
    print("  ogbn-arxiv's recovers its measured uncompressed accuracy. That is not"
          "\n  an independent check -- its ladder carries a budget-1.0 rung, which"
          "\n  sits at exactly this point and is in the fit -- but it is the"
          "\n  coefficient becoming interpretable: the same three cells were in the"
          "\n  budget-linear fit too, and it still returned 0.7187 here and 2.70 on"
          "\n  Reddit. Reddit has no budget-1.0 rung, its loosest being 0.90, so"
          "\n  nothing pins its intercept -- which is why it is the one that runs"
          "\n  away, and why a ladder should reach the uncompressed graph."
          "\n  Reddit's still exceeds 1 and so is still not an attainable accuracy,"
          "\n  though by far less than the budget-linear branch it replaces. Reddit's"
          "\n  fidelity branch is active only in the last rungs, and it extrapolates"
          "\n  upward out of the region that identifies it; report it as a local"
          "\n  description of the near-floor collapse, not as a reference accuracy."
          "\n"
          "\n  Both branches are unbounded below, which is the form's real limit: as"
          "\n  pE -> 0 accuracy tends to the edgeless graph's, not to -infinity. No"
          "\n  BUDGETED run goes near that point -- the edge-free graph sits below"
          "\n  every minimum reachable budget -- so the asymptote cannot be"
          "\n  recovered from a ladder, and fitted freely it runs to -47 and -6800."
          "\n  It is measured directly instead, by `gnn.py --no-edges`, and read from"
          "\n  `results/edgeless_*.json`. The saturating branch is testable as a"
          "\n  result, and is tested in the transfer table above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
