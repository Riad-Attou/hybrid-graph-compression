"""Refit the ceiling branch on a TRAINING-label ceiling.

The published fit uses C_test, the oracle majority share on the held-out split.
That is a genuine hard bound on cluster-constant test predictions, but it is a
hindsight quantity: it reads test labels, so a prediction built on it could not
have been made before the run. C_train is available before any model is trained.

The question this answers is narrow and specific: does the two-branch model
still hold when its input is the quantity a prospective claim is allowed to use?
"""
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

S = Path(__file__).parent
RES = Path(__file__).resolve().parents[1] / "results"

LINE = re.compile(
    r"ward b=(?P<b>[\d.]+) mix=(?P<m>[\d.]+).*?ceil=(?P<te>[\d.]+) ceilTr=(?P<tr>[\d.]+)")


def parse(log):
    out = {}
    for ln in Path(log).read_text().splitlines():
        mt = LINE.search(ln)
        if mt:
            out[(round(float(mt["b"]), 2), float(mt["m"]))] = (
                float(mt["te"]), float(mt["tr"]))
    return out


def rows(name):
    d = json.loads((RES / f"{name}.json").read_text())
    return next(v for v in d.values() if isinstance(v, list) and v and isinstance(v[0], dict))


def acc(name, where=lambda r: True):
    g = defaultdict(list)
    for r in rows(name):
        if where(r):
            g[(round(r["budget_ratio"], 2), r["mix"])].append(r["test_deployed"])
    return {k: st.mean(v) for k, v in g.items()}


def fit(pairs):
    """Ceiling branch A = C - s. s is the mean gap; RMSE is its spread."""
    diffs = [c - a for c, a in pairs]
    s = st.mean(diffs)
    rmse = math.sqrt(sum((x - s) ** 2 for x in diffs) / len(diffs))
    return s, rmse, st.stdev(diffs)


base = parse(S / "ct_base.log")
pur = parse(S / "ct_pur.log")
A_base = acc("gnn_reddit_v2", lambda r: r["matching"] == "ward")
A_pur = acc("gnn_reddit_purity")
rec_pur_ceil = {}
for r in rows("gnn_reddit_purity"):
    rec_pur_ceil.setdefault((round(r["budget_ratio"], 2), r["mix"]), []).append(r["ceiling_test"])
rec_pur_ceil = {k: st.mean(v) for k, v in rec_pur_ceil.items()}

print("=" * 78)
print("PARTITION CHECK -- recomputed C_test must match what the sweeps recorded")
print("=" * 78)
ok = True
for k, v in sorted(rec_pur_ceil.items(), reverse=True):
    if k in pur:
        same = abs(pur[k][0] - v) < 5e-4
        ok &= same
        print(f"  purity b={k[0]} mix={k[1]}: recomputed {pur[k][0]:.4f} vs recorded {v:.4f}"
              f"  {'MATCH' if same else 'DIFFERS'}")
print(f"  -> purity partitions reproduced: {ok}\n")

print("=" * 78)
print("IN-SAMPLE CEILING BRANCH, nine runtime-matched Ward configurations")
print("=" * 78)
print(f"{'budget':>7} {'mix':>4} {'C_test':>8} {'C_train':>8} {'achieved':>9} "
      f"{'gap_test':>9} {'gap_train':>10}")
pt, pr = [], []
for k in sorted(base, reverse=True):
    te, tr = base[k]
    a = A_base[k]
    pt.append((te, a)); pr.append((tr, a))
    print(f"{k[0]:7.2f} {k[1]:4.1f} {te:8.4f} {tr:8.4f} {a:9.4f} {te-a:9.4f} {tr-a:10.4f}")

s_te, r_te, sd_te = fit(pt)
s_tr, r_tr, sd_tr = fit(pr)
print(f"\n  C_test  branch: s = {s_te:.4f} +- {sd_te:.4f}   RMSE = {r_te:.4f}")
print(f"  C_train branch: s = {s_tr:.4f} +- {sd_tr:.4f}   RMSE = {r_tr:.4f}")
print(f"  fidelity branch (unchanged, no ceiling enters it): RMSE = 0.0325")
print(f"  ceiling beats fidelity by {0.0325/r_te:.1f}x on C_test, "
      f"{0.0325/r_tr:.1f}x on C_train")

print("\n" + "=" * 78)
print("OUT-OF-SAMPLE: purity intervention predicted from each slack")
print("=" * 78)
for label, slack, idx in (("C_test  (hindsight)", s_te, 0), ("C_train (prospective)", s_tr, 1)):
    errs = []
    print(f"\n  {label}, s = {slack:.4f}")
    print(f"  {'budget':>7} {'mix':>4} {'ceiling':>8} {'predicted':>10} "
          f"{'measured':>9} {'error':>8}")
    for k in sorted(pur, reverse=True):
        c = pur[k][idx]
        pred = c - slack
        e = A_pur[k] - pred
        errs.append(e)
        print(f"  {k[0]:7.2f} {k[1]:4.1f} {c:8.4f} {pred:10.4f} {A_pur[k]:9.4f} {e:+8.4f}")
    print(f"  -> out-of-sample RMSE = {math.sqrt(sum(x*x for x in errs)/len(errs)):.4f}")
