"""Predict the minimum reachable memory budget of datasets that have never been run.

A prospective test of contribution 2, written down before any of these graphs
is loaded. The floor is

    floor = M0 / (M0 + s * m)

with ``M0`` the edge-independent peak (``M(n, 0)``) and ``s`` the per-edge
storage slope. Both measured datasets give ``s`` from their own two endpoints,
24.01 and 24.04 MB per million edges, so ``s`` is taken as a property of the
storage format, as `hgc.memory` already argues.

What makes ``M0`` transferable at all is a preparation detail: `gnn.py` keeps
the first ``--dim 128`` feature columns of every dataset, so above 128 input
features the per-node footprint no longer depends on the dataset. Across the
two measured graphs ``M0 / n`` is 6.03 kB (ogbn-arxiv) and 5.99 kB (Reddit),
which is that statement measured. Two corrections remain, and NEITHER IS
MEASURED -- they are an accounting of the GCN's retained tensors, so they carry
the band below rather than a point:

* class count ``C``: logits, their propagation, the log-softmax and the soft
  targets are each ``n x C`` float32, about five tensors, so ~20 bytes per class
  per node. Both measured graphs have C = 40-41 and cannot identify it;
* feature width below 128: ~4-8 bytes per missing column per node, taken as 6.

``M0`` is then ``c + n * (k + 20 (C - 40.5) + 6 (min(d, 128) - 128))`` with
``c`` and ``k`` fitted through the two measured endpoints, which means the two
measured rows are reproduced by construction and are not evidence. The evidence
is the cross-prediction printed first: each dataset's floor from the other
alone. The band is +-15% on ``M0``; it matters little near 1 and most around 0.5.

Scope, as for every floor in this thesis: GCN, hidden 256, depth 2, full-batch,
peak allocated, post-`spmm`-fix. Multi-label tasks are listed for their memory
arithmetic only -- the majority-label ceiling is not defined for them.

    python scripts/predict_floors.py
"""

from __future__ import annotations

#: Measured endpoints, (n, m, M(n, 0), M(n, m)) in MB, on the RTX 4060 Laptop GPU.
#: `results/mem_floor_arxiv.json` / `mem_uncompressed_arxiv.json` and the Reddit
#: pair quoted in `hgc.memory`. The 3090 floors agree to 0.0007.
MEASURED = {
    "ogbn-arxiv": (169_343, 1_157_799, 1021.0, 1048.8),
    "reddit": (232_965, 57_307_946, 1396.58, 2774.04),
}

#: (n, m with each undirected edge once, input features, classes, multi-label).
#: PyG's cheatsheet counts both directions for Planetoid, GraphSAINT and
#: Amazon/Coauthor sets (Reddit 114 615 892 = 2 x 57 307 946), so those are
#: halved; OGB and the Platonov et al. heterophily suite count each edge once.
#: The loader will count exactly -- duplicate and self-loop removal can move
#: small graphs by a few percent.
CANDIDATES = {
    "ogbn-products": (2_449_029, 61_859_140, 100, 47, False),
    "ogbn-proteins": (132_534, 39_561_252, 8, 112, True),
    "Reddit2": (232_965, 23_213_838 // 2, 602, 41, False),
    "AmazonProducts": (1_569_960, 264_339_468 // 2, 200, 107, True),
    "Yelp": (716_847, 13_954_819 // 2, 300, 100, True),
    "Flickr": (89_250, 899_756 // 2, 500, 7, False),
    "Coauthor-Physics": (34_493, 495_924 // 2, 8_415, 5, False),
    "Coauthor-CS": (18_333, 163_788 // 2, 6_805, 15, False),
    "Amazon-Computers": (13_752, 491_722 // 2, 767, 10, False),
    "Amazon-Photo": (7_650, 238_162 // 2, 745, 8, False),
    "PubMed": (19_717, 88_648 // 2, 500, 3, False),
    "Cora": (2_708, 10_556 // 2, 1_433, 7, False),
    "CiteSeer": (3_327, 9_104 // 2, 3_703, 6, False),
    "tolokers": (11_758, 519_000, 10, 2, False),
    "questions": (48_921, 153_540, 301, 2, False),
    "amazon-ratings": (24_492, 93_050, 300, 5, False),
    "roman-empire": (22_662, 32_927, 300, 18, False),
}

DIM = 128           # gnn.py --dim
C_REF = 40.5        # the two measured graphs' class counts, averaged
PER_CLASS = 20e-6   # MB per class per node, accounted, not measured
PER_COLUMN = 6e-6   # MB per missing input column per node, accounted
BAND = 0.15         # +- on M0

RTX4060_MB, RTX3090_MB = 8_188, 24_576


def slope() -> float:
    ss = [(full - m0) / m for _, m, m0, full in MEASURED.values()]
    return sum(ss) / len(ss)


def fit_m0() -> tuple[float, float]:
    """``c`` and ``k`` of ``M0 = c + k n`` through the two measured endpoints."""
    (n1, _, a, _), (n2, _, b, _) = MEASURED.values()
    k = (b - a) / (n2 - n1)
    return a - k * n1, k


def floor(m0: float, m: int, s: float) -> float:
    return m0 / (m0 + s * m)


def main() -> int:
    s = slope()
    c, k = fit_m0()
    print(f"edge slope s = {s * 1e6:.2f} MB per million edges; "
          f"M0 = {c:.1f} MB + {k * 1e3:.3f} kB x n\n")

    print("Cross-prediction, each measured dataset from the OTHER alone "
          "(M0 proportional to n):")
    names = list(MEASURED)
    for i, name in enumerate(names):
        n, m, m0, full = MEASURED[name]
        on, om, om0, ofull = MEASURED[names[1 - i]]
        os = (ofull - om0) / om
        pred = floor(om0 / on * n, m, os)
        print(f"  {name:12s} predicted {pred:.4f}  measured {m0 / full:.4f}  "
              f"error {pred - m0 / full:+.4f}")
    print()

    rows = []
    for name, (n, m, d, classes, multi) in CANDIDATES.items():
        per_node = k + PER_CLASS * (classes - C_REF) + PER_COLUMN * (min(d, DIM) - DIM)
        m0 = c + per_node * n
        mid = floor(m0, m, s)
        lo, hi = floor(m0 * (1 - BAND), m, s), floor(m0 * (1 + BAND), m, s)
        peak = m0 + s * m
        fits = ("4060" if peak < 0.8 * RTX4060_MB
                else "3090" if peak < 0.8 * RTX3090_MB else "neither")
        rows.append((mid, name, n, m, 2 * m / n, lo, hi, peak, fits, multi))

    print("| dataset | n | m | avg deg | predicted floor | band (M0 ±15%) "
          "| usable range | peak MB | fits | note |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for mid, name, n, m, deg, lo, hi, peak, fits, multi in sorted(rows):
        usable = 1 - mid
        note = "multi-label" if multi else ""
        if n < 50_000 and not note:
            note = "too small for the runtime budget"
        print(f"| {name} | {n:,} | {m:,} | {deg:.1f} | {mid:.3f} | {lo:.3f}–{hi:.3f} "
              f"| {usable:.1%} | {peak:,.0f} | {fits} | {note} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
