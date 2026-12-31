# Budget-Aware Hybrid Graph Compression for Node Classification: Matching Sparsification and Coarsening at Equal Measured Resource

Master's thesis, Riad Attou, Xi'an Jiaotong University, 2026, supervised by Prof. Minnan Luo.

The thesis is in [`thesis/thesis.pdf`](thesis/thesis.pdf). This repository holds
its text, the code behind it and the commands that rebuild its results.

Graph neural networks are widely used for node classification, but full-batch
training on large graphs is costly in time and memory. A graph can be shrunk
by deleting edges or by merging nodes. The two operations affect training cost
differently and lose classification information in different ways. This
thesis matches them on the measured time of a training step or on the peak
training memory. Reference runs and a dry run of the compression fix the
share of the resource saving assigned to each operation. The method then
merges nodes to that share, re-estimates the training cost and deletes enough
edges to meet the budget. In experiments on 15 graphs, it stays within 0.53
accuracy points of the best compared method at every budget on the four
measured-budget graphs, and within 0.08 points on average, against 0.82 and
0.13 for the strongest fixed method, pure algebraic-distance contraction.

## Contents

| Path | Contents |
|---|---|
| `thesis/` | The thesis: the PDF, its LaTeX source, bibliography and figures (`latexmk -pdf thesis.tex` builds it) |
| `src/hgc/` | The library: graphs and propagation, node contraction, edge deletion, the budgeted allocation rule, the cost and memory models, and the compared operators |
| `scripts/` | Experiment sweeps, platform calibration, and the reports that print every table and figure of the thesis |
| `tests/` | Correctness tests |
| `splits/` | Committed random splits for the graphs that ship none (Coauthor, Amazon) |
| `REPRODUCE.md` | The command behind every table, figure and recorded experiment |
| `pyproject.toml`, `requirements-lock.txt` | The package, and the exact package set of the RTX 4060 Laptop GPU platform |
| `LICENSE`, `LICENSE-RECORDS.md`, `thesis/LICENSE.md` | The licences of the code, of the run records and of the thesis |
| `CITATION.cff` | The citation of the thesis |

The run records are published separately, as described under Rebuilding the
tables.

## Install

`requirements-lock.txt` is the exact package set of the RTX 4060 Laptop GPU
platform. It pins wheels for Linux x86-64 and Python 3.14, with PyTorch 2.13
built for CUDA 12.9 and the CUDA libraries it needs, so it installs on that
platform only:

```sh
cd hybrid-graph-compression
python3.14 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu129
.venv/bin/pip install -e ".[dev]"
```

Without a CUDA GPU, install the CPU build of PyTorch and then the package.
That is enough for the tests, the quickstart and the reports:

```sh
cd hybrid-graph-compression
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[dev]"
```

The package needs Python 3.11 or later. The experiments need a CUDA GPU.
`scripts/figures.py` also needs the `figures` extra
(`pip install -e ".[figures]"`), a TeX distribution and poppler. With
`HGC_FIGURE_TYPEFACE=latin-modern` it draws the figures as `thesis/` shows them.
By default it uses XeLaTeX and Times New Roman, which must then be installed.

## Tests

```sh
.venv/bin/python -m pytest
```

The tests check the propagation normalisation, the coarsening algebra, the
restriction operator, the samplers' inclusion probabilities, the budget
accounting, the budget map, the cross-graph comparison and the selector. At
budget 1.0 the whole pipeline is the identity
(`test_full_budget_round_trips_to_zero_error`). Tests that need the datasets,
a GPU or the figure toolchain are skipped when these are absent.

## Quickstart

This example compresses a synthetic graph of 2000 nodes to half its training
cost. It prices a two-layer GCN training step by its floating-point
operations, so it needs no GPU and no calibration. `mix` is the share of the
required saving that merging nodes delivers: 0 deletes edges only, and 1
merges nodes only. Nodes are merged by algebraic-distance matching and edges
are deleted by effective-resistance sampling, the operator pair the thesis
uses on 13 of its 15 graphs.

```python
import torch

from hgc import graphs
from hgc.baselines import AlgebraicJCSchedule
from hgc.cost import analytic_price_fn
from hgc.reduce import compress

g = graphs.stochastic_block(n=2000, d=16, n_blocks=8, p_in=0.2, seed=0)
price = analytic_price_fn(d_in=g.dim, hidden=128, n_classes=8, depth=2)
full = price(g.num_nodes, g.num_edges)
print(f"{g.num_nodes} nodes, {g.num_edges} edges")
print(f"deleting every edge leaves {price(g.num_nodes, 0) / full:.3f} of the cost")

schedule = AlgebraicJCSchedule(g, generator=torch.Generator().manual_seed(0),
                               quotient="mass")
for mix in (0.0, 0.5, 1.0):
    red = compress(g, budget_ratio=0.5, mix=mix, cost_fn=price, schedule=schedule,
                   deletion="resistance", reweight="inverse_prob",
                   generator=torch.Generator().manual_seed(0))
    cost = price(red.graph.num_nodes, red.graph.num_edges) / full
    print(f"mix {mix}: {red.graph.num_nodes} nodes, {red.graph.num_edges} edges, "
          f"cost {cost:.3f}")
```

It prints:

```text
2000 nodes, 67300 edges
deleting every edge leaves 0.289 of the cost
mix 0.0: 2000 nodes, 19974 edges, cost 0.500
mix 0.5: 1192 nodes, 31024 edges, cost 0.500
mix 1.0: 762 nodes, 36905 edges, cost 0.500
```

The second line is the minimum reachable budget of pure deletion on this
graph. Below it, deleting edges alone cannot meet a budget, and `red.reached`
is false. `red.assignment` maps every original node to its node in the
compressed graph, and `hgc.lift(logits, red.assignment)` gives every original
node the prediction of its node. For budgets on measured runtime or peak
memory, `scripts/gnn.py` prices graphs with the calibrated models of
`hgc.cost` and `hgc.memory`.

## Rebuilding the tables

The run records of the thesis are published as the asset `run-records.tar.xz`
on the Releases page of this repository. Download it into the repository root
and extract it into `results/`:

```sh
mkdir -p results
tar -xJf run-records.tar.xz --strip-components=1 -C results/
(cd results && sha256sum -c MANIFEST.sha256)
```

The reports print the tables from the published records, on a CPU. This one
prints the shortfall and regret tables:

```sh
.venv/bin/python scripts/policy_shortfall.py
```

A few printed values differ from the thesis in the last digit, and a few
values of the thesis are not held in the records. `REPRODUCE.md` lists the
command behind every table and figure, the records each one reads, and the
commands of every recorded experiment. `results/README.md`, from the archive,
describes the records. The thesis counts 14 496 training runs. The archive
holds the records that its tables and figures are computed from, so
`scripts/run_count.py` returns a smaller number on it.

## Datasets

The loaders in `scripts/datasets.py` read each graph from `data/`, at the paths
below. A missing Reddit or ogbn-arxiv archive is reported with its download
command. The thesis uses 15 graphs:

| `--dataset` | File | Source |
|---|---|---|
| `reddit` | `data/reddit.zip` | <https://s3.us-west-2.amazonaws.com/dgl-data/dataset/reddit.zip> |
| `ogbn-arxiv` | `data/arxiv.zip` | <https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip> |
| `reddit2` | `data/reddit2/` | GraphSAINT release |
| `flickr` | `data/flickr/` | GraphSAINT release |
| `cora` | `data/planetoid/` | Planetoid release |
| `citeseer` | `data/planetoid/` | Planetoid release |
| `pubmed` | `data/planetoid/` | Planetoid release |
| `coauthor-cs` | `data/gnn-benchmark/ms_academic_cs.npz` | Shchur et al. (2018) |
| `coauthor-physics` | `data/gnn-benchmark/ms_academic_phy.npz` | Shchur et al. (2018) |
| `amazon-computers` | `data/gnn-benchmark/amazon_electronics_computers.npz` | Shchur et al. (2018) |
| `amazon-photo` | `data/gnn-benchmark/amazon_electronics_photo.npz` | Shchur et al. (2018) |
| `tolokers` | `data/heterophilous/tolokers.npz` | Platonov et al. (2023) |
| `roman-empire` | `data/heterophilous/roman_empire.npz` | Platonov et al. (2023) |
| `amazon-ratings` | `data/heterophilous/amazon_ratings.npz` | Platonov et al. (2023) |
| `questions` | `data/heterophilous/questions.npz` | Platonov et al. (2023) |

- The GraphSAINT release of each graph is four files (`adj_full.npz`,
  `feats.npy`, `class_map.json`, `role.json`), the Google Drive files that
  PyTorch Geometric's loaders download
  (<https://github.com/GraphSAINT/GraphSAINT>). Reddit2 takes only its edges
  from its release. Its features, labels and split are Reddit's, so it also
  needs `data/reddit.zip`.
- The Planetoid release holds eight files per graph,
  `ind.<name>.{x,y,tx,ty,allx,ally,graph,test.index}`
  (<https://github.com/kimiyoung/planetoid/raw/master/data/>).
- The files of Shchur et al. are at
  <https://github.com/shchur/gnn-benchmark/raw/master/data/npz/>. These graphs
  ship no split, so ten random splits of each are committed under `splits/`.
- The files of Platonov et al. are at
  <https://github.com/yandex-research/heterophilous-graphs/raw/main/data/>.

## Measured platforms

The runs were made on two platforms, an RTX 4060 Laptop GPU and an RTX 3090.
`REPRODUCE.md` lists their drivers and software. A budget on peak memory or on
measured runtime is a fraction of the uncompressed graph's cost under a model
fitted to one GPU, so the same budget names a different compressed graph on
other hardware. `scripts/gnn.py` refuses a calibration fitted on another GPU
unless `--allow-foreign-calibration` is passed, and the achieved ratios then
describe the GPU that was fitted. A budget on the floating-point operation
count (`--budget-on analytic`) needs no calibration.

As usual with floating-point work on a GPU, a compressed graph rebuilt on
another machine can differ from the recorded one by up to about one percent of
its nodes and edges, at the same budget.

To match budgets on a new GPU, recalibrate there:

1. `scripts/calibrate.py --device cuda --out results/mine/calibration.json`
   fits the forward-layer model that sizes every dry run.
2. A short sweep with `--budget-on runtime` records, for each dataset and
   network, the uncompressed graph, the graph with every edge deleted, and
   intermediate deletion and contraction arms. Give it `--out` and
   `--journal` below `results/mine/` too.
3. `scripts/calibrate_memory.py SOURCES --out results/mine/memory_calibration.json`
   and
   `scripts/calibrate_runtime.py SOURCES --out results/mine/runtime_calibration.json`,
   where `SOURCES` are the result files of that sweep, fit the peak-memory
   model and the training-step model. Both refuse to pool readings from two
   GPUs. The training-step model needs contraction arms and the uncompressed
   graph in one session to separate its per-node and per-edge terms.
4. Later sweeps take `--budget-on memory`, or
   `--budget-on runtime --runtime-price measured`. Then
   `scripts/calibrate_runtime.py SOURCES --audit --out results/mine/runtime_audit.json`
   compares the measured step times of the arms.

Each step writes below `results/mine/`, so the published calibrations stay as
they are. Pass the new files to `scripts/gnn.py` with `--layer-calibration`,
`--memory-calibration` and `--runtime-calibration`. A runtime
comparison across operator families also needs a per-arm budget map
(`scripts/budget_map.py`, then `scripts/gnn.py --budget-map`).

## Conventions

- The propagation operator is `S = D^{-1/2}(A + I)D^{-1/2}`, with the
  self-loops counted in the degree.
- `edge_index` stores each undirected edge once, with `row < col`. Both
  directions are built only inside `normalised_adjacency`, and the cost model
  charges each edge twice.
- Each layer transforms before it propagates, so the edge term of the cost
  carries the layer's output width.
- Errors and accuracies are measured on the original nodes, after lifting.
- A budget `B` is a fraction of the uncompressed graph's cost: the compressed
  graph `G_c` satisfies `T(G_c) / T(G) <= B`.
- Every sweep appends one row per run to the `.jsonl` journal named by
  `--journal` and resumes from it. Pass `--out` and `--journal` explicitly,
  since the default journal is per dataset.

## Licence

Copyright (c) 2026 Riad Attou and Xi'an Jiaotong University

The code is licensed under the MIT licence (`LICENSE`). The thesis in `thesis/`
and the run records are licensed under the Creative Commons Attribution 4.0
International licence (`thesis/LICENSE.md`, `LICENSE-RECORDS.md`).

## Citation

Please cite the thesis. `CITATION.cff` holds the same reference.

```bibtex
@mastersthesis{attou2026hybrid,
  author = {Riad Attou},
  title  = {Budget-Aware Hybrid Graph Compression for Node Classification:
            Matching Sparsification and Coarsening at Equal Measured Resource},
  school = {Xi'an Jiaotong University},
  type   = {Master's thesis},
  year   = {2026},
}
```
