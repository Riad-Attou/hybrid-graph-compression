"""Real-graph loaders, with the expensive parsing cached.

One place, because the experiments have to agree on what ``|E|`` means. Every
loader returns an ``edge_index`` that is undirected, deduplicated, self-loop
free and stored ``row < col`` -- the convention the cost model is calibrated
against. Getting that wrong silently halves or doubles the edge count, and the
budget is built on it.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

__all__ = ["load_arxiv", "load_reddit", "load_reddit2", "load_flickr",
           "load_planetoid", "load_heterophilous", "load_shchur", "load_products",
           "load", "load_task", "load_splits", "make_shchur_splits",
           "write_shchur_splits", "feature_width", "DATASETS"]

DATASETS = {
    "ogbn-arxiv": {"archive": "data/arxiv.zip",
                   "url": "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"},
    "reddit": {"archive": "data/reddit.zip",
               "url": "https://s3.us-west-2.amazonaws.com/dgl-data/dataset/reddit.zip"},
    "ogbn-products": {"archive": "data/products.zip",
                      "url": "https://snap.stanford.edu/ogb/data/"
                             "nodeproppred/products.zip"},
    # A directory of four files from the GraphSAINT release, not one archive.
    "reddit2": {"archive": "data/reddit2",
                "source": "the GraphSAINT release (adj_full.npz, feats.npy, "
                          "class_map.json, role.json), retrieved from the "
                          "Google Drive files that PyTorch Geometric's Reddit2 "
                          "loader downloads (https://github.com/GraphSAINT/"
                          "GraphSAINT)"},
    "flickr": {"archive": "data/flickr",
               "source": "the GraphSAINT release (adj_full.npz, feats.npy, "
                         "class_map.json, role.json), retrieved from the "
                         "Google Drive files that PyTorch Geometric's Flickr "
                         "loader downloads (https://github.com/GraphSAINT/"
                         "GraphSAINT)"},
}
#: The Planetoid citation graphs share one directory of eight files per graph
#: (``ind.<name>.{x,y,tx,ty,allx,ally,graph,test.index}``).
_PLANETOID = ("cora", "citeseer", "pubmed")
#: Platonov et al.'s heterophilous graphs, one .npz each with ten fixed splits.
#: Reported in ROC-AUC (tolokers, questions; select with `--select-on roc_auc`)
#: or accuracy (roman-empire, amazon-ratings), as in their paper.
_HETEROPHILOUS = ("tolokers", "roman-empire", "amazon-ratings", "questions")
#: Shchur et al.'s co-authorship and co-purchase graphs. They ship no split;
#: theirs is 20 / 30 per class at random, so ten are drawn once from a fixed
#: seed and COMMITTED under splits/, never redrawn per run.
_SHCHUR = {"coauthor-cs": "ms_academic_cs", "coauthor-physics": "ms_academic_phy",
           "amazon-computers": "amazon_electronics_computers",
           "amazon-photo": "amazon_electronics_photo"}
for _name, _stem in _SHCHUR.items():
    DATASETS[_name] = {"archive": f"data/gnn-benchmark/{_stem}.npz",
                       "source": "shchur/gnn-benchmark on GitHub (Shchur et al. "
                                 "2018), retrieved from https://github.com/"
                                 "shchur/gnn-benchmark/raw/master/data/npz/"
                                 f"{_stem}.npz"}
SPLITS_DIR = Path(__file__).resolve().parents[1] / "splits"
#: The seed the committed splits were drawn from. Changing it changes every
#: split; the committed files, not this constant, are what runs read.
SHCHUR_SEED = 20261008
for _name in _HETEROPHILOUS:
    DATASETS[_name] = {"archive": f"data/heterophilous/{_name.replace('-', '_')}.npz",
                       "source": "yandex-research/heterophilous-graphs (Platonov "
                                 "et al., ICLR 2023), retrieved from https://"
                                 "github.com/yandex-research/heterophilous-graphs"
                                 f"/raw/main/data/{_name.replace('-', '_')}.npz"}
for _name in _PLANETOID:
    DATASETS[_name] = {"archive": "data/planetoid",
                       "source": "the Planetoid release (kimiyoung/planetoid on "
                                 "GitHub, the files PyG's Planetoid reads), "
                                 "retrieved from https://github.com/kimiyoung/"
                                 "planetoid/raw/master/data/"}


#: Input feature columns a run keeps when ``--dim`` is not given. Reddit,
#: ogbn-arxiv and ogbn-products keep at most the first 128 (``--dim 128``), as
#: every run on them was recorded; Reddit2 too, as Reddit's controlled twin. Every
#: other dataset uses its full width: on a bag-of-words graph the first 128
#: columns are an arbitrary slice of the vocabulary.
_RECORDED_WIDTH = 128
_FULL_WIDTH = {"flickr", "cora", "citeseer", "pubmed", "tolokers", "roman-empire",
               "amazon-ratings", "questions", "coauthor-cs", "coauthor-physics",
               "amazon-computers", "amazon-photo"}


def feature_width(name: str, available: int, requested: int | None = None) -> int:
    """How many leading feature columns a run on ``name`` keeps."""
    if requested is not None:
        return min(requested, available)
    return available if name in _FULL_WIDTH else min(_RECORDED_WIDTH, available)


def _undirected(pairs: torch.Tensor, n: int) -> torch.Tensor:
    """Symmetrise, drop self-loops, deduplicate, return ``row < col``.

    Packing into ``lo * n + hi`` before the unique is what keeps this feasible
    at a hundred million edges: one sort of one integer array rather than a
    lexicographic sort of a pair array.
    """
    lo = torch.minimum(pairs[0], pairs[1])
    hi = torch.maximum(pairs[0], pairs[1])
    keys = torch.unique(lo * n + hi)
    keys = keys[(keys // n) != (keys % n)]
    return torch.stack([keys // n, keys % n])


def load_arxiv(archive: Path) -> tuple[torch.Tensor, int, torch.Tensor]:
    """ogbn-arxiv: 169343 nodes, 128-dim features, average degree 13.7."""
    archive = Path(archive)
    _require(archive, "ogbn-arxiv")
    with zipfile.ZipFile(archive) as z:
        with z.open("arxiv/raw/num-node-list.csv.gz") as fh:
            n = int(gzip.decompress(fh.read()).split()[0])

    cache = archive.with_name("arxiv_edges.npy")
    if cache.exists():
        edge_index = torch.from_numpy(np.load(cache)).long()
    else:
        with zipfile.ZipFile(archive) as z, z.open("arxiv/raw/edge.csv.gz") as fh:
            raw = gzip.decompress(fh.read())
        flat = np.frombuffer(
            raw.replace(b"\n", b",").rstrip(b","), dtype=np.uint8)
        pairs = torch.from_numpy(
            np.fromstring(flat.tobytes().decode(), dtype=np.int64, sep=",")
        ).view(-1, 2).t()
        edge_index = _undirected(pairs, n)
        np.save(cache, edge_index.numpy().astype(np.int32))

    feat_cache = archive.with_name("arxiv_feat.npy")
    if feat_cache.exists():
        x = torch.from_numpy(np.load(feat_cache))
    else:
        with zipfile.ZipFile(archive) as z, z.open("arxiv/raw/node-feat.csv.gz") as fh:
            text = gzip.decompress(fh.read()).decode()
        flat = np.fromstring(text.replace("\n", ",").rstrip(","),
                             dtype=np.float32, sep=",")
        x = torch.from_numpy(flat.reshape(n, -1))
        np.save(feat_cache, x.numpy())
    return edge_index, n, x


def load_reddit(archive: Path) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Reddit: 232965 nodes, 602-dim features, average degree 492.

    The aggregation-dominant tier. Its sparsification floor is 0.035 against
    ogbn-arxiv's 0.564, so deletion is eligible across essentially the whole
    budget range -- which is the only regime where the hybrid question is not
    decided in advance by the cost structure.

    Its ``|V|`` also happens to fall inside the calibration's fitted band, so
    the budget transfers without a new calibration run.
    """
    archive = Path(archive)
    _require(archive, "reddit")
    edge_cache = archive.with_name("reddit_edges.npy")
    feat_cache = archive.with_name("reddit_feat.npy")

    if edge_cache.exists() and feat_cache.exists():
        edge_index = torch.from_numpy(np.load(edge_cache)).long()
        x = torch.from_numpy(np.load(feat_cache))
        return edge_index, int(x.size(0)), x

    with zipfile.ZipFile(archive) as z:
        with z.open("reddit_data.npz") as fh:
            data = np.load(io.BytesIO(fh.read()))
            x = torch.from_numpy(data["feature"].astype(np.float32))
        n = int(x.size(0))
        if not edge_cache.exists():
            with z.open("reddit_graph.npz") as fh:
                graph = np.load(io.BytesIO(fh.read()))
                pairs = torch.stack([
                    torch.from_numpy(graph["row"].astype(np.int64)),
                    torch.from_numpy(graph["col"].astype(np.int64)),
                ])
            edge_index = _undirected(pairs, n)
            np.save(edge_cache, edge_index.numpy().astype(np.int32))
        else:
            edge_index = torch.from_numpy(np.load(edge_cache)).long()

    if not feat_cache.exists():
        np.save(feat_cache, x.numpy())
    return edge_index, n, x



# ── streaming CSV parsing ───────────────────────────────────────────────────
#
# The two smaller loaders decompress a whole member, decode it to `str` and
# hand the result to `np.fromstring`. That is fine for ogbn-arxiv and it is not
# fine for ogbn-products, whose feature member is 2.45M rows of 100 floats:
# the text alone runs to several gigabytes before a single number is parsed,
# and the machine this project calibrates on has 23 GB total. So the large
# members are parsed in bounded chunks into a preallocated array instead.
#
# Chunks are cut at the last newline, never mid-number, and the remainder is
# carried into the next read. Getting that wrong splices two numbers into one
# and the result still parses, so the row-count assertions below are not
# decoration.

_CHUNK = 1 << 24        # 16 MiB of decompressed text per read


def _stream_rows(fh, rows: int, cols: int, dtype, sep: str = ","):
    """Parse a headerless numeric CSV of known shape without holding the text.

    ``fh`` is a binary stream of DECOMPRESSED bytes.
    """
    out = np.empty((rows, cols), dtype=dtype)
    filled = 0
    tail = b""
    while True:
        block = fh.read(_CHUNK)
        if not block:
            break
        block = tail + block
        cut = block.rfind(b"\n")
        if cut < 0:                       # no complete row yet, read more
            tail = block
            continue
        chunk, tail = block[: cut + 1], block[cut + 1 :]
        values = np.fromstring(chunk.decode().replace("\n", sep).rstrip(sep),
                               dtype=dtype, sep=sep)
        if values.size % cols:
            raise ValueError(f"chunk holds {values.size} values, not a multiple "
                             f"of {cols}; the split fell mid-row")
        take = values.size // cols
        if filled + take > rows:
            raise ValueError(f"more than {rows} rows in the member")
        out[filled : filled + take] = values.reshape(take, cols)
        filled += take
    if tail.strip():
        values = np.fromstring(tail.decode().replace("\n", sep).rstrip(sep),
                               dtype=dtype, sep=sep)
        take = values.size // cols
        out[filled : filled + take] = values.reshape(take, cols)
        filled += take
    if filled != rows:
        raise ValueError(f"member held {filled} rows, expected {rows}")
    return out


def _member(z: zipfile.ZipFile, suffix: str) -> str:
    """Resolve an archive member by suffix, and say what is there if it is not.

    OGB's archives are laid out identically per dataset, but the top-level
    directory is the dataset's own name, so hardcoding one path makes the
    loader silently dataset-specific.
    """
    hits = [name for name in z.namelist() if name.endswith(suffix)]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise SystemExit(f"no member ending {suffix!r} in the archive; it holds "
                         f"{sorted(z.namelist())[:12]} ...")
    raise SystemExit(f"{len(hits)} members end {suffix!r}: {hits}")


def load_products(archive: Path) -> tuple[torch.Tensor, int, torch.Tensor]:
    """ogbn-products: 2449029 nodes, 100-dim features, average degree 50.5.

    The intermediate-density tier, added because the other two leave a 36-fold
    gap in average degree with nothing between them, and because both are a few
    hundred thousand nodes where the whole study is about resource budgets.
    Its peak-memory sparsification floor is about 0.90 against Reddit's 0.504
    and ogbn-arxiv's 0.974, so it is the second dataset on which the memory
    budget has a usable range at all.

    THE EDGE COUNT, accounted for exactly, because a secondary source claimed
    otherwise and the budget is built on this number.

    The raw ``edge.csv.gz`` holds **61,859,140 rows, one per undirected pair**
    -- verified against ``num-edge-list.csv.gz`` and by taking the unique of
    the packed pairs, which returns the row count unchanged. It is the OGB and
    PyG *loaders* that materialise both directions at load time, not the
    archive; reading the CSV directly, as here, never sees the doubling. The
    symmetrise-deduplicate pass still runs, because it is the gate that defines
    ``|E|`` for the whole project and it must not be skipped on the strength of
    an archive being well behaved today.

    That pass drops **exactly 128 self-loops**, so this loader returns
    61,859,012 against OGB's headline 61,859,140. The difference is those loops
    and nothing else. They are excluded because ``S`` is built from ``A + I``:
    a self-loop left in ``edge_index`` would be counted twice, once by the
    convention and once by the operator.

    ``|V|`` is 2.45M against the 129K-233K span the memory model was fitted on.
    That is a TENFOLD extrapolation of a coefficient whose own calibration note
    says the residuals go monotone across a threefold span, so the budget must
    be REFITTED here before any ratio it produces is quoted. Transferring
    Reddit's coefficients is not an option.

    48,421 nodes -- 2.0% -- carry no edge at all. They are unreachable by
    deletion and unmergeable by any edge-based matching, so they are pure
    per-node cost, which raises the effective sparsification floor above what
    the average degree alone suggests. Report them beside any connectivity
    diagnostic on this dataset.
    """
    archive = Path(archive)
    _require(archive, "ogbn-products")

    with zipfile.ZipFile(archive) as z:
        with z.open(_member(z, "raw/num-node-list.csv.gz")) as fh:
            n = int(gzip.decompress(fh.read()).split()[0])

    edge_cache = archive.with_name("products_edges.npy")
    feat_cache = archive.with_name("products_feat.npy")

    if edge_cache.exists():
        edge_index = torch.from_numpy(np.load(edge_cache)).long()
    else:
        with zipfile.ZipFile(archive) as z:
            name = _member(z, "raw/edge.csv.gz")
            rows = _count_rows(z, name)
            with z.open(name) as raw, gzip.GzipFile(fileobj=raw) as fh:
                pairs = torch.from_numpy(
                    _stream_rows(fh, rows, 2, np.int64).T.copy())
        edge_index = _undirected(pairs, n)
        del pairs
        np.save(edge_cache, edge_index.numpy().astype(np.int32))

    if feat_cache.exists():
        x = torch.from_numpy(np.load(feat_cache))
    else:
        with zipfile.ZipFile(archive) as z:
            name = _member(z, "raw/node-feat.csv.gz")
            with z.open(name) as raw, gzip.GzipFile(fileobj=raw) as probe:
                cols = probe.readline().decode().count(",") + 1
            with z.open(name) as raw, gzip.GzipFile(fileobj=raw) as fh:
                x = torch.from_numpy(_stream_rows(fh, n, cols, np.float32))
        np.save(feat_cache, x.numpy())

    assert int(edge_index.max()) < n, "edge index addresses a node that is not there"
    assert bool((edge_index[0] < edge_index[1]).all()), "edges are not row < col"
    return edge_index, n, x


def _count_rows(z: zipfile.ZipFile, name: str) -> int:
    """Rows in a gzipped member, counted without holding it in memory."""
    total, last = 0, b""
    with z.open(name) as raw, gzip.GzipFile(fileobj=raw) as fh:
        while block := fh.read(_CHUNK):
            total += block.count(b"\n")
            last = block
    if last and not last.endswith(b"\n"):
        total += 1              # a final row with no trailing newline
    return total


def _require(archive: Path, name: str) -> None:
    if not archive.exists():
        entry = DATASETS[name]
        if "url" not in entry:
            raise SystemExit(f"{archive} not found. It comes from {entry['source']}.")
        raise SystemExit(
            f"{archive} not found. Download it once with:\n"
            f"  curl -L -o {archive} {entry['url']}"
        )


# ── the GraphSAINT release format ───────────────────────────────────────────
#
# Reddit2 and Flickr ship as a directory: ``adj_full.npz``, a
# scipy CSR holding each undirected edge in both directions; ``feats.npy``;
# ``class_map.json``, node id -> label; ``role.json``, the split as index lists.


def _graphsaint_edges(path: Path, n: int) -> torch.Tensor:
    """``adj_full.npz`` to this project's ``edge_index``, through `_undirected`.

    Read with numpy rather than ``scipy.sparse.load_npz``: the file is the five
    arrays ``save_npz`` writes, and only two of them are needed.
    """
    with np.load(path) as csr:
        shape = tuple(int(v) for v in csr["shape"])
        if shape != (n, n):
            raise ValueError(f"{path} is a {shape} matrix, expected ({n}, {n})")
        indptr = csr["indptr"].astype(np.int64)
        cols = torch.from_numpy(csr["indices"].astype(np.int64))
    rows = torch.repeat_interleave(torch.arange(n), torch.from_numpy(np.diff(indptr)))
    return _undirected(torch.stack([rows, cols]), n)


def _graphsaint_labels(path: Path, n: int) -> torch.Tensor:
    """``class_map.json`` to a label per node, by node id.

    A multi-label map (Yelp, AmazonProducts) is refused: the majority-label
    ceiling is not defined there, so the regime model has no ceiling branch.
    """
    class_map = json.loads(Path(path).read_text())
    if any(isinstance(v, list) for v in class_map.values()):
        raise ValueError(f"{path} is a multi-label map; this study is single-label")
    if len(class_map) != n or set(map(int, class_map)) != set(range(n)):
        raise ValueError(f"{path} labels {len(class_map)} ids, expected every "
                         f"node 0..{n - 1}")
    y = torch.empty(n, dtype=torch.long)
    for node, label in class_map.items():
        y[int(node)] = label
    return y


def _graphsaint_split(path: Path, n: int) -> dict[str, torch.Tensor]:
    """``role.json``'s ``tr`` / ``va`` / ``te`` index lists as boolean masks."""
    role = json.loads(Path(path).read_text())
    masks = {}
    for name, key in (("train", "tr"), ("valid", "va"), ("test", "te")):
        idx = torch.tensor(role[key], dtype=torch.long)
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= n):
            raise ValueError(f"{path}: {key} names node {int(idx.max())}, but the "
                             f"graph has {n} nodes")
        mask = torch.zeros(n, dtype=torch.bool)
        mask[idx] = True
        masks[name] = mask
    if bool((masks["train"] & masks["valid"]).any() | (masks["train"] & masks["test"]).any()
            | (masks["valid"] & masks["test"]).any()):
        raise ValueError(f"{path}: the training, validation and test sets overlap")
    return masks


def _standardise(raw: np.ndarray, train: np.ndarray) -> torch.Tensor:
    """Centre and scale each feature on the TRAINING rows only, as float32.

    GraphSAINT's own preprocessing, and exactly how Reddit's features in this
    study were prepared: applied to Reddit2's raw features with Reddit's
    training split it reproduces Reddit's matrix bit for bit
    (``tests/test_datasets``). Statistics in float64, population standard
    deviation; a constant column is centred and left unscaled.
    """
    mean = raw[train].mean(0)
    std = raw[train].std(0)
    return torch.from_numpy(((raw - mean) / np.where(std > 0, std, 1.0)).astype(np.float32))


def load_flickr(archive: Path) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Flickr: 89,250 images, 449,878 edges, 500 features, 7 classes.

    A third graph on the runtime budget: mid-size and sparse, average
    degree 10.1, no isolated node, and a memory floor of about 0.978, so the
    memory budget has no range here. The raw features are word counts (up to
    1,827, 54% zeros); they are standardised on the official training split,
    GraphSAINT's own pipeline and the preparation Reddit's features had. The
    split is the official one (`_flickr_task`).
    """
    archive = Path(archive)
    _require(archive, "flickr")
    with np.load(archive / "adj_full.npz") as csr:
        n = int(csr["shape"][0])

    edge_cache = archive.with_name("flickr_edges.npy")
    if edge_cache.exists():
        edge_index = torch.from_numpy(np.load(edge_cache)).long()
    else:
        edge_index = _graphsaint_edges(archive / "adj_full.npz", n)
        np.save(edge_cache, edge_index.numpy().astype(np.int32))

    # The cache holds the STANDARDISED matrix, so it depends on the split as
    # well as on feats.npy; delete it if either changes.
    feat_cache = archive.with_name("flickr_feat.npy")
    if feat_cache.exists():
        x = torch.from_numpy(np.load(feat_cache))
    else:
        train = _graphsaint_split(archive / "role.json", n)["train"].numpy()
        x = _standardise(np.load(archive / "feats.npy"), train)
        np.save(feat_cache, x.numpy())
    return edge_index, n, x


def _planetoid_unpickler(fh):
    """An unpickler that builds arrays, sparse matrices and containers only.

    The files are Python 2 pickles naming ``scipy.sparse.csr.csr_matrix``, a
    module path SciPy deprecates and 2.0 removes; it is mapped to
    ``scipy.sparse``. Anything outside NumPy, ``scipy.sparse`` and the plain
    containers is refused, because unpickling runs whatever a file names.
    """
    import pickle

    # Python 2 names the built-ins `__builtin__` and the copy helpers
    # `copy_reg`; the default `find_class` maps both under `fix_imports`.
    plain = {"collections", "builtins", "__builtin__", "copyreg", "copy_reg",
             "_codecs"}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):  # noqa: ANN001, ANN201
            if module.startswith("scipy.sparse."):
                module = "scipy.sparse"
            if not (module in plain or module == "scipy.sparse"
                    or module == "numpy" or module.startswith("numpy.")):
                raise pickle.UnpicklingError(
                    f"refusing to build {module}.{name} from a Planetoid file")
            return super().find_class(module, name)

    return Unpickler(fh, encoding="latin1")


def _planetoid_files(directory: Path, name: str) -> dict:
    """The eight Planetoid members of one graph, unpickled.

    Python 2 pickles of scipy matrices and a dict of adjacency lists, read with
    ``encoding="latin1"`` as PyG's Planetoid does, through an unpickler that
    builds nothing but arrays, sparse matrices and containers.
    """
    out = {}
    for key in ("y", "allx", "ally", "tx", "ty", "graph"):
        with open(Path(directory) / f"ind.{name}.{key}", "rb") as fh:
            out[key] = _planetoid_unpickler(fh).load()
    out["test"] = np.loadtxt(Path(directory) / f"ind.{name}.test.index",
                             dtype=np.int64, ndmin=1)
    return out


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _planetoid_size(files: dict) -> int:
    return max(files["allx"].shape[0], int(files["test"].max()) + 1)


def load_planetoid(directory: Path, name: str) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Cora, CiteSeer or PubMed, with the public Planetoid split.

    Nodes ``0 .. len(allx)-1`` carry ``allx``; row ``i`` of ``tx`` belongs to
    the node named on line ``i`` of ``test.index``, which is not in node order.
    CiteSeer has fifteen nodes inside the test range with no row at all; they
    keep zero features and belong to no split, as in Kipf and Welling's loader
    and PyG's. Features are row-normalised to sum 1, the reference
    preprocessing for these benchmarks (Kipf and Welling 2017; PyG's
    ``NormalizeFeatures``). Small enough that nothing is cached.
    """
    directory = Path(directory)
    _require(directory, name)
    files = _planetoid_files(directory, name)
    n = _planetoid_size(files)
    allx = _dense(files["allx"])
    x = np.zeros((n, allx.shape[1]))
    x[: allx.shape[0]] = allx
    x[files["test"]] = _dense(files["tx"])
    sums = x.sum(1, keepdims=True)
    x = x / np.where(sums > 0, sums, 1.0)

    pairs = torch.tensor([(u, v) for u, nbrs in files["graph"].items() for v in nbrs],
                         dtype=torch.long).t()
    if int(pairs.max()) >= n:
        raise ValueError(f"{name}: the graph names node {int(pairs.max())} of {n}")
    return _undirected(pairs, n), n, torch.from_numpy(x.astype(np.float32))


def _planetoid_task(directory: Path, name: str, n: int, n_valid: int = 500
                    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Labels and the public split: the first ``len(y)`` nodes train, the next
    ``n_valid`` validate, ``test.index`` tests.

    A node with no label row gets the placeholder 0, as in PyG; it is in no
    split, so nothing reads it.
    """
    files = _planetoid_files(Path(directory), name)
    y = np.zeros(n, dtype=np.int64)
    ally = _dense(files["ally"])
    y[: ally.shape[0]] = ally.argmax(1)
    y[files["test"]] = _dense(files["ty"]).argmax(1)
    n_train = _dense(files["y"]).shape[0]
    masks = {k: torch.zeros(n, dtype=torch.bool) for k in ("train", "valid", "test")}
    masks["train"][:n_train] = True
    masks["valid"][n_train : n_train + n_valid] = True
    masks["test"][torch.from_numpy(files["test"])] = True
    return torch.from_numpy(y), masks


def load_heterophilous(path: Path) -> tuple[torch.Tensor, int, torch.Tensor]:
    """One of Platonov et al.'s heterophilous graphs.

    Each undirected edge is stored once in the release; it goes through
    `_undirected` regardless. Features are used as shipped: Platonov et al.
    apply no preprocessing, and tolokers' ten are already in [0, 1]. Ten fixed
    splits come with the graph (`_heterophilous_splits`); split ``i`` is
    paired with training seed ``i``.
    """
    path = Path(path)
    with np.load(path) as data:
        x = torch.from_numpy(data["node_features"].astype(np.float32))
        pairs = torch.from_numpy(data["edges"].astype(np.int64)).t()
    n = int(x.size(0))
    if int(pairs.max()) >= n:
        raise ValueError(f"{path}: an edge names node {int(pairs.max())} of {n}")
    return _undirected(pairs, n), n, x


def _heterophilous_splits(path: Path, n: int
                          ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Labels and every one of the release's fixed splits, in order."""
    with np.load(Path(path)) as data:
        y = torch.from_numpy(data["node_labels"].astype(np.int64))
        stacks = {k: torch.from_numpy(data[f"{key}_masks"].astype(bool))
                  for k, key in (("train", "train"), ("valid", "val"), ("test", "test"))}
    if y.numel() != n or any(m.size(1) != n for m in stacks.values()):
        raise ValueError(f"{path}: labels or masks do not cover {n} nodes")
    count = stacks["train"].size(0)
    return y, [{k: stacks[k][i].clone() for k in stacks} for i in range(count)]


def _shchur_raw(path: Path):
    """Adjacency, features and labels of one Shchur et al. ``.npz``, and the
    nodes of its largest connected component."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    with np.load(Path(path)) as d:
        adj = sp.csr_matrix((d["adj_data"], d["adj_indices"], d["adj_indptr"]),
                            shape=tuple(d["adj_shape"]))
        attr = sp.csr_matrix((d["attr_data"], d["attr_indices"], d["attr_indptr"]),
                             shape=tuple(d["attr_shape"]))
        labels = d["labels"].astype(np.int64)
    sym = (adj + adj.T).tocsr()
    _, comp = connected_components(sym, directed=False)
    keep = comp == np.bincount(comp).argmax()
    return sym, attr, labels, keep


def load_shchur(path: Path) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Coauthor CS / Physics or Amazon Computers / Photo, as Shchur et al. used
    them: undirected, largest connected component only (their Section 3), which
    reproduces their Table 3 counts exactly. The Amazon files store one
    direction and are symmetrised here. Features are bag-of-words counts,
    row-normalised as for the Planetoid graphs; Shchur et al. state no
    normalisation of their own.
    """
    path = Path(path)
    sym, attr, _, keep = _shchur_raw(path)
    sub = sym[keep][:, keep].tocoo()
    pairs = torch.from_numpy(np.stack([sub.row, sub.col]).astype(np.int64))
    n = int(keep.sum())
    x = attr[keep].toarray().astype(np.float64)
    sums = x.sum(1, keepdims=True)
    x = x / np.where(sums > 0, sums, 1.0)
    return _undirected(pairs, n), n, torch.from_numpy(x.astype(np.float32))


def make_shchur_splits(labels: np.ndarray, seed: int, count: int = 10,
                       train_per_class: int = 20, valid_per_class: int = 30
                       ) -> list[dict[str, list[int]]]:
    """Shchur et al.'s split, ``count`` times from one seed: per class, a
    random ``train_per_class`` train and ``valid_per_class`` validate, and every
    other node tests."""
    rng = np.random.default_rng(seed)
    splits = []
    for _ in range(count):
        train, valid = [], []
        for c in range(int(labels.max()) + 1):
            order = rng.permutation(np.flatnonzero(labels == c))
            train += order[:train_per_class].tolist()
            valid += order[train_per_class:train_per_class + valid_per_class].tolist()
        splits.append({"train": sorted(int(i) for i in train),
                       "valid": sorted(int(i) for i in valid)})
    return splits


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_shchur_splits(source: Path, out: Path, seed: int = SHCHUR_SEED,
                        count: int = 10, train_per_class: int = 20,
                        valid_per_class: int = 30) -> None:
    """Draw the splits once and write them, bound to the source file's SHA-256."""
    _, _, labels, keep = _shchur_raw(source)
    labels = labels[keep]
    Path(out).write_text(json.dumps({
        "protocol": "Shchur et al. 2018: largest connected component; per class "
                    f"{train_per_class} train and {valid_per_class} validation at "
                    "random, the rest test",
        "seed": seed, "count": count, "train_per_class": train_per_class,
        "valid_per_class": valid_per_class, "n": int(labels.size),
        "source": Path(source).name, "source_sha256": _sha256(source),
        "splits": make_shchur_splits(labels, seed, count, train_per_class,
                                     valid_per_class)}))


def _shchur_task_splits(source: Path, split_file: Path, n: int
                        ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Labels on the largest component and the committed splits, refused if
    they were drawn for a different file."""
    meta = json.loads(Path(split_file).read_text())
    if meta["source_sha256"] != _sha256(source):
        raise ValueError(f"{split_file} was drawn for a file with a different "
                         f"sha256 than {source}; the splits do not belong to it")
    _, _, labels, keep = _shchur_raw(source)
    y = torch.from_numpy(labels[keep])
    if y.numel() != n or meta["n"] != n:
        raise ValueError(f"{split_file}: {meta['n']} nodes, the graph has {n}")
    splits = []
    for split in meta["splits"]:
        masks = {k: torch.zeros(n, dtype=torch.bool) for k in ("train", "valid", "test")}
        masks["train"][split["train"]] = True
        masks["valid"][split["valid"]] = True
        masks["test"] = ~(masks["train"] | masks["valid"])
        splits.append(masks)
    return y, splits


def load_reddit2(archive: Path) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Reddit2: Reddit's nodes and features with a fifth of Reddit's edges.

    THE CONTROLLED DENSITY EXPERIMENT, and only the edge set comes from this
    release. Checked against Reddit (``tests/test_datasets``):

    * its 11,606,919 undirected edges are a SUBSET of Reddit's 57,307,946
      (20.25%); 1,522 nodes are left with no edge;
    * its labels are Reddit's, node for node, so the node order is shared;
    * its raw ``feats.npy``, standardised on Reddit's training split, is
      Reddit's feature matrix bit for bit. So the features returned here ARE
      Reddit's, read from Reddit's archive, and nothing about them differs.

    The split is Reddit's too (see `_reddit2_task`): the published Reddit2
    split moves 501 nodes from Reddit's validation and
    test sets into training, and taking it would make the comparison differ in
    split membership as well as in edges.
    """
    archive = Path(archive)
    _require(archive, "reddit2")
    reddit = Path(DATASETS["reddit"]["archive"])
    _, n, x = load_reddit(reddit)

    edge_cache = archive.with_name("reddit2_edges.npy")
    if edge_cache.exists():
        edge_index = torch.from_numpy(np.load(edge_cache)).long()
    else:
        edge_index = _graphsaint_edges(archive / "adj_full.npz", n)
        np.save(edge_cache, edge_index.numpy().astype(np.int32))
    return edge_index, n, x


_LOADERS = {"ogbn-arxiv": load_arxiv, "reddit": load_reddit,
            "reddit2": load_reddit2, "flickr": load_flickr,
            "ogbn-products": load_products}
_LOADERS.update({name: (lambda archive, _name=name: load_planetoid(archive, _name))
                 for name in _PLANETOID})
_LOADERS.update({name: load_heterophilous for name in _HETEROPHILOUS})
_LOADERS.update({name: load_shchur for name in _SHCHUR})


def load(name: str, archive: Path | None = None):
    """Return ``(edge_index, num_nodes, features)`` for a named dataset."""
    if name not in _LOADERS:
        raise SystemExit(f"unknown dataset {name!r}; have {sorted(_LOADERS)}")
    return _LOADERS[name](Path(archive or DATASETS[name]["archive"]))


# ── node classification task data ───────────────────────────────────────────


def _arxiv_task(archive: Path, n: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    with zipfile.ZipFile(archive) as z:
        with z.open("arxiv/raw/node-label.csv.gz") as fh:
            y = _ints(gzip.decompress(fh.read()))
        masks = {}
        for name, key in (("train", "train"), ("valid", "valid"), ("test", "test")):
            with z.open(f"arxiv/split/time/{key}.csv.gz") as fh:
                idx = _ints(gzip.decompress(fh.read()))
            m = torch.zeros(n, dtype=torch.bool)
            m[idx] = True
            masks[name] = m
    return y[:n], masks


def _reddit_task(archive: Path, n: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reddit ships its split as node_types: 1 train, 2 validation, 3 test."""
    with zipfile.ZipFile(archive) as z, z.open("reddit_data.npz") as fh:
        data = np.load(io.BytesIO(fh.read()))
        y = torch.from_numpy(data["label"].astype(np.int64))
        kind = torch.from_numpy(data["node_types"].astype(np.int64))
    masks = {"train": kind == 1, "valid": kind == 2, "test": kind == 3}
    return y[:n], masks


def _reddit2_task(archive: Path, n: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Reddit's labels and Reddit's split, after checking the release agrees.

    The release's own labels must equal Reddit's node for node -- that is what
    licenses reusing Reddit's features -- and they are checked on every load
    because it is cheap. Its ``role.json`` split is deliberately not used; see
    `load_reddit2`.
    """
    y, masks = _reddit_task(Path(DATASETS["reddit"]["archive"]), n)
    if not torch.equal(_graphsaint_labels(archive / "class_map.json", n), y):
        raise ValueError("Reddit2's labels differ from Reddit's; the node order "
                         "is not shared and Reddit's features cannot be reused")
    return y, masks


def _flickr_task(archive: Path, n: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Flickr's labels and its official split."""
    return (_graphsaint_labels(archive / "class_map.json", n),
            _graphsaint_split(archive / "role.json", n))


def _ints(raw: bytes) -> torch.Tensor:
    return torch.from_numpy(
        np.fromstring(raw.decode().replace("\n", ",").rstrip(","),
                      dtype=np.int64, sep=",")
    )


def _products_task(archive: Path, n: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """ogbn-products labels and the official sales-ranking split.

    The split is by product sales rank, not at random: 8% train, 2% validation,
    90% test. That is far harsher than ogbn-arxiv's temporal split and much
    harsher than Reddit's, and it is the published one, so it stays. Accuracies
    here are not comparable with the other two datasets' and are not meant to
    be -- what carries across datasets is the shape of the budget curve.
    """
    with zipfile.ZipFile(archive) as z:
        with z.open(_member(z, "raw/node-label.csv.gz")) as fh:
            y = _ints(gzip.decompress(fh.read()))
        masks = {}
        for split in ("train", "valid", "test"):
            with z.open(_member(z, f"sales_ranking/{split}.csv.gz")) as fh:
                idx = _ints(gzip.decompress(fh.read()))
            m = torch.zeros(n, dtype=torch.bool)
            m[idx] = True
            masks[split] = m
    return y[:n], masks


_TASKS = {"ogbn-arxiv": _arxiv_task, "reddit": _reddit_task,
          "reddit2": _reddit2_task, "flickr": _flickr_task,
          "ogbn-products": _products_task}
_TASKS.update({name: (lambda archive, n, _name=name: _planetoid_task(archive, _name, n))
               for name in _PLANETOID})
# load_task answers with a multi-split dataset's FIRST split; load_splits gives all.
_TASKS.update({name: (lambda archive, n: (lambda y, s: (y, s[0]))(
    *_heterophilous_splits(archive, n))) for name in _HETEROPHILOUS})
_TASKS.update({name: (lambda archive, n, _name=name: (lambda y, s: (y, s[0]))(
    *_shchur_task_splits(archive, SPLITS_DIR / f"{_name}.json", n))) for name in _SHCHUR})


def load_task(name: str, num_nodes: int, archive: Path | None = None):
    """Return ``(labels, {train, valid, test} boolean masks)``.

    The official splits, not a re-derived one: the whole point of measuring
    downstream accuracy is that the number can be read against the literature.
    One deliberate exception: Reddit2 takes Reddit's split, because it exists
    here as a controlled density experiment on Reddit (`load_reddit2`).
    """
    archive = Path(archive or DATASETS[name]["archive"])
    _require(archive, name)
    y, masks = _TASKS[name](archive, num_nodes)
    assert y.numel() == num_nodes, f"{name}: {y.numel()} labels for {num_nodes} nodes"
    total = sum(int(m.sum()) for m in masks.values())
    assert total <= num_nodes and int((masks["train"] & masks["test"]).sum()) == 0
    return y, masks


def load_splits(name: str, num_nodes: int, archive: Path | None = None
                ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """Labels and EVERY split a dataset has: ten for the heterophilous set and
    the committed ten for Shchur et al.'s graphs, one for everything else, where
    it is `load_task`'s."""
    if name not in _HETEROPHILOUS and name not in _SHCHUR:
        y, masks = load_task(name, num_nodes, archive)
        return y, [masks]
    path = Path(archive or DATASETS[name]["archive"])
    _require(path, name)
    if name in _SHCHUR:
        split_file = SPLITS_DIR / f"{name}.json"
        if not split_file.exists():
            raise SystemExit(f"{split_file} is missing; the splits are drawn once "
                             f"and committed: scripts/make_splits.py")
        y, splits = _shchur_task_splits(path, split_file, num_nodes)
    else:
        y, splits = _heterophilous_splits(path, num_nodes)
    for masks in splits:
        assert not bool((masks["train"] & masks["test"]).any()), f"{name}: split overlaps"
    return y, splits
