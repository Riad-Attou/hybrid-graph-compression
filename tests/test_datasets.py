"""Loaders for the graphs beyond Reddit and ogbn-arxiv: Reddit2, Flickr, the
Planetoid citation graphs, and Platonov et al.'s heterophilous set.

The first block runs on small synthetic files in the GraphSAINT release format
and needs no data. The second pins, on the real files, the three facts that make
Reddit2 a controlled density experiment rather than a second dataset: its edges
are a subset of Reddit's, its labels are Reddit's node for node, and its raw
features standardised on Reddit's training split ARE Reddit's features, bit for
bit. The tests keep them checked, and skip on a machine without the data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _write_csr(path: Path, n: int, pairs: list[tuple[int, int]]) -> None:
    """A ``scipy.sparse.save_npz`` CSR file, written without scipy.sparse."""
    rows = sorted(pairs)
    indptr = np.zeros(n + 1, dtype=np.int32)
    for r, _ in rows:
        indptr[r + 1] += 1
    np.savez(path, indices=np.array([c for _, c in rows], dtype=np.int32),
             indptr=np.cumsum(indptr).astype(np.int32),
             format=np.bytes_(b"csr"), shape=np.array([n, n]),
             data=np.ones(len(rows), dtype=np.float32))


def test_a_graphsaint_csr_becomes_one_row_per_undirected_edge(tmp_path) -> None:
    """Both directions stored, a self-loop and a one-sided entry: three edges."""
    from datasets import _graphsaint_edges

    path = tmp_path / "adj_full.npz"
    _write_csr(path, 4, [(0, 1), (1, 0), (1, 2), (2, 1), (2, 2), (3, 0)])

    edge_index = _graphsaint_edges(path, 4)

    assert edge_index.tolist() == [[0, 0, 1], [1, 3, 2]]


def test_a_graphsaint_csr_of_the_wrong_size_is_refused(tmp_path) -> None:
    from datasets import _graphsaint_edges

    path = tmp_path / "adj_full.npz"
    _write_csr(path, 4, [(0, 1), (1, 0)])

    with pytest.raises(ValueError, match="4"):
        _graphsaint_edges(path, 5)


def test_graphsaint_labels_are_read_by_node_id(tmp_path) -> None:
    from datasets import _graphsaint_labels

    path = tmp_path / "class_map.json"
    path.write_text(json.dumps({"2": 1, "0": 3, "1": 0}))

    assert _graphsaint_labels(path, 3).tolist() == [3, 0, 1]


def test_a_multilabel_class_map_is_refused(tmp_path) -> None:
    """Yelp and AmazonProducts ship lists; the label ceiling is undefined there."""
    from datasets import _graphsaint_labels

    path = tmp_path / "class_map.json"
    path.write_text(json.dumps({"0": [0, 1], "1": [1, 0]}))

    with pytest.raises(ValueError, match="multi-label"):
        _graphsaint_labels(path, 2)


def test_a_class_map_missing_a_node_is_refused(tmp_path) -> None:
    from datasets import _graphsaint_labels

    path = tmp_path / "class_map.json"
    path.write_text(json.dumps({"0": 1, "2": 0}))

    with pytest.raises(ValueError, match="node"):
        _graphsaint_labels(path, 3)


def test_a_graphsaint_split_becomes_three_disjoint_masks(tmp_path) -> None:
    from datasets import _graphsaint_split

    path = tmp_path / "role.json"
    path.write_text(json.dumps({"tr": [0, 3], "va": [1], "te": [2, 4]}))

    masks = _graphsaint_split(path, 6)

    assert masks["train"].tolist() == [True, False, False, True, False, False]
    assert masks["valid"].tolist() == [False, True, False, False, False, False]
    assert masks["test"].tolist() == [False, False, True, False, True, False]


def test_an_overlapping_split_is_refused(tmp_path) -> None:
    from datasets import _graphsaint_split

    path = tmp_path / "role.json"
    path.write_text(json.dumps({"tr": [0, 1], "va": [1], "te": [2]}))

    with pytest.raises(ValueError, match="overlap"):
        _graphsaint_split(path, 3)


def test_a_split_naming_a_missing_node_is_refused(tmp_path) -> None:
    from datasets import _graphsaint_split

    path = tmp_path / "role.json"
    path.write_text(json.dumps({"tr": [0], "va": [1], "te": [7]}))

    with pytest.raises(ValueError, match="7"):
        _graphsaint_split(path, 3)


def test_features_are_standardised_on_the_training_rows_only() -> None:
    """Training columns come out mean 0, std 1; other rows use the same shift.

    The test rows are far from the training rows on purpose: a scaler fitted on
    every row would centre them too, and that is reading the test split.
    """
    from datasets import _standardise

    raw = np.array([[1.0, 5.0], [3.0, 5.0], [101.0, 5.0], [201.0, 5.0]])
    train = np.array([True, True, False, False])

    x = _standardise(raw, train)

    assert x.dtype == torch.float32
    assert x[:2, 0].tolist() == [-1.0, 1.0]
    assert x[2:, 0].tolist() == [99.0, 199.0]
    # a constant column is centred and left unscaled, never divided by zero
    assert x[:, 1].tolist() == [0.0, 0.0, 0.0, 0.0]


def test_the_recorded_datasets_keep_their_first_128_feature_columns() -> None:
    """The datasets recorded at `--dim 128` keep it; that must not move."""
    from datasets import feature_width

    assert feature_width("reddit", 602) == 128
    assert feature_width("reddit2", 602) == 128        # Reddit's controlled twin
    assert feature_width("ogbn-arxiv", 128) == 128
    assert feature_width("ogbn-products", 100) == 100


def test_new_datasets_use_their_full_feature_width() -> None:
    """A bag-of-words graph cut to its first 128 columns would keep an
    arbitrary slice of its vocabulary."""
    from datasets import feature_width

    assert feature_width("flickr", 500) == 500
    assert feature_width("cora", 1433) == 1433
    assert feature_width("citeseer", 3703) == 3703
    assert feature_width("pubmed", 500) == 500
    assert feature_width("tolokers", 10) == 10
    assert feature_width("roman-empire", 300) == 300
    assert feature_width("questions", 301) == 301
    assert feature_width("coauthor-cs", 6805) == 6805


def test_an_explicit_width_overrides_the_default_but_never_exceeds_the_data() -> None:
    from datasets import feature_width

    assert feature_width("flickr", 500, requested=64) == 64
    assert feature_width("reddit", 602, requested=602) == 602
    assert feature_width("ogbn-arxiv", 128, requested=4096) == 128



def _write_planetoid(directory: Path, name: str) -> None:
    """A seven-node Planetoid set with every trap the real ones have.

    The test rows arrive in file order, not node order (node 6 before node 4);
    node 5 sits inside the test range with no row at all, as fifteen CiteSeer
    nodes do; and the graph dictionary repeats an edge and holds a self-loop.
    """
    import pickle

    import scipy.sparse as sp

    def dump(key, obj):
        with open(directory / f"ind.{name}.{key}", "wb") as fh:
            pickle.dump(obj, fh)

    allx = sp.csr_matrix(np.array([[1, 1, 0], [0, 2, 0], [0, 0, 3], [1, 0, 0]], float))
    tx = sp.csr_matrix(np.array([[0, 1, 1], [2, 0, 0]], float))
    eye = np.eye(3)
    dump("x", allx[:2])
    dump("y", eye[[0, 1]])
    dump("allx", allx)
    dump("ally", eye[[0, 1, 2, 0]])
    dump("tx", tx)
    dump("ty", eye[[2, 1]])
    dump("graph", {0: [1, 1, 0], 1: [0], 2: [3], 3: [2], 4: [6], 5: [], 6: [4]})
    (directory / f"ind.{name}.test.index").write_text("6\n4\n")


def test_planetoid_test_rows_land_on_the_nodes_the_index_names(tmp_path) -> None:
    from datasets import load_planetoid

    _write_planetoid(tmp_path, "toy")
    edge_index, n, x = load_planetoid(tmp_path, "toy")

    assert n == 7
    assert edge_index.tolist() == [[0, 2, 4], [1, 3, 6]]
    # row-normalised, the reference preprocessing for these benchmarks
    assert x[6].tolist() == [0.0, 0.5, 0.5]
    assert x[4].tolist() == [1.0, 0.0, 0.0]
    assert x[1].tolist() == [0.0, 1.0, 0.0]
    assert x[5].tolist() == [0.0, 0.0, 0.0]   # in the test range, but no row


def test_planetoid_labels_and_public_split(tmp_path) -> None:
    from datasets import _planetoid_task

    _write_planetoid(tmp_path, "toy")
    y, masks = _planetoid_task(tmp_path, "toy", 7, n_valid=1)

    assert y.tolist() == [0, 1, 2, 0, 1, 0, 2]
    assert masks["train"].nonzero().flatten().tolist() == [0, 1]
    assert masks["valid"].nonzero().flatten().tolist() == [2]
    assert masks["test"].nonzero().flatten().tolist() == [4, 6]
    # the node with no row belongs to no split, so its placeholder label is never read
    assert not any(bool(m[5]) for m in masks.values())



def test_a_planetoid_file_naming_an_unexpected_class_is_refused(tmp_path) -> None:
    """Unpickling runs what the file names; only arrays, sparse matrices and
    plain containers may be built."""
    import pickle

    from datasets import _planetoid_files

    _write_planetoid(tmp_path, "toy")
    with open(tmp_path / "ind.toy.graph", "wb") as fh:
        pickle.dump(Path("/etc/passwd"), fh)          # any class outside the list

    with pytest.raises(pickle.UnpicklingError, match="pathlib"):
        _planetoid_files(tmp_path, "toy")



def _write_heterophilous(path: Path) -> None:
    """Five nodes in Platonov et al.'s format: one edge repeated reversed, a
    self-loop, and two fixed splits that differ."""
    np.savez(path,
             node_features=np.arange(10, dtype=np.float32).reshape(5, 2),
             node_labels=np.array([0, 1, 1, 0, 1]),
             edges=np.array([[0, 1], [1, 0], [1, 2], [3, 3], [4, 2]]),
             train_masks=np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]], bool),
             val_masks=np.array([[0, 0, 1, 0, 0], [1, 0, 0, 0, 0]], bool),
             test_masks=np.array([[0, 0, 0, 1, 1], [0, 1, 0, 0, 1]], bool))


def test_a_heterophilous_graph_loads_with_its_features_untouched(tmp_path) -> None:
    from datasets import load_heterophilous

    _write_heterophilous(tmp_path / "toy.npz")
    edge_index, n, x = load_heterophilous(tmp_path / "toy.npz")

    assert n == 5
    assert edge_index.tolist() == [[0, 1, 2], [1, 2, 4]]
    assert torch.equal(x, torch.arange(10, dtype=torch.float32).view(5, 2))


def test_every_fixed_split_of_a_heterophilous_graph_is_returned(tmp_path) -> None:
    from datasets import _heterophilous_splits

    _write_heterophilous(tmp_path / "toy.npz")
    y, splits = _heterophilous_splits(tmp_path / "toy.npz", 5)

    assert y.tolist() == [0, 1, 1, 0, 1]
    assert len(splits) == 2
    assert splits[0]["train"].nonzero().flatten().tolist() == [0, 1]
    assert splits[1]["train"].nonzero().flatten().tolist() == [2, 3]
    assert splits[1]["test"].nonzero().flatten().tolist() == [1, 4]


def test_a_single_split_dataset_has_one_split(tmp_path, monkeypatch) -> None:
    import datasets
    from datasets import load_splits, load_task

    masks = {k: torch.zeros(4, dtype=torch.bool) for k in ("train", "valid", "test")}
    masks["train"][0], masks["valid"][1], masks["test"][2] = True, True, True
    monkeypatch.setitem(datasets._TASKS, "cora",
                        lambda archive, n: (torch.tensor([0, 1, 0, 1]), masks))
    y, splits = load_splits("cora", 4, archive=tmp_path)
    y_one, masks = load_task("cora", 4, archive=tmp_path)

    assert torch.equal(y, y_one) and len(splits) == 1
    assert all(torch.equal(splits[0][k], masks[k]) for k in masks)



def _write_shchur(path: Path) -> None:
    """Seven nodes in Shchur et al.'s format: a five-node component stored one
    direction only, a two-node component, a self-loop, and count features."""
    import scipy.sparse as sp

    rows, cols = [0, 1, 2, 3, 3, 5], [1, 2, 3, 4, 3, 6]
    adj = sp.csr_matrix((np.ones(6), (rows, cols)), shape=(7, 7))
    attr = sp.csr_matrix(np.array([[1, 1], [2, 0], [0, 3], [1, 0], [0, 0], [1, 1], [0, 2]],
                                  dtype=np.float32))
    np.savez(path, adj_data=adj.data, adj_indices=adj.indices, adj_indptr=adj.indptr,
             adj_shape=np.array(adj.shape), attr_data=attr.data,
             attr_indices=attr.indices, attr_indptr=attr.indptr,
             attr_shape=np.array(attr.shape), labels=np.array([0, 1, 0, 1, 1, 0, 1]))


def test_a_shchur_graph_keeps_its_largest_component(tmp_path) -> None:
    """Their protocol: undirected, largest connected component only."""
    from datasets import load_shchur

    _write_shchur(tmp_path / "toy.npz")
    edge_index, n, x = load_shchur(tmp_path / "toy.npz")

    assert n == 5
    assert edge_index.tolist() == [[0, 1, 2, 3], [1, 2, 3, 4]]
    assert x[0].tolist() == [0.5, 0.5]          # row-normalised
    assert x[4].tolist() == [0.0, 0.0]


def test_shchur_splits_take_a_fixed_number_per_class_and_reproduce(tmp_path) -> None:
    from datasets import make_shchur_splits

    labels = np.repeat(np.arange(3), 10)               # three classes of ten
    first = make_shchur_splits(labels, seed=7, count=4, train_per_class=2,
                               valid_per_class=3)
    again = make_shchur_splits(labels, seed=7, count=4, train_per_class=2,
                               valid_per_class=3)

    assert first == again and len(first) == 4
    for split in first:
        assert np.bincount(labels[split["train"]]).tolist() == [2, 2, 2]
        assert np.bincount(labels[split["valid"]]).tolist() == [3, 3, 3]
        assert not set(split["train"]) & set(split["valid"])
    assert first[0]["train"] != first[1]["train"]


def test_shchur_splits_are_read_from_the_committed_file(tmp_path) -> None:
    from datasets import _shchur_task_splits, write_shchur_splits

    _write_shchur(tmp_path / "toy.npz")
    out = tmp_path / "toy.json"
    write_shchur_splits(tmp_path / "toy.npz", out, seed=1, count=2,
                        train_per_class=1, valid_per_class=1)

    y, splits = _shchur_task_splits(tmp_path / "toy.npz", out, 5)

    assert y.tolist() == [0, 1, 0, 1, 1]
    assert len(splits) == 2
    for masks in splits:
        assert int(masks["train"].sum()) == 2 and int(masks["valid"].sum()) == 2
        assert int(masks["test"].sum()) == 1     # the rest
    meta = json.loads(out.read_text())
    assert meta["seed"] == 1 and len(meta["source_sha256"]) == 64


def test_a_split_file_for_a_different_source_is_refused(tmp_path) -> None:
    from datasets import _shchur_task_splits, write_shchur_splits

    _write_shchur(tmp_path / "toy.npz")
    write_shchur_splits(tmp_path / "toy.npz", tmp_path / "toy.json", seed=1, count=1,
                        train_per_class=1, valid_per_class=1)
    _write_shchur(tmp_path / "other.npz")
    with open(tmp_path / "other.npz", "ab") as fh:
        fh.write(b"different bytes")

    with pytest.raises(ValueError, match="sha256"):
        _shchur_task_splits(tmp_path / "other.npz", tmp_path / "toy.json", 5)


# ── on the real files ───────────────────────────────────────────────────────

HAVE_REDDIT2 = ((ROOT / "data/reddit2/adj_full.npz").exists()
                and (ROOT / "data/reddit.zip").exists())
needs_reddit2 = pytest.mark.skipif(not HAVE_REDDIT2,
                                   reason="Reddit and Reddit2 data not present")


@pytest.fixture
def at_root(monkeypatch):
    """The loaders resolve ``data/...`` from the repository root, as sweeps do."""
    monkeypatch.chdir(ROOT)


@needs_reddit2
def test_reddit2_is_reddit_with_a_fifth_of_its_edges(at_root) -> None:
    from datasets import load

    e1, n1, x1 = load("reddit")
    e2, n2, x2 = load("reddit2")

    assert n2 == n1 == 232_965
    assert e2.size(1) == 11_606_919
    assert bool((e2[0] < e2[1]).all())
    keys1 = (e1[0] * n1 + e1[1]).numpy()
    keys2 = (e2[0] * n1 + e2[1]).numpy()
    assert np.isin(keys2, keys1, assume_unique=True).all()
    assert torch.equal(x1, x2)


@needs_reddit2
def test_reddit2_task_is_reddits_split_and_labels(at_root) -> None:
    from datasets import load_task

    y1, m1 = load_task("reddit", 232_965)
    y2, m2 = load_task("reddit2", 232_965)

    assert torch.equal(y1, y2)
    assert all(torch.equal(m1[k], m2[k]) for k in ("train", "valid", "test"))


@needs_reddit2
def test_reddit2_raw_features_standardised_on_reddits_train_split_are_reddits(at_root) -> None:
    """Why the loader may take Reddit's features: they are the same bits.

    It also pins `_standardise`, which Flickr uses, against the one feature
    matrix in this study whose standardisation was done by someone else.
    """
    from datasets import _standardise, load, load_task

    _, _, x = load("reddit")
    _, masks = load_task("reddit", 232_965)
    raw = np.load(ROOT / "data/reddit2/feats.npy")

    assert torch.equal(_standardise(raw, masks["train"].numpy()), x)


HAVE_FLICKR = (ROOT / "data/flickr/adj_full.npz").exists()
needs_flickr = pytest.mark.skipif(not HAVE_FLICKR, reason="Flickr data not present")


@needs_flickr
def test_flickr_loads_with_its_published_shape(at_root) -> None:
    from datasets import load

    edge_index, n, x = load("flickr")

    assert n == 89_250
    assert edge_index.size(1) == 449_878
    assert bool((edge_index[0] < edge_index[1]).all())
    assert x.shape == (89_250, 500) and x.dtype == torch.float32


@needs_flickr
def test_flickr_task_is_its_official_split(at_root) -> None:
    from datasets import load, load_task

    _, _, x = load("flickr")
    y, masks = load_task("flickr", 89_250)

    assert int(y.max()) + 1 == 7
    assert [int(masks[k].sum()) for k in ("train", "valid", "test")] == [
        44_625, 22_312, 22_313]
    # standardised on exactly that training split
    train_mean = x[masks["train"]].double().mean(0)
    assert float(train_mean.abs().max()) < 1e-4


HAVE_PLANETOID = (ROOT / "data/planetoid/ind.cora.x").exists()
needs_planetoid = pytest.mark.skipif(not HAVE_PLANETOID, reason="Planetoid data not present")


@needs_planetoid
@pytest.mark.parametrize("name, n, m, d, classes, split", [
    ("cora", 2_708, 5_278, 1_433, 7, (140, 500, 1000)),
    ("citeseer", 3_327, 4_552, 3_703, 6, (120, 500, 1000)),
    ("pubmed", 19_717, 44_324, 500, 3, (60, 500, 1000)),
])
def test_planetoid_graphs_have_their_published_shape(at_root, name, n, m, d, classes,
                                                      split) -> None:
    """The counts PyG's Planetoid reports, edges halved to one row per pair."""
    from datasets import load, load_task

    edge_index, n_got, x = load(name)
    y, masks = load_task(name, n_got)

    assert (n_got, edge_index.size(1), x.size(1)) == (n, m, d)
    assert int(y.max()) + 1 == classes
    assert tuple(int(masks[k].sum()) for k in ("train", "valid", "test")) == split
    sums = x.sum(1)
    assert torch.allclose(sums[sums > 0], torch.ones(int((sums > 0).sum())))


@needs_planetoid
def test_the_real_planetoid_pickles_load_without_deprecated_scipy_paths(at_root) -> None:
    """They name ``scipy.sparse.csr.csr_matrix``, a path SciPy 2.0 removes."""
    import warnings

    from datasets import load

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        load("citeseer")


HAVE_TOLOKERS = (ROOT / "data/heterophilous/tolokers.npz").exists()
needs_tolokers = pytest.mark.skipif(not HAVE_TOLOKERS, reason="tolokers data not present")


@needs_tolokers
def test_tolokers_has_its_published_shape_and_ten_splits(at_root) -> None:
    from datasets import load, load_splits

    edge_index, n, x = load("tolokers")
    y, splits = load_splits("tolokers", n)

    assert (n, edge_index.size(1), x.size(1)) == (11_758, 519_000, 10)
    assert int(y.max()) + 1 == 2 and int(y.sum()) == 2_566
    assert len(splits) == 10
    for masks in splits:
        assert [int(masks[k].sum()) for k in ("train", "valid", "test")] == [
            5_879, 2_939, 2_940]
        assert not bool((masks["train"] & masks["test"]).any())
    assert not torch.equal(splits[0]["train"], splits[1]["train"])


@pytest.mark.parametrize("name, n, m, d, classes, train", [
    ("roman-empire", 22_662, 32_927, 300, 18, 11_331),
    ("amazon-ratings", 24_492, 93_050, 300, 5, 12_246),
    ("questions", 48_921, 153_540, 301, 2, 24_460),
])
def test_the_other_heterophilous_graphs_have_their_published_shape(
        at_root, name, n, m, d, classes, train) -> None:
    """Platonov et al.'s dataset table."""
    path = ROOT / DATA_FILES[name]
    if not path.exists():
        pytest.skip(f"{name} data not present")
    from datasets import load, load_splits

    edge_index, n_got, x = load(name)
    y, splits = load_splits(name, n_got)

    assert (n_got, edge_index.size(1), x.size(1)) == (n, m, d)
    assert int(y.max()) + 1 == classes and len(splits) == 10
    assert int(splits[0]["train"].sum()) == train


DATA_FILES = {"roman-empire": "data/heterophilous/roman_empire.npz",
              "amazon-ratings": "data/heterophilous/amazon_ratings.npz",
              "questions": "data/heterophilous/questions.npz"}


@pytest.mark.parametrize("name, n, m, d, classes", [
    ("coauthor-cs", 18_333, 81_894, 6_805, 15),
    ("coauthor-physics", 34_493, 247_962, 8_415, 5),
    ("amazon-computers", 13_381, 245_778, 767, 10),
    ("amazon-photo", 7_487, 119_043, 745, 8),
])
def test_shchur_graphs_have_their_published_shape(at_root, name, n, m, d, classes) -> None:
    """Shchur et al.'s Table 3, after their largest-component restriction, and
    the committed splits: ten, 20 and 30 per class, reproducible from the seed."""
    from datasets import DATASETS, load, load_splits, make_shchur_splits

    if not (ROOT / DATASETS[name]["archive"]).exists():
        pytest.skip(f"{name} data not present")
    edge_index, n_got, x = load(name)
    y, splits = load_splits(name, n_got)

    assert (n_got, edge_index.size(1), x.size(1)) == (n, m, d)
    assert int(y.max()) + 1 == classes and len(splits) == 10
    for masks in splits:
        assert int(masks["train"].sum()) == 20 * classes
        assert int(masks["valid"].sum()) == 30 * classes
    meta = json.loads((ROOT / "splits" / f"{name}.json").read_text())
    assert make_shchur_splits(y.numpy(), seed=meta["seed"], count=10) == meta["splits"]
