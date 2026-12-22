"""The run counter and pre-training gate of the Reddit compression redraws.

``scripts/redraw_gate.py`` decides two things the redraw job cannot afford to
get wrong: how many runs of a draw are already done (so a relaunch skips them
and a short draw is retried), and whether the redrawn graphs may train at all.
These pin both on synthetic journals, with the recorded draw-0 journals
redirected to a temporary directory.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import redraw_gate  # noqa: E402


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n")


def _row(budget: float, mix: float, matching: str, seed: int = 0, cs: int = 0, **extra) -> dict:
    row = dict(budget_ratio=budget, mix=mix, matching=matching, deletion="resistance",
               seed=seed, reached=True, test_deployed=0.9, n_nodes=1000, n_edges=5000,
               components=1, isolated=0, largest_fraction=1.0, ceiling_train=0.98,
               cluster_max=2, num_contractions=100, edge_fingerprint="fp0")
    if cs:
        row["compression_seed"] = cs
    row.update(extra)
    return row


# ── count ───────────────────────────────────────────────────────────────────

def test_count_is_per_draw_and_ignores_errors_and_other_cells(tmp_path: Path) -> None:
    rows = [_row(0.51, 0.5, "loukas", seed=s, cs=1) for s in range(10)]
    rows += [_row(0.51, 0.5, "loukas", seed=3, cs=1)]                     # a duplicate
    rows += [_row(0.51, 0.5, "loukas", seed=s, cs=2) for s in range(4)]   # another draw
    rows += [dict(_row(0.51, 0.5, "loukas", seed=11, cs=1), error="OOM")]
    rows += [{k: v for k, v in _row(0.51, 0.5, "loukas", seed=12, cs=1).items()
              if k != "test_deployed"}]
    rows += [_row(0.52, 0.5, "loukas", seed=s, cs=1) for s in range(10)]  # other budget
    rows += [_row(0.51, 1.0, "loukas", seed=s, cs=1) for s in range(10)]  # other mix
    j = tmp_path / "j.jsonl"
    _write(j, rows)
    assert redraw_gate.count(str(j), "1", "0.5100", "0.5") == 10
    assert redraw_gate.count(str(j), "2", "0.5100", "0.5") == 4
    assert redraw_gate.count(str(j), "1", "0.5100 0.5200", "0.5") == 20
    assert redraw_gate.count(str(j), "1", "0.5100", "1.0 0.5") == 20
    assert redraw_gate.count(str(j), "0", "0.5100", "0.5") == 0
    assert redraw_gate.count(str(tmp_path / "missing.jsonl"), "1", "0.51", "0.5") == 0


def test_count_keeps_deletion_arms_apart(tmp_path: Path) -> None:
    rows = [_row(0.8, 0.0, "ward", seed=s, cs=1) for s in range(10)]
    rows += [dict(_row(0.8, 0.0, "ward", seed=s, cs=1), deletion="random") for s in range(10)]
    j = tmp_path / "j.jsonl"
    _write(j, rows)
    assert redraw_gate.count(str(j), "1", "0.80", "0.0") == 20


# ── check ───────────────────────────────────────────────────────────────────

@pytest.fixture
def recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Recorded draw-0 journals for every arm the gate knows, in a temp dir."""
    monkeypatch.setattr(redraw_gate, "RESULTS", tmp_path)
    _write(tmp_path / "baselines_loukas_3090.jsonl", [_row(0.51, 0.5, "loukas")])
    _write(tmp_path / "crossing_reddit_long_3090.jsonl",
           [_row(0.51, 0.0, "ward", n_nodes=1500, components=30, isolated=20,
                 largest_fraction=0.97, ceiling_train=1.0, cluster_max=1)])
    _write(tmp_path / "crossing_cap4_3090.jsonl",
           [_row(0.5125, 0.5, "ward", cluster_max=4, size_cap=4)])
    _write(tmp_path / "baselines_jc_3090.jsonl",
           [_row(0.51, 1.0, "algebraic_jc", n_edges=9000),
            _row(0.51, 0.5, "algebraic_jc", n_edges=4000)])
    return tmp_path


def _dry(recorded_dir: Path) -> list[dict]:
    """A dry run that passes: draw 0 equals the recorded rows, draw 1 differs."""
    out = []
    for stem in ("baselines_loukas_3090", "crossing_reddit_long_3090", "crossing_cap4_3090",
                 "baselines_jc_3090"):
        for line in (recorded_dir / f"{stem}.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.append(dict(r, dry_run=True))
            d1 = dict(r, compression_seed=1, edge_fingerprint="fp1", dry_run=True)
            if r["matching"] in ("ward", "algebraic_jc") and r["mix"] > 0:
                d1.update(n_nodes=r["n_nodes"] + 3, n_edges=r["n_edges"] + 50)
            if r["mix"] == 0.0:
                d1.update(components=r["components"] + 2)
            out.append(d1)
    return out


def _check(tmp_path: Path, rows: list[dict], strict: bool = True) -> int:
    path = tmp_path / "gate.dryrun.jsonl"
    _write(path, rows)
    return redraw_gate.check([str(path)], strict)


def test_a_consistent_dry_run_passes(recorded: Path, capsys) -> None:
    assert _check(recorded, _dry(recorded)) == 0
    assert "GATE PASSED" in capsys.readouterr().out


@pytest.mark.parametrize("arm", [("loukas", 0.5, 0.51), ("ward", 0.0, 0.51),
                                 ("ward", 0.5, 0.5125), ("algebraic_jc", 1.0, 0.51),
                                 ("algebraic_jc", 0.5, 0.51)])
def test_a_draw_identical_to_draw_0_is_refused(recorded: Path, arm, capsys) -> None:
    rows = _dry(recorded)
    for r in rows:
        if (r["matching"], r["mix"], r["budget_ratio"]) == arm and r.get("compression_seed") == 1:
            r["edge_fingerprint"] = "fp0"
    assert _check(recorded, rows) == 1
    assert "SAME graph as draw 0" in capsys.readouterr().out


def test_draw_0_that_misses_the_recorded_graph_is_refused(recorded: Path, capsys) -> None:
    rows = _dry(recorded)
    for r in rows:
        if r["matching"] == "ward" and r["mix"] == 0.5 and not r.get("compression_seed"):
            r["n_nodes"] += 3
    assert _check(recorded, rows) == 1
    assert "does not rebuild the recorded graph" in capsys.readouterr().out
    assert _check(recorded, rows, strict=False) == 0


def test_edge_count_is_fixed_for_deletion_and_ours_only(recorded: Path, capsys) -> None:
    rows = _dry(recorded)
    for r in rows:
        if r["mix"] == 0.0 and r.get("compression_seed") == 1:
            r["n_edges"] += 1
    assert _check(recorded, rows) == 1
    assert "edge count" in capsys.readouterr().out
    # JC and Ward redraws already move the edge count in _dry, and pass.


def test_ours_must_keep_its_partition(recorded: Path, capsys) -> None:
    rows = _dry(recorded)
    for r in rows:
        if r["matching"] == "loukas" and r.get("compression_seed") == 1:
            r["ceiling_train"] = 0.97
    assert _check(recorded, rows) == 1
    assert "local variation draws nothing" in capsys.readouterr().out


def test_unreached_rows_and_a_broken_cap_are_refused(recorded: Path, capsys) -> None:
    rows = _dry(recorded)
    rows[0]["reached"] = False
    for r in rows:
        if r["matching"] == "ward" and r["mix"] == 0.5 and r.get("compression_seed") == 1:
            r["cluster_max"] = 5
    assert _check(recorded, rows) == 1
    out = capsys.readouterr().out
    assert "reached=False" in out and "above the cap" in out


def test_an_empty_dry_run_is_refused(tmp_path: Path, recorded: Path) -> None:
    assert redraw_gate.check([str(tmp_path / "nothing.jsonl")], True) == 1
