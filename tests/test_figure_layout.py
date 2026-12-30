"""Regression checks for clipped depth curves and scaled figure typography."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("peak", [0.71, 1.4])
def test_all_depth_samples_remain_in_view(monkeypatch, peak):
    import figures
    from matplotlib.figure import Figure

    def load(name):
        budget = 0.6 if "arxiv" in name else 0.5
        rows = [
            {"reached": True, "matching": "ward", "budget_ratio": budget,
             "mix": mix, "depth": {"degree": [
                 {"depth": k, "propagation_error": peak * k / 8 if mix == 0
                  else (0.0001 if mix == 1 else 0.02) / k}
                 for k in range(1, 9)]}}
            for mix in (0, 0.5, 1)
        ]
        return rows, {}

    captured = []
    monkeypatch.setattr(figures, "load", load)
    monkeypatch.setattr(figures, "save", lambda fig, path: captured.append(fig))
    monkeypatch.setattr(figures, "save_panels",
                        lambda fig, path, rows, strip=None: captured.append(fig) or [str(path)])
    monkeypatch.setattr(Figure, "tight_layout", lambda *args, **kwargs: None)
    figures.fig_depth()
    try:
        for ax in captured[0].axes:
            lo, hi = ax.get_ylim()
            for line in ax.lines:
                assert len(line.get_ydata()) == 8
                assert all(lo < value < hi for value in line.get_ydata())
        assert captured[0].axes[0].get_ylim() == captured[0].axes[1].get_ylim()
    finally:
        figures.plt.close(captured[0])


def test_pdf_width_preserves_label_sizes_and_external_annotations(tmp_path):
    for program in ("xelatex", "fc-match", "pdfinfo", "pdftotext", "pdftocairo"):
        if not shutil.which(program):
            pytest.skip(f"Figure export requires {program}")
    family = subprocess.check_output(
        ["fc-match", "-f", "%{family}", "Times New Roman"], text=True
    )
    if "Times New Roman" not in family.split(","):
        pytest.skip("Figure export requires Times New Roman")

    import figstyle

    figstyle.use_style()
    fig, ax = figstyle.plt.subplots(figsize=(figstyle.TEXTWIDTH, 2.5))
    ax.plot([0, 1], [0, 1])
    ax.text(0.5, 1.15, "External annotation", ha="center", transform=ax.transAxes)
    target = tmp_path / "figure"
    figstyle.save(fig, target)
    info = subprocess.check_output(["pdfinfo", str(target.with_suffix(".pdf"))], text=True)
    width = float(re.search(r"Page size:\s+([\d.]+)", info).group(1))
    assert width == pytest.approx(158 / 25.4 * 72, abs=0.02)
    text = subprocess.check_output(
        ["pdftotext", str(target.with_suffix(".pdf")), "-"], text=True
    )
    assert "External annotation" in text


def test_panels_split_at_half_the_authored_width(tmp_path):
    """Each panel of a two-panel figure is exported at half of 158 mm."""
    for program in ("xelatex", "fc-match", "pdfinfo"):
        if not shutil.which(program):
            pytest.skip(f"Figure export requires {program}")
    family = subprocess.check_output(
        ["fc-match", "-f", "%{family}", "Times New Roman"], text=True
    )
    if "Times New Roman" not in family.split(","):
        pytest.skip("Figure export requires Times New Roman")

    import figstyle

    figstyle.use_style()
    fig, axes = figstyle.plt.subplots(1, 2, figsize=(figstyle.TEXTWIDTH, 2.5))
    for ax in axes:
        ax.plot([0, 1], [0, 1])
        ax.set_ylabel("label")
    fig.tight_layout(w_pad=3.0)
    paths = figstyle.save_panels(fig, tmp_path / "figure", [axes])
    assert [Path(p).name for p in paths] == ["figure_a.pdf", "figure_b.pdf"]
    for path in paths:
        info = subprocess.check_output(["pdfinfo", path], text=True)
        width = float(re.search(r"Page size:\s+([\d.]+)", info).group(1))
        assert width == pytest.approx(158 / 25.4 * 72 / 2, abs=0.02)


def test_the_typeface_is_chosen_by_the_environment(monkeypatch):
    import figstyle

    monkeypatch.delenv("HGC_FIGURE_TYPEFACE", raising=False)
    figstyle.use_style()
    assert figstyle.plt.rcParams["font.serif"] == ["Times New Roman"]
    assert figstyle.plt.rcParams["pgf.texsystem"] == "xelatex"
    monkeypatch.setenv("HGC_FIGURE_TYPEFACE", "latin-modern")
    figstyle.use_style()
    assert figstyle.plt.rcParams["pgf.texsystem"] == "pdflatex"
    assert "Times" not in figstyle.plt.rcParams["pgf.preamble"]
    monkeypatch.setenv("HGC_FIGURE_TYPEFACE", "comic")
    with pytest.raises(ValueError, match="comic"):
        figstyle.typeface()


@pytest.mark.parametrize("label, changes", [("0.5", False), ("a label far too wide", True)])
def test_a_panel_is_narrowed_only_when_it_overruns_its_cell(monkeypatch, tmp_path, label, changes):
    for program in ("pdflatex", "pdftocairo", "kpsewhich"):
        if not shutil.which(program):
            pytest.skip(f"Figure export requires {program}")
    if subprocess.run(["kpsewhich", "lmodern.sty"], capture_output=True).returncode:
        pytest.skip("Figure export requires Latin Modern")

    import figstyle

    monkeypatch.setenv("HGC_FIGURE_TYPEFACE", "latin-modern")
    figstyle.use_style()
    fig, (ax, bx) = figstyle.plt.subplots(1, 2, figsize=(figstyle.TEXTWIDTH, 2.0))
    ax.set_position([0.10, 0.2, 0.36, 0.7])
    bx.set_position([0.62, 0.2, 0.30, 0.7])
    ax.set_yticks([0.5], [label])
    before = ax.get_position().bounds
    figstyle.fit_cell(fig, ax, 2)
    after = ax.get_position().bounds
    assert (after != before) is changes
    assert after[:2] == before[:2] and after[3] == before[3]
    width = ax.get_tightbbox(fig.canvas.get_renderer()).width / fig.dpi
    assert width + 2 * figstyle.plt.rcParams["savefig.pad_inches"] <= figstyle.TEXTWIDTH / 2
    figstyle.plt.close(fig)
