"""The Ward signal of a wide graph, built a snapshot at a time.

`_ward_signal` stacks nine propagated snapshots of the full feature matrix
before projecting them, which on Coauthor-Physics (8,415 columns) is 10.4 GB
and runs the 8 GB RTX 4060 Laptop GPU out of memory. The projection is
linear, so it can be applied to each snapshot with its own block of the same
random matrix and summed. That path is used only above a fixed size, so every
graph below it keeps the stacked path and its partitions bit for bit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from hgc.graphs import stochastic_block  # noqa: E402


def test_the_streamed_signal_equals_the_stacked_one() -> None:
    from gnn import _ward_signal

    g = stochastic_block(n=200, d=40, seed=5)
    cpu = torch.device("cpu")

    stacked = _ward_signal(g, cpu, depth=8, dim=16, stream_above_bytes=None)
    streamed = _ward_signal(g, cpu, depth=8, dim=16, stream_above_bytes=0)

    assert torch.allclose(stacked, streamed, rtol=1e-5, atol=1e-6)


def test_a_graph_under_the_threshold_keeps_the_stacked_path_bit_for_bit() -> None:
    from gnn import WARD_STREAM_BYTES, _ward_signal

    g = stochastic_block(n=200, d=40, seed=5)
    cpu = torch.device("cpu")

    assert WARD_STREAM_BYTES == 2 * 1024 ** 3
    assert torch.equal(_ward_signal(g, cpu, depth=8, dim=16),
                       _ward_signal(g, cpu, depth=8, dim=16, stream_above_bytes=None))
