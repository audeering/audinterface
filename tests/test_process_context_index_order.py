import numpy as np
import pandas as pd

import audformat

import audinterface
from audinterface.core import process_with_context


def test_process_context_preserves_interleaved_rows_and_ignores_unused_levels(
    monkeypatch,
):
    files = []
    calls = []

    def read_audio(file, *, root=None):
        files.append(file)
        return np.zeros((1, 20)), 10

    def process_func(signal, sampling_rate, starts, ends, *, file, idx):
        calls.append((file, idx))
        return [(file, int(start)) for start in starts]

    monkeypatch.setattr(process_with_context.utils, "read_audio", read_audio)
    index = audformat.segmented_index(
        ["b", "a", "b", "not-a-file"],
        pd.to_timedelta([0, 0, 1, 0], unit="s"),
        pd.to_timedelta([1, 1, 2, 1], unit="s"),
    )[:3]
    interface = audinterface.ProcessWithContext(process_func=process_func)
    result = interface.process_index(index)

    assert result.index.equals(index)
    assert result.tolist() == [("b", 0), ("a", 0), ("b", 10)]
    assert files == ["a", "b"]
    assert calls == [("a", 0), ("b", 1)]
