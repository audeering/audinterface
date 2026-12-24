import numpy as np
import pandas as pd
import pytest

import audformat

import audinterface


@pytest.mark.parametrize("with_features", [False, True])
def test_process_table_preserves_mixed_numeric_labels(monkeypatch, with_features):
    source = audformat.segmented_index(["input"], ["0s"], ["2s"])
    large_id = 2**53 + 1
    table = pd.DataFrame({"recording_id": [large_id], "quality": [0.5]}, index=source)
    segments = audinterface.utils.signal_index(["0s", "1s"], ["1s", "2s"])
    if with_features:
        interface = audinterface.SegmentWithFeature(["value"])
        data = pd.Series(
            [np.array([0.1]), np.array([0.2])], index=segments, dtype=object
        )
    else:
        interface = audinterface.Segment()
        data = segments
    monkeypatch.setattr(
        interface.process,
        "process_index",
        lambda *args, **kwargs: pd.Series([data], index=source, dtype=object),
    )

    result = interface.process_table(table)

    assert result["recording_id"].tolist() == [large_id, large_id]
    assert result["recording_id"].dtype == table["recording_id"].dtype
    assert result["quality"].tolist() == [0.5, 0.5]
    if with_features:
        assert result["value"].tolist() == [0.1, 0.2]
