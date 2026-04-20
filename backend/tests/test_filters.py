from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing.filters import lowpass_filter
from src.preprocessing.outlier_rejection import reject_outliers_dataframe


def test_lowpass_filter_reduces_high_frequency_energy():
    fs = 200.0
    t = np.arange(0, 2, 1 / fs)
    signal = np.sin(2 * np.pi * 1.0 * t) + 0.6 * np.sin(2 * np.pi * 40.0 * t)

    filtered = lowpass_filter(signal, sample_rate_hz=fs, cutoff_hz=5.0, order=2)

    assert np.std(filtered) < np.std(signal)


def test_outlier_rejection_marks_spike():
    df = pd.DataFrame({"x": [0.0, 0.0, 0.0, 100.0, 0.0]})
    cleaned, outlier_count = reject_outliers_dataframe(df, columns=["x"], sigma_threshold=3.0)

    assert outlier_count >= 1
    assert np.isnan(cleaned["x"].iloc[3])
