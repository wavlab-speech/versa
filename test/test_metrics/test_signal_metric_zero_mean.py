#!/usr/bin/env python3

#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Tests for the zero_mean option of the signal metrics."""

import numpy as np
import pytest

from versa.sequence_metrics.signal_metric import SignalMetric


def _pair(offset):
    """Return a zero-mean reference and a noisy estimate shifted by offset."""
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(16000)
    ref -= ref.mean()
    noise = rng.standard_normal(16000)
    noise -= noise.mean()
    return ref + 0.1 * noise + offset, ref


def test_zero_mean_is_off_by_default():
    """Existing configurations keep their scores."""
    est, ref = _pair(offset=0.5)
    default = SignalMetric().compute(est, ref)
    assert default == SignalMetric(config={"zero_mean": False}).compute(est, ref)
    # The offset counts as distortion: 10 * log10(1 / (0.1**2 + 0.5**2)) dB.
    assert default["si_snr"] == pytest.approx(5.85, abs=0.1)


def test_zero_mean_ignores_an_offset_in_si_snr_only():
    """An offset leaves SI-SNR unchanged, and the other scores do not move."""
    metric = SignalMetric(config={"zero_mean": True})
    est, ref = _pair(offset=0.0)
    shifted, _ = _pair(offset=0.5)

    scores = metric.compute(shifted, ref)

    assert scores["si_snr"] == pytest.approx(metric.compute(est, ref)["si_snr"], 1e-4)
    assert scores["si_snr"] == pytest.approx(20.0, abs=0.1)
    default = SignalMetric().compute(shifted, ref)
    for key in ("sdr", "sir", "sar", "ci_sdr"):
        assert scores[key] == default[key]


def test_zero_mean_applies_to_each_source():
    """Each source has its own mean, also after the sources are reordered."""
    est0, ref0 = _pair(offset=0.5)
    ref1 = ref0[::-1].copy()
    est1 = est0[::-1] - 1.0
    metric = SignalMetric(config={"zero_mean": True, "compute_permutation": True})

    scores = metric.compute(np.stack([est1, est0]), np.stack([ref0, ref1]))

    assert scores["permutation"] == [1, 0]
    assert scores["si_snr_src0"] == pytest.approx(20.0, abs=0.1)
    assert scores["si_snr_src1"] == pytest.approx(20.0, abs=0.1)
