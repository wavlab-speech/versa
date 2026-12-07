"""Contracts for the optional Jev call-quality metric; no model download."""

import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

from versa.definition import MetricRegistry
from versa.utterance_metrics import jev_nisqa_live as jev


def test_reuses_model_and_preserves_pcm(monkeypatch):
    """Keep one backend for multiple sample rates and release temporary WAVs."""
    setups, inputs = [], []

    def load(config):
        """Record setup and inspect the PCM waveform passed to the SDK."""
        setups.append(config)

        def score(path):
            """Read the exact waveform that a real processor would open."""
            x, rate = sf.read(path)
            inputs.append((Path(path), x, rate))
            return 3.25

        return score

    monkeypatch.setattr(jev, "_load_scorer", load)
    metric = jev.JevNisqaLiveMetric()
    integer = np.array([-32768, 0, 32767] * 400, dtype=np.int16)
    floating = integer.astype(np.float64) / 32768
    assert metric.compute(integer, metadata={"sample_rate": 48000}) == {
        "jev_nisqa_live": 3.25
    }
    assert metric.compute(floating) == {"jev_nisqa_live": 3.25}
    assert len(setups) == 1 and [v[2] for v in inputs] == [48000, 16000]
    for path, samples, _ in inputs:
        np.testing.assert_array_equal(samples, floating)
        assert not path.exists()


@pytest.mark.parametrize(
    "audio,rate",
    [
        ([], 16000),
        ([[0.0], [0.0]], 16000),
        ([np.nan], 16000),
        ([np.inf], 16000),
        ([1.02], 16000),
        ([-32768 / 32767, 0.0], 16000),
        ([True], 16000),
        ([0.0], True),
        ([0.0], 0),
        ([0.0], 16000.5),
    ],
)
def test_invalid_input(monkeypatch, audio, rate):
    """Reject bad audio or sample rates before executing the model."""
    monkeypatch.setattr(jev, "_load_scorer", lambda _: None)
    with pytest.raises(ValueError):
        jev.JevNisqaLiveMetric().compute(audio, metadata={"sample_rate": rate})


def test_missing_sdk(monkeypatch):
    """Explain how to install the optional SDK on first use."""
    monkeypatch.setitem(sys.modules, "qwen_audio_jev", None)
    with pytest.raises(ImportError, match="Jev.*SDK"):
        jev.JevNisqaLiveMetric()


def test_registration():
    """Discover the canonical reference-free score without a backend import."""
    from versa.metric_registry import load_metric_symbol

    registry = MetricRegistry()
    jev.register_jev_nisqa_live_metric(registry)
    meta = registry.get_metadata("jev_nisqa_live")
    assert not meta.auto_install and not meta.requires_reference
    assert not meta.gpu_compatible
    assert load_metric_symbol("JevNisqaLiveMetric") is jev.JevNisqaLiveMetric


@pytest.mark.real_model
@pytest.mark.skipif(
    not os.environ.get("VERSA_JEV_NISQA_EXAMPLE"),
    reason="Set VERSA_JEV_NISQA_EXAMPLE to the published example.wav and prepare both snapshots",
)
def test_published_example():
    """Check the released model and its fixed reference-condition recording on CPU."""
    path = Path(os.environ["VERSA_JEV_NISQA_EXAMPLE"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "f3840d09ae70ee57c427e3c69e5dc09677350d2cec475fd5510bd3805aebd35f"
    )
    wave, rate = sf.read(path)
    score = jev.JevNisqaLiveMetric().compute(wave, metadata={"sample_rate": rate})
    # The released SDK on this WAV in CPU FP32 with the fixed head gives 3.28729.
    assert score["jev_nisqa_live"] == pytest.approx(3.28729, abs=0.01)
