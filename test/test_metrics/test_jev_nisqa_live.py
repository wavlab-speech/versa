"""Contracts for the optional Jev call-quality metric; no model download."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import soundfile as sf

from versa.definition import MetricRegistry
from versa.utterance_metrics import jev_nisqa_live as jev


def test_reuses_model_and_preserves_pcm(monkeypatch):
    """Keep one backend for multiple sample rates and release temporary WAVs."""
    setups, inputs = [], []

    def load(**config):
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
    monkeypatch.setattr(jev, "_load_scorer", lambda **kw: None)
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


def test_validate_checkpoint_parameters(monkeypatch):
    """Discover all supported keys from _setup and reject a misspelled one."""
    from versa import config_validation

    registry = MetricRegistry()
    jev.register_jev_nisqa_live_metric(registry)
    monkeypatch.setattr(config_validation, "_dependency_available", lambda _: True)
    config = dict(
        name="jev_nisqa_live",
        checkpoint="base",
        decision_head="head",
        cache_dir="cache",
    )
    config_validation.validate_score_config([config], registry=registry, use_gt=False)
    with pytest.raises(
        config_validation.ScoreConfigValidationException, match="checkpiont"
    ):
        config_validation.validate_score_config(
            [dict(config, checkpiont="typo")], registry=registry
        )


@pytest.mark.parametrize("local", [True, False])
def test_sdk_initialization(tmp_path, monkeypatch, local):
    """Check local overrides, pinned offline lookups and head identity without an SDK."""
    spec = dict(task="score", sha256=jev.HEAD_SHA, base_receipt_sha256=jev.BASE_RECEIPT)
    base, head = tmp_path / "base", tmp_path / "head"
    path = head / "decision-head.json"
    download = Mock(side_effect=[str(base), str(head)])
    read = Mock(return_value=spec)
    load = Mock()
    processor = Mock()
    modules = {
        "huggingface_hub": dict(snapshot_download=download),
        "qwen_audio_jev": dict(JevProcessor=processor),
        "qwen_audio_jev.decision_head": dict(read_descriptor=read),
        "qwen_audio_jev.hf.inference": dict(load_inference_model=load),
        "qwen_audio_jev.hf.streaming_jev": dict(probabilities_for=Mock()),
        "qwen_audio_jev.protocol": dict(answer_for=Mock()),
    }
    for module, attrs in modules.items():
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(**attrs))
    cache = tmp_path / "cache"
    monkeypatch.setenv("VERSA_HF_CACHE_DIR", str(cache))
    configure = Mock(return_value=cache)
    monkeypatch.setattr(jev, "configure_huggingface_cache", configure)
    overrides = dict(checkpoint=str(base), decision_head=str(path))
    jev.JevNisqaLiveMetric(overrides if local else {})
    if local:
        download.assert_not_called()
        configure.assert_not_called()
    else:
        configure.assert_called_with(str(cache))
        assert download.call_args_list == [
            call(
                jev.BASE_REPO,
                revision=jev.BASE_REV,
                cache_dir=cache,
                local_files_only=True,
            ),
            call(
                jev.HEAD_REPO,
                revision=jev.HEAD_REV,
                cache_dir=cache,
                local_files_only=True,
            ),
        ]
    read.assert_called_once_with(path)
    load.assert_called_once_with(base, "cpu", decision_head=spec)
    load.return_value.eval.assert_called_once_with()
    processor.from_pretrained.assert_called_once_with(base)
    read.return_value = dict(spec, base_receipt_sha256="wrong-base")
    with pytest.raises(ValueError, match="published Jev"):
        jev.JevNisqaLiveMetric(overrides)
    assert load.call_count == 1
