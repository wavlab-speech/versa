"""CAL-MOS adapter contracts without downloading pretrained models."""

from types import SimpleNamespace
from unittest.mock import Mock
import sys

import numpy as np
import pytest
import torch

from versa.definition import MetricRegistry
from versa.utterance_metrics import calmos


class Model:
    inference_device = "cpu"
    config = SimpleNamespace(mos_min=1, mos_max=5)

    def __init__(self, scores):
        self.scores = scores

    def feature_extractor(self, waveforms, **kwargs):
        assert len(waveforms) == 1
        assert waveforms[0].shape == (16000,)
        assert kwargs == dict(
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        return {
            "input_features": torch.ones(1, 50, 160),
            "attention_mask": torch.ones(1, 50),
            "ignored": "metadata",
        }

    def __call__(self, **inputs):
        assert not torch.is_grad_enabled()
        assert set(inputs) == {"input_features", "attention_mask"}
        return SimpleNamespace(scores=torch.tensor(self.scores))


@pytest.mark.parametrize("rate", [8000, 16000, 48000])
@pytest.mark.parametrize("raw,expected", [(3.25, 3.25), (-2.0, 1.0), (7.0, 5.0)])
def test_preprocessing_and_clipping(rate, raw, expected):
    assert calmos.calmos_calculate(Model([raw]), np.zeros(rate), rate) == {
        "calmos_mos": expected
    }


@pytest.mark.parametrize("audio", [[], [[0.0]], [float("nan")], [float("inf")]])
def test_invalid_audio(audio):
    with pytest.raises(ValueError, match="mono waveform"):
        calmos.calmos_calculate(None, audio, 16000)


@pytest.mark.parametrize("rate", [True, 0, -1, 16000.5])
def test_invalid_rate(rate):
    with pytest.raises(ValueError, match="sample rate"):
        calmos.calmos_calculate(None, [0.0], rate)


@pytest.mark.parametrize("scores", [[], [1.0, 2.0], [float("nan")], [float("inf")]])
def test_invalid_output(scores):
    with pytest.raises(ValueError, match="invalid MOS"):
        calmos.calmos_calculate(Model(scores), np.zeros(16000), 16000)


def test_setup_pins_nested_backbone(monkeypatch):
    snapshot = Mock(return_value="/cache/snapshots/pinned-encoder")
    config = SimpleNamespace(backbone_name=calmos.BACKBONE_ID)
    auto_config = SimpleNamespace(from_pretrained=Mock(return_value=config))
    model = Mock()
    model.to.return_value = model
    model.eval.return_value = model
    auto_model = SimpleNamespace(from_pretrained=Mock(return_value=model))
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoConfig=auto_config, AutoModel=auto_model),
    )
    assert calmos.calmos_setup() is model
    assert snapshot.call_args.kwargs["revision"] == calmos.BACKBONE_REVISION
    assert config.backbone_name == snapshot.return_value
    assert (
        auto_config.from_pretrained.call_args.kwargs["revision"]
        == calmos.MODEL_REVISION
    )
    assert auto_model.from_pretrained.call_args.kwargs == dict(
        revision=calmos.MODEL_REVISION,
        code_revision=calmos.MODEL_REVISION,
        trust_remote_code=True,
        config=config,
    )
    model.to.assert_called_once_with("cpu")
    model.eval.assert_called_once_with()


def test_discovery_and_compute(monkeypatch):
    from versa.metric_registry import load_metric_symbol

    registry = MetricRegistry()
    calmos.register_calmos_metric(registry)
    assert registry.get_metric("calmos") is calmos.CalmosMetric
    assert load_metric_symbol("CalmosMetric") is calmos.CalmosMetric
    assert registry.get_metadata("calmos").requires_reference is False
    monkeypatch.setattr(calmos, "calmos_setup", lambda _: Model([3.0]))
    metric = calmos.CalmosMetric({})
    assert metric.compute(np.zeros(8000), metadata={"sample_rate": 8000}) == {
        "calmos_mos": 3.0
    }
