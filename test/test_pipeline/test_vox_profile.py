"""Verify the Vox-Profile adapter's official head contracts without weights."""

import json
import os
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from versa.bin import scorer
from versa.metric_discovery import create_metric_discovery_registry
from versa.metric_registry import register_metric_for_config
from versa.utterance_metrics import vox_profile as vp


def _logits(count, selected):
    """Make a single-example classifier output with a clear winning class."""
    logits = torch.full((1, count), -2.0)
    logits[0, selected] = 3.0
    return logits


@pytest.fixture
def mock_backend(monkeypatch):
    """Capture model selection, window lengths, and inference mode."""
    loaded, lengths = {}, {}
    outputs = {
        "broad_accent": (_logits(3, 1),),
        "narrow_accent": _logits(16, 15),
        "voice_quality": _logits(25, 5),
        "fluency": (_logits(2, 1), _logits(5, 2)),
        "emotion": (_logits(9, 4), None, None, None, None),
        "emotion_dim": (torch.tensor([0.2]), torch.tensor([0.4]), torch.tensor([0.6])),
        "age_sex": (torch.tensor([0.35]), _logits(2, 0)),
    }

    def load_head(trait, revision, cache_dir, device):
        loaded[trait] = (revision, device)
        lengths[trait] = []

        def predict(waveform):
            assert not torch.is_grad_enabled()
            assert waveform.ndim == 2 and waveform.shape[0] == 1
            assert 48000 <= waveform.shape[1] <= 240000
            lengths[trait].append(waveform.shape[1])
            return outputs[trait]

        return predict

    monkeypatch.setattr(vp, "_load_head", load_head)
    backend = ModuleType("vox_profile")
    backend.__spec__ = ModuleSpec("vox_profile", loader=None, is_package=True)
    monkeypatch.setitem(sys.modules, "vox_profile", backend)
    return loaded, lengths


def test_all_heads_through_standard_scorer(tmp_path, monkeypatch, mock_backend):
    """Discover, score and serialize every released head through the normal CLI."""
    registry = create_metric_discovery_registry()
    metadata = registry.get_metadata("vox_profile")
    assert not metadata.requires_reference and metadata.gpu_compatible
    register_metric_for_config(registry, "voxprofile")
    assert registry.get_metric("vox_profile") is vp.VoxProfileMetric

    audio_path = tmp_path / "stereo.wav"
    sample = np.tile([-0.3, 0.3], 63000)
    sf.write(audio_path, np.column_stack((sample, sample / 2)), 8000)
    scp = tmp_path / "wav.scp"
    scp.write_text(f"utt {audio_path}\n")
    config = tmp_path / "score.yaml"
    config.write_text(
        yaml.safe_dump(
            [
                {
                    "name": "vox_profile",
                    "traits": list(vp.HEADS),
                    "include_segments": True,
                    "cache_dir": str(tmp_path / "cache"),
                    "model_revisions": {"emotion": "a-test-revision"},
                }
            ]
        )
    )
    output = tmp_path / "result.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "versa-score",
            "--pred",
            str(scp),
            "--io",
            "soundfile",
            "--score_config",
            str(config),
            "--output_file",
            str(output),
            "--strict",
        ],
    )
    scorer.main()
    row = json.loads(output.read_text())
    profile = row["vox_profile"]
    assert set(profile) == set(vp.HEADS)
    assert profile["broad_accent"]["label"] == "North America"
    assert profile["narrow_accent"]["label"] == "Welsh"
    assert profile["voice_quality"]["labels"] == ["raspy"]
    assert profile["emotion"]["label"] == "Happiness"
    assert profile["emotion_dim"]["arousal"] == pytest.approx(0.2)
    assert profile["emotion_dim"]["valence"] == pytest.approx(0.4)
    assert profile["emotion_dim"]["dominance"] == pytest.approx(0.6)
    assert profile["age_sex"]["age_years"] == pytest.approx(35)
    assert profile["age_sex"]["sex_label"] == "Female"
    assert profile["fluency"]["label"] == "Disfluent"
    assert profile["fluency"]["disfluency_labels"] == ["Sound Repetition"]
    assert sum(profile["emotion"]["probabilities"].values()) == pytest.approx(1)
    assert profile["voice_quality"]["segments"][-1]["end"] == pytest.approx(15.75)
    assert profile["fluency"]["segments"][-1]["end"] == pytest.approx(15.75)
    loaded, lengths = mock_backend
    assert loaded["emotion"] == ("a-test-revision", "cpu")
    assert lengths["voice_quality"] == [126000, 126000]
    assert len(lengths["fluency"]) == 14 and set(lengths["fluency"]) == {48000}


def test_default_and_short_audio(tmp_path, mock_backend):
    """Default to one head and reject audio outside the minimum training window."""
    metric = vp.VoxProfileMetric({"cache_dir": str(tmp_path)})
    assert set(mock_backend[0]) == {"voice_quality"}
    result = metric.compute(np.ones(48000))["vox_profile"]["voice_quality"]
    assert result["window_count"] == 1 and "segments" not in result
    with pytest.raises(ValueError, match="at least 3 seconds"):
        metric.compute(np.ones(47999))
    with pytest.raises(ValueError, match="finite"):
        metric.compute(np.full(48000, np.nan))


@pytest.mark.parametrize("traits", [[], "emotion", ["missing"], ["emotion", "emotion"]])
def test_validate_trait_selection(traits):
    """Reject invalid selections before loading an optional backend."""
    with pytest.raises(ValueError, match="traits"):
        vp.VoxProfileMetric({"traits": traits})


def test_load_namespaced_wrapper(monkeypatch, tmp_path):
    """Call the packaged wrapper with the correct model and revision on setup."""

    class Model:
        def to(self, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

    def from_pretrained(name, **kwargs):
        assert name == "tiantiaf/wavlm-large-speech-flow"
        assert kwargs == {"revision": "test", "cache_dir": tmp_path}
        return Model()

    def import_wrapper(path):
        assert path == "vox_profile.model.fluency.wavlm_fluency"
        return SimpleNamespace(
            WavLMWrapper=SimpleNamespace(from_pretrained=from_pretrained)
        )

    monkeypatch.setattr(vp, "import_module", import_wrapper)
    assert isinstance(vp._load_head("fluency", "test", tmp_path, "cpu"), Model)


def test_aggregation_and_multilabel_decisions():
    """Average probabilities before choosing labels, and reject wrong head widths."""
    predicted = [
        {
            "probabilities": {"Fluent": 0.8, "Disfluent": 0.2},
            "disfluency_probabilities": {"Block": 0.95},
        },
        {
            "probabilities": {"Fluent": 0.6, "Disfluent": 0.4},
            "disfluency_probabilities": {"Block": 0.85},
        },
    ]
    result = vp._describe("fluency", vp._mean_predictions(predicted))
    assert result["label"] == "Fluent"
    assert result["disfluency_probabilities"]["Block"] == pytest.approx(0.9)
    assert result["disfluency_labels"] == []
    with pytest.raises(ValueError, match="logits"):
        vp._probabilities(torch.ones(1, 2), vp.EMOTIONS)


@pytest.mark.real_model
@pytest.mark.skipif(
    os.environ.get("VERSA_RUN_REAL_MODEL_TESTS") != "1",
    reason="Set VERSA_RUN_REAL_MODEL_TESTS=1 for checkpoint-backed inference",
)
def test_voice_quality_real_model():
    """Compare the adapter and direct released voice-quality head probabilities."""
    path = Path(__file__).resolve().parents[1] / "test_samples/test1/test.wav"
    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    audio = np.tile(waveform.mean(axis=1), 4)
    metric = vp.VoxProfileMetric()
    device_audio = vp._prepare_audio(audio, rate).unsqueeze(0)
    with torch.inference_mode():
        direct = metric.models["voice_quality"](device_audio).sigmoid()[0]
    profile = metric.compute(audio, metadata={"sample_rate": rate})["vox_profile"]
    assert profile["voice_quality"]["window_count"] == 1
    assert list(profile["voice_quality"]["probabilities"].values()) == pytest.approx(
        direct.tolist(), abs=1e-5
    )
