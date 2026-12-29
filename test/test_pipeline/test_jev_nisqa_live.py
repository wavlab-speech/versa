"""Exercise discovery and input routing without downloading the optional model."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from versa.scorer_shared import (
    VersaScorer,
    audio_loader_setup,
    configure_metric_cache_dirs,
)
from versa.utterance_metrics import jev_nisqa_live


def test_scorer_keeps_one_backend_for_two_rates(tmp_path, monkeypatch):
    """Send two mono files through the example YAML and the default registry."""
    cfg = yaml.safe_load(Path("egs/separate_metrics/jev_nisqa_live.yaml").read_text())
    inputs, loads = {}, []

    def load(**config):
        """Report the waveform length after it passes through the file scorer."""
        loads.append(config)

        def score(path):
            """A deterministic stand-in for the optional model."""
            info = sf.info(path)
            return 1.0 + info.frames / info.samplerate

        return score

    monkeypatch.setattr(jev_nisqa_live, "_load_scorer", load)
    for rate, seconds in [(8000, 1), (48000, 2)]:
        path = tmp_path / f"{rate}.wav"
        sf.write(path, np.tile([0.125, -0.125], rate * seconds // 2), rate)
        inputs[str(rate)] = str(path)
    scorer = VersaScorer()
    suite = scorer.load_metrics(
        configure_metric_cache_dirs(cfg, tmp_path), use_gt=False, use_gpu=False
    )
    rows = scorer.score_utterances(inputs, suite, io="soundfile")
    assert len(loads) == 1 and Path(loads[0]["cache_dir"]) == tmp_path / "huggingface"
    assert sorted(float(row["jev_nisqa_live"]) for row in rows) == [2.0, 3.0]


@pytest.mark.parametrize("bits", [16, 24, 32])
@pytest.mark.parametrize("stereo", [False, True])
def test_kaldi_pcm_matches_soundfile(tmp_path, monkeypatch, bits, stereo):
    """Keep every signed PCM bit and the first channel in both audio readers."""
    scale = 1 << (bits - 1)
    dtype = np.int16 if bits == 16 else np.int32
    pcm = np.tile(np.array([-scale, -13, 0, 3217, scale - 1], dtype=dtype), 1000)
    expected = pcm.astype(np.float64) / scale
    if bits == 24:
        # libsndfile stores 24-bit samples in the high bits of an int32.
        pcm <<= 8
    if stereo:
        pcm = np.column_stack((pcm, np.zeros_like(pcm)))
    observed = []

    def score(path):
        """Capture the PCM delivered to the real frontend."""
        observed.append(sf.read(path))
        return 3.25

    monkeypatch.setattr(jev_nisqa_live, "_load_scorer", lambda **config: score)
    scorer = VersaScorer()
    metrics = scorer.load_metrics(
        [{"name": "jev_nisqa_live"}], use_gt=False, use_gpu=False
    )
    wav = tmp_path / "full-scale.wav"
    sf.write(wav, pcm, 16000, subtype=f"PCM_{bits}")
    scp = tmp_path / "wav.scp"
    scp.write_text(f"high {wav}\n")
    for io in ["kaldi", "soundfile"]:
        inputs = audio_loader_setup(str(scp), io)
        rows = scorer.score_utterances(inputs, metrics, io=io)
        assert rows[0]["jev_nisqa_live"] == 3.25
    assert len(observed) == 2
    for samples, rate in observed:
        assert rate == 16000
        np.testing.assert_array_equal(samples, expected)


def test_reference_alignment_does_not_change_jev(tmp_path, monkeypatch):
    """Send the original prediction to Jev and aligned signals to a paired metric."""
    from versa import scorer_shared
    from versa.definition import BaseMetric, MetricSuite

    received = []
    aligned = []

    def load(**kwargs):
        """Record exactly what the SDK would read from disk."""

        def score(path):
            """Use the rate as a visible proxy for the model input."""
            waveform, rate = sf.read(path)
            received.append((rate, waveform))
            return rate / 16000

        return score

    class Paired(BaseMetric):
        """Record inputs after normal pairwise sample rate alignment."""

        def _setup(self):
            """The probe needs no weights."""

        def get_metadata(self):
            """Use an existing paired metric descriptor."""
            from versa.metric_metadata import _stoi_metadata

            return _stoi_metadata("stoi", False)

        def compute(self, predictions, references=None, metadata=None):
            """Return a scalar after capturing the aligned pair."""
            aligned.append((metadata["sample_rate"], predictions, references))
            return 0.75

    monkeypatch.setattr(jev_nisqa_live, "_load_scorer", load)
    jev = jev_nisqa_live.JevNisqaLiveMetric()
    scorer = VersaScorer()
    name = "jev_nisqa_live"
    mixed = MetricSuite({"stoi": Paired(), name: jev})
    monkeypatch.setattr(scorer_shared, "_worker_metric_suite", mixed)
    prediction = np.tile(np.array([-32768, 32767, 3, 0], dtype=np.int16), 12000)
    reference = np.tile(np.array([-2048, 2048], dtype=np.int16), 8000)
    path, ref = tmp_path / "pred.wav", tmp_path / "ref.wav"
    sf.write(path, prediction, 48000)
    sf.write(ref, reference, 16000)
    for io, gen, gt in [
        ("soundfile", str(path), str(ref)),
        ("kaldi", (48000, prediction), (16000, reference)),
    ]:
        alone = scorer.score_utterances({"x": gen}, MetricSuite({name: jev}), io=io)[0]
        together = scorer.score_utterances({"x": gen}, mixed, {"x": gt}, io=io)[0]
        worker = scorer_shared._score_utterance_worker(
            ("x", gen, gt, None, io, None, None)
        )
        assert alone[name] == together[name] == worker[name] == 3.0
        assert together["stoi"] == worker["stoi"] == 0.75
    assert len(received) == 6 and len(aligned) == 4
    for rate, audio in received:
        assert rate == 48000
        np.testing.assert_array_equal(audio, prediction.astype(np.float64) / 32768)
    for rate, pred, gt in aligned:
        assert rate == len(pred) == len(gt) == 16000
