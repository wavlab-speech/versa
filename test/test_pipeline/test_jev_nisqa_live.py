"""Exercise discovery and input routing without downloading the optional model."""

from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from versa.scorer_shared import VersaScorer, configure_metric_cache_dirs
from versa.utterance_metrics import jev_nisqa_live


def test_scorer_keeps_one_backend_for_two_rates(tmp_path, monkeypatch):
    """Send two mono files through the example YAML and the default registry."""
    cfg = yaml.safe_load(Path("egs/separate_metrics/jev_nisqa_live.yaml").read_text())
    inputs, loads = {}, []

    def load(config):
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
