#!/usr/bin/env python3

#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""Tests for the source language of the OWSM error rates."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from versa.corpus_metrics import owsm_wer

TOKENS = ["<sos>", "<abk>", "<eng>", "<jpn>", "<kor>", "<zul>", "<asr>", "a"]


class DummyDecoder:
    """Return fixed scores whose best symbol is no language, followed by Korean."""

    def batch_score(self, ys, states, xs):
        """Score the first symbol after the start symbol."""
        assert ys.tolist() == [[TOKENS.index("<sos>")]]
        return torch.tensor([[0.0, 1.0, 2.0, 1.0, 5.0, 1.0, 9.0, 9.0]]), states


class DummySpeech2Text:
    """Record the language symbol that is used for recognition."""

    def __init__(self):
        """Expose the attributes of ESPnet's Speech2Text used by the metric."""
        self.device = "cpu"
        self.dtype = "float32"
        self.beam_search = SimpleNamespace(beam_size=1)
        self.s2t_model = SimpleNamespace(
            token_list=TOKENS,
            sos=TOKENS.index("<sos>"),
            decoder=DummyDecoder(),
            encode=lambda speech, speech_lengths: (speech[:, None, :4], speech_lengths),
        )
        self.lang_syms = []

    def __call__(self, speech, text_prev, lang_sym, task_sym):
        """Return one hypothesis in the format of Speech2Text."""
        self.lang_syms.append(lang_sym)
        return [(f"{lang_sym}{task_sym} a", [], [], "a", None)]


@pytest.fixture
def model(monkeypatch):
    """Replace the OWSM model and its text cleaner."""
    model = DummySpeech2Text()
    monkeypatch.setattr(
        owsm_wer, "Speech2Text", SimpleNamespace(from_pretrained=lambda **kwargs: model)
    )
    monkeypatch.setattr(owsm_wer, "TextCleaner", lambda name: lambda text: text)
    return model


@pytest.mark.parametrize(
    "config, lang_sym",
    [({}, "<eng>"), ({"src_lang": "jpn"}, "<jpn>"), ({"src_lang": "none"}, "<kor>")],
)
def test_source_language(model, config, lang_sym):
    """The default is English, and none detects the language."""
    metric = owsm_wer.OwsmWerMetric({"cache_dir": None, "use_gpu": False, **config})

    scores = metric.compute(np.zeros(16000), metadata={"text": "a"})

    assert model.lang_syms == [lang_sym]
    assert scores["owsm_wer_equal"] == 1


def test_unknown_source_language_is_rejected(model):
    """A wrong code fails when the model is loaded, not for each utterance."""
    with pytest.raises(ValueError, match="src_lang='ko'"):
        owsm_wer.OwsmWerMetric({"cache_dir": None, "src_lang": "ko"})
