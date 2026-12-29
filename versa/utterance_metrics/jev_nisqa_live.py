"""Reference-free call quality with the fixed Jev Tiny NISQA Live rating head."""

from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

from versa.definition import BaseMetric, MetricCategory, MetricMetadata, MetricType
from versa.huggingface_cache import configure_huggingface_cache, get_hf_cache_dir

BASE_REPO = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
BASE_REV = "63057b786f90c0faf5a98ffaa285e05c9bb76a5d"
HEAD_REPO = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live"
HEAD_REV = "44048dff53a161e25160577a0824bc8c2974e3dd"
HEAD_SHA = "ec3f5b3d01cb94d9dd961200f5996d574e8259b18f2b2e6edfb3cf3d59f11ffe"
BASE_RECEIPT = "06272070fb934bd781090aa51eb609f36605557d20a7a0ff9f4a4bd1129ee520"
CRITERIA = ["Very poor (1)", "Poor (2)", "Fair (3)", "Good (4)", "Excellent (5)"]
VALUES = [1, 2, 3, 4, 5]


def _load_scorer(*, checkpoint, decision_head, cache_dir):
    """Open local assets or pinned cached snapshots, verify the head and load once."""
    try:
        from qwen_audio_jev import JevProcessor
        from qwen_audio_jev.decision_head import read_descriptor
        from qwen_audio_jev.hf.inference import load_inference_model
        from qwen_audio_jev.hf.streaming_jev import probabilities_for
        from qwen_audio_jev.protocol import answer_for
        import torch
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Install the Jev SDK and its HF extra; see docs/jev_nisqa_live.md"
        ) from exc

    if not checkpoint or not decision_head:
        cache_dir = configure_huggingface_cache(get_hf_cache_dir(cache_dir))

    def cached(repo, revision):
        """Locate a fixed revision without contacting the Hub."""
        return snapshot_download(
            repo,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=True,
        )

    base = Path(checkpoint or cached(BASE_REPO, BASE_REV)).expanduser()
    descriptor = (
        decision_head or Path(cached(HEAD_REPO, HEAD_REV)) / "decision-head.json"
    )
    spec = read_descriptor(Path(descriptor).expanduser())
    if (spec["task"], spec["sha256"], spec["base_receipt_sha256"]) != (
        "score",
        HEAD_SHA,
        BASE_RECEIPT,
    ):
        raise ValueError("Expected the published Jev Tiny NISQA Live decision head")
    model = load_inference_model(base, "cpu", decision_head=spec).eval()
    processor = JevProcessor.from_pretrained(base)

    def score(path):
        """Run the training question and return its native mapped 1–5 score."""
        request = dict(
            audio=[str(path)],
            task="score",
            question_id="quality",
            question="Rate the overall perceptual speech quality from 1 to 5.",
            criteria=CRITERIA,
            score_values=VALUES,
        )
        with torch.inference_mode():
            output = model(**processor(request))
        probabilities = probabilities_for(output, "score", len(VALUES))
        return answer_for("score", CRITERIA, probabilities, score_values=VALUES)[
            "mapped_score"
        ]

    return score


class JevNisqaLiveMetric(BaseMetric):
    """Predict a five-level listening quality rating from a single phone recording."""

    def _setup(self):
        """Load one CPU scorer from local files or the shared offline HF cache."""
        self._score = _load_scorer(
            checkpoint=self.config.get("checkpoint"),
            decision_head=self.config.get("decision_head"),
            cache_dir=self.config.get("cache_dir"),
        )

    def compute(self, predictions, references=None, metadata=None):
        """Rate one mono waveform and return `jev_nisqa_live` (1–5, higher is better).

        Pass normalized floats or signed int16/int32 PCM with a positive integer
        sample_rate in metadata (default 16000). Invalid samples raise ValueError.
        No reference or transcript is needed. The file scorer supplies the
        original mono audio before alignment with any reference.
        """
        import numpy as np
        import soundfile as sf

        metadata = metadata or {}
        rate, predictions = metadata.get(
            "original_audio", (metadata.get("sample_rate", 16000), predictions)
        )
        if isinstance(rate, bool) or not isinstance(rate, Integral) or rate <= 0:
            raise ValueError("Jev requires a positive integer sample rate")
        waveform = np.asarray(predictions)
        if waveform.ndim != 1 or not waveform.size:
            raise ValueError("Jev requires a nonempty mono waveform")
        if waveform.dtype in (np.int16, np.int32):
            # Kaldi reads PCM_24 left-aligned in int32, on the same scale as PCM_32.
            # Use float64 to retain the low bits of full-scale int32 samples.
            waveform = waveform.astype(np.float64) / -np.iinfo(waveform.dtype).min
        if (
            waveform.dtype.kind != "f"
            or not np.isfinite(waveform).all()
            or np.max(np.abs(waveform)) > 1
        ):
            raise ValueError("Jev requires finite floats in [-1, 1] or int16/int32 PCM")
        # PCM WAV preserves the source frame count used by the SDK when resampling.
        with TemporaryDirectory(prefix="versa-jev-") as directory:
            path = Path(directory) / "input.wav"
            sf.write(
                path,
                waveform.astype(np.float64, copy=False),
                int(rate),
                subtype="PCM_32",
            )
            return {"jev_nisqa_live": self._score(path)}

    def get_metadata(self):
        """Return the input requirements and provenance without loading any weights."""
        return _metadata()


def _metadata():
    """Describe the scorer for VERSA's lazy metric catalog."""
    return MetricMetadata(
        name="jev_nisqa_live",
        category=MetricCategory.INDEPENDENT,
        metric_type=MetricType.FLOAT,
        requires_reference=False,
        requires_text=False,
        gpu_compatible=False,
        auto_install=False,
        dependencies=["qwen_audio_jev", "torch", "soundfile", "huggingface_hub"],
        description="Jev Tiny NISQA Live overall phone speech quality (1–5; higher is better)",
        paper_reference="https://arxiv.org/abs/2610.21614",
        implementation_source="https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live",
    )


def register_jev_nisqa_live_metric(registry):
    """Register the reference-free NISQA Live rating under its own metric name."""
    registry.register(JevNisqaLiveMetric, _metadata())
