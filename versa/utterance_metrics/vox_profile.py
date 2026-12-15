"""Reference-free speech and speaker profiling using released Vox-Profile heads."""

from importlib import import_module
from numbers import Integral

import numpy as np
import torch

from versa.audio_utils import resample_audio
from versa.definition import BaseMetric, MetricCategory, MetricMetadata, MetricType
from versa.huggingface_cache import configure_huggingface_cache, get_hf_cache_dir

SAMPLE_RATE = 16000
MIN_SAMPLES = 3 * SAMPLE_RATE
MAX_SAMPLES = 15 * SAMPLE_RATE

# Labels follow the classifier index order in the official Vox-Profile examples.
BROAD_ACCENTS = ("British Isles", "North America", "Other")
NARROW_ACCENTS = (
    "East Asia",
    "English",
    "Germanic",
    "Irish",
    "North America",
    "Northern Irish",
    "Oceania",
    "Other",
    "Romance",
    "Scottish",
    "Semitic",
    "Slavic",
    "South African",
    "Southeast Asia",
    "South Asia",
    "Welsh",
)
VOICE_QUALITIES = (
    "shrill",
    "nasal",
    "deep",
    "silky",
    "husky",
    "raspy",
    "guttural",
    "vocal-fry",
    "booming",
    "authoritative",
    "loud",
    "hushed",
    "soft",
    "crisp",
    "slurred",
    "lisp",
    "stammering",
    "singsong",
    "pitchy",
    "flowing",
    "monotone",
    "staccato",
    "punctuated",
    "enunciated",
    "hesitant",
)
EMOTIONS = (
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
    "Other",
)
DISFLUENCIES = (
    "Block",
    "Prolongation",
    "Sound Repetition",
    "Word Repetition",
    "Interjection",
)

# Checkpoint IDs come from the authors' model collection. Use the package's
# namespaced model wrappers to avoid importing the upstream generic "src" package.
HEADS = {
    "broad_accent": ("accent.wavlm_accent", "wavlm-large-broader-accent"),
    "narrow_accent": ("accent.wavlm_accent", "wavlm-large-narrow-accent"),
    "voice_quality": ("voice_quality.wavlm_voice_quality", "wavlm-large-voice-quality"),
    "fluency": ("fluency.wavlm_fluency", "wavlm-large-speech-flow"),
    "emotion": ("emotion.wavlm_emotion", "wavlm-large-categorical-emotion"),
    "emotion_dim": ("emotion.wavlm_emotion_dim", "wavlm-large-msp-podcast-emotion-dim"),
    "age_sex": ("age_sex.wavlm_demographics", "wavlm-large-age-sex"),
}
DEFAULT_REVISIONS = {
    "broad_accent": "49394e54c52c6463e9367050ea2efe109aba8b6e",
    "voice_quality": "5c0df77121ce879d9cdb86040d376c0d1ac40174",
    "fluency": "aea5a480f3767faf640c52a86f463abaac660789",
    "emotion_dim": "348ce815faa5dd1fd27adb72d78d7d0733cadcd9",
    "age_sex": "b7ea6c8b169c66da6728cc7523f4bb38390dd2cc",
}


def _load_head(trait, revision, cache_dir, device):
    """Load one upstream WavLM-Large fine-tuned head in evaluation mode."""
    module, checkpoint = HEADS[trait]
    try:
        wrapper = import_module(f"vox_profile.model.{module}").WavLMWrapper
    except ImportError as exc:
        raise ImportError(
            "Vox-Profile requires hyperion-voxprofile==0.1.0 "
            "and transformers==4.46.3. See docs/vox_profile.md."
        ) from exc
    model = wrapper.from_pretrained(
        f"tiantiaf/{checkpoint}", revision=revision, cache_dir=cache_dir
    )
    return model.to(device).eval()


def _prepare_audio(prediction, sample_rate):
    """Convert VERSA's time-major audio to finite mono samples at 16 kHz."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral):
        raise ValueError("Vox-Profile requires an integer sample rate")
    if sample_rate <= 0:
        raise ValueError("Vox-Profile requires a positive sample rate")
    audio = np.asarray(prediction, dtype=np.float32)
    if audio.ndim not in (1, 2) or not audio.size or not np.isfinite(audio).all():
        raise ValueError(
            "Vox-Profile requires nonempty finite mono or multichannel audio"
        )
    if audio.shape[0] < 3 * sample_rate:
        raise ValueError("Vox-Profile requires at least 3 seconds of audio")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = resample_audio(audio, sample_rate, SAMPLE_RATE)
    return torch.as_tensor(audio, dtype=torch.float32)


def _windows(sample_count, trait):
    """Cover the full recording using a trait's training-compatible windows."""
    if trait == "fluency":
        # The released flow models were trained with three-second segments.
        # Include one final end-aligned window when the duration is fractional.
        last_start = sample_count - MIN_SAMPLES
        starts = list(range(0, last_start + 1, SAMPLE_RATE))
        if starts[-1] != last_start:
            starts.append(last_start)
        return [(start, start + MIN_SAMPLES) for start in starts]
    count = (sample_count + MAX_SAMPLES - 1) // MAX_SAMPLES
    boundaries = [i * sample_count // count for i in range(count + 1)]
    return list(zip(boundaries, boundaries[1:]))


def _probabilities(logits, labels, multilabel=False):
    """Decode one example's logits using the released label ordering."""
    tensor = torch.as_tensor(logits).float()
    if tensor.shape != (1, len(labels)) or not torch.isfinite(tensor).all():
        raise ValueError(
            f"Invalid Vox-Profile logits; expected shape (1, {len(labels)})"
        )
    probabilities = tensor.sigmoid() if multilabel else tensor.softmax(dim=-1)
    return dict(zip(labels, probabilities[0].tolist()))


def _scalar(value):
    """Extract one finite regression output."""
    tensor = torch.as_tensor(value)
    if tensor.numel() != 1 or not torch.isfinite(tensor).all():
        raise ValueError("Invalid Vox-Profile regression output")
    return float(tensor.item())


def _predict_head(model, trait, waveform):
    """Run the official forward contract and preserve the numeric predictions."""
    output = model(waveform)
    if trait == "emotion_dim":
        arousal, valence, dominance = output[:3]
        return {
            "arousal": _scalar(arousal),
            "valence": _scalar(valence),
            "dominance": _scalar(dominance),
        }
    if trait == "age_sex":
        return {
            "age_years": 100 * _scalar(output[0]),
            "sex_probabilities": _probabilities(output[1], ("Female", "Male")),
        }
    if trait == "fluency":
        return {
            "probabilities": _probabilities(output[0], ("Fluent", "Disfluent")),
            "disfluency_probabilities": _probabilities(output[1], DISFLUENCIES, True),
        }
    if trait == "voice_quality":
        return {"probabilities": _probabilities(output, VOICE_QUALITIES, True)}
    labels = {
        "broad_accent": BROAD_ACCENTS,
        "narrow_accent": NARROW_ACCENTS,
        "emotion": EMOTIONS,
    }[trait]
    # Accent wrappers can include an auxiliary dataset classifier, and the
    # emotion wrapper also returns auxiliary outputs. The first is the main head.
    logits = output[0] if isinstance(output, (tuple, list)) else output
    return {"probabilities": _probabilities(logits, labels)}


def _mean_predictions(predictions):
    """Average corresponding numeric leaves over all analyzed windows."""
    result = {}
    for name, value in predictions[0].items():
        values = [prediction[name] for prediction in predictions]
        if isinstance(value, dict):
            result[name] = _mean_predictions(values)
        else:
            result[name] = sum(values) / len(values)
    return result


def _describe(trait, prediction):
    """Add categorical or multilabel decisions to a numeric profile."""
    result = dict(prediction)
    if trait == "age_sex":
        probabilities = result["sex_probabilities"]
        result["sex_label"] = max(probabilities, key=probabilities.get)
    elif trait == "voice_quality":
        result["labels"] = [
            name
            for name, probability in result["probabilities"].items()
            if probability > 0.5
        ]
    elif trait == "fluency":
        result["label"] = (
            "Fluent" if result["probabilities"]["Fluent"] > 0.5 else "Disfluent"
        )
        result["disfluency_labels"] = [
            name
            for name, probability in result["disfluency_probabilities"].items()
            if probability > 0.7 and result["label"] == "Disfluent"
        ]
    elif trait != "emotion_dim":
        probabilities = result["probabilities"]
        result["label"] = max(probabilities, key=probabilities.get)
    return result


class VoxProfileMetric(BaseMetric):
    """Produce a configurable, structured per-recording Vox-Profile description."""

    def _setup(self):
        """Validate the head selection and load only the configured checkpoints."""
        traits = self.config.get("traits", ["voice_quality"])
        if (
            not isinstance(traits, list)
            or not traits
            or any(not isinstance(trait, str) or trait not in HEADS for trait in traits)
            or len(set(traits)) != len(traits)
        ):
            raise ValueError(
                f"Vox-Profile traits must be a unique nonempty list from {list(HEADS)}"
            )
        revisions = self.config.get("model_revisions", {})
        if not isinstance(revisions, dict) or any(
            trait not in traits or not isinstance(revision, str) or not revision
            for trait, revision in revisions.items()
        ):
            raise ValueError(
                "Vox-Profile model_revisions must map selected traits to revisions"
            )
        self.include_segments = self.config.get("include_segments", False)
        if not isinstance(self.include_segments, bool):
            raise ValueError("Vox-Profile include_segments must be a boolean")
        self.device = "cuda" if self.config.get("use_gpu", False) else "cpu"
        cache_dir = configure_huggingface_cache(
            get_hf_cache_dir(self.config.get("cache_dir"))
        )
        self.revisions = {
            trait: revisions.get(trait, DEFAULT_REVISIONS.get(trait, "main"))
            for trait in traits
        }
        self.models = {
            trait: _load_head(trait, revision, cache_dir, self.device)
            for trait, revision in self.revisions.items()
        }

    def compute(self, predictions, references=None, metadata=None):
        """Predict each selected trait, with optional timestamped window profiles."""
        sample_rate = (metadata or {}).get("sample_rate", SAMPLE_RATE)
        audio = _prepare_audio(predictions, sample_rate)
        profile = {}
        with torch.inference_mode():
            for trait, model in self.models.items():
                windows = _windows(len(audio), trait)
                estimates = [
                    _predict_head(
                        model, trait, audio[start:end].unsqueeze(0).to(self.device)
                    )
                    for start, end in windows
                ]
                result = {
                    "model": f"tiantiaf/{HEADS[trait][1]}",
                    "revision": self.revisions[trait],
                    "window_count": len(windows),
                    **_describe(trait, _mean_predictions(estimates)),
                }
                if self.include_segments:
                    result["segments"] = [
                        {
                            "start": start / SAMPLE_RATE,
                            "end": end / SAMPLE_RATE,
                            **_describe(trait, estimate),
                        }
                        for (start, end), estimate in zip(windows, estimates)
                    ]
                profile[trait] = result
        return {"vox_profile": profile}

    def get_metadata(self):
        """Return the metric's discoverable metadata."""
        return _vox_profile_metadata()


def _vox_profile_metadata():
    """Describe the optional reference-free Vox-Profile metric."""
    return MetricMetadata(
        name="vox_profile",
        category=MetricCategory.INDEPENDENT,
        metric_type=MetricType.DICT,
        requires_reference=False,
        requires_text=False,
        gpu_compatible=True,
        auto_install=False,
        dependencies=["torch", "numpy", "scipy", "vox_profile"],
        description="Vox-Profile WavLM-Large speaker and speech trait descriptions",
        paper_reference="https://arxiv.org/abs/2505.14648",
        implementation_source="https://github.com/tiantiaf0627/vox-profile-release",
    )


def register_vox_profile_metric(registry):
    """Register the metric and its spelling alias without loading checkpoints."""
    registry.register(VoxProfileMetric, _vox_profile_metadata(), aliases=["voxprofile"])
