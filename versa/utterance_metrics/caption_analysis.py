"""VERSA metrics for caption similarity and timestamped descriptors."""

from pathlib import Path

from versa.caption_io import COMPLETE, CaptionInput, parse_caption_input, read_captions
from versa.caption_metrics import (
    DEFAULT_CAPTION_ENCODER,
    CaptionSimilarity,
    CaptionTimeline,
    LongCapDescriptors,
)
from versa.completion import INPUT_IDENTITY_CONTENT, input_signature
from versa.definition import (
    BaseMetric,
    IncompleteMetricResult,
    MetricCategory,
    MetricMetadata,
    MetricType,
)


class _CaptionAnalysisMetric(BaseMetric):
    """Resolve either saved timelines or live LongCap output for a recording."""

    def _setup(self):
        """Load configured saved predictions and defer live client setup until needed."""
        longcap = self.config.get("longcap")
        if longcap is not None and not isinstance(longcap, dict):
            raise ValueError("longcap must be a mapping of LongCap client options")
        self.longcap_config = longcap
        self.cache_dir = self.config.get("cache_dir")
        self.longcap = None
        self.input_files = []
        self._input_identity = None
        if longcap and longcap.get("model_path"):
            self.input_files.append(
                Path(longcap["model_path"]).expanduser() / "SHA256SUMS"
            )
        self.predictions = self._read_saved(
            self.config.get("predictions_jsonl"), self.config.get("pred_status_jsonl")
        )

    def _read_saved(self, path, status_path=None, allow_plain=False):
        """Load a keyed caption file and include its content in resume identity."""
        if not path:
            if status_path:
                raise ValueError("pred_status_jsonl requires predictions_jsonl")
            return None
        path = Path(path).expanduser()
        status_path = Path(status_path).expanduser() if status_path else None
        self.input_files.extend([path, status_path])
        records = read_captions(path, allow_plain=allow_plain, status_path=status_path)
        if not records:
            raise ValueError(f"No captions in {path}")
        return records

    def evaluation_identity(self):
        """Invalidate resumed scores if a configured caption file or checkpoint changes."""
        if not self.input_files:
            return {}
        if self._input_identity is None:
            self._input_identity = input_signature(
                self.input_files, INPUT_IDENTITY_CONTENT
            )
        return {"caption_inputs": self._input_identity}

    @staticmethod
    def _saved_entry(records, metadata, role):
        """Resolve the scorer's utterance key against a configured caption file."""
        key = metadata.get("key")
        if key not in records:
            raise ValueError(f"No saved {role} caption for {key!r}")
        return records[key]

    def _caption(self, value, metadata, *, allow_plain=False):
        """Accept prepared captions directly or generate a timeline from audio."""
        if isinstance(value, CaptionInput):
            return value
        if isinstance(value, CaptionTimeline):
            return CaptionInput("ok", value)
        if isinstance(value, dict):
            return parse_caption_input(value, allow_plain=allow_plain)
        if isinstance(value, str) and allow_plain and value.strip():
            return CaptionInput("ok", value.strip())
        if value is None or not self.longcap_config:
            raise ValueError(
                "Provide a saved caption timeline or configure 'longcap' for audio"
            )
        if self.longcap is None:
            from versa.utterance_metrics.longcap import LongCapCaptionMetric

            options = {"cache_dir": self.cache_dir, **self.longcap_config}
            self.longcap = LongCapCaptionMetric(options)
        try:
            result = self.longcap.compute(value, metadata=metadata)
        except IncompleteMetricResult as error:
            result = error.results
        return parse_caption_input(result)

    def _prediction(self, predictions, metadata):
        """Use the configured prediction file or the input supplied by the scorer."""
        if self.predictions is not None:
            return self._saved_entry(self.predictions, metadata, "prediction")
        return self._caption(predictions, metadata)


class LongCapDescriptorsMetric(_CaptionAnalysisMetric):
    """Expose selected LongCap attributes with their timing and coverage."""

    def _setup(self):
        """Configure the descriptor projection and its caption source."""
        super()._setup()
        self.descriptors = LongCapDescriptors(fields=self.config.get("fields"))

    def compute(self, predictions, references=None, metadata=None):
        """Extract raw descriptors from normalized audio or a precomputed timeline."""
        prediction = self._prediction(
            predictions, metadata if metadata is not None else {}
        )
        if not isinstance(prediction.content, CaptionTimeline):
            raise ValueError("longcap_descriptors requires a prediction timeline")
        result = {
            "longcap_descriptors": {
                "status": prediction.status,
                **self.descriptors.compute(prediction.content),
            }
        }
        if prediction.status not in COMPLETE:
            raise IncompleteMetricResult(
                f"Prediction caption is {prediction.status}", result
            )
        return result

    @classmethod
    def get_metadata(cls):
        """Describe the registered raw descriptor metric."""
        return MetricMetadata(
            name="longcap_descriptors",
            category=MetricCategory.INDEPENDENT,
            metric_type=MetricType.DICT,
            requires_reference=False,
            requires_text=False,
            gpu_compatible=False,
            auto_install=False,
            dependencies=["numpy", "scipy"],
            description="Timestamped LongCap attributes and per-type coverage",
        )


class CaptionSimilarityMetric(_CaptionAnalysisMetric):
    """Compare a predicted timeline with reference captions or paired audio."""

    def _setup(self):
        """Configure reference precedence, time matching, and text similarity."""
        super()._setup()
        self.references = self._read_saved(
            self.config.get("reference_jsonl"), allow_plain=True
        )
        self.include_partial = self.config.get("include_partial", False)
        self.similarity = CaptionSimilarity(
            backend=self.config.get("backend", "embedding"),
            model_tag=self.config.get("model_tag", DEFAULT_CAPTION_ENCODER),
            model_revision=self.config.get("model_revision"),
            cache_dir=self.cache_dir,
            min_iou=self.config.get("min_iou", 0.1),
            attributes=self.config.get("attributes"),
        )

    def compute(self, predictions, references=None, metadata=None):
        """Compare timelines or a clip caption and retain incomplete input status."""
        metadata = metadata if metadata is not None else {}
        if self.references is not None:
            reference = self._saved_entry(self.references, metadata, "reference")
        else:
            text = metadata.get("text")
            reference = self._caption(text or references, metadata, allow_plain=True)
        prediction = self._prediction(predictions, metadata)
        status = {
            "prediction_status": prediction.status,
            "reference_status": reference.status,
        }
        result = {"caption_similarity_provenance": status}
        if prediction.usable(self.include_partial) and reference.usable(
            self.include_partial
        ):
            if not isinstance(prediction.content, CaptionTimeline):
                raise ValueError("caption_similarity requires a prediction timeline")
            mode = "clip" if isinstance(reference.content, str) else "timestamped"
            result.update(
                self.similarity.compute(prediction.content, reference.content)
            )
            status.update(self.similarity.provenance(mode))
        if prediction.status not in COMPLETE or reference.status not in COMPLETE:
            raise IncompleteMetricResult(
                "Caption similarity received incomplete input", result
            )
        return result

    @classmethod
    def get_metadata(cls):
        """Describe the comparison metric with interchangeable reference sources."""
        return MetricMetadata(
            name="caption_similarity",
            category=MetricCategory.DEPENDENT,
            metric_type=MetricType.DICT,
            requires_reference=False,
            requires_text=False,
            gpu_compatible=False,
            auto_install=False,
            dependencies=["numpy", "scipy"],
            description="Caption similarity and temporal event coverage against reference captions or audio",
        )


def register_caption_analysis_metric(registry):
    """Register the caption analysis metrics for ordinary VERSA score configs."""
    for metric in (LongCapDescriptorsMetric, CaptionSimilarityMetric):
        registry.register(metric, metric.get_metadata())
