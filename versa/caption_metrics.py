"""Descriptive and reference-based metrics for saved audio captions."""

import json
import math
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.util import find_spec
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from versa.result_summary import to_float


DEFAULT_CAPTION_ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(frozen=True)
class CaptionTimeline:
    """One recording's events in the native LongCap JSONL schema."""

    duration: float
    events: list

    @classmethod
    def from_record(cls, record):
        """Validate the timeline structure while preserving raw event values."""
        duration = to_float(record.get("duration"))
        events = record.get("events")
        if duration is None or not math.isfinite(duration) or duration <= 0:
            raise ValueError("timeline duration must be finite and positive")
        if not isinstance(events, list):
            raise ValueError("timeline events must be a list")
        for index, event in enumerate(events):
            if not isinstance(event, dict):
                raise ValueError(f"event {index} must be an object")
            times = [to_float(event.get(field)) for field in ("start", "end")]
            if any(time is None or not math.isfinite(time) for time in times):
                raise ValueError(f"event {index} must have finite start and end times")
            attributes = event.get("attributes")
            label = attributes.get("type") if isinstance(attributes, dict) else None
            if not isinstance(label, str) or not label:
                raise ValueError(f"event {index} must have attributes.type")
        return cls(duration, events)

    def by_type(self):
        """Group events by their declared type, preserving the input order."""
        groups = defaultdict(list)
        for event in self.events:
            groups[event["attributes"]["type"]].append(event)
        return groups


def _bounds(event, duration):
    """Clip an event to the recording for coverage and matching calculations."""
    return tuple(max(0.0, min(duration, float(event[key]))) for key in ("start", "end"))


def _coverage(events, duration):
    """Measure the union of valid event intervals in seconds."""
    total = right = 0.0
    for start, end in sorted(_bounds(event, duration) for event in events):
        if end > max(start, right):
            total += end - max(start, right)
            right = end
    return total


def _has_value(value):
    """Count zero and false as present, while ignoring empty strings and containers."""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    return value is not None


class LongCapDescriptors:
    """Project configurable native attributes and summarize their time coverage."""

    def __init__(self, fields=None):
        """Map output names to native attribute keys for each applicable event type."""
        if fields is not None and (
            not isinstance(fields, dict)
            or any(
                not isinstance(event_type, str)
                or not isinstance(mapping, dict)
                or any(
                    not isinstance(name, str)
                    or not isinstance(source, str)
                    or name == "type"
                    for name, source in mapping.items()
                )
                for event_type, mapping in fields.items()
            )
        ):
            raise ValueError("fields must map event types to {output_name: native_key}")
        self.fields = fields

    def compute(self, timeline):
        """Keep timestamped values and report per-type event counts and coverage."""
        events = []
        for event in timeline.events:
            attributes = event["attributes"]
            event_type = attributes["type"]
            if self.fields is not None:
                attributes = {"type": event_type}
                for name, source in self.fields.get(event_type, {}).items():
                    if source in event["attributes"]:
                        attributes[name] = event["attributes"][source]
            events.append({**event, "attributes": attributes})

        projected = CaptionTimeline(timeline.duration, events)
        summary = {}
        for event_type, group in projected.by_type().items():
            seconds = _coverage(group, timeline.duration)
            fields = (
                self.fields.get(event_type, {})
                if self.fields is not None
                else {key for event in group for key in event["attributes"]} - {"type"}
            )
            attribute_coverage = (
                {
                    field: _coverage(
                        [e for e in group if _has_value(e["attributes"].get(field))],
                        timeline.duration,
                    )
                    / seconds
                    for field in sorted(fields)
                }
                if seconds
                else dict.fromkeys(sorted(fields))
            )
            summary[event_type] = {
                "event_count": len(group),
                "covered_seconds": seconds,
                "attribute_coverage": attribute_coverage,
            }
        return {"duration": timeline.duration, "events": events, "by_type": summary}


def _match_events(predicted, reference, pred_duration, ref_duration, min_iou):
    """Maximize match count, then total time IoU, within one event type."""
    if not predicted or not reference:
        return []
    p_start, p_end = np.asarray([_bounds(e, pred_duration) for e in predicted]).T
    r_start, r_end = np.asarray([_bounds(e, ref_duration) for e in reference]).T
    overlap = np.minimum(p_end[:, None], r_end) - np.maximum(p_start[:, None], r_start)
    union = np.maximum(p_end[:, None], r_end) - np.minimum(p_start[:, None], r_start)
    iou = np.divide(overlap, union, out=np.zeros_like(overlap), where=overlap > 0)
    eligible = (overlap > 0) & (iou >= min_iou)
    bonus = min(len(predicted), len(reference)) + 1
    pi, ri = linear_sum_assignment(-np.where(eligible, bonus + iou, 0.0))
    return [(predicted[p], reference[r]) for p, r in zip(pi, ri) if eligible[p, r]]


def _as_text(value):
    """Represent strings and structured LongCap values consistently for comparison."""
    return (
        value.strip()
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, sort_keys=True)
    )


def _character_dice(left, right):
    """Compare Unicode-normalized character trigram counts on a zero-to-one scale."""

    def grams(text):
        """Make padded trigrams so even single-character labels can be compared."""
        normalized = unicodedata.normalize("NFKC", text).casefold()
        padded = f"  {' '.join(normalized.split())}  "
        return Counter(padded[i : i + 3] for i in range(len(padded) - 2))

    a, b = grams(left), grams(right)
    return 2 * sum((a & b).values()) / (sum(a.values()) + sum(b.values()))


class CaptionSimilarity:
    """Compare captions at clip level or aligned events on a shared timeline."""

    def __init__(
        self,
        *,
        backend="embedding",
        model_tag=DEFAULT_CAPTION_ENCODER,
        model_revision=None,
        cache_dir=None,
        min_iou=0.1,
        attributes=None,
    ):
        """Configure text similarity and time matching, loading the model on demand."""
        if backend not in ("embedding", "lexical"):
            raise ValueError("backend must be 'embedding' or 'lexical'")
        if backend == "embedding" and find_spec("transformers") is None:
            raise ImportError(
                "The embedding backend requires Transformers. "
                "Install the VERSA ml extra or set backend: lexical."
            )
        threshold = to_float(min_iou)
        if threshold is None or not 0 <= threshold <= 1:
            raise ValueError("min_iou must be between 0 and 1")
        if attributes is not None and (
            not isinstance(attributes, list)
            or not attributes
            or any(
                not isinstance(key, str) or not key or key == "type"
                for key in attributes
            )
        ):
            raise ValueError(
                "attributes must be a nonempty list of native attribute keys"
            )
        self.backend = backend
        self.model_tag = model_tag
        self.model_revision = model_revision
        self.cache_dir = cache_dir
        self.min_iou = threshold
        self.attributes = (
            list(dict.fromkeys(attributes)) if attributes is not None else None
        )
        self.model = self.tokenizer = None

    def _text_pairs(self, predicted, reference):
        """Compare free-text captions when paired, or align shared native fields."""
        shared = (predicted.keys() & reference.keys()) - {"type"}
        valid = {
            key
            for key in shared
            if _has_value(predicted[key]) and _has_value(reference[key])
        }
        if self.attributes is not None:
            valid.intersection_update(self.attributes)
        elif "caption" in valid:
            valid = {"caption"}
        return [
            (_as_text(predicted[key]), _as_text(reference[key]))
            for key in sorted(valid)
        ]

    def _compare(self, pairs):
        """Score ordered text pairs with the configured backend in batches."""
        if not pairs:
            return []
        if self.backend == "lexical":
            return [_character_dice(a, b) for a, b in pairs]

        import torch

        if self.model is None:
            try:
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    f"Caption embeddings require a working Transformers install: {exc}"
                ) from exc
            options = {"revision": self.model_revision, "cache_dir": self.cache_dir}
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_tag, **options)
            self.model = AutoModel.from_pretrained(self.model_tag, **options).eval()

        texts = list(dict.fromkeys(value for pair in pairs for value in pair))
        encoded = {}
        with torch.inference_mode():
            for offset in range(0, len(texts), 64):
                batch = texts[offset : offset + 64]
                tokens = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                mask = tokens["attention_mask"].unsqueeze(-1)
                hidden = self.model(**tokens).last_hidden_state
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                encoded.update(zip(batch, torch.nn.functional.normalize(pooled, dim=1)))
            left = torch.stack([encoded[a] for a, _ in pairs])
            right = torch.stack([encoded[b] for _, b in pairs])
            return (left * right).sum(1).clamp(-1, 1).tolist()

    def provenance(self, mode):
        """Identify the comparison protocol and the configured embedding model."""
        info = {"mode": mode, "backend": self.backend, "attributes": self.attributes}
        if mode == "timestamped":
            info["min_iou"] = self.min_iou
        if self.backend == "embedding":
            info["model_tag"] = self.model_tag
            revision = getattr(
                getattr(self.model, "config", None), "_commit_hash", None
            )
            info["model_revision"] = revision or self.model_revision
        return info

    def compute(self, prediction, reference):
        """Score a timeline against another timeline or a plain clip caption."""
        if isinstance(reference, str):
            parts = []
            for event in sorted(prediction.events, key=lambda e: e["start"]):
                attributes = event["attributes"]
                keys = self.attributes or (
                    ["caption"]
                    if _has_value(attributes.get("caption"))
                    else sorted(attributes.keys() - {"type"})
                )
                parts.extend(
                    _as_text(attributes[key])
                    for key in keys
                    if _has_value(attributes.get(key))
                )
            scores = self._compare([(". ".join(parts), reference)]) if parts else []
            return {"caption_clip_similarity": scores[0] if scores else None}

        predicted, expected = prediction.by_type(), reference.by_type()
        details = {}
        text_pairs = []
        spans = []
        for label in sorted(predicted.keys() | expected.keys()):
            p_events, r_events = predicted.get(label, []), expected.get(label, [])
            matches = _match_events(
                p_events,
                r_events,
                prediction.duration,
                reference.duration,
                self.min_iou,
            )
            details[label] = _match_summary(len(p_events), len(r_events), len(matches))
            for p_event, r_event in matches:
                fields = self._text_pairs(p_event["attributes"], r_event["attributes"])
                if fields:
                    spans.append(
                        (label, len(text_pairs), len(text_pairs) + len(fields))
                    )
                    text_pairs.extend(fields)

        similarities = self._compare(text_pairs)
        by_type = defaultdict(list)
        for label, start, end in spans:
            by_type[label].append(mean(similarities[start:end]))
        for label, group in details.items():
            _add_similarity(group, by_type[label])
        overall = _match_summary(
            len(prediction.events),
            len(reference.events),
            sum(d["matched_events"] for d in details.values()),
        )
        _add_similarity(
            overall, [score for group in by_type.values() for score in group]
        )
        return {
            "caption_similarity": overall["similarity"],
            "caption_event_precision": overall["event_precision"],
            "caption_event_recall": overall["event_recall"],
            "caption_event_f1": overall["event_f1"],
            "caption_semantic_coverage": overall["semantic_coverage"],
            "caption_similarity_details": {"overall": overall, "by_type": details},
        }


def _match_summary(predicted, reference, matched):
    """Keep event counts and report precision, recall, and F1 when defined."""
    return {
        "predicted_events": predicted,
        "reference_events": reference,
        "matched_events": matched,
        "event_precision": matched / predicted if predicted else None,
        "event_recall": matched / reference if reference else None,
        "event_f1": (
            2 * matched / (predicted + reference) if predicted + reference else None
        ),
    }


def _add_similarity(group, scores):
    """Average per-event similarities and expose the fraction of matches scored."""
    group["similarity"] = mean(scores) if scores else None
    group["scored_events"] = len(scores)
    matched = group["matched_events"]
    group["semantic_coverage"] = len(scores) / matched if matched else None
