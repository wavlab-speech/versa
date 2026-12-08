"""Read native and VERSA caption JSONL inputs."""

import json
from dataclasses import dataclass
from typing import Optional, Union

from versa.caption_metrics import CaptionTimeline


CAPTION_STATUSES = {"ok", "empty", "partial", "parse_error", "failed"}
COMPLETE = {"ok", "empty"}


@dataclass(frozen=True)
class CaptionInput:
    """Keep the upstream conversion status with the parsed caption data."""

    status: str
    content: Optional[Union[str, CaptionTimeline]]

    def usable(self, include_partial):
        """Use complete captions and optionally usable partial timelines."""
        return self.content is not None and (
            self.status in COMPLETE or (include_partial and self.status == "partial")
        )


def _jsonl(path):
    """Read keyed JSONL objects with their source positions for error messages."""
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:{number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: {exc.msg}") from exc
            key = record.get("key") if isinstance(record, dict) else None
            if not isinstance(key, str) or not key:
                raise ValueError(f"{location}: expected a nonempty recording key")
            yield location, key, record


def _check_status(status):
    """Reject unknown statuses instead of treating them as completed captions."""
    if not isinstance(status, str) or status not in CAPTION_STATUSES:
        raise ValueError(f"unsupported caption status {status!r}")
    return status


def parse_caption_input(record, *, allow_plain=False):
    """Parse one native timeline, VERSA caption result, or reference caption."""
    if "longcap_caption" in record:
        result = record["longcap_caption"]
        if result is None:
            return CaptionInput("failed", None)
        if not isinstance(result, dict) or not isinstance(
            result.get("prediction"), dict
        ):
            raise ValueError("expected longcap_caption.prediction to be a timeline")
        key = record.get("key")
        status, record = _check_status(result.get("status")), result["prediction"]
        if key is not None and record.get("key") != key:
            raise ValueError("inner caption key differs from the VERSA row key")
    else:
        status = _check_status(record.get("status", "ok"))
    if allow_plain and "events" not in record:
        text = record.get("caption")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("plain reference requires a nonempty caption string")
        return CaptionInput(status, text.strip())
    return CaptionInput(status, CaptionTimeline.from_record(record))


def read_captions(path, *, allow_plain=False, status_path=None):
    """Load native records, VERSA rows, or plain reference captions by key.

    VERSA may append a replacement row during resume, so its latest row wins.
    Repeated keys in native caption files are an input error.
    """
    records = {}
    versa_rows = set()
    for location, key, record in _jsonl(path):
        try:
            wrapped = "longcap_caption" in record
            if key in records and not (wrapped and key in versa_rows):
                raise ValueError(f"duplicate caption key {key!r}")
            if wrapped:
                versa_rows.add(key)
            records[key] = parse_caption_input(record, allow_plain=allow_plain)
        except ValueError as exc:
            raise ValueError(f"{location}: {exc}") from exc

    if status_path is not None:
        seen = set()
        for location, key, record in _jsonl(status_path):
            if key not in records or key in seen or key in versa_rows:
                raise ValueError(
                    f"{location}: expected a unique key in native predictions"
                )
            seen.add(key)
            records[key] = CaptionInput(
                _check_status(record.get("status")), records[key].content
            )
        if records.keys() - seen:
            raise ValueError(f"{status_path}: status missing for some predictions")
    return records
