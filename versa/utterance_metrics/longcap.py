"""Timestamped captioning and speaker-attributed ASR via the LongCap client."""

import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from filelock import FileLock

from versa.completion import digest
from versa.definition import (
    BaseMetric,
    IncompleteMetricResult,
    MetricCategory,
    MetricMetadata,
    MetricType,
)


def _read_record(path, key):
    """Read and verify the single recording returned by the client."""
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != 1 or not isinstance(rows[0], dict) or rows[0].get("key") != key:
        raise ValueError(f"Expected one LongCap record for {key!r} in {path}")
    return rows[0]


class _LongCapMetric(BaseMetric):
    """Run one whole recording through the upstream CPU client."""

    def _setup(self):
        """Resolve the client, checkpoint, service, and optional journal cache."""
        model_path = self.config.get("model_path")
        if not model_path:
            raise ValueError(
                "LongCap requires model_path pointing to a local checkpoint"
            )
        self.model_path = Path(model_path).expanduser().resolve()
        manifest = self.model_path / "SHA256SUMS"
        self.checkpoint_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()

        executable = self.config.get("client_executable", "longcap")
        self.client = shutil.which(os.path.expanduser(executable))
        if not self.client:
            raise FileNotFoundError(
                f"LongCap client {executable!r} was not found. Install the upstream "
                "CPU client or set client_executable to its executable path."
            )
        self.client = os.path.abspath(self.client)
        self.server_url = self.config.get("server_url", "http://127.0.0.1:20000")
        endpoint = urlsplit(self.server_url)
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
            raise ValueError("LongCap server_url must be an HTTP or HTTPS service URL")

        self.http_timeout = self.config.get("http_timeout", 1800)
        if not math.isfinite(self.http_timeout) or self.http_timeout <= 0:
            raise ValueError("LongCap http_timeout must be finite and positive")
        max_tokens = self.config.get("max_tokens", self.default_max_tokens)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("LongCap max_tokens must be a positive integer")
        self.decoding_args = ["--max-tokens", str(max_tokens), *self._task_args()]

        cache_dir = self.config.get("cache_dir")
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client_hash = hashlib.sha256(Path(self.client).read_bytes()).hexdigest()

    def _task_args(self):
        """Return client arguments specific to this task."""
        return []

    def evaluation_identity(self):
        """Invalidate VERSA resume records when checkpoint or client files change."""
        return {"checkpoint": self.checkpoint_hash, "client": self.client_hash}

    def compute(self, predictions, references=None, metadata=None):
        """Run the client and return its native timeline with the conversion status.

        Input is a normalized waveform at metadata sample_rate (default 16 kHz).
        With cache_dir, the source and client journal survive interruption.
        """
        if predictions is None:
            raise ValueError("LongCap requires a prediction waveform")
        audio = np.asarray(predictions)
        if audio.ndim not in (1, 2) or not audio.size:
            raise ValueError("LongCap requires nonempty mono or multichannel audio")
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        metadata = metadata or {}
        sample_rate = metadata.get("sample_rate", 16000)
        key = metadata.get("key", "recording")
        if not isinstance(key, str) or not key:
            raise ValueError("LongCap requires a nonempty string recording key")

        if self.cache_dir is None:
            with TemporaryDirectory(prefix="longcap-") as directory:
                scratch = Path(directory)
                source = scratch / "audio.wav"
                self._write_audio(source, audio, sample_rate)
                return self._run_client(source, scratch / "run", key)

        # LongCap keys its chunk schedule on the recording ID and its journal
        # on the source path and contents. Reuse a stable path per evaluation.
        run_id = digest(
            {
                "key": key,
                "audio": hashlib.sha256(memoryview(audio)).hexdigest(),
                "shape": audio.shape,
                "sample_rate": sample_rate,
                "task": self.task,
                "model": str(self.model_path),
                "service": self.server_url,
                "args": self.decoding_args,
                **self.evaluation_identity(),
            }
        )
        run_dir = self.cache_dir / run_id
        with FileLock(str(run_dir.with_suffix(".lock"))):
            run_dir.mkdir(exist_ok=True)
            source = run_dir / "audio.wav"
            if not source.exists():
                with TemporaryDirectory(dir=run_dir) as directory:
                    staged = Path(directory) / "audio.wav"
                    self._write_audio(staged, audio, sample_rate)
                    staged.replace(source)
            return self._run_client(source, run_dir / "run", key)

    @staticmethod
    def _write_audio(path, audio, sample_rate):
        """Write native-rate float audio, using RF64 for recordings over 4 GiB."""
        audio_format = "RF64" if audio.nbytes >= 2**32 - 1024 else "WAV"
        sf.write(path, audio, sample_rate, format=audio_format, subtype="FLOAT")

    def _run_client(self, audio_path, output_dir, key):
        """Invoke the released CLI and preserve partial output as retryable."""
        command = [
            self.client,
            self.task,
            "--audio",
            str(audio_path),
            f"--key={key}",
            "--model",
            str(self.model_path),
            "--service",
            self.server_url,
            "--output",
            str(output_dir),
            "--http-timeout",
            str(self.http_timeout),
            *self.decoding_args,
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if completed.returncode not in (0, 2):
            detail = completed.stderr.strip()[-1000:]
            raise RuntimeError(
                f"LongCap exited with code {completed.returncode}: {detail}"
            )

        output = output_dir / "predictions"
        record = _read_record(output / self.prediction_filename, key)
        if (
            not isinstance(record.get(self.timeline_field), list)
            or "duration" not in record
        ):
            raise ValueError(f"Invalid LongCap {self.task} prediction for {key!r}")
        conversion = _read_record(output / "conversion.jsonl", key)
        status = conversion.get("status")
        if status not in {"ok", "empty", "partial", "parse_error"}:
            raise ValueError(
                f"Unexpected LongCap conversion status for {key!r}: {status!r}"
            )
        if completed.returncode == 2 and status in {"ok", "empty"}:
            status = "partial"
        results = {self.get_metadata().name: {"status": status, "prediction": record}}
        if status in {"partial", "parse_error"}:
            raise IncompleteMetricResult(
                f"LongCap output for {key!r} is {status}", results
            )
        return results


class LongCapCaptionMetric(_LongCapMetric):
    """Extract timestamped speech, music, and sound events with attributes."""

    task = "caption"
    timeline_field = "events"
    prediction_filename = "predictions.jsonl"
    default_max_tokens = 8192

    def _setup(self):
        """Initialize the client and identify compatible caption requests."""
        super()._setup()
        self.cache_identity = digest(
            {
                "model": str(self.model_path),
                "service": self.server_url,
                "args": self.decoding_args,
                "cache_dir": str(self.cache_dir),
                **self.evaluation_identity(),
            }
        )

    def compute(self, predictions, references=None, metadata=None):
        """Reuse a caption timeline across metrics in the same utterance pass."""
        cache = metadata.get("general_cache") if metadata is not None else None
        if cache is None:
            return super().compute(predictions, references, metadata)
        captions = cache.setdefault("longcap_caption", {})
        key = (
            self.cache_identity,
            id(predictions),
            metadata.get("key"),
            metadata.get("sample_rate"),
        )
        if key not in captions:
            try:
                result = super().compute(predictions, references, metadata)
            except IncompleteMetricResult as error:
                result = error.results
            captions[key] = (predictions, result)
        _, result = captions[key]
        status = result["longcap_caption"]["status"]
        if status in {"partial", "parse_error"}:
            raise IncompleteMetricResult(
                f"LongCap output for {metadata.get('key')!r} is {status}", result
            )
        return result

    def _task_args(self):
        """Expose the client's caption retry and future-timestamp controls."""
        limit = self.config.get("max_retried_chunks", 20)
        if type(limit) is not int or limit < 0:
            raise ValueError("LongCap max_retried_chunks must be a nonnegative integer")
        args = ["--max-retried-chunks", str(limit)]
        if self.config.get("future_start_guard", False):
            args.append("--future-start-guard")
        return args

    @classmethod
    def get_metadata(cls):
        """Describe timestamped audio captioning without loading a model."""
        return MetricMetadata(
            name="longcap_caption",
            category=MetricCategory.INDEPENDENT,
            metric_type=MetricType.DICT,
            requires_reference=False,
            requires_text=False,
            gpu_compatible=False,
            auto_install=False,
            dependencies=["numpy", "soundfile", "filelock"],
            description="Timestamped speech, music, and sound event captions via LongCap",
            paper_reference="https://arxiv.org/abs/2611.11125",
            implementation_source="https://github.com/jctian98/longcap-code",
        )


class LongCapDiarizeMetric(_LongCapMetric):
    """Transcribe speech with timestamped, recording-local speaker labels."""

    task = "diarize"
    timeline_field = "segments"
    prediction_filename = "diarization.jsonl"
    default_max_tokens = 32768

    @classmethod
    def get_metadata(cls):
        """Describe diarized transcription without loading a model."""
        return MetricMetadata(
            name="longcap_diarize",
            category=MetricCategory.INDEPENDENT,
            metric_type=MetricType.DICT,
            requires_reference=False,
            requires_text=False,
            gpu_compatible=False,
            auto_install=False,
            dependencies=["numpy", "soundfile", "filelock"],
            description="Timestamped speaker-attributed transcription via LongCap",
            paper_reference="https://arxiv.org/abs/2611.11125",
            implementation_source="https://github.com/jctian98/longcap-code",
        )


def register_longcap_metric(registry):
    """Register both LongCap timeline tasks with the runtime registry."""
    for metric_class in (LongCapCaptionMetric, LongCapDiarizeMetric):
        registry.register(metric_class, metric_class.get_metadata())
