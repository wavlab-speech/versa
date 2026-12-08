"""Exercise VERSA's LongCap entries through YAML and a stand-in client process."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from versa.bin import scorer
from versa.completion import metric_entry
from versa.metric_discovery import create_metric_discovery_registry


CLIENT = """\
import argparse
import json
import os
from pathlib import Path

import soundfile as sf

root = argparse.ArgumentParser()
commands = root.add_subparsers(dest='task', required=True)
for task in ('caption', 'diarize'):
    parser = commands.add_parser(task)
    parser.add_argument('--audio', required=True)
    parser.add_argument('--key', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--service', required=True)
    parser.add_argument('--http-timeout', type=float, required=True)
    parser.add_argument('--max-tokens', type=int, required=True)
    if task == 'caption':
        parser.add_argument('--max-retried-chunks', type=int, required=True)
        parser.add_argument('--future-start-guard', action='store_true')
args = root.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
journal = args.output / 'journal'
resumed = journal.exists()
journal.touch()
audio = sf.info(args.audio)
call = {**vars(args), 'output': str(args.output), 'resumed': resumed,
        'sample_rate': audio.samplerate, 'duration': audio.duration}
with open(os.environ['VERSA_LONGCAP_TEST_CALLS'], 'a') as stream:
    stream.write(json.dumps(call) + '\\n')

mode = os.environ.get('VERSA_LONGCAP_TEST_MODE')
if mode == 'interrupted' and not resumed:
    raise SystemExit('connection interrupted')

prediction = {'key': args.key, 'duration': audio.duration}
start = 0.25 if audio.duration < 32 else 33.25
segment = {'start': start, 'end': start + 0.5}
if args.task == 'caption':
    name = 'predictions.jsonl'
    prediction['events'] = [{**segment, 'attributes': {'type': 'speech', '文字转写': 'Hi'}}]
else:
    name = 'diarization.jsonl'
    prediction['segments'] = [{**segment, 'speaker': '0', 'text': 'Hi'}]
status = 'partial' if mode == 'partial' and not resumed else 'ok'
output = args.output / 'predictions'
output.mkdir(exist_ok=True)
(output / name).write_text(json.dumps(prediction) + '\\n')
(output / 'conversion.jsonl').write_text(json.dumps({'key': args.key, 'status': status}) + '\\n')
raise SystemExit(2 if status == 'partial' or (mode == 'early_stop' and not resumed) else 0)
"""


@pytest.fixture
def longcap_run(tmp_path, monkeypatch):
    """Provide a CPU-only client with a durable journal and observable calls."""
    model = tmp_path / "model dir"
    model.mkdir()
    (model / "SHA256SUMS").write_text("fixture checkpoint\n", encoding="utf-8")
    client = tmp_path / "longcap client"
    client.write_text(f"#!{sys.executable}\n{CLIENT}", encoding="utf-8")
    client.chmod(0o755)
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("VERSA_LONGCAP_TEST_CALLS", str(calls))
    config_path = tmp_path / "config.yaml"
    audio_path = tmp_path / "recording.wav"
    scp = tmp_path / "recordings.scp"
    key = "-recording/分段"
    scp.write_text(f"{key} {audio_path}\n", encoding="utf-8")
    output = tmp_path / "scores.jsonl"
    base_args = [
        "versa-scorer",
        "--pred",
        str(scp),
        "--io",
        "soundfile",
        "--score_config",
        str(config_path),
        "--output_file",
        str(output),
        "--strict",
    ]
    config = {
        "model_path": str(model),
        "client_executable": str(client),
        "server_url": "https://longcap.example.test:20000",
        "http_timeout": 60,
    }

    def prepare(duration, *entries):
        """Write a full recording and build a score config from task options."""
        sf.write(audio_path, np.tile([-0.2, 0.2], duration * 4000), 8000)
        entries = [
            (
                {**config, **entry}
                if entry["name"] in {"longcap_caption", "longcap_diarize"}
                else {"longcap": config, **entry}
            )
            for entry in entries
        ]
        config_path.write_text(yaml.safe_dump(entries), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", base_args)

    return prepare, base_args, output, calls


@pytest.mark.parametrize("reference_type", ["text", "audio"])
def test_longcap_analysis_shares_inference(
    longcap_run, tmp_path, monkeypatch, reference_type
):
    """Route text or paired audio and reuse the prediction across all three metrics."""
    registry = create_metric_discovery_registry()
    names = ("longcap_caption", "longcap_descriptors", "caption_similarity")
    assert all(registry.get_metadata(name) is not None for name in names)
    prepare, argv, output, calls_path = longcap_run
    prepare(
        2,
        {"name": names[0]},
        {"name": names[1]},
        {"name": names[2], "backend": "lexical"},
    )
    if reference_type == "text":
        reference = tmp_path / "text"
        reference.write_text("-recording/分段 Hi\n", encoding="utf-8")
        extra = ["--text", str(reference)]
    else:
        audio = tmp_path / "reference.wav"
        sf.write(audio, np.tile([-0.1, 0.1], 8000), 8000)
        reference = tmp_path / "reference.scp"
        reference.write_text(f"-recording/分段 {audio}\n", encoding="utf-8")
        extra = ["--gt", str(reference)]
    monkeypatch.setattr(sys, "argv", [*argv, *extra])
    scorer.main()
    row = json.loads(output.read_text(encoding="utf-8"))
    assert (
        row["longcap_caption"]["prediction"]["events"]
        == row["longcap_descriptors"]["events"]
    )
    assert all(metric_entry(row, name)["status"] == "success" for name in names)
    if reference_type == "text":
        assert row["caption_clip_similarity"] == 1
    else:
        assert row["caption_similarity"] == row["caption_event_f1"] == 1
    assert len(calls_path.read_text().splitlines()) == (
        1 if reference_type == "text" else 2
    )


def test_longcap_caption_and_diarization(longcap_run):
    """Both task entries are discoverable and preserve upstream JSONL records."""
    registry = create_metric_discovery_registry()
    names = ("longcap_caption", "longcap_diarize")
    assert all(registry.get_metadata(name) is not None for name in names)
    prepare, _, output, calls_path = longcap_run
    prepare(
        2,
        {"name": names[0], "max_retried_chunks": 3, "future_start_guard": True},
        {"name": names[1], "max_tokens": 4096},
    )
    scorer.main()
    row = json.loads(output.read_text(encoding="utf-8"))
    caption = row[names[0]]["prediction"]
    diarization = row[names[1]]["prediction"]
    assert caption["key"] == diarization["key"] == row["key"] == "-recording/分段"
    assert caption["events"][0]["attributes"]["文字转写"] == "Hi"
    assert diarization["segments"][0] == {
        "start": 0.25,
        "end": 0.75,
        "speaker": "0",
        "text": "Hi",
    }
    assert all(metric_entry(row, name)["status"] == "success" for name in names)
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert [call["task"] for call in calls] == ["caption", "diarize"]
    assert [call["max_tokens"] for call in calls] == [8192, 4096]
    assert calls[0]["max_retried_chunks"] == 3 and calls[0]["future_start_guard"]
    for call in calls:
        assert call["service"] == "https://longcap.example.test:20000"
        assert call["http_timeout"] == 60
        assert call["sample_rate"] == 8000 and call["duration"] == 2
        assert not Path(call["output"]).exists()


def test_longcap_analysis_uses_saved_captions_and_rescores_changed_reference(
    longcap_run, tmp_path, monkeypatch
):
    """Reuse caption JSONL with audio input and track edited references during resume."""
    prepare, argv, output, calls_path = longcap_run
    key = "-recording/分段"
    pred = tmp_path / "captions.jsonl"
    status = tmp_path / "conversion.jsonl"
    reference = tmp_path / "references.jsonl"
    pred.write_text(
        json.dumps(
            {
                "key": key,
                "duration": 2,
                "events": [
                    {
                        "start": 0,
                        "end": 1,
                        "attributes": {"type": "speech", "caption": "Hi"},
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    status.write_text(json.dumps({"key": key, "status": "ok"}) + "\n", encoding="utf-8")
    reference.write_text(
        json.dumps({"key": key, "caption": "Hi"}) + "\n", encoding="utf-8"
    )
    prepare(
        2,
        {
            "name": "caption_similarity",
            "backend": "lexical",
            "longcap": None,
            "predictions_jsonl": str(pred),
            "pred_status_jsonl": str(status),
            "reference_jsonl": str(reference),
        },
    )
    scorer.main()
    assert json.loads(output.read_text())["caption_clip_similarity"] == 1

    reference.write_text(
        json.dumps({"key": key, "caption": "Different"}) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    scorer.main()
    assert json.loads(output.read_text())["caption_clip_similarity"] < 1
    assert not calls_path.exists()


@pytest.mark.parametrize("mode", ["interrupted", "partial", "early_stop"])
def test_longcap_retry_keeps_recording_and_journal(
    longcap_run, tmp_path, monkeypatch, mode
):
    """Retain incomplete output and retry the same full recording on resume."""
    prepare, argv, output, calls_path = longcap_run
    metric = "longcap_caption"
    prepare(65, {"name": metric, "cache_dir": str(tmp_path / "cache")})
    monkeypatch.setenv("VERSA_LONGCAP_TEST_MODE", mode)
    with pytest.raises(SystemExit) as failure:
        scorer.main()
    assert failure.value.code != 0
    first = json.loads(output.read_text(encoding="utf-8"))
    assert metric_entry(first, metric)["status"] == "failed"
    if mode != "interrupted":
        assert first[metric]["status"] == "partial"
        assert first[metric]["prediction"]["events"][0]["start"] == 33.25
    else:
        assert first[metric] is None

    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    scorer.main()
    scorer.main()  # A third invocation should skip the now complete record.
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 1
    assert metric_entry(rows[0], metric)["status"] == "success"
    assert rows[0][metric]["prediction"]["events"][0]["start"] == 33.25
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()]
    assert [call["resumed"] for call in calls] == [False, True]
    assert calls[0]["duration"] == calls[1]["duration"] == 65
    assert calls[0]["output"] == calls[1]["output"]
