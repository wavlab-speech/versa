"""Verify offline caption metrics through the CLI and native LongCap schema."""

import json
import sys

import pytest
import yaml

from versa import caption_metrics
from versa import config_validation
from versa.bin import scorer, scorer_chunk
from versa.caption_io import read_captions


def timeline(key, events):
    """Build a native timeline long enough to cover the test events."""
    return {"key": key, "duration": 60.0, "events": events}


def event(start, end, label, **attributes):
    """Build an event with native attributes at recording-relative times."""
    return {"start": start, "end": end, "attributes": {"type": label, **attributes}}


@pytest.fixture
def score(tmp_path, monkeypatch):
    """Run the CLI over temporary JSONL inputs using deterministic lexical scoring."""

    def run(
        predictions, references=None, config=None, statuses=None, include_partial=False
    ):
        """Write configured inputs and return output rows keyed by recording."""

        def write_jsonl(name, records):
            """Encode the temporary file as Unicode JSONL."""
            path = tmp_path / name
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
                encoding="utf-8",
            )
            return str(path)

        cfg = tmp_path / "config.yaml"
        out = tmp_path / "scores.jsonl"
        options = config or [{"name": "caption_similarity", "backend": "lexical"}]
        if include_partial:
            options = [{**metric, "include_partial": True} for metric in options]
        cfg.write_text(yaml.safe_dump(options), encoding="utf-8")
        if statuses is not None:
            status_by_key = {row["key"]: row["status"] for row in statuses}
            predictions = [
                {**row, "status": status_by_key[row["key"]]} for row in predictions
            ]
        args = [
            "versa-score",
            "--io",
            "caption_jsonl",
            "--pred",
            write_jsonl("pred.jsonl", predictions),
            "--score_config",
            str(cfg),
            "--output_file",
            str(out),
        ]
        if references is not None:
            args.extend(["--gt", write_jsonl("gt.jsonl", references)])
        monkeypatch.setattr(sys, "argv", args)
        scorer.main()
        rows = [
            json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()
        ]
        return {row["key"]: row for row in rows}

    return run


def test_metrics_share_timeline_and_preserve_raw_descriptors(score):
    """A perfect matched label cannot hide missed events or overlapping event time."""
    pred = timeline(
        "a",
        [
            event(0, 4, "speech", 语言识别="英语", 语速=["慢", "快"]),
            event(2, 6, "speech"),
            event(15, 16, "sound_event", caption="Applause"),
        ],
    )
    wrapped = {"key": "a", "longcap_caption": {"status": "ok", "prediction": pred}}
    reference = timeline(
        "a",
        [
            event(0, 4, "speech", 语言识别="英语"),
            event(8, 9, "sound_event", caption="Applause"),
        ],
    )
    config = [
        {"name": "caption_similarity", "backend": "lexical"},
        {
            "name": "longcap_descriptors",
            "fields": {
                "speech": {
                    "language": "语言识别",
                    "rate": "语速",
                    "intonation": "音高语调",
                }
            },
        },
    ]
    row = score([{"key": "a", "longcap_caption": None}, wrapped], [reference], config)[
        "a"
    ]
    assert row["caption_similarity"] == 1
    assert row["caption_event_precision"] == pytest.approx(1 / 3)
    assert row["caption_event_recall"] == 0.5
    assert row["caption_event_f1"] == 0.4
    assert (
        row["caption_similarity_details"]["by_type"]["sound_event"]["matched_events"]
        == 0
    )
    raw = row["longcap_descriptors"]
    assert raw["events"][0] == event(0, 4, "speech", language="英语", rate=["慢", "快"])
    assert raw["by_type"]["speech"] == {
        "event_count": 2,
        "covered_seconds": 6.0,
        "attribute_coverage": {
            "language": pytest.approx(2 / 3),
            "rate": pytest.approx(2 / 3),
            "intonation": 0.0,
        },
    }


def test_timing_assignment_maximizes_matches_before_iou(score):
    """A locally best match cannot consume a reference needed by another event."""
    prediction = timeline(
        "a", [event(0, 6, "speech", caption="long"), event(1, 2, "speech")]
    )
    reference = timeline(
        "a",
        [event(0, 5, "speech", caption="short"), event(5, 7, "speech", caption="long")],
    )
    row = score([prediction], [reference])["a"]
    assert row["caption_event_f1"] == 1
    assert row["caption_similarity"] == 1
    assert row["caption_semantic_coverage"] == 0.5


def test_plain_clip_caption_and_empty_prediction(score):
    """Clip similarity has its own output and defined absence of comparable text."""
    predictions = [
        timeline("a", [event(0, 1, "speech", caption="Hello")]),
        timeline("b", []),
    ]
    rows = score(predictions, [{"key": key, "caption": "hello"} for key in ("a", "b")])
    assert rows["a"]["caption_clip_similarity"] == 1
    assert rows["a"]["caption_similarity_provenance"]["mode"] == "clip"
    assert rows["b"]["caption_clip_similarity"] is None
    assert "caption_event_recall" not in rows["a"]


def test_partial_native_and_missing_records_remain_visible(score):
    """Coverage distinguishes incomplete inference from completed empty timelines."""
    predictions = [
        timeline("partial", [event(0, 1, "speech", caption="Hi")]),
        timeline("empty", []),
    ]
    refs = [
        timeline(key, [event(0, 1, "speech", caption="Hi")])
        for key in ("partial", "empty", "missing")
    ]
    statuses = [{"key": key, "status": key} for key in ("partial", "empty")]
    rows = score(predictions, refs, statuses=statuses)
    assert (
        rows["partial"]["caption_similarity_provenance"]["prediction_status"]
        == "partial"
    )
    assert "caption_event_recall" not in rows["partial"]
    assert rows["empty"]["caption_event_recall"] == 0
    assert rows["empty"]["caption_similarity"] is None
    assert "missing" not in rows
    rows = score(predictions, refs, statuses=statuses, include_partial=True)
    assert rows["partial"]["caption_similarity"] == 1


def test_descriptors_accept_native_only_and_reject_duplicate_keys(score, capsys):
    """Raw extraction can run alone and native duplicates fail clearly."""
    prediction = timeline("a", [event(0, 1, "sound_event", caption="Applause")])
    config = [{"name": "longcap_descriptors"}]
    assert (
        score([prediction], config=config)["a"]["longcap_descriptors"]["events"]
        == prediction["events"]
    )
    with pytest.raises(SystemExit):
        score([prediction, prediction], config=config)
    assert "duplicate caption key 'a'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "case,keys,message",
    [
        ("unknown", ["other"], "expected a unique key in native predictions"),
        ("duplicate", ["a", "a"], "expected a unique key in native predictions"),
        ("wrapped", ["a"], "expected a unique key in native predictions"),
        ("missing", [], "status missing for some predictions"),
    ],
)
def test_invalid_prediction_status_sidecar(tmp_path, case, keys, message):
    """Require a one-to-one sidecar for native predictions only."""
    prediction = timeline("a", [])
    if case == "wrapped":
        prediction = {
            "key": "a",
            "longcap_caption": {"status": "ok", "prediction": prediction},
        }
    pred = tmp_path / "predictions.jsonl"
    pred.write_text(json.dumps(prediction) + "\n", encoding="utf-8")
    statuses = tmp_path / "conversion.jsonl"
    statuses.write_text(
        "".join(json.dumps({"key": key, "status": "ok"}) + "\n" for key in keys),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        read_captions(pred, status_path=statuses)


@pytest.mark.parametrize(
    "entrypoint,io",
    [(scorer, "caption_jsonl"), (scorer, "soundfile"), (scorer_chunk, "soundfile")],
)
@pytest.mark.parametrize(
    "input_key", ["reference_jsonl", "predictions_jsonl", "pred_status_jsonl"]
)
def test_output_protects_configured_caption_inputs(
    tmp_path, monkeypatch, capsys, entrypoint, io, input_key
):
    """Reject configured inputs as output before opening them in either scorer."""
    cfg = tmp_path / "config.yaml"
    inputs = {
        key: tmp_path / f"{key}.jsonl"
        for key in ("reference_jsonl", "predictions_jsonl", "pred_status_jsonl")
    }
    original = b'{"key":"a"}\n'
    output = inputs[input_key]
    output.write_bytes(original)
    cfg.write_text(
        yaml.safe_dump(
            [
                {
                    "name": "caption_similarity",
                    "backend": "lexical",
                    **{key: str(path) for key, path in inputs.items()},
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "versa-score",
            "--io",
            io,
            "--pred",
            str(tmp_path / "pred"),
            "--score_config",
            str(cfg),
            "--output_file",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        entrypoint.main()
    assert exc.value.code == 2
    assert "--output_file must differ from all input files" in capsys.readouterr().err
    assert output.read_bytes() == original


def test_missing_transformers_only_prevents_embedding_setup(monkeypatch):
    """Fail at setup without Transformers and keep lexical scoring available."""
    monkeypatch.setattr(caption_metrics, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="embedding backend requires Transformers"):
        caption_metrics.CaptionSimilarity()
    assert caption_metrics.CaptionSimilarity(backend="lexical").backend == "lexical"


@pytest.mark.parametrize("entrypoint", [scorer, scorer_chunk])
def test_corpus_output_protects_configured_caption_input(
    tmp_path, monkeypatch, capsys, entrypoint
):
    """Reject a derived corpus filename that aliases a configured caption input."""
    monkeypatch.setattr(config_validation, "_dependency_available", lambda name: True)
    output = tmp_path / "scores.jsonl"
    reference = tmp_path / "scores.jsonl.corpus"
    original = b'{"key":"a","caption":"hello"}\n'
    reference.write_bytes(original)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            [
                {
                    "name": "caption_similarity",
                    "backend": "lexical",
                    "reference_jsonl": str(reference),
                },
                {"name": "fad"},
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "versa-score",
            "--io",
            "soundfile",
            "--pred",
            str(tmp_path / "pred.scp"),
            "--gt",
            str(tmp_path / "gt.scp"),
            "--score_config",
            str(cfg),
            "--output_file",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        entrypoint.main()
    assert exc.value.code == 2
    assert f"collision at {reference}" in capsys.readouterr().err
    assert reference.read_bytes() == original


def test_cli_tilde_is_a_literal_path_for_caption_output_check(
    tmp_path, monkeypatch, capsys
):
    """Handle quoted CLI input paths the same way as the caption reader."""
    monkeypatch.chdir(tmp_path)
    literal = tmp_path / "~"
    literal.mkdir()
    path = literal / "pred.jsonl"
    original = (json.dumps(timeline("a", [])) + "\n").encode()
    path.write_bytes(original)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("- name: longcap_descriptors\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "versa-score",
            "--io",
            "caption_jsonl",
            "--pred",
            "~/pred.jsonl",
            "--score_config",
            str(cfg),
            "--output_file",
            "~/pred.jsonl",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        scorer.main()
    assert exc.value.code == 2
    assert "collision at ~/pred.jsonl" in capsys.readouterr().err
    assert path.read_bytes() == original
