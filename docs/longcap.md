# LongCap in VERSA

`longcap_caption` describes speech, music, and sound events with timestamps and
attributes. `longcap_diarize` produces a timestamped transcript with
recording-local speaker labels. LongCap owns chunking and retains context across
chunks. Give VERSA one input per full recording to retain that context.

## Setup

Install the upstream LongCap CPU client in its Python 3.12 environment. Use
`client_executable` in the score YAML to point to that environment's `longcap`
executable, or put it on `PATH`. The client needs a local model directory that
matches the server's checkpoint. Use the GPU server in a Python environment or
in Docker on the same host, or set `server_url` to a trusted shared deployment.
Run the VERSA process on CPU and allocate GPUs to the LongCap server. See the
[LongCap quickstart](https://github.com/jctian98/longcap-code/blob/main/docs/quickstart.md).

| Workload | Server profile |
| --- | --- |
| Long recordings and diarization | `long` |
| High-throughput captioning of short clips | `short` |

Start with [the score YAML](../egs/separate_metrics/longcap.yaml). Both tasks may
use the same public 35B checkpoint and server. Each task can also specify its own
endpoint and matching checkpoint. Keep only the entries you want to run. For
parallel inference across recordings, set VERSA's `--num_workers` to match
available server capacity. See the [LongCap inference guide](https://github.com/jctian98/longcap-code/blob/main/docs/inference.md).

```bash
python -m versa.bin.scorer \
    --score_config egs/separate_metrics/longcap.yaml \
    --pred recordings.scp --io soundfile \
    --output_file longcap_results.jsonl --resume
```

The sample YAML sets `cache_dir` so source audio, chunks, and the upstream
journal survive interruptions. On resume VERSA skips completed tasks, and
LongCap can resume interrupted inference from the journal. Temporary client
files are cleaned up when `cache_dir` is omitted. Use a fresh cache directory
when changing the server profile or updating client internals in place and
rerun with a new output file so the new setup is evaluated. Use
`--input_identity content` if audio can change at the same input path. Keep
the LongCap input cache and server spool in locations suitable for the audio
they retain.

## Saved output

The nested `prediction` object retains LongCap's JSONL schema. Timestamps are
in seconds from the start of the recording. Caption attributes keep their
original keys and values, including Chinese labels and the original transcript
language. See the [attribute key map](https://huggingface.co/JinchuanTian/LongCap-35B-A3B-FP8/blob/main/attribute_keys.json).

```json
{"key":"recording_001","longcap_caption":{"status":"ok","prediction":{"key":"recording_001","duration":60.0,"events":[{"start":33.2,"end":35.8,"attributes":{"type":"speech","文字转写":"Hello"}}]}}}
```

`ok` and `empty` represent completed inference. `partial` and `parse_error`
retain the available prediction and mark the metric as retryable in VERSA's
completion record. LongCap can reuse a finished decode when its conversion was
partial. For those cases, review `run/predictions/conversion.jsonl` in the cache
and adjust decoding settings or use a fresh cache to rerun generation.

Export completed caption predictions for downstream analysis or reference-based
evaluation. The diarization export uses `longcap_diarize` in the same expression.

```bash
jq -c '.longcap_caption | select(.status == "ok" or .status == "empty") | .prediction' \
    longcap_results.jsonl > captions.jsonl
```

## Caption metrics in VERSA

Add `caption_similarity` and `longcap_descriptors` to a regular VERSA score
configuration. The [example YAML](../egs/separate_metrics/longcap_scoring.yaml)
includes both. Use `backend: lexical` for model-free scoring or install the
`ml` extra for the default multilingual sentence encoder. See the
[encoder model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2).

### Saved captions

From the VERSA checkout, point the scorer at your saved captions and
references. Set `backend: lexical` in the example YAML to run this workflow
without downloading a model or connecting to a LongCap server.

```bash
versa-score --io caption_jsonl \
    --pred longcap_results.jsonl --gt references.jsonl \
    --score_config egs/separate_metrics/longcap_scoring.yaml \
    --output_file caption_metrics.jsonl
```

`--pred` accepts native LongCap timeline JSONL or the original VERSA results.
`--gt` accepts either timeline format or one clip caption per recording.
These examples show a clip reference and a timestamped reference. Use one
format per recording.

```jsonl
{"key":"clip_001","caption":"A short exchange followed by applause."}
{"key":"recording_001","duration":60.0,"events":[{"start":33.2,"end":35.8,"attributes":{"type":"speech","文字转写":"Hello"}}]}
```

Inputs are paired by `key`. Timestamped pairs should use a shared time
origin. To extract descriptors only, keep `longcap_descriptors` in the
YAML and omit `--gt`.

### Audio inputs

Use your normal audio `--io` setting and add a `longcap` mapping with
`model_path`, `server_url`, and any other client options to each caption
metric. With matching client settings, `longcap_caption`,
`longcap_descriptors`, and `caption_similarity` reuse a timeline within the
same utterance pass. For metric-oriented scheduling, use the same persistent
`cache_dir` so the LongCap client can reuse its saved run.

Caption similarity takes its reference from `reference_jsonl` in the
metric config, from the per-recording caption supplied by `--text`, or from
paired audio supplied by `--gt`, in that order. For paired audio, LongCap
generates a timeline for each side using the same settings. To reuse saved
predictions alongside regular waveform metrics, set `predictions_jsonl` in
each caption metric. You can also set `pred_status_jsonl` to an upstream
`conversion.jsonl` when loading native predictions this way. The status
file must contain exactly one row for each prediction key. Use the
embedded status when reading VERSA result rows.

### Input and output paths

Choose an output path distinct from the caption inputs, including
`reference_jsonl`, `predictions_jsonl`, and `pred_status_jsonl` set in YAML.
If the config includes a corpus metric, the scorer also checks the derived
`<output_file>.corpus` path for collisions. Configured caption paths expand
`~`. For CLI paths, leave the tilde unquoted for shell expansion or use
absolute paths.

### Outputs

Timestamped comparison matches events one-to-one within each event type. It
maximizes the number of overlapping pairs that meet `min_iou` (default 0.1),
then their total IoU. Event precision, recall, and F1 account for unmatched
events. `caption_similarity` averages text scores across matched events
with comparable attributes. It compares free-text captions when both are
present and shared native attributes otherwise. Set `attributes` to score
specific native fields. `caption_semantic_coverage` gives the fraction of
matched events with comparable text. Results include the same statistics by
event type. See the [LongCap paper](https://arxiv.org/abs/2611.11125) for its
TER, GER, and tcpCapSim definitions.

Clip-level comparison joins event descriptions in time order and reports
`caption_clip_similarity`. The embedding backend truncates each input to
128 tokens, so use this mode for short clips.

`longcap_descriptors` preserves timestamps and raw values. Configure
`fields` by event type to select and rename native keys, or omit it to
retain every attribute. The metric reports event counts and covered time by
type. Attribute coverage is the union of intervals with a populated value
divided by the type's total covered time.

Saved VERSA rows carry inference status. Native rows can carry a `status`
field and default to `ok`. Partial timelines retain available descriptors
and remain eligible for retry. Caption similarity leaves partial timelines
unscored by default. Set `include_partial: true` to compute diagnostic
similarity while keeping the attempt marked incomplete.
