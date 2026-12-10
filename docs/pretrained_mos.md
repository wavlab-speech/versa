# Additional pretrained MOS adapters

WhiSQA, DNSMOS-C, and CAL-MOS implement M4, M5, and M6 of the
October 2026 MOS survey. They are optional, reference-free
utterance metrics. Discovery imports neither backend nor downloads weights.
These adapters have contract tests; numerical parity with real pretrained weights
and domain/hardware qualification remain pending.

## WhiSQA

Use a separate environment with the upstream requirements compatible with your
PyTorch installation. Obtain the pinned author code and Git LFS checkpoints:

```sh
git clone https://github.com/leto19/WhiSQA tools/WhiSQA
git -C tools/WhiSQA checkout 0ad007e97093aa54c0c8cdac1af3e6ad6305af3f
git -C tools/WhiSQA lfs pull
python -m pip install -r tools/WhiSQA/requirements.txt
```

Configure `repo_path` and `head: single` or `head: multi`, as in
[the example](../egs/separate_metrics/whisqa.yaml). The checkpoint must contain
actual LFS weights, not a pointer file. The author architecture also loads its
Whisper encoder through Transformers; pre-cache that encoder for offline runs.
Keep the checkout available at runtime. Upstream uses a generic `models` Python
package; a conflicting package produces an error and requires a fresh process.

Input must be nonempty finite mono audio; VERSA resamples it to 16 kHz and passes
the entire waveform to the author model, preserving its internal duration policy.
The upstream CLI multiplies raw predictions by five; this adapter does likewise
without clipping. `whisqa_mos` is always emitted. Multi-head mode additionally
emits `whisqa_noisiness`, `whisqa_coloration`, `whisqa_discontinuity`, and
`whisqa_loudness`, in the author's order. These quality ratings are distinct from
physical measurements. Code/checkpoint repository: MIT; encoder terms are separate.

## DNSMOS-C

Obtain the survey-pinned TorchScript assets:

```sh
git clone https://github.com/Hope-Liang/DNSMOS-C tools/DNSMOS-C
git -C tools/DNSMOS-C checkout 861583995c10a8bf7b18462081c99ae2c258b16e
git -C tools/DNSMOS-C lfs pull
python -m pip install torch librosa numpy scipy
```

Configure both `dataset` (`NISQA`, `BVCC`, or `Tencent`) and `checkpoint`, following
[the example](../egs/separate_metrics/dnsmos_c.yaml). Dataset selection records the
training identity; it cannot prove the provenance of an arbitrary local file.
Use the corresponding `runs/<dataset>/model_best.pt`. Only load trusted TorchScript
assets. The author repository declares MIT.

The adapter resamples mono audio to 16 kHz using librosa's default resampler (as in the upstream dataset loaders), repeats
short clips and crops long clips to the first ten seconds, then computes the
author default log-magnitude STFT (320-sample FFT/window, 160-sample hop, centered
librosa defaults, magnitude clipped to 1e-7…1e7 before log10). It handles both
plain and tuple TorchScript outputs. `dnsmos_c_mean` is the predicted MOS;
`dnsmos_c_variance` is uncertainty in score-squared units, not a MOS rating or a
validated confidence interval. Reports retain its descriptive statistics but omit
quality best/worst labels and group rankings. No additional calibration or clipping is applied.

## Reproducibility and qualification

Preserve the code commits above and record SHA-256 hashes of downloaded weight
payloads and encoder revisions with evaluation results. Local assets allow offline
DNSMOS-C runs; WhiSQA additionally requires a populated encoder cache. CPU is the
default; `use_gpu: true` selects CUDA explicitly. Setup never selects MPS silently.

Before claiming pretrained parity, compare these wrappers against the pinned
upstream inference on a fixed audio manifest spanning silence, short inputs,
resampling and duration boundaries, with stated numerical tolerances. Contract
tests use synthetic models and verify shape, preprocessing and output semantics;
they do not establish human-label accuracy or numerical checkpoint parity.

## CAL-MOS

The optional `calmos` adapter implements M6 with the W2V-BERT 2.0 / BVCC
Adapters + Mean head. Install `torch`, `torchaudio`, `transformers>=4.37.0`,
`huggingface_hub`, and `safetensors` in the scoring environment, then use
[`calmos.yaml`](../egs/separate_metrics/calmos.yaml). Set `use_gpu: true` for CUDA.

The first setup downloads the head and a roughly 2.3-GB frozen encoder.
The adapter loads Hugging Face custom code with `trust_remote_code=True`, pinned
along with the head to `6b090a18842c441f218a486df7a0e120bb53107c` from
[`alefiury/CALMOS-W2V-BERT-2.0-BVCC`](https://huggingface.co/alefiury/CALMOS-W2V-BERT-2.0-BVCC/tree/6b090a18842c441f218a486df7a0e120bb53107c).
The encoder and feature extractor are resolved together from
[`facebook/w2v-bert-2.0`](https://huggingface.co/facebook/w2v-bert-2.0/tree/da985ba0987f70aaeb84a80f2851cfac8c697a7b)
at `da985ba0987f70aaeb84a80f2851cfac8c697a7b`. Passing that local snapshot
into the head configuration prevents upstream's nested loads from following
an unpinned encoder revision. If the cache path contains “whisper”, VERSA
uses a temporary filesystem alias to the same snapshot during model setup
so the head selects W2V-BERT and loads the feature extractor from that snapshot
before removing the alias. Both repositories declare MIT licenses.

Input must be finite, nonempty mono audio. The adapter resamples to 16 kHz,
uses the upstream feature extractor with attention masks and masked pooling,
and emits `calmos_mos`, clipped to 1–5 as in upstream `predict`. It scores the
whole utterance, without introducing a crop or chunk aggregation policy.

Contract tests cover resampling, masking, clipping, malformed inputs/outputs,
registry discovery, and pinned loading without downloading weights. Actual
checkpoint parity against upstream `predict`, CPU/GPU comparison, throughput,
and domain qualification remain pending; this is an experimental adapter.
