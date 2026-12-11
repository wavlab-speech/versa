# Release history

For downloadable releases and full changelogs, see [GitHub Releases](https://github.com/wavlab-speech/versa/releases).

## Highlights

- December 2026 - VERSA v1.2.0: expanded pretrained quality metrics and timestamped audio understanding, more reliable scoring, and a new documentation website.
- September 2026 - VERSA v1.1.0: registry-backed metrics, metric discovery, local parallel scoring, reporting, SongEval, and WavLM speaker similarity.
- May 2026 - Completed the metric object-oriented migration cleanup, including
  registry-backed corpus FAD, individual FAD, and KID metrics.
- Sep 2025 - Add visualization and text LLM summarization supports for VERSA-v2.
- Jun 2025 - Update launch scripts for local machine to support multi-process/multi-gpu (automatic rank assignment) for VERSA.
- May 2025 – VERSA presented at NAACL 2025, showcasing its unified multi-metric evaluation framework for speech and audio ([🎥 Presentation Video](https://www.youtube.com/watch?v=e7TdOlzyJcE))
- Feb 2025 – Integrated support for Qwen2-Audio-based perceptual metrics, extending VERSA's capacity for LLM-informed audio quality profiling
- Dec 2024 – Official release of VERSA v1.0, featuring 90+ evaluation metrics and full integration with ESPnet and Slurm-based distributed evaluation

## v1.2.0 details

Since [v1.1.0](https://github.com/wavlab-speech/versa/releases/tag/v1.1.0):

- **Audio understanding:** LongCap captioning and speaker-attributed transcription (`longcap_caption`, `longcap_diarize`), plus `caption_similarity` and `longcap_descriptors` for evaluating saved timestamped captions. See the [LongCap guide](longcap.md).
- **Speech quality:** KOMOS (Korean MOS), WhiSQA, DNSMOS-C, Distill-MOS, and CAL-MOS. See the [pretrained MOS guide](pretrained_mos.md) and [Distill-MOS guide](distill_mos.md) for optional dependencies, checkpoints, and validation status. Checkpoint parity with the original implementations is still pending for WhiSQA, DNSMOS-C, Distill-MOS, and CAL-MOS.
- **Source separation:** MAPSS perceptual separation and match metrics, with ordered multi-source inputs and retained frame-level diagnostics. Multi-source signal metrics also support opt-in permutation-invariant matching.
- **Reliable, scalable evaluation:** metric-level completion tracking and input-aware resume, strict failure reporting, isolated lazy imports, consistent result aggregation, and Slurm resource safeguards.
- **Installation and interoperability:** Python 3.10+; OmniIO replaces kaldiio while preserving Kaldi input syntax; Uni-VERSA and ARECHO now use released ESPnet AQA inference. Discrete-speech backends remain opt-in. The package now validates both sdist and wheel metadata and tests installed wheels independently of the checkout.
- **Documentation and maintenance:** a new [documentation website](https://wavlab-speech.github.io/versa/) with a live [metric catalog](https://wavlab-speech.github.io/versa/docs/metrics/) and [dated metric statistics](https://wavlab-speech.github.io/versa/docs/statistics/), expanded CI, and enforced docstring coverage.

See the [full change comparison](https://github.com/wavlab-speech/versa/compare/v1.1.0...v1.2.0) for all changes.
