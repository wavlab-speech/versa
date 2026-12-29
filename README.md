<div align="left"><img src="assets/images/versa-light-char.png" width="430" alt="VERSA"/></div>

# VERSA: Versatile Evaluation of Speech and Audio

A unified toolkit for evaluating **speech, audio, and music**, from signal-level
metrics to learned perceptual scores and audio-language understanding.

[Website](https://wavlab-speech.github.io/versa/) · [Documentation](https://wavlab-speech.github.io/versa/docs/) · [Metric catalog](https://wavlab-speech.github.io/versa/docs/metrics/) · [Colab demo](https://colab.research.google.com/drive/11c0vZxbSa8invMSfqM999tI3MnyAVsOp?usp=sharing)

[![Release](https://img.shields.io/github/v/release/wavlab-speech/versa)](https://github.com/wavlab-speech/versa/releases/latest)
[![CI](https://github.com/wavlab-speech/versa/actions/workflows/ci.yml/badge.svg)](https://github.com/wavlab-speech/versa/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/wavlab-speech/versa?style=social)](https://github.com/wavlab-speech/versa/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2412.17667-b31b1b.svg)](https://arxiv.org/abs/2412.17667)

## What's new

**[v1.2.0 (December 2026)](https://github.com/wavlab-speech/versa/releases/tag/v1.2.0)**

- **Audio understanding:** LongCap captioning, diarization, caption similarity, and event descriptors.
- **Quality and separation:** KOMOS, WhiSQA, DNSMOS-C, Distill-MOS, CAL-MOS, and MAPSS.
  See setup guides for optional model dependencies and validation status.
- **Scoring at scale:** metric-level resume, strict mode, lazy imports, OmniIO integration, and expanded CI.

[Full release notes](https://github.com/wavlab-speech/versa/releases/tag/v1.2.0) · [Release history](docs/release_history.md)

## 📦 Installation

Python 3.10 or newer is required. Install the stable release:

```bash
python -m pip install git+https://github.com/wavlab-speech/versa.git@v1.2.0
```

Metric-specific dependencies are optional. See the [installation guide](docs/installation.md)
for extras, model checkpoints, ESPnet integration, and offline setup.

For optional [Jev Tiny phone speech quality scoring](docs/jev_nisqa_live.md),
run these commands from a checkout containing the metric, then follow the guide
to prepare the weights. Use a separate environment if you need Transformers 4.x.

```bash
python -m pip install .
bash tools/install_jev_nisqa_live.sh
```

## 🔧 Usage Examples

Run a small reference-based evaluation with the included audio samples:

```bash
git clone https://github.com/wavlab-speech/versa.git
cd versa
python -m pip install . pesq pystoi
versa-score --score_config egs/separate_metrics/pesq_stoi.yaml \
    --pred test/test_samples/test2 --gt test/test_samples/test1 \
    --output_file scores.jsonl --io dir --strict
```

Find a metric or generate a configuration:

```bash
versa-score --list-metrics
versa-score --describe-metric pesq
versa-score --recommend-config --task tts --device gpu
```

The [usage guide](docs/usage.md) covers SCP and Kaldi inputs, text references,
caption evaluation, local workers, resume, and distributed Slurm scoring.

## 📊 Supported Metrics

| Category | What it measures |
| --- | --- |
| Independent | Reference-free speech/audio quality and profiling |
| Dependent | Fidelity, intelligibility, and similarity to a paired recording |
| Non-match | Similarity, text alignment, and non-paired references |
| Distributional | Differences between collections of recordings |

Explore the [complete metric catalog](https://wavlab-speech.github.io/versa/docs/metrics/)
and [current metric count](https://wavlab-speech.github.io/versa/docs/statistics/).
Many metrics have multiple variants or outputs and require optional dependencies.

## Documentation

| Guide | Contents |
| --- | --- |
| [Installation](docs/installation.md) | Dependencies, checkpoints, caches |
| [Usage](docs/usage.md) | Configs, input formats, scaling and resume |
| [LongCap](docs/longcap.md) | Timestamped captions and caption evaluation |
| [Vox-Profile](docs/vox_profile.md) | Reference-free speech and speaker trait profiling |
| [Pretrained MOS](docs/pretrained_mos.md), [Distill-MOS](docs/distill_mos.md) | Setup and checkpoint validation status |
| [Visualization](docs/visualization.md) | Aggregate scores, tables, reports and charts |
| [Testing & CI](docs/ci.md) | Core tests, optional real-model tests, package validation |
| [Community](docs/users.md) | Toolkits, challenges, and projects using VERSA |

## 📝 Citation

If you use VERSA in research, please cite our
[NAACL 2025 demo paper](https://openreview.net/forum?id=zU0hmbnyQm) and
[ESPnet-Codec (SLT 2024)](https://doi.org/10.1109/SLT61566.2024.10832289),
as appropriate. See [BibTeX and citation details](docs/citation.md).

## 🤝 Contributing

Contributions are welcome! See the [contributing guide](docs/contributing.md).
Thanks to the authors of the open-source implementations integrated into VERSA.

## 📄 License

[MIT License](LICENSE).
