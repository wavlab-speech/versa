# Vox-Profile in VERSA

`vox_profile` produces descriptive profiles of English speech using the
released WavLM-Large checkpoints from
[Vox-Profile](https://github.com/tiantiaf0627/vox-profile-release)
([paper](https://arxiv.org/abs/2505.14648)). Each enabled head predicts
attributes of the speech. Interpret the estimates as model predictions for
analysis, with no universal quality ranking or speaker identity implication.

## Setup and usage

Install the optional namespaced Hyperion packaging of the original model
wrappers with Python 3.10 or newer. Use the Transformers version from the
original release's requirements.

```bash
pip install "hyperion-voxprofile==0.1.0" "transformers==4.46.3"
```

The weights come from the original authors'
[Hugging Face model collection](https://huggingface.co/collections/tiantiaf/vox-profile).
The wrappers also load the WavLM-Large backbone. Check the upstream code and
model licenses before use. You can use the shared `cache_dir` configuration
or set `VERSA_HF_CACHE_DIR` and `HF_HOME` before starting the scorer.
Each selected checkpoint is approximately 1.3 GB; choose only the heads
needed to control memory and download size.

```bash
versa-score --pred wav.scp --io soundfile \
    --score_config egs/separate_metrics/vox_profile.yaml \
    --output_file vox_profile_results.jsonl
```

Add `--use_gpu` for CUDA. The default `traits` list contains only
`voice_quality`; the example YAML enables voice quality, fluency and
dimensional emotion. Select any combination from the following table.

| Trait | Output | Author checkpoint under `tiantiaf/` |
| --- | --- | --- |
| `voice_quality` | Independent probabilities for 25 voice descriptors and labels above 0.5 | `wavlm-large-voice-quality` |
| `fluency` | Fluent/disfluent probabilities and five disfluency-type probabilities | `wavlm-large-speech-flow` |
| `emotion` | Nine-class emotion probabilities and predicted label | `wavlm-large-categorical-emotion` |
| `emotion_dim` | Arousal, valence, dominance in the native model scale | `wavlm-large-msp-podcast-emotion-dim` |
| `broad_accent` | Three-class accent distribution and predicted label | `wavlm-large-broader-accent` |
| `narrow_accent` | Sixteen-class accent distribution and predicted label | `wavlm-large-narrow-accent` |
| `age_sex` | Estimated age in years, binary sex probabilities and predicted label | `wavlm-large-age-sex` |

The adapter follows the official example scripts' label ordering and
activation functions. Five model revisions are pinned in the adapter;
`narrow_accent` and `emotion` use the authors' `main` branch. Set
`model_revisions` per selected trait to use explicit Hugging Face commit SHAs.
The configured model and revision are recorded with every trait's result.

## Recording duration and output

The original training window is 3–15 seconds at 16 kHz. VERSA downmixes
time-major multichannel waveforms, resamples audio, and raises an error for
recordings shorter than three seconds. For longer recordings, other heads use
balanced, contiguous windows of at most 15 seconds; the fluency head uses
three-second windows shifted by one second and an additional end-aligned
window if needed. Each window uses the upstream model's own feature
extraction. The utterance profile averages window probabilities/regression
outputs equally, and then derives predicted labels from the averaged values.
For fluency, types above 0.7 are reported when the window or aggregate is
classified as disfluent.

The output record contains a nested `vox_profile` dictionary keyed by the
selected traits. For example, dimensional emotion yields:

```json
{
  "key": "utterance_001",
  "vox_profile": {
    "emotion_dim": {
      "model": "tiantiaf/wavlm-large-msp-podcast-emotion-dim",
      "revision": "348ce815faa5dd1fd27adb72d78d7d0733cadcd9",
      "window_count": 1,
      "arousal": 0.42,
      "valence": 0.61,
      "dominance": 0.55
    }
  }
}
```

These numbers illustrate the JSON schema. Set `include_segments: true` to
also obtain each window's timestamps (seconds within the recording), raw
predictions and labels. For mixed-speaker recordings, these predictions
describe the audio windows; supply single-speaker segments for
speaker-specific analysis. The nested fields are intended for downstream
profiling and attribute-level comparisons.

The adapter's registration, scoring contract and transformations are covered
by mocked backend tests. To run the optional checkpoint-backed parity test in
an environment with the dependencies and weights available, use:

```bash
VERSA_RUN_REAL_MODEL_TESTS=1 pytest test/test_pipeline/test_vox_profile.py -k real_model
```

Live model/checkpoint parity remains to be verified.
