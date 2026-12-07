# Jev Tiny NISQA Live

`jev_nisqa_live` estimates the overall listening quality of a single phone speech recording on a 1–5 scale. It uses the [NISQA Live rating head](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live) trained on English phone speech with the original Jev Tiny checkpoint. The output is the expected rating across five ordered levels. It needs no reference audio or transcript.

## Run on CPU

In a VERSA environment with a matching CPU PyTorch and TorchAudio installation, install the [published SDK 0.5.0](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/tag/sdk-v0.5.0) and prepare its two pinned snapshots. The base and rating-head weights use the [CC BY-NC-SA 4.0 license](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/63057b786f90c0faf5a98ffaa285e05c9bb76a5d/LICENSE), including its noncommercial condition. Enabling this metric requires obtaining the weights separately.

```sh
python -m pip install 'qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.5.0/qwen_audio_jev-0.5.0-py3-none-any.whl#sha256=511efc69d0aff5f65389ccd363914b06737fa90bacf99a31a0062daad7f48b6e'
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live decision-head.json score.safetensors --revision 44048dff53a161e25160577a0824bc8c2974e3dd
python -m versa.bin.scorer --score_config egs/separate_metrics/jev_nisqa_live.yaml --pred audio/ --io dir --output_file results.jsonl
```

Place mono WAV files in `audio/`. Scoring uses the local snapshots, loads the CPU model once per scorer process and verifies the rating head against its base. For an existing download, set `checkpoint` to the base directory and `decision_head` to the descriptor path in the example YAML. If using VERSA's `--cache_folder`, first download both snapshots with `hf download --cache-dir CACHE/huggingface`, where `CACHE` is that folder.

The metric accepts a one-dimensional waveform and its original sample rate. The SDK resamples to 16 kHz using FFmpeg and scores the full recording if the audio and question together fit the released processor’s 2,048-token context. Six minutes already exceeds that budget. Longer inputs produce a failed metric in VERSA. Split them into shorter clips before scoring and interpret each clip’s rating separately. Both mono float audio in [-1, 1] and signed PCM16 are supported. The Python metric rejects multi-channel arrays; VERSA's file scorer selects the first channel before calling waveform metrics.

To check a prepared installation, set `VERSA_JEV_NISQA_EXAMPLE` to the local path of the [published example WAV](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live/resolve/44048dff53a161e25160577a0824bc8c2974e3dd/example.wav) and run `pytest -q test/test_metrics/test_jev_nisqa_live.py -m real_model`. The reference-condition clip scores about 3.29 in CPU FP32.

## Interpretation

The head was trained to predict listener mean opinion scores. Individual recordings can move farther from the human mean after tuning. The [232-recording held-out evaluation](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny-NISQA-Live#how-close-are-the-ratings-to-listeners) includes original and tuned predictions for German conversation recordings and reference conditions. This metric predicts overall quality; VERSA's separate `nisqa` metric also estimates degradation dimensions.
