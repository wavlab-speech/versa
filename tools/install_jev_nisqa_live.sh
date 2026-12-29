#!/bin/bash
set -euo pipefail
PYTHON_BIN="${PYTHON:-python}"
# Verify the release wheel whether downloaded by pip or supplied locally.
wheel="https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.6.4/qwen_audio_jev-0.6.4-py3-none-any.whl"
if [[ -n "${JEV_WHEEL:-}" ]]; then
    wheel=$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve(strict=True).as_uri())' "$JEV_WHEEL")
fi
"$PYTHON_BIN" -m pip install "qwen-audio-jev[hf] @ ${wheel}#sha256=18fc066e097d753f2a34da6ac863bf998ddcfdd504b279b687d59d8b4c2e81ef"
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" -c 'from qwen_audio_jev import JevProcessor; from qwen_audio_jev.hf.inference import load_inference_model'
