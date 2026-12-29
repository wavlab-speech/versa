"""Optional CPU inference with the published Jev rating head."""

import hashlib
import os
from pathlib import Path

import pytest
import soundfile as sf

from versa.huggingface_cache import get_hf_cache_dir
from versa.utterance_metrics import jev_nisqa_live as jev


@pytest.mark.real_model
@pytest.mark.skipif(
    os.environ.get("VERSA_RUN_REAL_MODEL_TESTS") != "1",
    reason="Set VERSA_RUN_REAL_MODEL_TESTS=1 after preparing the two snapshots and example.wav",
)
def test_published_example():
    """Check the released model and its fixed reference-condition recording on CPU."""
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(
            jev.HEAD_REPO,
            "example.wav",
            revision=jev.HEAD_REV,
            cache_dir=get_hf_cache_dir(),
            local_files_only=True,
        )
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "f3840d09ae70ee57c427e3c69e5dc09677350d2cec475fd5510bd3805aebd35f"
    )
    wave, rate = sf.read(path)
    score = jev.JevNisqaLiveMetric().compute(wave, metadata={"sample_rate": rate})
    # The released SDK on this WAV in CPU FP32 with the fixed head gives 3.28729.
    assert score["jev_nisqa_live"] == pytest.approx(3.28729, abs=0.01)
