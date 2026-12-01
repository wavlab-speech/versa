"""Optional CAL-MOS W2V-BERT 2.0 / BVCC quality prediction."""

from versa.definition import BaseMetric, MetricCategory, MetricMetadata, MetricType

MODEL_ID = "alefiury/CALMOS-W2V-BERT-2.0-BVCC"
MODEL_REVISION = "6b090a18842c441f218a486df7a0e120bb53107c"
BACKBONE_ID = "facebook/w2v-bert-2.0"
BACKBONE_REVISION = "da985ba0987f70aaeb84a80f2851cfac8c697a7b"


def calmos_setup(use_gpu=False):
    """Pin both the custom head code and its separately loaded encoder."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModel

    backbone = snapshot_download(
        BACKBONE_ID,
        revision=BACKBONE_REVISION,
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
    )
    config = AutoConfig.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True
    )
    # Upstream loads the encoder and feature extractor from this field without
    # accepting a revision. A resolved snapshot path pins both nested loads.
    config.backbone_name = backbone
    model = AutoModel.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        code_revision=MODEL_REVISION,
        trust_remote_code=True,
        config=config,
    )
    return model.to("cuda" if use_gpu else "cpu").eval()


def calmos_calculate(model, pred_x, gen_sr):
    """Match upstream predict preprocessing, masking, and default clipping."""
    import torch
    import torchaudio

    if isinstance(gen_sr, bool) or not isinstance(gen_sr, int) or gen_sr <= 0:
        raise ValueError("CAL-MOS requires a positive integer sample rate")
    waveform = torch.as_tensor(pred_x, dtype=torch.float32)
    if (
        waveform.ndim != 1
        or waveform.numel() == 0
        or not torch.isfinite(waveform).all()
    ):
        raise ValueError("CAL-MOS requires a nonempty finite mono waveform")
    if gen_sr != 16000:
        waveform = torchaudio.functional.resample(waveform, gen_sr, 16000)
    with torch.inference_mode():
        inputs = model.feature_extractor(
            [waveform.cpu().numpy()],
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        inputs = {
            key: value.to(model.inference_device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }
        scores = model(**inputs).scores.reshape(-1)
        if scores.numel() != 1 or not torch.isfinite(scores).all():
            raise ValueError("CAL-MOS returned an invalid MOS score")
        score = scores.clamp(float(model.config.mos_min), float(model.config.mos_max))
    return {"calmos_mos": score.item()}


class CalmosMetric(BaseMetric):
    def _setup(self):
        self.model = calmos_setup(self.config.get("use_gpu", False))

    def compute(self, predictions, references=None, metadata=None):
        return calmos_calculate(
            self.model, predictions, (metadata or {}).get("sample_rate", 16000)
        )

    def get_metadata(self):
        return _calmos_metadata()


def _calmos_metadata():
    return MetricMetadata(
        name="calmos",
        category=MetricCategory.INDEPENDENT,
        metric_type=MetricType.FLOAT,
        requires_reference=False,
        requires_text=False,
        gpu_compatible=True,
        auto_install=False,
        dependencies=[
            "torch",
            "torchaudio",
            "transformers",
            "huggingface_hub",
            "safetensors",
        ],
        description="CAL-MOS W2V-BERT 2.0 / BVCC speech MOS (1–5, higher is better)",
        paper_reference="https://arxiv.org/abs/2609.14956",
        implementation_source="https://github.com/Akcit-MOS-Prediction/CAL-MOS",
    )


def register_calmos_metric(registry):
    registry.register(CalmosMetric, _calmos_metadata())
