import logging

import pytest
import torch

from fashn_vton import pipeline as pipeline_module
from fashn_vton.pipeline import TryOnPipeline
from fashn_vton.tryon_mmdit import TryOnModel


def make_tiny_model() -> TryOnModel:
    return TryOnModel(
        input_shape=(24, 24),
        hidden_size=40,
        n_heads=2,
        double_blocks_depth=1,
        single_blocks_depth=1,
        mlp_ratio=2,
        patch_size=12,
        axes_dim=(4, 8, 8),
        use_patch_mixer=False,
    )


def test_position_embedding_is_checkpoint_compatible():
    model = make_tiny_model()

    assert model.position_embedding.shape == (1, 1, 4, 10, 2, 2)
    assert "position_embedding" not in model.state_dict()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_model_dtype_conversion_preserves_float32_position_embedding(dtype):
    model = make_tiny_model()
    expected = model.position_embedding.clone()

    model.to(dtype=dtype)

    assert model.position_embedding.dtype == torch.float32
    torch.testing.assert_close(model.position_embedding, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_model_mps_conversion_preserves_float32_position_embedding():
    model = make_tiny_model()
    expected = model.position_embedding.clone()

    model.to(device="mps", dtype=torch.float16)

    assert model.position_embedding.device.type == "mps"
    assert model.position_embedding.dtype == torch.float32
    torch.testing.assert_close(model.position_embedding.cpu(), expected, rtol=0, atol=0)


def test_pipeline_setup_preserves_float32_position_embedding(monkeypatch, tmp_path):
    model = make_tiny_model()
    expected = model.position_embedding.clone()
    monkeypatch.setattr(pipeline_module, "TryOnModel", lambda: model)
    monkeypatch.setattr(pipeline_module, "load_checkpoint", lambda *_args, **_kwargs: model.state_dict())
    pipeline = TryOnPipeline.__new__(TryOnPipeline)
    pipeline.weights_dir = str(tmp_path)
    pipeline.logger = logging.getLogger("test")
    pipeline.device = torch.device("cpu")
    pipeline.inference_dtype = torch.bfloat16

    pipeline._setup_tryon_model()

    assert pipeline.tryon_model.position_embedding.dtype == torch.float32
    torch.testing.assert_close(pipeline.tryon_model.position_embedding, expected, rtol=0, atol=0)


def test_auto_device_prefers_mps_after_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    assert TryOnPipeline._resolve_device(None) == torch.device("mps")


def test_mps_uses_float16():
    pipeline = TryOnPipeline.__new__(TryOnPipeline)
    pipeline.device = torch.device("mps")

    assert pipeline._resolve_dtype() == torch.float16


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_tiny_forward_on_mps():
    model = make_tiny_model().to("mps", dtype=torch.float16).eval()
    image = torch.randn(1, 3, 24, 24, device="mps", dtype=torch.float16)
    pose = torch.randn(1, 1, 24, 24, device="mps", dtype=torch.float16)

    with torch.inference_mode():
        result = model(
            image,
            torch.rand(1, device="mps", dtype=torch.float16),
            image,
            image,
            pose,
            pose,
            garment_categories=torch.tensor([1], device="mps"),
        )

    assert result["x"].shape == image.shape
    assert result["x"].dtype == torch.float16
