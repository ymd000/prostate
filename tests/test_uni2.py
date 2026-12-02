import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from prostate.__main__ import main
from prostate.config import Config
from prostate.data import IGNORE_INDEX, prepare_dataset
from prostate.extractor import _encode_batch, extract_sample, load_encoder, spatial_token_map
from prostate.inference import load_checkpoint_model, predict_image, predict_tiled_with_encoder
from prostate.model import TokenDecoder
from prostate.pipeline import evaluate_run, extract_run, run_cv
from prostate.token_data import TokenPatchDataset
from prostate.training_evaluation import evaluate_training_run


class FakeUni2(nn.Module):
    """Preserve UNI2's patch stride, channels and prefixes without downloading weights."""

    num_prefix_tokens = 9

    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.patch_embed = SimpleNamespace(patch_size=(14, 14))
        self.calls = 0

    def forward_features(self, images):
        assert not torch.is_grad_enabled()
        self.calls += 1
        values = F.avg_pool2d(images[:, :1] * 255, 14, 14).flatten(2).transpose(1, 2)
        tokens = values.expand(-1, -1, 1536)
        prefixes = images.new_full((len(images), 9, 1536), -999)
        return torch.cat((prefixes, tokens), dim=1)


@pytest.fixture
def uni2_preset(monkeypatch):
    from wsi_toolbox.presets.tile import TilePreset

    models = []

    def create():
        model = FakeUni2()
        models.append(model)
        return model

    preset = TilePreset("uni2", create_model=create, norm_mean=(0, 0, 0), norm_std=(1, 1, 1))

    def lookup(name):
        assert name == "uni2"
        return preset

    monkeypatch.setattr("wsi_toolbox.presets.tile.get_tile_preset", lookup)
    return models


def make_data(path):
    path.mkdir()
    for name in ("caseA_1", "caseA_2", "caseB_1", "caseC_1"):
        Image.new("RGB", (21, 19), (100, 80, 160)).save(path / f"{name}.jpg")
        Image.new("RGBA", (21, 19), (0, 0, 255, 255)).save(path / f"{name}.png")


def test_uni2_defaults_and_explicit_sizes_do_not_change_existing_configs():
    assert Config().patch_size == Config(encoder="gigapath-flash").patch_size == 256
    assert Config().token_dir == Path("outputs/tokens")
    config = Config(encoder="uni2")
    assert config.patch_size == 224 and config.token_dir == Path("outputs/tokens-uni2")
    assert config.to_dict()["patch_size"] == 224
    assert Config(encoder="uni2", patch_size=448).patch_size == 448
    with pytest.raises(ValueError, match="multiple of 14"):
        Config(encoder="uni2", patch_size=256)


def test_cli_selects_uni2_defaults_without_loading_encoder(monkeypatch, tmp_path):
    captured = []

    def capture(config, folds, resume):
        captured.append(config)
        return {
            "complete": False,
            "images_evaluated": 0,
            "cases_evaluated": 0,
            "primary_case_mean": {},
        }

    monkeypatch.setattr("prostate.__main__.run_cv", capture)
    main(["cv", "--encoder", "uni2", "--run-dir", str(tmp_path)])
    assert captured[-1].patch_size == 224
    assert captured[-1].token_dir == Path("outputs/tokens-uni2")
    main(["cv", "--encoder", "uni2", "--patch-size", "448", "--token-dir", str(tmp_path)])
    assert captured[-1].patch_size == 448 and captured[-1].token_dir == tmp_path


def test_wsi_preset_is_frozen_and_all_nine_prefix_tokens_are_excluded(uni2_preset):
    model, mean, std = load_encoder("uni2", torch.device("cpu"))
    assert model is uni2_preset[0] and not model.training
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert mean == [0, 0, 0] and std == [1, 1, 1]
    values = np.arange(6, dtype=np.uint8).reshape(2, 3)
    pixels = np.repeat(np.repeat(values, 14, axis=0), 14, axis=1)
    rgb = np.repeat(pixels[None, ..., None], 3, axis=3)
    tokens = _encode_batch(model, rgb, mean, std, torch.device("cpu"))
    assert tokens.shape == (1, 2, 3, 1536) and tokens.dtype == np.float16
    np.testing.assert_array_equal(tokens[0, ..., 0], values)
    assert tokens.min() >= 0
    model.num_prefix_tokens = 1
    with torch.inference_mode(), pytest.raises(ValueError, match="spatial tokens"):
        spatial_token_map(model, torch.zeros(1, 3, 28, 42))


def test_timm_uni2_layout_at_standard_and_dynamic_sizes_without_weights():
    from timm.models.vision_transformer import VisionTransformer

    torch.set_num_threads(1)
    model = VisionTransformer(
        img_size=224,
        patch_size=14,
        embed_dim=24,
        depth=1,
        num_heads=3,
        reg_tokens=8,
        no_embed_class=True,
        dynamic_img_size=True,
    ).eval()
    assert model.num_prefix_tokens == 9
    with torch.inference_mode():
        for side, grid in ((224, 16), (448, 32)):
            inputs = torch.randn(1, 3, side, side)
            all_tokens = model.forward_features(inputs)
            assert all_tokens.shape == (1, 9 + grid * grid, 24)
            spatial = spatial_token_map(model, inputs)
            expected = all_tokens[:, 9:].reshape(1, grid, grid, 24).permute(0, 3, 1, 2)
            torch.testing.assert_close(spatial, expected)


@pytest.mark.parametrize("token_dim,token_size", [(384, 16), (1536, 14)])
def test_decoder_restores_pixel_size_and_backward_for_each_encoder(token_dim, token_size):
    torch.set_num_threads(1)
    model = TokenDecoder(base_channels=2, token_dim=token_dim, token_size=token_size)
    logits = model(torch.randn(1, token_dim, 2, 3))
    assert logits.shape == (1, 5, 2 * token_size, 3 * token_size)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert model.head.weight.grad is not None
    assert model.upsamples[0].weight.grad is not None


@pytest.mark.parametrize("problem", ["encoder", "missing_encoder", "channels", "height"])
def test_cache_identity_shape_and_reuse_are_checked(tmp_path, uni2_preset, problem):
    make_data(tmp_path / "data")
    samples = prepare_dataset(tmp_path / "data", tmp_path / "cache")
    model, mean, std = load_encoder("uni2", torch.device("cpu"))
    path = extract_sample(
        samples[0], model, mean, std, tmp_path / "tokens", 28, 1, torch.device("cpu"), "uni2"
    )
    dataset = TokenPatchDataset(samples[:1], path.parent, 28, 42, encoder="uni2")
    tokens, labels = dataset[0]
    assert tokens.shape == (1536, 2, 2)
    assert int((labels != IGNORE_INDEX).sum()) == 21 * 19
    with h5py.File(path, "r+") as cache:
        if problem == "encoder":
            cache.attrs["encoder"] = "gigapath-flash"
        elif problem == "missing_encoder":
            del cache.attrs["encoder"]
        elif problem == "height":
            cache.attrs["height"] += 1
        else:
            values = cache["tokens"][..., :384]
            del cache["tokens"]
            cache.create_dataset("tokens", data=values)
    calls = model.calls
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Token cache .*mismatch"):
        extract_sample(
            samples[0], model, mean, std, path.parent, 28, 1, torch.device("cpu"), "uni2"
        )
    assert model.calls == calls and path.read_bytes() == before
    with pytest.raises(ValueError, match="Token cache .*mismatch"):
        TokenPatchDataset(samples[:1], path.parent, 28, 42, encoder="uni2")


@pytest.mark.parametrize("patch_size", [14, 28])
def test_uni2_inference_preserves_pixel_coordinates_at_partial_image_edges(tmp_path, patch_size):
    class DecodeValues(nn.Module):
        def forward(self, tokens):
            values = tokens[:, :1] / 40
            logits = torch.cat([-(values - value).square() for value in range(5)], dim=1)
            return logits.repeat_interleave(14, dim=2).repeat_interleave(14, dim=3)

    # Constant classes per token, including partial 28px tiles at the image edges.
    y, x = np.indices((42, 70))
    truth = ((y // 14 + x // 14) % 5).astype(np.uint8)
    rgb = np.repeat((truth * 40)[..., None], 3, axis=2)
    output = tmp_path / "prediction.npy"
    prediction = predict_tiled_with_encoder(
        FakeUni2(),
        [0, 0, 0],
        [1, 1, 1],
        DecodeValues(),
        rgb,
        output,
        patch_size,
        0,
        torch.device("cpu"),
        amp=False,
        target=truth,
    )
    np.testing.assert_array_equal(prediction, truth)
    report = json.loads(output.with_suffix(".archive_metrics.json").read_text())
    assert report["pixels"] == truth.size


def test_uni2_extraction_cv_recovery_and_prediction_use_the_same_preset(
    tmp_path, uni2_preset, monkeypatch
):
    make_data(tmp_path / "data")
    config = Config(
        encoder="uni2",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        token_dir=tmp_path / "tokens",
        run_dir=tmp_path / "run",
        patch_size=28,
        halo=4,
        epochs=1,
        n_splits=2,
        batch_size=2,
        base_channels=2,
        device="cpu",
        cpu_threads=1,
    )
    extract_run(config, batch_size=2)
    with h5py.File(config.token_dir / "caseA_1.h5", "r") as cache:
        assert cache.attrs["encoder"] == "uni2" and cache.attrs["token_size"] == 14
        assert cache["tokens"].shape == (1, 2, 2, 1536)
    result = run_cv(config)
    assert result["complete"] and result["archive_metrics"]["complete"]
    assert result["images_evaluated"] == 4 and result["cases_evaluated"] == 3
    records = json.loads((config.run_dir / "oof_images.json").read_text())
    for record in records:
        path = config.run_dir / f"fold_{record['fold']}/checkpoint.pt"
        checkpoint = torch.load(path, weights_only=True)
        assert checkpoint["encoder"] == "uni2"
        assert checkpoint["model"]["token_dim"] == 1536
        assert checkpoint["model"]["token_size"] == 14
        assert record["case_id"] not in checkpoint["train_case_ids"]
        restored = load_checkpoint_model(checkpoint, torch.device("cpu"))
        assert restored.token_size == 14 and restored.upsamples[0].in_channels == 1536

    def no_training(*args, **kwargs):
        pytest.fail("A saved final checkpoint must not be retrained")

    monkeypatch.setattr("prostate.pipeline.train_token_fold", no_training)
    assert run_cv(config, resume=True) == result
    sidecar = config.run_dir / "oof/caseA_1.archive_metrics.json"
    sidecar.unlink()
    recovered = evaluate_run(config.run_dir, infer_missing=True, requested_device="cpu")
    assert recovered == result and sidecar.exists()
    training = evaluate_training_run(config.run_dir, "cpu", output_dir=tmp_path / "diagnostics")
    assert training["complete"] and training["folds_evaluated"] == [0, 1]
    output = tmp_path / "single.png"
    predict_image(
        config.run_dir / "fold_0/checkpoint.pt",
        config.data_dir / "caseA_1.jpg",
        output,
        torch.device("cpu"),
    )
    with Image.open(output) as image:
        assert image.size == (21, 19) and np.asarray(image).max() < 5
    assert len(uni2_preset) >= 5
