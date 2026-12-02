import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from prostate.config import Config
from prostate.inference import load_checkpoint_model
from prostate.lora_model import LORA_ARCHITECTURE, LoRALinear, Uni2LoRASegmenter


def test_lora_starts_as_exact_base_projection_and_only_adapters_update():
    torch.manual_seed(7)
    base = nn.Linear(12, 36)
    inputs = torch.randn(2, 5, 12)
    expected = base(inputs).detach()
    frozen = base.weight.detach().clone()
    layer = LoRALinear(base, rank=4, alpha=8)
    torch.testing.assert_close(layer(inputs), expected)
    optimizer = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        layer(inputs).square().mean().backward()
        optimizer.step()
    torch.testing.assert_close(base.weight, frozen, rtol=0, atol=0)
    assert base.weight.grad is None
    assert layer.lora_a.weight.grad.abs().sum() > 0
    assert layer.lora_b.weight.abs().sum() > 0
    assert not torch.equal(layer(inputs), expected)


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_online_uni2_has_adapter_gradients_and_preserves_frozen_weights(
    tiny_uni2_preset, checkpointing, autocast
):
    model = Uni2LoRASegmenter(
        base_channels=2,
        lora_rank=4,
        lora_alpha=8,
        lora_dropout=0.1,
        encoder_grad_checkpointing=checkpointing,
    )
    assert model.training and not model.encoder.training and model.decoder.training
    assert all(
        layer.dropout.training for layer in model.encoder.modules() if isinstance(layer, LoRALinear)
    )
    frozen = {
        name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad
    }
    assert all(
        ".lora_" in name or name.startswith("decoder.")
        for name, p in model.named_parameters()
        if p.requires_grad
    )
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    images = torch.rand(2, 3, 28, 42)
    targets = torch.randint(0, 5, (2, 28, 42))
    for _ in range(2):
        optimizer.zero_grad()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
            logits = model(images)
        assert logits.shape == (2, 5, 28, 42) and torch.isfinite(logits).all()
        F.cross_entropy(logits.float(), targets).backward()
        optimizer.step()
    for name, p in model.named_parameters():
        if name in frozen:
            torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
            assert p.grad is None
        elif ".lora_" in name:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    model.eval()
    assert not any(
        layer.dropout.training for layer in model.encoder.modules() if isinstance(layer, LoRALinear)
    )


def checkpoint_for(model):
    return {
        "architecture": LORA_ARCHITECTURE,
        "model": {
            "num_classes": 5,
            "base_channels": 2,
            "normalization": "group",
            "lora_rank": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "encoder_grad_checkpointing": False,
        },
        "encoder": "uni2",
        "encoder_fingerprint": model.base_fingerprint,
        "lora_targets": model.lora_targets,
        "model_state": model.adapter_state_dict(),
    }


def test_compact_checkpoint_round_trip_restores_exact_predictions(tiny_uni2_preset, tmp_path):
    model = Uni2LoRASegmenter(base_channels=2, lora_rank=4, lora_alpha=8).eval()
    with torch.no_grad():
        for layer in model.encoder.modules():
            if isinstance(layer, LoRALinear):
                layer.lora_b.weight.normal_(std=0.05)
    inputs = torch.rand(1, 3, 28, 28)
    with torch.inference_mode():
        expected = model(inputs)
    data = checkpoint_for(model)
    state = data["model_state"]
    assert "input_mean" in state and "decoder.head.weight" in state
    assert all(not name.startswith("encoder.") or ".lora_" in name for name in state)
    assert not any(".base." in name or "patch_embed" in name for name in state)
    path = tmp_path / "checkpoint.pt"
    torch.save(data, path)
    restored = load_checkpoint_model(
        torch.load(path, weights_only=True), torch.device("cpu")
    ).eval()
    assert restored.encoder is not model.encoder
    with torch.inference_mode():
        torch.testing.assert_close(restored(inputs), expected, rtol=0, atol=0)


@pytest.mark.parametrize("problem", ["fingerprint", "targets", "missing_adapter", "extra_base"])
def test_incomplete_or_incompatible_adapter_checkpoint_is_rejected(tiny_uni2_preset, problem):
    model = Uni2LoRASegmenter(base_channels=2, lora_rank=4, lora_alpha=8)
    data = copy.deepcopy(checkpoint_for(model))
    if problem == "fingerprint":
        data["encoder_fingerprint"] = "different-base-weights"
    elif problem == "targets":
        data["lora_targets"] = []
    elif problem == "missing_adapter":
        del data["model_state"][next(key for key in data["model_state"] if ".lora_a." in key)]
    else:
        data["model_state"]["encoder.patch_embed.proj.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="LoRA checkpoint"):
        load_checkpoint_model(data, torch.device("cpu"))


@pytest.mark.parametrize(
    "changes",
    [
        {"lora_rank": -1},
        {"encoder": "gigapath-flash"},
        {"lora_alpha": 0},
        {"lora_alpha": float("nan")},
        {"lora_dropout": -0.1},
        {"lora_dropout": 1},
        {"lora_learning_rate": 0},
        {"lora_learning_rate": float("inf")},
        {"encoder": "none"},
    ],
)
def test_bad_lora_configuration_fails_before_loading_weights(changes):
    settings = {"encoder": "uni2", "lora_rank": 8} | changes
    with pytest.raises(ValueError):
        Config(**settings)


def test_lora_disabled_keeps_old_saved_configs_compatible():
    for encoder in ("none", "gigapath-flash", "uni2"):
        assert not any(
            "lora" in key or "grad_checkpointing" in key
            for key in Config(encoder=encoder).to_dict()
        )
    with pytest.raises(ValueError, match="requires LoRA"):
        Config(encoder="uni2", encoder_grad_checkpointing=True)
