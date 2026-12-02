"""UNI2 segmentation with trainable QKV LoRA and compact, base-verified checkpoints."""

import hashlib
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from prostate.config import ENCODER_SPECS
from prostate.extractor import load_encoder, spatial_token_map
from prostate.model import TokenDecoder

LORA_ARCHITECTURE = "uni2_lora_segmentation_v1"


class LoRALinear(nn.Module):
    """Frozen projection plus (alpha / rank) * B(A(x)); B starts at zero."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank < 1 or not math.isfinite(alpha) or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError("LoRA requires positive rank/alpha and dropout in [0, 1)")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        options = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.lora_a = nn.Linear(base.in_features, rank, bias=False, **options)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False, **options)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.base(inputs) + self.lora_b(self.lora_a(self.dropout(inputs))) * self.scale


def encoder_fingerprint(encoder: nn.Module) -> str:
    """Identify the exact frozen weights without storing them in every fold.

    Stream one tensor at a time; do not keep another copy of the full UNI2 model.
    This runs at construction/load, never in the per-batch training path.
    """
    digest = hashlib.sha256()
    for name, tensor in encoder.state_dict().items():
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        values = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(values.numpy().tobytes())
    return digest.hexdigest()


def attach_qkv_lora(encoder: nn.Module, rank: int, alpha: float, dropout: float) -> list[str]:
    encoder.requires_grad_(False)
    targets = [
        name
        for name, layer in encoder.named_modules()
        if name.endswith(".attn.qkv") and isinstance(layer, nn.Linear)
    ]
    if not targets:
        raise ValueError("UNI2 model has no supported attention qkv projections")
    for name in targets:
        parent_name, attribute = name.rsplit(".", 1)
        parent = encoder.get_submodule(parent_name)
        setattr(parent, attribute, LoRALinear(getattr(parent, attribute), rank, alpha, dropout))
    return targets


class Uni2LoRASegmenter(nn.Module):
    """RGB [0,1] -> internally normalized UNI2 + LoRA -> full-resolution logits."""

    def __init__(
        self,
        num_classes: int = 5,
        base_channels: int = 32,
        normalization: str = "group",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        encoder_grad_checkpointing: bool = False,
        device: torch.device | None = None,
    ):
        super().__init__()
        device = device or torch.device("cpu")
        self.encoder, mean, std = load_encoder("uni2", device)
        self.base_fingerprint = encoder_fingerprint(self.encoder)
        self.lora_targets = attach_qkv_lora(self.encoder, lora_rank, lora_alpha, lora_dropout)
        spec = ENCODER_SPECS["uni2"]
        self.decoder = TokenDecoder(
            num_classes, base_channels, normalization, spec.token_dim, spec.token_size
        )
        self.encoder_grad_checkpointing = encoder_grad_checkpointing
        self.register_buffer("input_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("input_std", torch.tensor(std).view(1, 3, 1, 1))
        self.to(device)
        self.train()

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the pretrained backbone deterministic; only LoRA dropout follows train mode.
        self.encoder.eval()
        for module in self.encoder.modules():
            if isinstance(module, LoRALinear):
                module.train(mode)
        return self

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        inputs = (rgb - self.input_mean) / self.input_std
        if self.encoder_grad_checkpointing and self.training and torch.is_grad_enabled():
            # Non-reentrant checkpointing also works when the frozen patch embedding's
            # input does not require gradients, while preserving all adapter gradients.
            tokens = checkpoint(
                lambda images: spatial_token_map(self.encoder, images), inputs, use_reentrant=False
            )
        else:
            tokens = spatial_token_map(self.encoder, inputs)
        return self.decoder(tokens.float())

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """Decoder, normalization and adapter tensors; exclude the frozen backbone."""
        return {
            name: value.detach().cpu()
            for name, value in self.state_dict().items()
            if not name.startswith("encoder.") or ".lora_a." in name or ".lora_b." in name
        }

    def load_adapter_state(self, checkpoint_data: dict):
        if checkpoint_data.get("encoder_fingerprint") != self.base_fingerprint:
            raise ValueError("LoRA checkpoint requires different UNI2 base weights")
        if checkpoint_data.get("lora_targets") != self.lora_targets:
            raise ValueError("LoRA checkpoint attention targets do not match UNI2")
        state = checkpoint_data["model_state"]
        expected = set(self.adapter_state_dict())
        if set(state) != expected:
            raise ValueError("LoRA checkpoint must contain exactly its adapters and decoder")
        # All missing entries belong to the verified frozen base. Extra/missing adapter
        # keys have already been rejected; load_state_dict still validates tensor shapes.
        self.load_state_dict(state, strict=False)
