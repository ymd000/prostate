"""Wrap wsi-toolbox presets to extract frozen spatial tokens for segmentation."""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from prostate.config import ENCODER_SPECS
from prostate.data import Sample, cached_arrays, grid_positions, read_tile
from prostate.token_data import validate_token_cache

ENCODER_ID = "gigapath-flash"
TOKEN_DIM = 384
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_gigapath_flash(device: torch.device) -> tuple[nn.Module, list[float], list[float]]:
    """Compatibility entry point for existing GigaPath experiments."""
    return _load_preset("gigapath-flash", device)


def _load_preset(name: str, device: torch.device) -> tuple[nn.Module, list[float], list[float]]:
    from wsi_toolbox.presets.tile import get_tile_preset

    preset = get_tile_preset(name)
    model = preset.create_model()
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model.to(device), list(preset.norm_mean), list(preset.norm_std)


def load_encoder(name: str, device: torch.device) -> tuple[nn.Module, list[float], list[float]]:
    if name == "gigapath-flash":
        return load_gigapath_flash(device)
    if name not in ENCODER_SPECS:
        raise ValueError(f"Unsupported spatial encoder: {name}")
    return _load_preset(name, device)


def spatial_token_map(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Remove all prefix tokens and preserve the encoder's patch-coordinate order.

    Use the preset model directly: pooled CLS features and fixed tail slices are
    insufficient for variable-size spatial grids. UNI2 has 1 CLS + 8 registers.
    """
    features = model.forward_features(images)
    prefix = getattr(model, "num_prefix_tokens", 1)
    tokens = features[:, prefix:, :]
    token_size = getattr(getattr(model, "patch_embed", None), "patch_size", (16, 16))
    if isinstance(token_size, int):
        token_size = (token_size, token_size)
    height = (images.shape[-2] + token_size[0] - 1) // token_size[0]
    width = (images.shape[-1] + token_size[1] - 1) // token_size[1]
    if tokens.shape[1] != height * width:
        raise ValueError(
            f"Encoder returned {tokens.shape[1]} spatial tokens; expected {height}x{width} "
            f"after removing {prefix} prefix tokens"
        )
    return tokens.reshape(len(images), height, width, -1).permute(0, 3, 1, 2)


def _encode_batch(
    model: nn.Module,
    rgb_batch: np.ndarray,
    mean: list[float],
    std: list[float],
    device: torch.device,
) -> np.ndarray:
    """Run encoder on BHWC uint8 RGB; save BHWD spatial features in float16."""
    x = torch.from_numpy(np.ascontiguousarray(rgb_batch.transpose(0, 3, 1, 2))).float().div_(255)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - mean_t) / std_t
    x = x.to(device)
    with torch.inference_mode():
        tokens_2d = spatial_token_map(model, x).permute(0, 2, 3, 1)
    return tokens_2d.half().cpu().numpy()


def extract_sample(
    sample: Sample,
    model: nn.Module,
    mean: list[float],
    std: list[float],
    token_dir: Path,
    patch_size: int,
    batch_size: int,
    device: torch.device,
    encoder: str = "gigapath-flash",
) -> Path:
    h5_path = token_dir / f"{sample.image_id}.h5"
    if h5_path.exists():
        validate_token_cache(sample, h5_path, patch_size, encoder)
        return h5_path

    rgb, _ = cached_arrays(sample.rgb_cache, sample.label_cache)
    height, width = rgb.shape[:2]
    positions = list(grid_positions(height, width, patch_size))

    all_tokens: list[np.ndarray] = []
    buf: list[np.ndarray] = []

    def _flush():
        all_tokens.append(_encode_batch(model, np.stack(buf), mean, std, device))
        buf.clear()

    for top, left in positions:
        buf.append(read_tile(rgb, top, left, patch_size))
        if len(buf) == batch_size:
            _flush()
    if buf:
        _flush()

    tokens_array = np.concatenate(all_tokens, axis=0)  # (N, grid, grid, TOKEN_DIM)
    spec = ENCODER_SPECS[encoder]
    grid = patch_size // spec.token_size
    if tokens_array.shape != (len(positions), grid, grid, spec.token_dim):
        raise ValueError(f"Unexpected spatial token shape for {encoder}: {tokens_array.shape}")
    pos_array = np.array(positions, dtype=np.int32)  # (N, 2)

    temp = h5_path.with_suffix(".tmp.h5")
    token_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(temp, "w") as f:
        f.attrs["image_id"] = sample.image_id
        f.attrs["width"] = width
        f.attrs["height"] = height
        f.attrs["patch_size"] = patch_size
        f.attrs["encoder"] = encoder
        f.attrs["token_dim"] = spec.token_dim
        f.attrs["token_size"] = spec.token_size
        f.create_dataset("tokens", data=tokens_array, compression="lzf")
        f.create_dataset("positions", data=pos_array)
    temp.replace(h5_path)
    return h5_path


def extract_dataset(
    samples: list[Sample],
    token_dir: Path,
    patch_size: int,
    batch_size: int,
    device: torch.device,
    encoder: str = "gigapath-flash",
):
    if batch_size < 1:
        raise ValueError("extract batch size must be positive")
    model, mean, std = load_encoder(encoder, device)
    for sample in tqdm(samples, desc="Extracting tokens"):
        extract_sample(sample, model, mean, std, token_dir, patch_size, batch_size, device, encoder)
