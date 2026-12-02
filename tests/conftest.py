"""Small, deterministic pretrained-model substitutes for offline LoRA tests."""

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn


@pytest.fixture
def tiny_uni2_preset(monkeypatch):
    from timm.models.vision_transformer import VisionTransformer
    from wsi_toolbox.presets.tile import TilePreset

    class TinyUni2(VisionTransformer):
        def __init__(self):
            super().__init__(
                img_size=224,
                patch_size=14,
                embed_dim=24,
                depth=2,
                num_heads=3,
                reg_tokens=8,
                no_embed_class=True,
                dynamic_img_size=True,
                num_classes=0,
            )
            self.output_projection = nn.Linear(24, 1536)

        def forward_features(self, inputs):
            return self.output_projection(super().forward_features(inputs))

    models = []

    def create():
        # Like loading pretrained weights, always return the same frozen base while
        # preserving the fold-specific RNG used to initialize adapters and decoder.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            model = TinyUni2()
        models.append(model)
        return model

    preset = TilePreset("uni2", create_model=create)

    def lookup(name):
        assert name == "uni2"
        return preset

    monkeypatch.setattr("wsi_toolbox.presets.tile.get_tile_preset", lookup)
    torch.set_num_threads(1)
    return models


@pytest.fixture
def lora_data(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    palette = np.array(
        [
            [255, 255, 255, 255],
            [0, 0, 0, 255],
            [0, 0, 255, 255],
            [0, 255, 0, 255],
            [255, 0, 0, 255],
        ],
        dtype=np.uint8,
    )
    for case in range(5):
        for image in range(2 if case == 0 else 1):
            image_id = f"case{case}_{image}"
            labels = ((np.indices((19, 29)).sum(0) + case + image) % 5).astype(np.uint8)
            rgb = np.repeat((labels * 40 + 20)[..., None], 3, axis=2)
            Image.fromarray(rgb).save(source / f"{image_id}.jpg")
            Image.fromarray(palette[labels]).save(source / f"{image_id}.png")
    return source
