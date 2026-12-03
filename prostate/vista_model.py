"""Load the official VISTA implementation without redistributing its source/weights."""

import hashlib
import importlib.util
import inspect
from functools import partial
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from prostate.config import VISTA_REPO_ID, VistaConfig
from prostate.precision import resolve_precision

TEXT_TEMPLATE = "an image of {}"
TEXT_MODEL = "vinid/plip"
IMAGE_MODEL = "facebook/mask2former-swin-small-ade-semantic"
SAM_MODEL = "facebook/sam-vit-base"


class _PositionEmbeddingAdapter(torch.nn.Module):
    """Bridge transformers 5's shape-based call to VISTA's tensor-based call."""

    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, features, mask=None):
        return self.embedding(features.shape, features.device, features.dtype, mask=mask)


def adapt_transformers(model):
    embedding = model.transformer_module.position_embedder
    parameters = inspect.signature(embedding.forward).parameters
    if "shape" in parameters and "dtype" in parameters:
        # This position encoder has no state, so the checkpoint keys stay intact.
        if embedding.state_dict():
            raise ValueError("Unexpected stateful Mask2Former positional embedding")
        model.transformer_module.position_embedder = _PositionEmbeddingAdapter(embedding)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_model_identity(directory: Path) -> dict:
    """Fail early for incomplete snapshots and detect replaced code or weights."""
    files = ("models/backbones.py", "pytorch_model.bin", "LICENSE")
    for name in files:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing VISTA snapshot file: {directory / name}")
    return {name: file_sha256(directory / name) for name in files}


def import_official_model(path: Path, cache_dir: Path | None = None):
    spec = importlib.util.spec_from_file_location("_prostate_vista_backbones", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import the official VISTA implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if cache_dir is not None:
        # Only this private module gets cache-aware factories; transformers itself
        # is unchanged. The official constructors only use their from_pretrained.
        for name in ("CLIPTextModelWithProjection", "Mask2FormerModel", "SamModel"):
            upstream = getattr(module, name)
            setattr(
                module,
                name,
                SimpleNamespace(
                    from_pretrained=partial(upstream.from_pretrained, cache_dir=str(cache_dir))
                ),
            )
    return module.CustomSegmentationModel


def load_model_state(model: torch.nn.Module, path: Path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict) or not state:
        raise ValueError("VISTA checkpoint must contain a nonempty state_dict")
    prefixed = [key.startswith("model.") for key in state]
    if any(prefixed):
        if not all(prefixed):
            raise ValueError("VISTA checkpoint mixes wrapped and unwrapped state keys")
        state = {key.removeprefix("model."): value for key, value in state.items()}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(
            "VISTA weights do not match the official model implementation. "
            "Use code and weights from the same snapshot; the upstream reference uses "
            "transformers==4.46.1 (uv run --with 'transformers==4.46.1' python -m prostate vista ...)."
        ) from error


class VistaPredictor:
    """Four independent binary foreground probabilities, never a five-way softmax."""

    def __init__(self, model, processor, tokenizer, config: VistaConfig, device: torch.device):
        self.model = model.to(device).eval().requires_grad_(False)
        self.processor = processor
        self.config = config
        self.device = device
        self.amp, self.dtype = resolve_precision(device, config.amp, config.amp_dtype)
        self.texts = [TEXT_TEMPLATE.format(prompt) for prompt in config.prompts]
        encoded = tokenizer(
            self.texts, return_tensors="pt", padding="max_length", truncation=True, max_length=77
        )
        self.tokens = {key: encoded[key].to(device) for key in ("input_ids", "attention_mask")}
        self.provenance = {}

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("VISTA input must be HWC uint8 RGB")
        height, width = rgb.shape[:2]
        size = self.config.model_input_size
        resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        inputs = self.processor(images=resized, return_tensors="pt", do_resize=False, do_pad=False)[
            "pixel_values"
        ].to(self.device)
        maps = []
        for index in range(4):
            text = {key: value[index : index + 1] for key, value in self.tokens.items()}
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.amp):
                logits, _ = self.model(inputs, **text, box=None)
            if logits.shape != (1, 2, size, size) or not torch.isfinite(logits).all():
                raise ValueError("VISTA must return finite (1, 2, 512, 512) binary outputs")
            foreground = logits.float().softmax(dim=1)[0, 1].cpu().numpy()
            maps.append(cv2.resize(foreground, (width, height), interpolation=cv2.INTER_LINEAR))
        return np.stack(maps)


def load_vista(config: VistaConfig, device: torch.device) -> VistaPredictor:
    from huggingface_hub import snapshot_download
    from transformers import AutoImageProcessor, CLIPTokenizer

    directory = config.model_dir
    if directory is None:
        directory = Path(
            snapshot_download(
                VISTA_REPO_ID,
                revision=config.model_revision,
                cache_dir=str(config.model_cache_dir),
                allow_patterns=["models/backbones.py", "pytorch_model.bin", "LICENSE"],
            )
        )
    identity = local_model_identity(directory)
    constructor = import_official_model(directory / "models/backbones.py", config.model_cache_dir)
    model = constructor(
        TEXT_MODEL,
        bbx_random=1.0,
        tune_mode="freeze",
        mask2former_name=IMAGE_MODEL,
        num_queries=20,
        image_size=config.model_input_size,
        sam_pretrained=SAM_MODEL,
    )
    load_model_state(model, directory / "pytorch_model.bin")
    adapt_transformers(model)
    predictor = VistaPredictor(
        model,
        AutoImageProcessor.from_pretrained(IMAGE_MODEL, cache_dir=str(config.model_cache_dir)),
        CLIPTokenizer.from_pretrained(TEXT_MODEL, cache_dir=str(config.model_cache_dir)),
        config,
        device,
    )
    predictor.provenance = {
        "repo_id": VISTA_REPO_ID,
        "revision": config.model_revision if config.model_dir is None else None,
        "source": "huggingface_snapshot" if config.model_dir is None else "local_snapshot",
        "files_sha256": identity,
        "packages": {name: version(name) for name in ("torch", "transformers", "huggingface-hub")},
        "precision": str(predictor.dtype) if predictor.amp else "torch.float32",
        "device": str(device),
    }
    return predictor
