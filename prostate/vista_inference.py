"""Bounded-memory VISTA probability caching and threshold-based five-class labels."""

import json
from pathlib import Path

import numpy as np

from prostate.config import VISTA_PROTOCOL, VISTA_REPO_ID, VistaConfig
from prostate.data import CLASS_NAMES, Sample, read_tile
from prostate.inference import save_label_png, tile_positions
from prostate.vista_model import TEXT_TEMPLATE, local_model_identity


def write_json(path: Path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def inference_identity(config: VistaConfig) -> dict:
    return {
        "protocol": VISTA_PROTOCOL,
        "repo_id": VISTA_REPO_ID,
        "revision": config.model_revision if config.model_dir is None else None,
        "local_files_sha256": local_model_identity(config.model_dir) if config.model_dir else None,
        "texts": [TEXT_TEMPLATE.format(p) for p in config.prompts],
        "classes": list(CLASS_NAMES[1:]),
        "model_input_size": config.model_input_size,
        "patch_size": config.patch_size,
        "halo": config.halo,
        "amp": config.amp,
        "amp_dtype": config.amp_dtype,
        "tiling": "retained_core_reflect_v1",
        "probabilities": "independent_binary_softmax_foreground_float32",
        "box_prompts": False,
        "tissue_mask": False,
    }


def probability_metadata(sample: Sample, identity: dict) -> dict:
    return {
        "image_id": sample.image_id,
        "image_fingerprint": sample.fingerprint["image"],
        "shape": [4, sample.height, sample.width],
        "inference": identity,
    }


def probability_current(path: Path, expected: dict) -> bool:
    if not path.is_file() or not path.with_suffix(".json").is_file():
        return False
    try:
        metadata = json.loads(path.with_suffix(".json").read_text())
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        return (
            all(metadata.get(key) == value for key, value in expected.items())
            and list(values.shape) == expected["shape"]
            and values.dtype == np.float32
            and isinstance(metadata.get("model"), dict)
        )
    except (OSError, ValueError, KeyError, EOFError):
        return False


def validate_probabilities(probabilities: np.ndarray):
    if (
        probabilities.ndim != 3
        or probabilities.shape[0] != 4
        or min(probabilities.shape[1:]) < 1
        or not np.issubdtype(probabilities.dtype, np.floating)
        or not np.isfinite(probabilities).all()
        or probabilities.min() < 0
        or probabilities.max() > 1
    ):
        raise ValueError(
            "Expected four finite probability maps in [0, 1], ordered non_cancer/GP3/GP4/GP5"
        )


def labels_from_probabilities(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    validate_probabilities(probabilities)
    # Ties between foreground classes use the first class in the saved order.
    # Exactly equal to threshold is background; never subtract the four-way sum.
    labels = probabilities.argmax(axis=0).astype(np.uint8) + 1
    labels[probabilities.max(axis=0) <= threshold] = 0
    return labels


def predict_probabilities(predictor, rgb: np.ndarray, path: Path, config: VistaConfig):
    height, width = rgb.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=(4, height, width)
    )
    try:
        for top, left, core_h, core_w in tile_positions(
            height, width, config.patch_size, config.halo
        ):
            rgb_tile = read_tile(rgb, top - config.halo, left - config.halo, config.patch_size)
            probabilities = predictor(rgb_tile)
            validate_probabilities(probabilities)
            if probabilities.shape[1:] != (config.patch_size, config.patch_size):
                raise ValueError("VISTA probabilities must match the original RGB tile size")
            halo = config.halo
            output[:, top : top + core_h, left : left + core_w] = probabilities[
                :, halo : halo + core_h, halo : halo + core_w
            ]
        output.flush()
    finally:
        del output
    temporary.replace(path)


def save_threshold_prediction(probability_path: Path, output_path: Path, threshold: float):
    probabilities = np.load(probability_path, mmap_mode="r", allow_pickle=False)
    if probabilities.ndim != 3 or probabilities.shape[0] != 4:
        raise ValueError("Probability cache must have shape (4, H, W)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".partial.npy")
    output = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.uint8, shape=probabilities.shape[1:]
    )
    try:
        for top in range(0, probabilities.shape[1], 256):
            output[top : top + 256] = labels_from_probabilities(
                probabilities[:, top : top + 256], threshold
            )
        output.flush()
    finally:
        del output
    temporary.replace(output_path)
    labels = np.load(output_path, mmap_mode="r", allow_pickle=False)
    save_label_png(labels, output_path.with_suffix(".png"))
