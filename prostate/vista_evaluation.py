"""Evaluate a frozen VISTA model and cached scores, without training or OOF claims."""

import json

import numpy as np
import torch
from tqdm import tqdm

from prostate.config import VISTA_PROTOCOL, VistaConfig
from prostate.data import Sample
from prostate.evaluation import evaluate_prediction
from prostate.metrics import summarize_oof
from prostate.train import resolve_device, seed_training
from prostate.vista_inference import (
    inference_identity,
    predict_probabilities,
    probability_current,
    probability_metadata,
    save_threshold_prediction,
    write_json,
)
from prostate.vista_model import load_vista


def evaluate_vista_samples(
    config: VistaConfig,
    samples: list[Sample],
    assignments: dict[str, int],
    *,
    saved_only: bool = False,
    requested_device: str | None = None,
) -> dict:
    identity = inference_identity(config)
    predictor = None
    records = []
    for sample in tqdm(samples, desc="VISTA zero-shot evaluation"):
        probabilities = config.probability_dir / f"{sample.image_id}.npy"
        metadata = probability_metadata(sample, identity)
        if not probability_current(probabilities, metadata):
            if saved_only:
                raise ValueError(f"Missing or incompatible VISTA probabilities: {probabilities}")
            # Never overwrite another experiment's scores, including ones from
            # different prompts, tiling, model weights or input images.
            if probabilities.exists() and probabilities.with_suffix(".json").exists():
                raise ValueError(
                    f"Incompatible VISTA cache: {probabilities}. Use a new --probability-dir."
                )
            if predictor is None:
                seed_training(config.seed)
                torch.set_num_threads(config.cpu_threads)
                device = resolve_device(requested_device or config.device)
                print(f"VISTA: {device}; frozen model; four prompts; threshold={config.threshold}")
                predictor = load_vista(config, device)
            rgb = np.load(sample.rgb_cache, mmap_mode="r", allow_pickle=False)
            predict_probabilities(predictor, rgb, probabilities, config)
            write_json(
                probabilities.with_suffix(".json"), metadata | {"model": predictor.provenance}
            )
        output = config.run_dir / "zero_shot" / f"{sample.image_id}.npy"
        save_threshold_prediction(probabilities, output, config.threshold)
        record = evaluate_prediction(sample, output, assignments[sample.image_id])
        record["evaluation_protocol"] = VISTA_PROTOCOL
        records.append(record)
    # Reuse exactly the same case/fold aggregation and undefined-class policy.
    # Folds only group reports here: there is one external frozen model, no OOF training.
    summary = summarize_oof(records, [s.image_id for s in samples], config.n_splits)
    summary.update(
        split="zero_shot",
        evaluation_protocol=VISTA_PROTOCOL,
        training_performed=False,
        is_oof=False,
        fold_assignment_role="reporting_groups_only",
        threshold=config.threshold,
        decision_rule="max_probability > threshold: foreground argmax; otherwise non_gland",
        foreground_classes=["non_cancer", "GP3", "GP4", "GP5"],
        prompts=list(config.prompts),
    )
    for fold in range(config.n_splits):
        folder = config.run_dir / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        write_json(folder / "evaluation.json", [r for r in records if r["fold"] == fold])
    write_json(config.run_dir / "zero_shot_images.json", records)
    write_json(config.run_dir / "zero_shot_metrics.json", summary)
    models = {
        s.image_id: json.loads((config.probability_dir / f"{s.image_id}.json").read_text())["model"]
        for s in samples
    }
    write_json(config.run_dir / "vista_models.json", models)
    return summary
