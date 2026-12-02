import csv
import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from prostate.__main__ import main
from prostate.config import Config
from prostate.experiment_registry import collect_results
from prostate.inference import predict_image
from prostate.pipeline import evaluate_run, extract_run, run_cv, run_holdout
from prostate.training_evaluation import evaluate_training_run


def test_cli_lora_settings_reach_cv_without_loading_weights(monkeypatch):
    captured = []

    def capture(config, folds, resume):
        captured.append(config.to_dict())
        return {
            "complete": False,
            "images_evaluated": 0,
            "cases_evaluated": 0,
            "primary_case_mean": {},
        }

    monkeypatch.setattr("prostate.__main__.run_cv", capture)
    main(
        [
            "cv",
            "--encoder",
            "uni2",
            "--lora-rank",
            "8",
            "--lora-alpha",
            "16",
            "--lora-learning-rate",
            "0.00002",
            "--encoder-grad-checkpointing",
        ]
    )
    settings = captured[0]
    assert settings["patch_size"] == 224 and settings["lora_rank"] == 8
    assert settings["lora_learning_rate"] == 2e-5 and settings["encoder_grad_checkpointing"]


def test_extract_is_rejected_for_online_lora_before_accessing_data(tmp_path):
    config = Config(encoder="uni2", lora_rank=8, data_dir=tmp_path / "missing")
    with pytest.raises(ValueError, match="directly from RGB"):
        extract_run(config)


def small_config(tmp_path, source):
    return Config(
        encoder="uni2",
        lora_rank=4,
        lora_alpha=8,
        lora_learning_rate=1e-3,
        data_dir=source,
        cache_dir=tmp_path / "cache",
        run_dir=tmp_path / "run",
        token_dir=tmp_path / "must-not-be-used",
        patch_size=28,
        halo=4,
        epochs=1,
        batch_size=3,
        base_channels=2,
        device="cpu",
        cpu_threads=1,
        amp=False,
        class_weighting="inverse-sqrt",
        encoder_grad_checkpointing=True,
    )


def test_five_fold_lora_training_resume_recovery_and_standalone_prediction(
    tmp_path, lora_data, tiny_uni2_preset, monkeypatch
):
    config = small_config(tmp_path, lora_data)
    assert not run_cv(config, selected_folds=[0])["complete"]
    result = run_cv(config, resume=True)
    assert result["complete"] and result["archive_metrics"]["complete"]
    assert result["images_evaluated"] == 6 and result["cases_evaluated"] == 5
    assert not config.token_dir.exists()
    assert len(tiny_uni2_preset) == 5  # A new model for each trained fold, no shared encoder.
    records = json.loads((config.run_dir / "oof_images.json").read_text())
    fingerprints, adapters = [], []
    for fold in range(5):
        folder = config.run_dir / f"fold_{fold}"
        checkpoint = torch.load(folder / "checkpoint.pt", weights_only=True)
        assert checkpoint["architecture"] == "uni2_lora_segmentation_v1"
        assert checkpoint["training_input"] == "rgb_online_augmented_before_encoder"
        assert all(
            not key.startswith("encoder.") or ".lora_" in key for key in checkpoint["model_state"]
        )
        assert checkpoint["optimizer"]["lora_learning_rate"] == 1e-3
        assert checkpoint["optimizer"]["decoder_learning_rate"] == config.learning_rate
        for record in records:
            if record["fold"] == fold:
                assert record["case_id"] not in checkpoint["train_case_ids"]
                assert record["image_id"] not in checkpoint["train_image_ids"]
        expected_patches = 2 * len(checkpoint["train_image_ids"])
        assert checkpoint["patches_per_epoch"] == expected_patches
        assert checkpoint["batches_per_epoch"] == math.ceil(expected_patches / 3)
        history = list(csv.DictReader((folder / "history.csv").open()))
        assert len(history) == 1 and int(history[0]["patches"]) == expected_patches
        train_report = json.loads((folder / "train_metrics.json").read_text())
        assert (
            sum(map(sum, train_report["pooled_confusion_matrix"]))
            == len(checkpoint["train_image_ids"]) * 19 * 29
        )
        loss = json.loads((folder / "loss.json").read_text())
        assert set(loss["train_image_ids"]) == set(checkpoint["train_image_ids"])
        assert sum(loss["class_counts"].values()) == len(checkpoint["train_image_ids"]) * 19 * 29
        fingerprints.append(checkpoint["encoder_fingerprint"])
        adapters.append(
            checkpoint["model_state"][
                next(key for key in checkpoint["model_state"] if ".lora_a." in key)
            ]
        )
        assert any(
            value.abs().sum() > 0
            for key, value in checkpoint["model_state"].items()
            if ".lora_b." in key
        )
    assert len(set(fingerprints)) == 1
    assert all(not torch.equal(adapters[0], adapter) for adapter in adapters[1:])

    def no_training(*args, **kwargs):
        pytest.fail("Final checkpoint recovery must not retrain")

    monkeypatch.setattr("prostate.lora_train.train_lora_fold", no_training)
    (config.run_dir / "fold_0/evaluation.json").unlink()
    assert run_cv(config, resume=True) == result
    sidecar = config.run_dir / "oof" / f"{records[0]['image_id']}.archive_metrics.json"
    sidecar.unlink()
    assert evaluate_run(config.run_dir, infer_missing=True, requested_device="cpu") == result
    assert sidecar.is_file()
    diagnostics = evaluate_training_run(config.run_dir, "cpu", output_dir=tmp_path / "diagnostics")
    assert diagnostics["complete"] and diagnostics["folds_evaluated"] == list(range(5))
    image_id, fold = records[0]["image_id"], records[0]["fold"]
    output = tmp_path / "prediction.png"
    predict_image(
        config.run_dir / f"fold_{fold}/checkpoint.pt",
        config.data_dir / f"{image_id}.jpg",
        output,
        torch.device("cpu"),
    )
    with Image.open(output) as image:
        np.testing.assert_array_equal(
            np.asarray(image), np.load(config.run_dir / "oof" / f"{image_id}.npy")
        )
    with pytest.raises(ValueError, match="Experiment differs"):
        run_cv(replace(config, lora_alpha=16), resume=True)
    registry = tmp_path / "registry"
    collect_results(config.run_dir, "cpu-test", registry)
    stored = list((registry / "experiments").glob("*.json"))
    assert len(stored) == 1
    record = json.loads(stored[0].read_text())
    assert record["model_and_training"]["model_name"] == "uni2_lora_segmentation"
    adaptation = record["model_and_training"]["encoder_adaptation"]
    assert adaptation["rank"] == 4 and adaptation["learning_rate"] == 1e-3
    assert adaptation["training_input"] == "rgb_online_augmented_before_encoder"
    assert (
        record["results"]["primary"]["primary_case_mean_foreground_macro_iou"]
        == result["primary_case_mean"]["foreground_macro_iou"]
    )


def test_lora_holdout_uses_only_training_cases(tmp_path, lora_data, tiny_uni2_preset):
    config = replace(small_config(tmp_path, lora_data), holdout_case_id="case0")
    result = run_holdout(config)
    assert result["complete"] and result["cases_evaluated"] == 1 and result["images_evaluated"] == 2
    checkpoint = torch.load(config.run_dir / "fold_0/checkpoint.pt", weights_only=True)
    assert "case0" not in checkpoint["train_case_ids"]
    assert len(tiny_uni2_preset) == 1 and not config.token_dir.exists()
