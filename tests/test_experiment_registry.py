"""Tests for the experiment registry collector."""

from __future__ import annotations

import csv
import io
import json
import shutil
import tarfile
import zipfile
from pathlib import Path

import pytest

from prostate.experiment_registry import collect_results

CLASSES = ("non_gland", "non_cancer", "GP3", "GP4", "GP5")


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def _make_full_grid_experiment(root: Path, name: str, *, complete: bool = True) -> Path:
    exp = root / name
    _write_json(
        exp / "config.json",
        {
            "data_dir": "/remote/data",
            "cache_dir": "/remote/cache",
            "run_dir": f"/remote/outputs/{name}",
            "token_dir": "/remote/tokens",
            "encoder": "gigapath-flash",
            "n_splits": 5,
            "seed": 42,
            "epochs": 20,
            "patch_sampling": "full_grid_v1",
            "patch_size": 256,
            "halo": 32,
            "batch_size": 1,
            "base_channels": 32,
            "normalization": "group",
            "learning_rate": 1e-4,
            "weight_decay": 1e-4,
            "class_weighting": "none",
            "device": "cuda",
            "amp": True,
            "amp_dtype": "auto",
            "num_workers": 0,
            "cpu_threads": 4,
        },
    )
    _write_json(exp / "manifest.json", {"classes": list(CLASSES), "samples": []})
    _write_csv(
        exp / "folds.csv",
        ["image_id", "case_id", "fold", "width", "height", *CLASSES],
        [
            ["A_1", "A", 0, 10, 10, 50, 20, 10, 10, 10],
            ["A_2", "A", 0, 10, 10, 60, 20, 10, 5, 5],
            ["B_1", "B", 1, 10, 10, 40, 30, 20, 10, 0],
        ],
    )
    metrics = {
        "complete": complete,
        "images_evaluated": 3 if complete else 1,
        "cases_evaluated": 2 if complete else 1,
        "missing_image_ids": [] if complete else ["B_1"],
        "primary_case_mean": {
            "iou": {c: 0.1 * (i + 1) for i, c in enumerate(CLASSES)},
            "foreground_macro_iou": 0.25,
            "pixel_accuracy": 0.8,
        },
        "image_mean": {"foreground_macro_iou": 0.22},
        "pooled_pixels": {"foreground_macro_iou": 0.30},
        "fold_case_means": {
            "0": {
                "iou": {c: 0.2 for c in CLASSES},
                "foreground_macro_iou": 0.2,
                "pixel_accuracy": 0.75,
            },
            "1": {
                "iou": {c: 0.3 for c in CLASSES},
                "foreground_macro_iou": 0.3,
                "pixel_accuracy": 0.85,
            },
        },
        "undefined_class_policy": "null excluded",
        "evaluation_protocol": "archive_balanced_tiles_v1",
    }
    _write_json(exp / "oof_metrics.json", metrics)
    for fold in (0, 1):
        _write_csv(
            exp / f"fold_{fold}" / "history.csv",
            ["epoch", "train_loss", "seconds"],
            [[1, 0.5, 10.0], [2, 0.3, 10.0]],
        )
    return exp


def _make_archive_experiment(root: Path, name: str, *, crop_step: int = 1) -> Path:
    exp = root / name
    _write_json(
        exp / "config.json",
        {
            "data_dir": "/remote/data",
            "cache_dir": "/remote/cache",
            "run_dir": f"/remote/outputs/{name}",
            "holdout_case_id": "15-1428",
            "model_name": "unet11",
            "pretrained": True,
            "patch_size": 768,
            "batch_size": 1,
            "epochs": 30,
            "learning_rate": 0.01,
            "momentum": 0.9,
            "lr_decay": 0.95,
            "samples_multiplier": 8,
            "max_sampling_attempts": 10000,
            "crop_start_step": crop_step,
            "inference_tile_size": 3000,
            "validation_mode": "eval",
            "seed": 42,
            "device": "cuda",
            "num_workers": 4,
            "cpu_threads": 4,
            "training_recipe": "archive_random_v1",
            "patch_sampling": "archive_random_v1",
            "optimizer": "sgd",
            "weight_decay": 0.0,
            "class_weighting": "none",
            "normalization": "batch",
            "input_color": "BGR",
            "input_normalization": "imagenet",
            "gradient_clip": None,
            "encoder": "none",
            "amp": False,
            "amp_dtype": "auto",
            "halo": 0,
        },
    )
    _write_json(exp / "manifest.json", {"classes": list(CLASSES), "samples": []})
    _write_csv(
        exp / "split.csv",
        ["image_id", "case_id", "split", "width", "height", *CLASSES],
        [["H_1", "H", "holdout", 10, 10, 50, 20, 10, 10, 10]],
    )
    _write_json(
        exp / "holdout_metrics.json",
        {
            "complete": True,
            "images_evaluated": 1,
            "cases_evaluated": 1,
            "missing_image_ids": [],
            "primary_case_mean": {
                "iou": {c: 0.15 for c in CLASSES},
                "foreground_macro_iou": 0.15,
                "pixel_accuracy": 0.7,
            },
            "archive_metrics": {
                "protocol": "archive_image_mean_of_tile_means_v1",
                "images_evaluated": 1,
                "image_mean": {"dice": 0.72, "jac": 0.57, "pdice": 0.73, "pjac": 0.58},
            },
            "evaluation_protocol": "archive_balanced_tiles_v1",
        },
    )
    _write_csv(
        exp / "fold_0" / "history.csv",
        ["epoch", "train_loss", "seconds", "patches", "batches", "online_foreground_macro_iou"],
        [[1, 0.6, 100.0, 1000, 1000, 0.1], [2, 0.3, 100.0, 1000, 1000, 0.22]],
    )
    _write_csv(
        exp / "fold_0" / "archive_history.csv",
        ["epoch", "learning_rate", "dice", "jac", "pdice", "pjac"],
        [[1, 0.01, 0.70, 0.55, 0.80, 0.70], [2, 0.0095, 0.80, 0.65, 0.85, 0.78]],
    )
    return exp


def test_imports_from_directory_and_zip_produce_matching_records(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    _make_full_grid_experiment(source_root, "unet-stable")
    # Directory import.
    dir_registry = tmp_path / "registry-dir"
    report_dir = collect_results(
        source_root, source_id="local", registry_dir=dir_registry, now="2026-11-28T00:00:00Z"
    )
    assert len(report_dir["created"]) == 1
    # Zip import.
    zip_path = tmp_path / "input.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for path in source_root.rglob("*"):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(source_root.parent).as_posix())
    zip_registry = tmp_path / "registry-zip"
    report_zip = collect_results(
        zip_path, source_id="local", registry_dir=zip_registry, now="2026-11-28T00:00:00Z"
    )
    assert len(report_zip["created"]) == 1
    # The canonical JSON (minus volatile import metadata) must match.
    dir_record = json.loads((dir_registry / "experiments" / "local__unet-stable.json").read_text())
    zip_record = json.loads(
        (zip_registry / "experiments" / "local__src-unet-stable.json").read_text()
    )
    for record in (dir_record, zip_record):
        record["import"] = {}
    # Different relative paths are expected (zip wraps "src/"). Everything else must match.
    assert dir_record["results"] == zip_record["results"]
    assert dir_record["sampling"] == zip_record["sampling"]
    assert dir_record["model_and_training"] == zip_record["model_and_training"]
    assert dir_record["training_fingerprint"] == zip_record["training_fingerprint"]


def test_reimport_updates_in_place_and_different_source_id_creates_separate_entry(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    _make_full_grid_experiment(source_root, "unet-stable", complete=False)
    registry = tmp_path / "registry"
    collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:00:00Z"
    )
    first = json.loads((registry / "experiments" / "local__unet-stable.json").read_text())
    assert first["results"]["status"] == "incomplete"
    # Upgrade to complete results.
    shutil.rmtree(source_root / "unet-stable")
    _make_full_grid_experiment(source_root, "unet-stable", complete=True)
    report = collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:01:00Z"
    )
    assert len(report["updated"]) == 1 and not report["created"]
    second = json.loads((registry / "experiments" / "local__unet-stable.json").read_text())
    assert second["results"]["status"] == "complete"
    # Same experiment name but different source-id must create a new entry.
    report_other = collect_results(
        source_root, source_id="prism-gpu", registry_dir=registry, now="2026-11-28T00:02:00Z"
    )
    assert len(report_other["created"]) == 1
    assert (registry / "experiments" / "prism-gpu__unet-stable.json").is_file()
    assert (registry / "experiments" / "local__unet-stable.json").is_file()


def test_conflicting_config_becomes_revision_not_overwrite(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    exp_dir = _make_full_grid_experiment(source_root, "unet-stable")
    registry = tmp_path / "registry"
    collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:00:00Z"
    )
    # Change a training hyperparameter — this is a different experiment reused under same path.
    config = json.loads((exp_dir / "config.json").read_text())
    config["learning_rate"] = 1e-3
    (exp_dir / "config.json").write_text(json.dumps(config, indent=2))
    report = collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:01:00Z"
    )
    assert len(report["revisions"]) == 1
    assert (registry / "experiments" / "local__unet-stable.json").is_file()
    assert (registry / "experiments" / "local__unet-stable__rev2.json").is_file()


def test_crop_step_is_preserved_and_differs_from_full_grid(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    _make_archive_experiment(source_root, "step1")
    _make_archive_experiment(source_root, "step16", crop_step=16)
    _make_full_grid_experiment(source_root, "fullgrid")
    registry = tmp_path / "registry"
    collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:00:00Z"
    )
    step1 = json.loads((registry / "experiments" / "local__step1.json").read_text())
    step16 = json.loads((registry / "experiments" / "local__step16.json").read_text())
    grid = json.loads((registry / "experiments" / "local__fullgrid.json").read_text())
    assert step1["sampling"]["crop_start_step_px"] == 1
    assert step16["sampling"]["crop_start_step_px"] == 16
    assert step1["sampling"]["method"] == "archive_random_v1"
    assert grid["sampling"]["method"] == "full_grid_v1"
    # full_grid with patch=256 must not be conflated with archive crop_start_step=256.
    assert grid["sampling"]["crop_start_step_px"] == 256
    assert grid["sampling"]["method"] != step1["sampling"]["method"]


def test_reevaluation_subdir_is_a_separate_entry(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    exp = _make_archive_experiment(source_root, "archive-unet11")
    sub = exp / "evaluation-tile768-eval-cuda"
    _write_json(
        sub / "evaluation_config.json",
        {
            "source_run_dir": str(exp),
            "inference_settings": {
                "inference_tile_size": 768,
                "validation_mode": "eval",
                "device": "cuda",
                "amp": False,
            },
            "evaluation_protocol": "archive_balanced_tiles_v1",
        },
    )
    _write_json(
        sub / "holdout_metrics.json",
        {
            "complete": True,
            "images_evaluated": 1,
            "cases_evaluated": 1,
            "primary_case_mean": {
                "iou": {c: 0.17 for c in CLASSES},
                "foreground_macro_iou": 0.17,
                "pixel_accuracy": 0.71,
            },
            "evaluation_protocol": "archive_balanced_tiles_v1",
        },
    )
    registry = tmp_path / "registry"
    report = collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:00:00Z"
    )
    assert len(report["reevaluations"]) == 1
    base = json.loads((registry / "experiments" / "local__archive-unet11.json").read_text())
    reeval_path = (
        registry / "experiments" / "local__archive-unet11__eval-evaluation-tile768-eval-cuda.json"
    )
    assert reeval_path.is_file()
    reeval = json.loads(reeval_path.read_text())
    assert reeval["kind"] == "re_evaluation"
    # Original holdout IoU (0.15) remains in the base record and is not overwritten.
    assert base["results"]["primary"]["primary_case_mean_iou"]["non_cancer"] == 0.15
    assert reeval["results"]["primary"]["primary_case_mean_iou"]["non_cancer"] == 0.17
    assert reeval["inference"]["tile_size_px"] == 768


def test_registry_self_is_not_reimported(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    _make_full_grid_experiment(source_root, "unet-stable")
    registry = tmp_path / "src" / "experiment-registry"
    collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:00:00Z"
    )
    # Running again with source_root as input must not re-wrap registry entries as experiments.
    report = collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:01:00Z"
    )
    assert len(report["discovered"]) == 1
    # Only one JSON per experiment.
    assert sorted(p.name for p in (registry / "experiments").glob("*.json")) == [
        "local__unet-stable.json"
    ]


def test_archive_extraction_rejects_escape_paths(tmp_path):
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "no")
    with pytest.raises(ValueError, match="escapes destination"):
        collect_results(bad_zip, source_id="local", registry_dir=tmp_path / "registry")
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        info = tarfile.TarInfo(name="../escape.txt")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"no"))
    with pytest.raises(ValueError, match="escapes destination"):
        collect_results(bad_tar, source_id="local", registry_dir=tmp_path / "registry")


def test_csv_and_html_numbers_match_json(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    _make_full_grid_experiment(source_root, "unet-stable")
    registry = tmp_path / "registry"
    collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:00:00Z"
    )
    record = json.loads((registry / "experiments" / "local__unet-stable.json").read_text())
    expected = record["results"]["primary"]["primary_case_mean_iou"]["non_cancer"]
    with (registry / "experiments.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert float(row["iou_non_cancer"]) == pytest.approx(expected)
    html = (registry / "comparison.html").read_text()
    # Both the summary data and the details payload embed the number.
    assert str(expected) in html
    assert "<!DOCTYPE html>" in html


def test_mixed_no_evaluation_and_evaluated_runs_write_csv(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    # An experiment without any metrics file (name sorts before the evaluated one).
    exp = _make_full_grid_experiment(source_root, "aaa-noeval")
    (exp / "oof_metrics.json").unlink()
    _make_full_grid_experiment(source_root, "zzz-evaluated")
    registry = tmp_path / "registry"
    collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:00:00Z"
    )
    with (registry / "experiments.csv").open() as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert "iou_non_cancer" in reader.fieldnames
    assert {r["experiment_name"] for r in rows} == {"aaa-noeval", "zzz-evaluated"}


def test_incomplete_and_missing_metrics_recorded_without_guessing(tmp_path):
    source_root = tmp_path / "src"
    source_root.mkdir()
    exp = _make_full_grid_experiment(source_root, "noeval")
    (exp / "oof_metrics.json").unlink()
    # Pre-v1 CV config with samples_per_epoch but no patch_sampling.
    (exp / "config.json").write_text(
        json.dumps(
            {
                "data_dir": "/x",
                "cache_dir": "/x",
                "run_dir": "/x/noeval",
                "n_splits": 5,
                "seed": 42,
                "epochs": 20,
                "samples_per_epoch": 256,
                "patch_size": 256,
                "halo": 32,
                "batch_size": 1,
                "base_channels": 32,
                "learning_rate": 1e-4,
                "weight_decay": 1e-4,
                "device": "cuda",
                "amp": True,
                "num_workers": 0,
                "cpu_threads": 4,
            }
        )
    )
    registry = tmp_path / "registry"
    collect_results(
        source_root, source_id="local", registry_dir=registry, now="2026-11-28T00:00:00Z"
    )
    record = json.loads((registry / "experiments" / "local__noeval.json").read_text())
    assert record["results"]["status"] == "no_evaluation"
    assert record["sampling"]["method"] == "legacy_random_pre_v1"
    assert any("sampling.method" in u for u in record["unknowns"])
