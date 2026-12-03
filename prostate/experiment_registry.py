"""Collect experiment results from directories and archives into a portable registry.

Reads existing config.json, manifest.json, metrics JSON and fold CSV files without
loading images, checkpoints or token caches. The registry's JSON files are canonical;
CSV and HTML outputs are regenerated from them on every import.
"""

from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import re
import socket
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CLASSES = ("non_gland", "non_cancer", "GP3", "GP4", "GP5")
FOREGROUND_CLASSES = ("non_cancer", "GP3", "GP4", "GP5")
_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9]+")
_FOLD_DIR_RE = re.compile(r"^fold_(\d+)$")


def sanitize_token(text: str) -> str:
    cleaned = _SANITIZE_RE.sub("-", text.strip()).strip("-")
    return cleaned.lower() or "unknown"


@dataclass
class ImportReport:
    input: str
    source_id: str
    registry_dir: str
    imported_at: str
    discovered: list[str] = field(default_factory=list)
    created: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    revisions: list[dict[str, str]] = field(default_factory=list)
    reevaluations: list[dict[str, str]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": self.input,
            "source_id": self.source_id,
            "registry_dir": self.registry_dir,
            "imported_at": self.imported_at,
            "discovered": self.discovered,
            "created": self.created,
            "updated": self.updated,
            "revisions": self.revisions,
            "reevaluations": self.reevaluations,
            "skipped": self.skipped,
            "warnings": self.warnings,
        }


def _utcnow() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_extract_zip(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        destination_resolved = destination.resolve()
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if (
                not str(target).startswith(str(destination_resolved) + "/")
                and target != destination_resolved
            ):
                raise ValueError(f"Archive entry escapes destination: {member.filename}")
        zf.extractall(destination)


def _safe_extract_tar(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:*") as tf:
        destination_resolved = destination.resolve()
        for member in tf.getmembers():
            target = (destination / member.name).resolve()
            if (
                not str(target).startswith(str(destination_resolved) + "/")
                and target != destination_resolved
            ):
                raise ValueError(f"Archive entry escapes destination: {member.name}")
            if member.islnk() or member.issym():
                raise ValueError(f"Archive contains symlink or hardlink: {member.name}")
        tf.extractall(destination)


def _prepare_input(input_path: Path, workdir: Path) -> Path:
    """Return a directory containing experiment candidates; extract archives if needed."""
    if input_path.is_dir():
        return input_path
    suffixes = [s.lower() for s in input_path.suffixes]
    name = input_path.name.lower()
    extracted = workdir / "extracted"
    extracted.mkdir()
    if name.endswith(".zip"):
        _safe_extract_zip(input_path, extracted)
    elif name.endswith((".tar.gz", ".tgz")) or suffixes[-1:] == [".tar"]:
        _safe_extract_tar(input_path, extracted)
    else:
        raise ValueError(f"Unsupported input: {input_path} (expected directory, zip or tar.gz)")
    return extracted


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _discover_experiments(root: Path, registry_dir: Path) -> list[tuple[Path, str]]:
    """Return (experiment_dir, relative_identifier) for every candidate experiment.

    A candidate is any directory that directly contains a config.json file and is not
    located inside the registry directory. Re-evaluation sub-directories that only have
    evaluation_config.json are discovered separately by _discover_reevaluations.
    """
    experiments: list[tuple[Path, str]] = []
    registry_resolved = registry_dir.resolve() if registry_dir.exists() else registry_dir
    for config_path in sorted(root.rglob("config.json")):
        exp_dir = config_path.parent
        if registry_dir.exists() and _is_within(exp_dir, registry_resolved):
            continue
        # Skip registries embedded inside the input.
        if (exp_dir / "experiments").is_dir() and (exp_dir / "experiments.csv").is_file():
            continue
        relative = exp_dir.relative_to(root).as_posix() or exp_dir.name
        experiments.append((exp_dir, relative))
    return experiments


def _discover_reevaluations(exp_dir: Path) -> list[Path]:
    """Return sub-directories of exp_dir that look like a re-evaluation of the training."""
    found: list[Path] = []
    for child in sorted(exp_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "evaluation_config.json").is_file() and not (child / "config.json").is_file():
            found.append(child)
    return found


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _build_experiment_id(source_id: str, relative: str, suffix: str = "") -> str:
    base = f"{sanitize_token(source_id)}__{sanitize_token(relative)}"
    if suffix:
        base = f"{base}__{sanitize_token(suffix)}"
    return base


def _training_fingerprint(training_fields: dict[str, Any]) -> str:
    """Hash of training configuration used to detect conflicts between revisions."""
    keys = sorted(
        k
        for k in training_fields
        if k
        not in {
            "data_dir",
            "cache_dir",
            "run_dir",
            "token_dir",
            "device",
            "num_workers",
            "cpu_threads",
        }
    )
    payload = {k: training_fields[k] for k in keys}
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def _recipe_of(config: dict[str, Any]) -> str:
    if config.get("evaluation_protocol") == "vista_zero_shot_v1":
        return "vista_zero_shot_v1"
    sampling = config.get("patch_sampling")
    if sampling in {"full_grid_v1", "archive_random_v1"}:
        return sampling
    if "samples_per_epoch" in config and "patch_sampling" not in config:
        # Pre-v1 CV runs used random patches; mark as unknown rather than guessing.
        return "legacy_random_pre_v1"
    if "samples_multiplier" in config or config.get("training_recipe") == "archive_random_v1":
        return "archive_random_v1"
    return "unknown"


def _sampling_block(config: dict[str, Any], recipe: str, unknowns: list[str]) -> dict[str, Any]:
    patch_size = config.get("patch_size")
    if recipe == "vista_zero_shot_v1":
        return {"method": "none", "description": "公開VISTA重みの凍結推論。追加学習なし。"}
    if recipe == "full_grid_v1":
        return {
            "method": "full_grid_v1",
            "description": "全グリッド巡回。重ならないグリッドパッチを毎epochで一巡。",
            "input_size_px": patch_size,
            "crop_start_step_px": patch_size,  # grid spacing equals patch size
            "samples_per_pass": "all_grid_patches",
            "allow_duplicates": False,
            "edge_handling": "end_patch_kept_labels_outside_image_ignored",
            "augmentations": "none_known",
        }
    if recipe == "archive_random_v1":
        crop_step = config.get("crop_start_step")
        if crop_step is None:
            # Historical archive runs omitted this field; original code defaults to 1.
            crop_step = 1
            unknowns.append("sampling.crop_start_step (defaulted to 1 per archive history)")
        return {
            "method": "archive_random_v1",
            "description": "任意位置のランダムcrop。開始位置の刻みで候補を離散化。",
            "input_size_px": patch_size,
            "crop_start_step_px": crop_step,
            "samples_multiplier": config.get("samples_multiplier"),
            "max_sampling_attempts": config.get("max_sampling_attempts"),
            "allow_duplicates": True,
            "edge_handling": "candidates_bounded_by_image_size_minus_patch",
            "augmentations": "horizontal_vertical_flip_90deg_rotation",
        }
    if recipe == "legacy_random_pre_v1":
        unknowns.append("sampling.method (legacy run predates patch_sampling marker)")
        return {
            "method": "legacy_random_pre_v1",
            "description": "旧CV実装のランダムサンプリング。詳細は記録なし。",
            "input_size_px": patch_size,
            "samples_per_epoch": config.get("samples_per_epoch"),
            "augmentations": "unknown",
        }
    unknowns.append("sampling.method")
    return {"method": "unknown", "input_size_px": patch_size}


def _inference_block(config: dict[str, Any], recipe: str) -> dict[str, Any]:
    if recipe == "vista_zero_shot_v1":
        return {
            "tile_size_px": config.get("patch_size"),
            "halo_px": config.get("halo"),
            "model_input_size_px": config.get("model_input_size"),
            "tiling": "non_overlapping_grid_with_halo",
            "padding": "reflect_within_halo",
            "threshold": config.get("threshold"),
            "prompts": config.get("prompts"),
            "model_revision": config.get("model_revision"),
            "box_prompts": False,
        }
    if recipe == "full_grid_v1":
        return {
            "tile_size_px": config.get("patch_size"),
            "tiling": "non_overlapping_grid_with_halo",
            "halo_px": config.get("halo"),
            "validation_mode": "eval",
            "padding": "reflect_within_halo",
        }
    if recipe in {"archive_random_v1", "legacy_random_pre_v1"}:
        return {
            "tile_size_px": config.get("inference_tile_size"),
            "tiling": "balanced_tiles_v1",
            "halo_px": config.get("halo", 0),
            "validation_mode": config.get("validation_mode", "eval"),
            "padding": "zero",
        }
    return {"tile_size_px": config.get("inference_tile_size") or config.get("patch_size")}


def _model_and_training_block(config: dict[str, Any], recipe: str) -> dict[str, Any]:
    if recipe == "vista_zero_shot_v1":
        return {
            "model_name": "vista-path",
            "pretrained": True,
            "training_performed": False,
            "epochs": 0,
            "seed": config.get("seed"),
            "optimizer": None,
            "amp": config.get("amp"),
            "amp_dtype": config.get("amp_dtype"),
        }
    is_archive = recipe == "archive_random_v1"
    result = {
        "model_name": config.get("model_name", "unet_baseline" if not is_archive else None),
        "encoder": config.get("encoder", "none"),
        "pretrained": config.get("pretrained"),
        "patch_size_px": config.get("patch_size"),
        "batch_size": config.get("batch_size"),
        "epochs": config.get("epochs"),
        "seed": config.get("seed"),
        "optimizer": config.get("optimizer", "adam" if not is_archive else "sgd"),
        "learning_rate": config.get("learning_rate"),
        "momentum": config.get("momentum"),
        "lr_decay": config.get("lr_decay"),
        "weight_decay": config.get("weight_decay"),
        "class_weighting": config.get("class_weighting", "none"),
        "normalization": config.get("normalization"),
        "amp": config.get("amp"),
        "amp_dtype": config.get("amp_dtype"),
        "input_color": config.get("input_color", "RGB" if not is_archive else "BGR"),
        "input_normalization": config.get("input_normalization"),
        "gradient_clip": config.get("gradient_clip"),
    }
    if config.get("lora_rank", 0):
        result["model_name"] = "uni2_lora_segmentation"
        result["encoder_adaptation"] = {
            "method": "lora_attention_qkv",
            "rank": config["lora_rank"],
            "alpha": config.get("lora_alpha"),
            "dropout": config.get("lora_dropout"),
            "learning_rate": config.get("lora_learning_rate"),
            "gradient_checkpointing": config.get("encoder_grad_checkpointing"),
            "training_input": "rgb_online_augmented_before_encoder",
        }
    return result


def _primary_result(metrics: dict[str, Any]) -> dict[str, Any] | None:
    primary = metrics.get("primary_case_mean") or {}
    foreground = primary.get("foreground_macro_iou")
    iou_map = primary.get("iou") or {}
    return {
        "primary_case_mean_foreground_macro_iou": foreground,
        "primary_case_mean_iou": {c: iou_map.get(c) for c in CLASSES},
        "image_mean_foreground_macro_iou": (metrics.get("image_mean") or {}).get(
            "foreground_macro_iou"
        ),
        "pooled_foreground_macro_iou": (metrics.get("pooled_pixels") or {}).get(
            "foreground_macro_iou"
        ),
        "pixel_accuracy": primary.get("pixel_accuracy"),
    }


def _evaluation_definitions(metrics: dict[str, Any]) -> dict[str, Any]:
    if not metrics:
        return {}
    return {
        "foreground_classes": list(FOREGROUND_CLASSES),
        "macro_computation": "per-image mean then mean across cases; null classes excluded from mean",
        "undefined_class_policy": metrics.get("undefined_class_policy"),
        "evaluation_protocol": metrics.get("evaluation_protocol"),
        "aggregations_available": [
            k for k in ("primary_case_mean", "image_mean", "pooled_pixels") if k in metrics
        ],
    }


def _fold_results_from_metrics(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    case_means = (metrics.get("fold_case_means") or {}).items() if metrics else []
    rows: list[dict[str, Any]] = []
    for fold_key, data in case_means:
        iou = data.get("iou") or {}
        rows.append(
            {
                "fold": int(fold_key),
                "foreground_macro_iou": data.get("foreground_macro_iou"),
                "iou": {c: iou.get(c) for c in CLASSES},
                "pixel_accuracy": data.get("pixel_accuracy"),
            }
        )
    rows.sort(key=lambda r: r["fold"])
    return rows


def _train_side_block(train_metrics: dict[str, Any]) -> dict[str, Any] | None:
    if not train_metrics:
        return None
    folds = []
    for key, data in sorted((train_metrics.get("folds") or {}).items(), key=lambda kv: int(kv[0])):
        primary = data.get("train_primary_case_mean") or {}
        iou = primary.get("iou") or {}
        folds.append(
            {
                "fold": int(key),
                "images_evaluated": data.get("train_images_evaluated"),
                "cases_evaluated": data.get("train_cases_evaluated"),
                "foreground_macro_iou": primary.get("foreground_macro_iou"),
                "iou": {c: iou.get(c) for c in CLASSES},
            }
        )
    return {
        "complete": train_metrics.get("complete"),
        "evaluation_split": train_metrics.get("evaluation_split"),
        "evaluation_protocol": train_metrics.get("evaluation_protocol"),
        "folds": folds,
    }


def _archive_metrics_block(metrics: dict[str, Any]) -> dict[str, Any] | None:
    if not metrics:
        return None
    archive = metrics.get("archive_metrics")
    if not archive:
        return None
    return {
        "protocol": archive.get("protocol"),
        "images_evaluated": archive.get("images_evaluated"),
        "image_mean": archive.get("image_mean"),
        "note": "Legacy jac/pjac metrics; distinct from per-class IoU above.",
    }


def _history_summary(exp_dir: Path) -> dict[str, Any]:
    """Collect actual epoch / patch / batch counts from fold_*/history.csv files."""
    folds = []
    for child in sorted(exp_dir.iterdir()):
        if not child.is_dir():
            continue
        match = _FOLD_DIR_RE.match(child.name)
        if not match:
            continue
        history_path = child / "history.csv"
        if not history_path.is_file():
            continue
        rows = _read_csv(history_path)
        if not rows:
            continue
        last = rows[-1]
        folds.append(
            {
                "fold": int(match.group(1)),
                "epochs_completed": int(last.get("epoch", len(rows))),
                "patches_total": int(last["patches"]) if last.get("patches") else None,
                "batches_total": int(last["batches"]) if last.get("batches") else None,
                "final_online_foreground_macro_iou": _try_float(
                    last.get("online_foreground_macro_iou")
                ),
                "archive_history_present": (child / "archive_history.csv").is_file(),
            }
        )
    return {"folds": sorted(folds, key=lambda f: f["fold"])}


def _try_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _data_block(exp_dir: Path, manifest: dict[str, Any], unknowns: list[str]) -> dict[str, Any]:
    folds_csv = exp_dir / "folds.csv"
    split_csv = exp_dir / "split.csv"
    rows: list[dict[str, Any]] = []
    assignment_kind = None
    if folds_csv.is_file():
        assignment_kind = "cv_5fold"
        for row in _read_csv(folds_csv):
            rows.append(
                {
                    "image_id": row["image_id"],
                    "case_id": row["case_id"],
                    "fold": int(row["fold"]),
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "class_counts": {c: int(row[c]) for c in CLASSES},
                }
            )
    elif split_csv.is_file():
        assignment_kind = "fixed_holdout"
        for row in _read_csv(split_csv):
            rows.append(
                {
                    "image_id": row["image_id"],
                    "case_id": row["case_id"],
                    "split": row["split"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "class_counts": {c: int(row[c]) for c in CLASSES},
                }
            )
    else:
        unknowns.append("data.images (no folds.csv or split.csv present)")
    cases = sorted({r["case_id"] for r in rows})
    return {
        "classes": manifest.get("classes", list(CLASSES)),
        "assignment_kind": assignment_kind,
        "n_splits": None,
        "image_count": len(rows),
        "case_count": len(cases),
        "cases": cases,
        "images": rows,
    }


def _collect_source_files(exp_dir: Path) -> dict[str, str]:
    files = {}
    known = [
        "config.json",
        "evaluation_config.json",
        "manifest.json",
        "folds.csv",
        "split.csv",
        "oof_metrics.json",
        "oof_images.json",
        "holdout_metrics.json",
        "holdout_images.json",
        "zero_shot_metrics.json",
        "zero_shot_images.json",
        "vista_models.json",
        "train_metrics.json",
        "train_images.json",
    ]
    for name in known:
        if (exp_dir / name).is_file():
            files[name] = (exp_dir / name).as_posix()
    for child in sorted(exp_dir.iterdir()):
        if child.is_dir() and _FOLD_DIR_RE.match(child.name):
            for subname in (
                "history.csv",
                "archive_history.csv",
                "loss.json",
                "train_metrics.json",
            ):
                candidate = child / subname
                if candidate.is_file():
                    files[f"{child.name}/{subname}"] = candidate.as_posix()
    return files


def _build_primary_record(
    exp_dir: Path,
    source_id: str,
    relative: str,
    importer_env: dict[str, str],
    imported_at: str,
    input_label: str,
) -> dict[str, Any]:
    config = _read_json(exp_dir / "config.json")
    manifest_path = exp_dir / "manifest.json"
    manifest = _read_json(manifest_path) if manifest_path.is_file() else {}
    unknowns: list[str] = []
    recipe = _recipe_of(config)
    oof = (
        _read_json(exp_dir / "oof_metrics.json") if (exp_dir / "oof_metrics.json").is_file() else {}
    )
    holdout = (
        _read_json(exp_dir / "holdout_metrics.json")
        if (exp_dir / "holdout_metrics.json").is_file()
        else {}
    )
    train = (
        _read_json(exp_dir / "train_metrics.json")
        if (exp_dir / "train_metrics.json").is_file()
        else {}
    )
    zero_shot = (
        _read_json(exp_dir / "zero_shot_metrics.json")
        if (exp_dir / "zero_shot_metrics.json").is_file()
        else {}
    )
    primary_metrics = oof or holdout or zero_shot
    evaluation_split = (
        "oof" if oof else ("holdout" if holdout else ("zero_shot" if zero_shot else None))
    )
    data = _data_block(exp_dir, manifest, unknowns)
    if config.get("n_splits"):
        data["n_splits"] = config["n_splits"]
    if config.get("holdout_case_id"):
        data["holdout_case_id"] = config["holdout_case_id"]
    status = "complete" if primary_metrics.get("complete") else "incomplete"
    if not primary_metrics:
        status = "no_evaluation"
        unknowns.append("results.primary_metrics (no oof/holdout metrics file)")
    record: dict[str, Any] = {
        "experiment_id": _build_experiment_id(source_id, relative),
        "experiment_name": exp_dir.name,
        "schema_version": 1,
        "kind": "frozen_evaluation" if zero_shot else "training_run",
        "source_id": source_id,
        "git_commit": None,
        "import": {
            "importer_environment": importer_env,
            "imported_at": imported_at,
            "input": input_label,
            "original_experiment_path": config.get("run_dir") or exp_dir.as_posix(),
            "relative_path": relative,
        },
        "data": data,
        "model_and_training": _model_and_training_block(config, recipe),
        "sampling": _sampling_block(config, recipe, unknowns),
        "inference": _inference_block(config, recipe),
        "evaluation_definitions": _evaluation_definitions(primary_metrics),
        "results": {
            "status": status,
            "evaluation_split": evaluation_split,
            "images_evaluated": primary_metrics.get("images_evaluated"),
            "cases_evaluated": primary_metrics.get("cases_evaluated"),
            "missing_image_ids": primary_metrics.get("missing_image_ids", []),
            "primary": _primary_result(primary_metrics) if primary_metrics else None,
            "fold_results": _fold_results_from_metrics(primary_metrics),
            "train_side": _train_side_block(train),
            "archive_metrics": _archive_metrics_block(primary_metrics),
        },
        "actual_training": _history_summary(exp_dir),
        "notes": "",
        "unknowns": unknowns,
        "training_fingerprint": _training_fingerprint(config),
        "source_files": _collect_source_files(exp_dir),
    }
    return record


def _build_reevaluation_record(
    base_record: dict[str, Any],
    subdir: Path,
    source_id: str,
    relative: str,
    importer_env: dict[str, str],
    imported_at: str,
    input_label: str,
) -> dict[str, Any]:
    evaluation_config = _read_json(subdir / "evaluation_config.json")
    holdout = (
        _read_json(subdir / "holdout_metrics.json")
        if (subdir / "holdout_metrics.json").is_file()
        else {}
    )
    oof = _read_json(subdir / "oof_metrics.json") if (subdir / "oof_metrics.json").is_file() else {}
    metrics = oof or holdout
    unknowns: list[str] = []
    if not metrics:
        unknowns.append("results.primary_metrics (re-evaluation lacks metrics file)")
    status = (
        "complete" if metrics.get("complete") else ("incomplete" if metrics else "no_evaluation")
    )
    experiment_id = _build_experiment_id(source_id, relative, suffix=f"eval-{subdir.name}")
    inference_settings = evaluation_config.get("inference_settings") or {}
    inference_block = {
        "tile_size_px": inference_settings.get("inference_tile_size"),
        "validation_mode": inference_settings.get("validation_mode"),
        "device_for_evaluation": inference_settings.get("device"),
        "amp": inference_settings.get("amp"),
        "tiling": "balanced_tiles_v1",
    }
    return {
        "experiment_id": experiment_id,
        "experiment_name": f"{base_record['experiment_name']}/{subdir.name}",
        "schema_version": 1,
        "kind": "re_evaluation",
        "source_id": source_id,
        "base_experiment_id": base_record["experiment_id"],
        "git_commit": None,
        "import": {
            "importer_environment": importer_env,
            "imported_at": imported_at,
            "input": input_label,
            "original_experiment_path": subdir.as_posix(),
            "relative_path": relative,
        },
        "data": base_record["data"],
        "model_and_training": base_record["model_and_training"],
        "sampling": base_record["sampling"],
        "inference": inference_block,
        "evaluation_definitions": _evaluation_definitions(metrics),
        "results": {
            "status": status,
            "evaluation_split": "oof" if oof else ("holdout" if holdout else None),
            "images_evaluated": metrics.get("images_evaluated"),
            "cases_evaluated": metrics.get("cases_evaluated"),
            "missing_image_ids": metrics.get("missing_image_ids", []),
            "primary": _primary_result(metrics) if metrics else None,
            "fold_results": _fold_results_from_metrics(metrics),
            "archive_metrics": _archive_metrics_block(metrics),
        },
        "actual_training": {"folds": []},
        "notes": "",
        "unknowns": unknowns,
        "training_fingerprint": base_record["training_fingerprint"],
        "evaluation_config": evaluation_config,
        "source_files": {
            "evaluation_config.json": (subdir / "evaluation_config.json").as_posix(),
            **{
                name: (subdir / name).as_posix()
                for name in ("oof_metrics.json", "holdout_metrics.json")
                if (subdir / name).is_file()
            },
        },
    }


def _preserve_notes(existing: dict[str, Any] | None, new_record: dict[str, Any]) -> None:
    """Carry over any existing notes field so re-imports never delete user-entered text."""
    if not existing:
        return
    existing_notes = existing.get("notes", "")
    if existing_notes:
        new_record["notes"] = existing_notes


def _write_record(registry_dir: Path, record: dict[str, Any]) -> Path:
    target = registry_dir / "experiments" / f"{record['experiment_id']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def _load_existing_records(registry_dir: Path) -> dict[str, dict[str, Any]]:
    experiments_dir = registry_dir / "experiments"
    if not experiments_dir.is_dir():
        return {}
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(experiments_dir.glob("*.json")):
        try:
            data = _read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and "experiment_id" in data:
            records[data["experiment_id"]] = data
    return records


def _flatten_iou(primary: dict[str, Any] | None) -> dict[str, Any]:
    iou = (primary or {}).get("primary_case_mean_iou") or {}
    return {f"iou_{c}": iou.get(c) for c in CLASSES}


def _experiments_csv_row(record: dict[str, Any]) -> dict[str, Any]:
    sampling = record.get("sampling") or {}
    model = record.get("model_and_training") or {}
    inference = record.get("inference") or {}
    results = record.get("results") or {}
    primary = results.get("primary") or {}
    row = {
        "experiment_id": record["experiment_id"],
        "source_id": record.get("source_id"),
        "experiment_name": record.get("experiment_name"),
        "kind": record.get("kind"),
        "status": results.get("status"),
        "evaluation_split": results.get("evaluation_split"),
        "sampling_method": sampling.get("method"),
        "input_size_px": sampling.get("input_size_px"),
        "crop_start_step_px": sampling.get("crop_start_step_px"),
        "model_name": model.get("model_name"),
        "encoder": model.get("encoder"),
        "epochs": model.get("epochs"),
        "seed": model.get("seed"),
        "batch_size": model.get("batch_size"),
        "optimizer": model.get("optimizer"),
        "learning_rate": model.get("learning_rate"),
        "class_weighting": model.get("class_weighting"),
        "inference_tile_size_px": inference.get("tile_size_px"),
        "validation_mode": inference.get("validation_mode"),
        "foreground_macro_iou": primary.get("primary_case_mean_foreground_macro_iou"),
        **_flatten_iou(primary),
        "images_evaluated": results.get("images_evaluated"),
        "cases_evaluated": results.get("cases_evaluated"),
        "missing_image_count": len(results.get("missing_image_ids") or []),
        "imported_at": (record.get("import") or {}).get("imported_at"),
        "original_experiment_path": (record.get("import") or {}).get("original_experiment_path"),
    }
    return row


def _folds_csv_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    results = record.get("results") or {}
    fold_rows = results.get("fold_results") or []
    train_folds = {f["fold"]: f for f in ((results.get("train_side") or {}).get("folds") or [])}
    actual = {f["fold"]: f for f in (record.get("actual_training") or {}).get("folds") or []}
    rows = []
    for fold in fold_rows:
        iou = fold.get("iou") or {}
        actual_fold = actual.get(fold["fold"], {})
        train_fold = train_folds.get(fold["fold"], {})
        train_iou = train_fold.get("iou") or {}
        rows.append(
            {
                "experiment_id": record["experiment_id"],
                "fold": fold["fold"],
                "foreground_macro_iou": fold.get("foreground_macro_iou"),
                **{f"iou_{c}": iou.get(c) for c in CLASSES},
                "pixel_accuracy": fold.get("pixel_accuracy"),
                "epochs_completed": actual_fold.get("epochs_completed"),
                "final_online_foreground_macro_iou": actual_fold.get(
                    "final_online_foreground_macro_iou"
                ),
                "train_side_foreground_macro_iou": train_fold.get("foreground_macro_iou"),
                **{f"train_iou_{c}": train_iou.get(c) for c in CLASSES},
            }
        )
    return rows


def _union_fieldnames(rows: list[dict[str, Any]], fallback: list[str]) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    return fieldnames or fallback


def _write_csvs(registry_dir: Path, records: dict[str, dict[str, Any]]) -> None:
    exp_rows = [_experiments_csv_row(r) for r in records.values()]
    fold_rows: list[dict[str, Any]] = []
    for r in records.values():
        fold_rows.extend(_folds_csv_rows(r))
    exp_fieldnames = _union_fieldnames(exp_rows, fallback=["experiment_id", "source_id", "status"])
    with (registry_dir / "experiments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=exp_fieldnames)
        writer.writeheader()
        for row in sorted(exp_rows, key=lambda r: r["experiment_id"]):
            writer.writerow(row)
    fold_fieldnames = _union_fieldnames(
        fold_rows,
        fallback=[
            "experiment_id",
            "fold",
            "foreground_macro_iou",
            *[f"iou_{c}" for c in CLASSES],
            "pixel_accuracy",
            "epochs_completed",
            "final_online_foreground_macro_iou",
            "train_side_foreground_macro_iou",
            *[f"train_iou_{c}" for c in CLASSES],
        ],
    )
    with (registry_dir / "folds.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fold_fieldnames)
        writer.writeheader()
        for row in sorted(fold_rows, key=lambda r: (r["experiment_id"], r["fold"])):
            writer.writerow(row)


def _importer_environment() -> dict[str, str]:
    return {"hostname": socket.gethostname(), "platform": "linux"}


def collect_results(
    input_path: Path,
    source_id: str,
    registry_dir: Path,
    importer_env: dict[str, str] | None = None,
    now: str | None = None,
) -> dict[str, Any]:
    """Main entry point. Returns the import report as a dict."""
    source_id = source_id.strip()
    if not source_id:
        raise ValueError("source_id must be non-empty")
    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")
    registry_dir = registry_dir.resolve()
    registry_dir.mkdir(parents=True, exist_ok=True)
    importer_env = importer_env or _importer_environment()
    imported_at = now or _utcnow()
    report = ImportReport(
        input=str(input_path),
        source_id=source_id,
        registry_dir=str(registry_dir),
        imported_at=imported_at,
    )
    existing_records = _load_existing_records(registry_dir)
    input_label = input_path.name
    with tempfile.TemporaryDirectory(prefix="prostate-registry-") as workdir_str:
        workdir = Path(workdir_str)
        root = _prepare_input(input_path, workdir)
        candidates = _discover_experiments(root, registry_dir)
        if not candidates:
            report.warnings.append(
                "No experiment candidates with config.json were found in the input."
            )
        for exp_dir, relative in candidates:
            report.discovered.append(relative)
            try:
                record = _build_primary_record(
                    exp_dir, source_id, relative, importer_env, imported_at, input_label
                )
            except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
                report.skipped.append({"path": relative, "reason": str(error)})
                continue
            existing = existing_records.get(record["experiment_id"])
            existing_fp = existing.get("training_fingerprint") if existing else None
            if existing and existing_fp != record["training_fingerprint"]:
                revised = dict(record)
                base_id = existing["experiment_id"]
                index = 2
                while f"{base_id}__rev{index}" in existing_records:
                    index += 1
                revised["experiment_id"] = f"{base_id}__rev{index}"
                revised["revision_of"] = base_id
                revised["revision_index"] = index
                _write_record(registry_dir, revised)
                existing_records[revised["experiment_id"]] = revised
                report.revisions.append(
                    {"base_id": base_id, "revision_id": revised["experiment_id"]}
                )
            else:
                _preserve_notes(existing, record)
                _write_record(registry_dir, record)
                existing_records[record["experiment_id"]] = record
                (report.updated if existing else report.created).append(record["experiment_id"])
            # Re-evaluation subdirectories become their own registry entries.
            for subdir in _discover_reevaluations(exp_dir):
                sub_relative = subdir.relative_to(root).as_posix()
                report.discovered.append(sub_relative)
                try:
                    sub_record = _build_reevaluation_record(
                        record, subdir, source_id, relative, importer_env, imported_at, input_label
                    )
                except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
                    report.skipped.append({"path": sub_relative, "reason": str(error)})
                    continue
                sub_existing = existing_records.get(sub_record["experiment_id"])
                _preserve_notes(sub_existing, sub_record)
                _write_record(registry_dir, sub_record)
                existing_records[sub_record["experiment_id"]] = sub_record
                report.reevaluations.append(
                    {
                        "base_id": record["experiment_id"],
                        "reevaluation_id": sub_record["experiment_id"],
                    }
                )
    _write_csvs(registry_dir, existing_records)
    from prostate.experiment_registry_html import write_comparison_html

    write_comparison_html(registry_dir, existing_records)
    report_dict = report.to_dict()
    (registry_dir / "import_report.json").write_text(
        json.dumps(report_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report_dict
