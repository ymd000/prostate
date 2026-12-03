"""Thresholding, geometry, cache isolation and complete zero-shot evaluation."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from prostate.__main__ import main
from prostate.config import VistaConfig
from prostate.experiment_registry import collect_results
from prostate.pipeline import run_vista
from prostate.thumbnails import generate_thumbnails
from prostate.vista_inference import labels_from_probabilities, predict_probabilities
from prostate.vista_model import VistaPredictor, load_model_state


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        VistaConfig(threshold=threshold)


def test_threshold_equality_ties_and_independent_outputs():
    probabilities = np.array(
        [
            [0.1, 0.8, 0.1, 0.1, 0.1, 0.5, 0.7, 1],
            [0.1, 0.1, 0.8, 0.1, 0.1, 0.5, 0.7, 1],
            [0.1, 0.1, 0.1, 0.8, 0.1, 0.5, 0.1, 1],
            [0.1, 0.1, 0.1, 0.1, 0.8, 0.5, 0.1, 1],
        ],
        dtype=np.float32,
    )[:, None, :]
    assert labels_from_probabilities(probabilities, 0.5).tolist() == [[0, 1, 2, 3, 4, 0, 1, 1]]
    assert np.all(labels_from_probabilities(probabilities, 1) == 0)
    assert labels_from_probabilities(probabilities, 0)[0, 0] == 1


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.01, 1.01])
def test_invalid_probabilities_are_rejected(bad):
    values = np.zeros((4, 2, 3), dtype=np.float32)
    values[0, 0, 0] = bad
    with pytest.raises(ValueError, match="probability"):
        labels_from_probabilities(values, 0.5)


def test_halo_tile_stitching_keeps_every_original_pixel(tmp_path):
    rgb = np.arange(11 * 19 * 3, dtype=np.uint8).reshape(11, 19, 3)
    config = VistaConfig(patch_size=8, halo=2)

    def predict(tile):
        return np.stack([tile[:, :, 0] / 255] * 4).astype(np.float32)

    path = tmp_path / "scores.npy"
    predict_probabilities(predict, rgb, path, config)
    scores = np.load(path)
    assert scores.shape == (4, 11, 19)
    np.testing.assert_array_equal(scores[0], (rgb[:, :, 0] / 255).astype(np.float32))


def test_predictor_uses_four_texts_no_boxes_and_binary_softmax():
    calls = []

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def forward(self, image, input_ids, attention_mask, box):
            assert not self.training and not torch.is_grad_enabled() and box is None
            assert image.shape == (1, 3, 512, 512)
            index = input_ids[0, 0].item()
            calls.append(index)
            logits = torch.zeros((1, 2, 512, 512))
            logits[:, 1] = index
            return logits, None

    def tokenizer(texts, **kwargs):
        assert texts == [
            "an image of benign tissue",
            "an image of G3_Mask",
            "an image of G4_Mask",
            "an image of G5_Mask",
        ]
        assert kwargs["max_length"] == 77
        return {"input_ids": torch.arange(4)[:, None], "attention_mask": torch.ones(4, 1)}

    def processor(images, **kwargs):
        assert images.dtype == np.uint8 and not kwargs["do_resize"]
        return {"pixel_values": torch.from_numpy(images.transpose(2, 0, 1).copy())[None].float()}

    core = Core()
    predictor = VistaPredictor(
        core, processor, tokenizer, VistaConfig(amp=False), torch.device("cpu")
    )
    maps = predictor(np.zeros((17, 29, 3), dtype=np.uint8))
    assert maps.shape == (4, 17, 29) and calls == [0, 1, 2, 3]
    assert not core.weight.requires_grad and core.weight.grad is None
    np.testing.assert_allclose(maps[:, 0, 0], torch.arange(4).float().sigmoid().numpy())
    assert maps[:, 0, 0].sum() > 1


@pytest.mark.parametrize("wrapped", [False, True])
def test_checkpoint_restoration_is_strict_and_accepts_official_prefix(tmp_path, wrapped):
    model = nn.Linear(2, 3)
    state = {
        ("model." if wrapped else "") + k: torch.ones_like(v) for k, v in model.state_dict().items()
    }
    path = tmp_path / "weights.bin"
    torch.save({"model_state_dict": state}, path)
    load_model_state(model, path)
    assert torch.all(model.weight == 1)
    torch.save({"wrong": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="weights do not match"):
        load_model_state(model, path)


@pytest.fixture
def vista_run(lora_data, tmp_path, monkeypatch):
    calls = []
    loads = []

    class Predictor:
        def __init__(self):
            self.provenance = {"test_model": "frozen", "weights_sha256": "test"}

        def __call__(self, rgb):
            assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8
            calls.append(rgb.copy())
            values = np.empty((4, 32, 32), dtype=np.float32)
            values[:] = np.array([0.2, 0.3, 0.8, 0.7], dtype=np.float32)[:, None, None]
            return values

    def load(config, device):
        loads.append(config)
        return Predictor()

    monkeypatch.setattr("prostate.vista_evaluation.load_vista", load)
    config = VistaConfig(
        data_dir=lora_data,
        cache_dir=tmp_path / "cache",
        run_dir=tmp_path / "vista",
        patch_size=32,
        halo=4,
        amp=False,
        device="cpu",
    )
    return config, calls, loads


def test_complete_pipeline_is_zero_shot_and_case_grouped(vista_run):
    config, calls, loads = vista_run
    summary = run_vista(config)
    assert summary["complete"] and summary["images_evaluated"] == 6
    assert summary["cases_evaluated"] == 5 and len(summary["fold_case_means"]) == 5
    assert not summary["training_performed"] and not summary["is_oof"]
    assert summary["split"] == "zero_shot" and len(loads) == 1 and len(calls) == 12
    assert not (config.run_dir / "oof_metrics.json").exists()
    assert not list(config.run_dir.rglob("checkpoint.pt"))
    records = json.loads((config.run_dir / "zero_shot_images.json").read_text())
    same_case = [r for r in records if r["case_id"] == "case0"]
    assert len({r["fold"] for r in same_case}) == 1
    for record in records:
        path = config.run_dir / "zero_shot" / f"{record['image_id']}.png"
        with Image.open(path) as image:
            assert image.size == (29, 19) and np.all(np.asarray(image) == 3)
        matrix = np.asarray(record["confusion_matrix"])
        assert matrix.sum() == 19 * 29
        assert matrix[:, 3].sum() == matrix.sum()
        assert record["iou"]["GP4"] == matrix[3, 3] / matrix.sum()


def test_rethreshold_and_generic_evaluate_never_load_model(vista_run, monkeypatch):
    config, calls, _ = vista_run
    run_vista(config)
    count = len(calls)

    def fail(*args):
        raise AssertionError("Cached evaluation must not load a model or resolve CUDA")

    monkeypatch.setattr("prostate.vista_evaluation.load_vista", fail)
    monkeypatch.setattr("prostate.vista_evaluation.resolve_device", fail)
    changed = replace(
        config, run_dir=config.run_dir.parent / "threshold09", threshold=0.9, device="cuda"
    )
    summary = run_vista(changed, saved_only=True)
    assert summary["complete"] and len(calls) == count
    assert summary["primary_case_mean"]["recall"]["GP4"] == 0
    assert all(np.all(np.load(p) == 0) for p in (changed.run_dir / "zero_shot").glob("*.npy"))
    main(["evaluate", "--run-dir", str(changed.run_dir), "--saved-only"])


def test_changed_prompts_do_not_reuse_or_overwrite_cache(vista_run):
    config, calls, _ = vista_run
    run_vista(config)
    count = len(calls)
    changed = replace(
        config,
        run_dir=config.run_dir.parent / "changed-prompts",
        prompts=(*config.prompts[:3], "other GP5"),
    )
    with pytest.raises(ValueError, match="Incompatible VISTA cache"):
        run_vista(changed)
    assert len(calls) == count


def test_interrupted_probability_write_is_recovered(vista_run):
    config, calls, loads = vista_run
    run_vista(config)
    count = len(calls)
    metadata = next(config.probability_dir.glob("*.json"))
    metadata.unlink()
    summary = run_vista(config)
    assert summary["complete"] and len(calls) == count + 2 and len(loads) == 2


def test_results_can_be_collected_and_visualized(vista_run, tmp_path):
    config, _, _ = vista_run
    run_vista(config)
    result = collect_results(config.run_dir, "test-vista", tmp_path / "registry")
    assert len(result["created"]) == 1
    experiment = json.loads(
        next((tmp_path / "registry" / "experiments").glob("*.json")).read_text()
    )
    assert experiment["kind"] == "frozen_evaluation"
    assert experiment["results"]["evaluation_split"] == "zero_shot"
    assert experiment["results"]["primary"]["primary_case_mean_foreground_macro_iou"] is not None
    thumbnails = generate_thumbnails(config.run_dir, max_side=128, contact_side=128, limit=1)
    assert thumbnails["images_generated"] == 1
    index = json.loads((config.run_dir / "thumbnails" / "index.json").read_text())
    assert index["evaluation_split"] == "zero_shot"


@pytest.mark.parametrize("installed", ["5.24.0", "4.57.0", "4.46.0"])
def test_unsupported_runtime_fails_before_any_model_download(installed, monkeypatch):
    from prostate.vista_model import load_vista

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Unsupported versions must fail before model download")

    monkeypatch.setattr("prostate.vista_model.version", lambda name: installed)
    monkeypatch.setattr("huggingface_hub.snapshot_download", unexpected_download)
    with pytest.raises(ValueError, match="uv run --with 'transformers==4.46.1'") as error:
        load_vista(VistaConfig(), torch.device("cpu"))
    assert f"found {installed}" in str(error.value)


def test_reference_runtime_is_accepted(monkeypatch):
    from prostate.vista_model import validate_vista_runtime

    monkeypatch.setattr("prostate.vista_model.version", lambda name: "4.46.1")
    validate_vista_runtime()


def test_cli_vista_uses_chosen_run_and_default_prompts(vista_run):
    config, calls, _ = vista_run
    run_dir = config.run_dir.parent / "via-cli"
    main(
        [
            "vista",
            "--data-dir",
            str(config.data_dir),
            "--cache-dir",
            str(config.cache_dir),
            "--run-dir",
            str(run_dir),
            "--patch-size",
            "32",
            "--halo",
            "4",
            "--no-amp",
            "--device",
            "cpu",
            "--threshold",
            "0.6",
        ]
    )
    saved = json.loads((run_dir / "config.json").read_text())
    assert saved["probability_dir"] == str((run_dir / "probabilities").resolve())
    assert saved["prompts"] == ["benign tissue", "G3_Mask", "G4_Mask", "G5_Mask"]
    assert saved["threshold"] == 0.6 and len(calls) == 12


def test_pinned_loader_restores_freezes_and_records_provenance(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Sequence, Whitespace
    from tokenizers.trainers import BpeTrainer
    from transformers import AutoImageProcessor

    from prostate.config import VISTA_REVISION
    from prostate.vista_model import file_sha256, load_vista

    class Core(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(0.0))
            self.transformer_module = SimpleNamespace(position_embedder=nn.Identity())

        def forward(self, image, input_ids, attention_mask, box=None):
            output = torch.zeros(1, 2, 512, 512)
            output[:, 1] = self.bias
            return output, None

    directory = tmp_path / "snapshot"
    (directory / "models").mkdir(parents=True)
    (directory / "models" / "backbones.py").write_text("# test model implementation")
    (directory / "LICENSE").write_text("test fixture")
    torch.save({"model.bias": torch.tensor(2.0)}, directory / "pytorch_model.bin")

    def snapshot(repo_id, **kwargs):
        assert repo_id == "zhihuanglab/VISTA-PATH" and kwargs["revision"] == VISTA_REVISION
        assert set(kwargs["allow_patterns"]) == {
            "models/backbones.py",
            "pytorch_model.bin",
            "LICENSE",
        }
        return str(directory)

    def processor(images, **kwargs):
        return {"pixel_values": torch.from_numpy(images.transpose(2, 0, 1).copy())[None].float()}

    # Match PLIP's actual distribution: serialized fast tokenizer only, with no
    # vocab.json/merges.txt. This catches the slow-tokenizer failure in production.
    tokenizer_dir = tmp_path / "plip-tokenizer"
    tokenizer_dir.mkdir()
    tokenizer = Tokenizer(BPE(unk_token="<|endoftext|>"))
    tokenizer.pre_tokenizer = Sequence([Whitespace()])
    tokenizer.train_from_iterator(
        ["an image of benign tissue G3_Mask G4_Mask G5_Mask"],
        BpeTrainer(vocab_size=128, special_tokens=["<|startoftext|>", "<|endoftext|>"]),
    )
    tokenizer.save(str(tokenizer_dir / "tokenizer.json"))
    (tokenizer_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "CLIPTokenizerFast", "model_max_length": 77})
    )
    assert not (tokenizer_dir / "vocab.json").exists()
    assert not (tokenizer_dir / "merges.txt").exists()

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr(
        "prostate.vista_model.version", lambda name: "4.46.1" if name == "transformers" else "test"
    )
    monkeypatch.setattr("prostate.vista_model.import_official_model", lambda *args: Core)
    monkeypatch.setattr("prostate.vista_model.TEXT_MODEL", str(tokenizer_dir))
    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    predictor = load_vista(
        VistaConfig(model_cache_dir=tmp_path / "cache", amp=False), torch.device("cpu")
    )
    assert not predictor.model.training and not predictor.model.bias.requires_grad
    assert predictor.model.bias.item() == 2
    assert predictor.tokens["input_ids"].shape == (4, 77)
    maps = predictor(np.zeros((11, 13, 3), dtype=np.uint8))
    np.testing.assert_allclose(maps, torch.tensor(2.0).sigmoid().item())
    assert predictor.provenance["revision"] == VISTA_REVISION
    assert predictor.provenance["files_sha256"]["pytorch_model.bin"] == file_sha256(
        directory / "pytorch_model.bin"
    )
