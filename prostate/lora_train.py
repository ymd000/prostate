"""Fixed-epoch UNI2 LoRA training directly from RGB, independently for each fold."""

import time

import torch
from torch import nn
from tqdm import tqdm

from prostate.config import Config
from prostate.data import NUM_CLASSES, PatchDataset, Sample
from prostate.lora_model import LORA_ARCHITECTURE, Uni2LoRASegmenter
from prostate.loss import prepare_cross_entropy
from prostate.precision import resolve_precision
from prostate.train import seed_training, training_loader
from prostate.training_history import ONLINE_PROTOCOL, EpochMetrics, TrainingHistory


def train_lora_fold(
    samples: list[Sample], config: Config, fold: int, device: torch.device
) -> Uni2LoRASegmenter:
    if config.encoder != "uni2" or config.lora_rank < 1:
        raise ValueError("UNI2 LoRA training requires --encoder uni2 --lora-rank > 0")
    seed = config.seed + fold
    seed_training(seed)
    torch.set_num_threads(config.cpu_threads)
    settings = {
        "num_classes": NUM_CLASSES,
        "base_channels": config.base_channels,
        "normalization": config.normalization,
        "lora_rank": config.lora_rank,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "encoder_grad_checkpointing": config.encoder_grad_checkpointing,
    }
    # Fresh base + zero-initialized adapters + decoder for every fold. No supervised
    # state is shared across folds and no cached latent features are read.
    model = Uni2LoRASegmenter(**settings, device=device)
    dataset = PatchDataset(samples, config.patch_size, seed)
    loader = training_loader(dataset, config, fold, device)
    adapters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    decoder = list(model.decoder.parameters())
    trainable = adapters + decoder
    optimizer = torch.optim.AdamW(
        [
            {"params": adapters, "lr": config.lora_learning_rate},
            {"params": decoder, "lr": config.learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    trainable_counts = {
        "lora": sum(parameter.numel() for parameter in adapters),
        "decoder": sum(parameter.numel() for parameter in decoder),
    }
    print(
        f"Fold {fold}: UNI2 LoRA rank={config.lora_rank}; trainable parameters={trainable_counts}"
    )
    criterion, loss_settings = prepare_cross_entropy(samples, config, fold, device)
    amp_enabled, amp_dtype = resolve_precision(device, config.amp, config.amp_dtype)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled and amp_dtype == torch.float16)
    fold_dir = config.run_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    with TrainingHistory(fold_dir) as history:
        for epoch in range(config.epochs):
            dataset.epoch = epoch
            model.train()
            loss_sum, count = 0.0, 0
            metrics = EpochMetrics(device)
            started = time.monotonic()
            progress = tqdm(loader, desc=f"Fold {fold} LoRA epoch {epoch + 1}/{config.epochs}")
            for batch_index, (images, targets) in enumerate(progress, start=1):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_enabled):
                    logits = model(images)
                loss = criterion(logits.float(), targets)
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite LoRA loss in fold {fold}, epoch {epoch + 1}, batch {batch_index}"
                    )
                metrics.update(logits, targets)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=not scaler.is_enabled())
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.item() * len(images)
                count += len(images)
                progress.set_postfix(loss=f"{loss_sum / count:.4f}")
            history.log(
                epoch + 1, loss_sum / count, time.monotonic() - started, count, len(loader), metrics
            )

    checkpoint = {
        "architecture": LORA_ARCHITECTURE,
        "model": settings,
        "model_state": model.adapter_state_dict(),
        "encoder": "uni2",
        "encoder_fingerprint": model.base_fingerprint,
        "lora_targets": model.lora_targets,
        "trainable_parameters": trainable_counts,
        "optimizer": {
            "name": "AdamW",
            "lora_learning_rate": config.lora_learning_rate,
            "decoder_learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
        },
        "training_input": "rgb_online_augmented_before_encoder",
        "precision": str(amp_dtype),
        "config": config.to_dict(),
        "fold": fold,
        "train_image_ids": [sample.image_id for sample in samples],
        "train_case_ids": sorted({sample.case_id for sample in samples}),
        "patches_per_epoch": len(dataset),
        "batches_per_epoch": len(loader),
        "history_metrics_protocol": ONLINE_PROTOCOL,
        "loss": loss_settings,
    }
    path = fold_dir / "checkpoint.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)
    return model
