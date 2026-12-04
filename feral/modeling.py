import logging

import torch
from torch.optim import AdamW
from timm.utils import ModelEma
from torchvision.transforms.v2 import MixUp
from transformers import get_cosine_schedule_with_warmup

from feral.backbones import warn_if_resize_mismatch
from feral.checkpoints import (
    checkpoint_metadata, checkpoint_state_dict, normalize_checkpoint_config,
    read_checkpoint,
)
from feral.model import FeralModel
from feral.utils import get_weights

logger = logging.getLogger(__name__)


def _warm_start_model(model, checkpoint, checkpoint_path, labels_json):
    """Restore shared weights strictly, resetting only a changed classifier."""
    state = checkpoint_state_dict(checkpoint)
    metadata = checkpoint_metadata(checkpoint)
    current = model.state_dict()
    head_keys = ('head.weight', 'head.bias')
    reset_head = any(key in state and state[key].shape != current[key].shape
                     for key in head_keys)
    if metadata is not None and labels_json is not None:
        source_names = {str(k): v for k, v in metadata['class_names'].items()}
        target_names = {str(k): v for k, v in labels_json['class_names'].items()}
        reset_head |= (source_names != target_names
                       or metadata['is_multilabel'] != labels_json['is_multilabel'])
    if reset_head:
        # Keep the newly initialized output layer. All other parameters/buffers,
        # and the presence of both classifier tensors, are still checked strictly.
        for key in head_keys:
            if key in state:
                state[key] = current[key]
    model.load_state_dict(state)
    if reset_head:
        logger.info("Warm-started backbone, pooling and normalization weights from '%s'; "
                    "using a new classifier because target labels or classifier shapes differ.",
                    checkpoint_path)
    else:
        logger.info("Warm-started all model weights, including the classifier, from '%s'.",
                    checkpoint_path)
        if metadata is None:
            logger.warning("Checkpoint has no class metadata; assuming its classifier "
                           "uses the target labels' class order.")
    logger.info("Warm-start uses a fresh optimizer and learning-rate schedule.")


def build_model(cfg, num_classes, device, *, with_ema=True, labels_json=None):
    """Construct FeralModel, optionally warm-start, then move/compile/wrap in EMA.

    Returns (model, model_ema). model_ema is None if cfg['ema_decay'] is None
    or with_ema is False. Target cfg controls training; starting_checkpoint only
    supplies weights. Pass target labels_json to detect changed class semantics.
    """
    cfg = normalize_checkpoint_config(cfg)
    warn_if_resize_mismatch(cfg)
    checkpoint_path = cfg.get('starting_checkpoint')
    checkpoint = read_checkpoint(checkpoint_path) if checkpoint_path is not None else None
    model_cfg = dict(cfg['model'])
    if checkpoint is not None:
        model_cfg['pretrained'] = False
    model = FeralModel(
        backbone=cfg['backbone'],
        num_classes=num_classes,
        predict_per_item=cfg['predict_per_item'],
        **model_cfg,
    )
    if checkpoint is not None:
        _warm_start_model(model, checkpoint, checkpoint_path, labels_json)
        del checkpoint  # release the CPU copy before moving/compiling the model
    model.to(device)

    if cfg['training']['compile']:
        model = torch.compile(model, mode="reduce-overhead")

    model_ema = None
    if with_ema and cfg['ema_decay'] is not None:
        model_ema = ModelEma(model, decay=cfg['ema_decay'], device=device)

    n_params = sum(el.numel() for el in model.state_dict().values())
    logger.info("parameters: %s", f"{n_params:_d}")

    return model, model_ema


def load_model_from_checkpoint(cfg, device, checkpoint_path, num_classes=None, *,
                               checkpoint=None, labels_json=None):
    """Build a fresh model and load weights from checkpoint_path.

    Supports all published Feral layouts and bare state_dicts, including old
    HFModel keys and compile/DDP wrappers. ``checkpoint`` can reuse an already
    loaded dictionary; ``labels_json`` supplies missing legacy class metadata.

    For new-style checkpoints, num_classes is derived from the metadata and the
    argument is ignored. For legacy checkpoints, num_classes must be provided.

    Returns (model, metadata) where metadata is a dict with 'class_names' and
    'is_multilabel', or None for legacy checkpoints.
    """
    raw = read_checkpoint(checkpoint_path) if checkpoint is None else checkpoint
    state_dict = checkpoint_state_dict(raw)
    metadata = checkpoint_metadata(raw, labels_json)
    if metadata is not None:
        num_classes = len(metadata['class_names'])
    else:
        logging.warning(
            "Checkpoint '%s' is a legacy format (bare state_dict) with no "
            "embedded class_names/is_multilabel. Falling back to labels_json.",
            checkpoint_path,
        )
        if num_classes is None:
            raise ValueError(
                f"Checkpoint '{checkpoint_path}' has no class metadata. Provide "
                "--labels-json labels.json for feral infer, or num_classes to this loader."
            )

    cfg = normalize_checkpoint_config(cfg)
    warn_if_resize_mismatch(cfg)
    model_cfg = {**cfg['model'], 'pretrained': False}
    model = FeralModel(
        backbone=cfg['backbone'],
        num_classes=num_classes,
        predict_per_item=cfg['predict_per_item'],
        **model_cfg,
    )
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        logging.error(
            "Checkpoint '%s' does not match the current model. "
            "This usually means the checkpoint was saved from a different model "
            "or a different number of classes.",
            checkpoint_path,
        )
        raise
    model.to(device)
    if cfg['training']['compile']:
        model = torch.compile(model, mode="max-autotune", dynamic=True)
    model.eval()
    return model, metadata


def build_training_objects(cfg, model, train_dataset, train_loader, labels_json, device):
    """Build criterion, optimizer, lr_scheduler, mixup. Returns dict-of-objects."""
    class_weights = get_weights(
        train_dataset.json_data, cfg['model']['class_weights'], device,
        max_weight=cfg['model'].get('max_class_weight'),
    )
    if labels_json['is_multilabel']:
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=class_weights)
    else:
        criterion = torch.nn.CrossEntropyLoss(
            label_smoothing=cfg['training']['label_smoothing'],
            weight=class_weights,
        )

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg['training']['lr'],
        weight_decay=cfg['training']['weight_decay'],
    )

    total_steps = len(train_loader) * cfg['training']['epochs']
    warmup_steps = round(total_steps * cfg['training']['part_warmup'])
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )

    mixup = (None if cfg['mixup_alpha'] is None
             else MixUp(alpha=cfg['mixup_alpha'], num_classes=cfg['training']['train_bs']))

    return criterion, optimizer, lr_scheduler, mixup
