"""Run inference on all videos in a folder using a saved checkpoint."""
import datetime
import hashlib
import json
import logging
import os
import sys

import torch
from torch.utils.data import DataLoader

import feral
from feral.backbones import get_hidden_dim
from feral.checkpoints import (
    checkpoint_metadata, legacy_inference_config, normalize_checkpoint_config,
    read_checkpoint,
)
from feral.dataset import (
    ClsDataset,
    collate_fn_inference,
)
from feral.files import is_hidden_file
from feral.loops import run_inference
from feral.metrics import EmbeddingWriter, InferenceWriter
from feral.modeling import load_model_from_checkpoint
from feral.utils import resolve_num_workers

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


def find_videos(folder):
    """Return sorted video filenames in folder; ignore hidden files, warn on skipped non-videos, raise if none found."""
    all_files = [fn for fn in sorted(os.listdir(folder))
                 if os.path.isfile(os.path.join(folder, fn)) and not is_hidden_file(os.path.join(folder, fn))]
    videos = [fn for fn in all_files if os.path.splitext(fn)[1].lower() in VIDEO_EXTENSIONS]
    logger.info("Found %d video files out of %d files in %s", len(videos), len(all_files), folder)
    if not videos:
        raise FileNotFoundError(f"No video files found in {folder}")
    if len(videos) < len(all_files):
        skipped = [fn for fn in all_files if fn not in videos]
        logger.warning("WARNING: %d FILES IN THE FOLDER ARE NOT VIDEOS AND WILL BE SKIPPED: %s",
                        len(skipped), skipped)
    return videos


def build_inference_labels_json(video_filenames, class_names, is_multilabel):
    """Build a minimal labels_json-like dict just for inference (no actual labels needed)."""
    return {
        'class_names': class_names,
        'is_multilabel': is_multilabel,
        'labels': {},
        'splits': {
            'inference': video_filenames,
        },
    }


def _load_default_cfg():
    """Return the historical defaults for checkpoints that predate embedded cfg."""
    return legacy_inference_config()


def _sha256(path, chunk_bytes=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk_bytes), b''):
            h.update(block)
    return h.hexdigest()


def _embeddings_metadata(checkpoint_path, cfg, class_names, is_multilabel, video_folder, mode, resolution):
    """Provenance stored inside every embeddings .npz so two runs' outputs can be told apart."""
    return {
        'checkpoint_path': os.path.abspath(checkpoint_path),
        'checkpoint_sha256': _sha256(checkpoint_path),
        'run_name': cfg.get('run_name'),
        'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'feral_version': feral.__version__,
        'torch_version': torch.__version__,
        'command': sys.argv,
        'video_folder': os.path.abspath(video_folder),
        'backbone': cfg['backbone'],
        'hidden_dim': get_hidden_dim(cfg['backbone']),
        'embedding_point': 'attention-pooled per-frame, after clip_projector, before fc_norm',
        'chunk_length': cfg['data']['chunk_length'],
        'chunk_shift': cfg['data']['chunk_shift'],
        'chunk_step': cfg['data']['chunk_step'],
        'resize_to': cfg['data']['resize_to'],
        'resize_style': cfg['data'].get('resize_style', 'square'),
        'mode': mode,
        'resolution_override': resolution,
        'class_names': class_names,
        'is_multilabel': is_multilabel,
    }


def run_inference_folder(checkpoint_path, video_folder, output=None,
                         batch_size=8, num_workers=-1, compile=False,
                         mode=None, resolution=None, save_embeddings=None,
                         labels_json=None, training_cfg=None):
    """Run inference on every video in video_folder using a saved checkpoint and write results to JSON.

    Reads the training cfg embedded in the checkpoint (falling back to
    historical inference defaults for legacy checkpoints), applies optional inference-time
    overrides (compile, mode -> chunk_shift, resolution -> resize_to), loads the
    model and its class metadata, builds a chunk dataset/loader, runs inference,
    and saves results to `output` (defaults to inference_<folder>.json). With
    `save_embeddings`, also writes one `{filename}.npz` per video to that folder, holding
    the (frames, hidden_dim) attention-pooled per-frame embeddings and a JSON metadata
    string recording the checkpoint and settings that produced them. For old
    checkpoints, ``labels_json`` is the original labels.json path (class metadata
    only), and ``training_cfg`` can supply the original config dict when none was
    saved. Embedded cfg remains authoritative. ``num_workers=-1`` sizes the loader
    to the available CPUs (capped at 16), the same as training.
    """
    requested_workers = num_workers
    num_workers = resolve_num_workers(num_workers)
    logger.info("DataLoader num_workers=%d (requested: %r)", num_workers, requested_workers)
    # Peek at the checkpoint to grab the training cfg (saved since v0.2.1).
    raw = read_checkpoint(checkpoint_path)
    stored_cfg = raw.get('cfg') if isinstance(raw, dict) else None
    if stored_cfg is not None:
        cfg = stored_cfg
        logger.info("Using training cfg embedded in checkpoint")
    elif training_cfg is not None:
        cfg = training_cfg
        logger.info("Using supplied training cfg for legacy checkpoint")
    else:
        logger.warning(
            "Checkpoint has no embedded training cfg (legacy format). Falling "
            "back to the historical Feral inference defaults (V-JEPA 2 ViT-L, "
            "64 frames, 256px). For custom training settings, supply the original "
            "training_cfg to run_inference_folder."
        )
        cfg = _load_default_cfg()

    cfg = normalize_checkpoint_config(cfg)
    cfg['training']['compile'] = compile

    label_metadata = None
    if labels_json is not None:
        with open(labels_json) as f:
            label_metadata = json.load(f)
    metadata = checkpoint_metadata(raw, label_metadata)
    if metadata is None:
        raise ValueError(
            'This checkpoint has no class_names/is_multilabel. Provide the original '
            'labels.json with --labels-json labels.json; retraining is not required.'
        )

    # Inference uses the eval-time chunk overlap (eval_chunk_shift) and per-frame
    # smoothing (eval_smoothing_window) the checkpoint was configured with, so a
    # plain `feral infer` matches how the model is evaluated. Both fall back to
    # "off" (chunk_shift / no smoothing) when the cfg doesn't define them.
    eval_chunk_shift = cfg['data'].get('eval_chunk_shift')
    if eval_chunk_shift is not None:
        logger.info("eval_chunk_shift: chunk_shift %s -> %s (%.0f%% overlap)",
                    cfg['data']['chunk_shift'], eval_chunk_shift,
                    100 * (1 - eval_chunk_shift / cfg['data']['chunk_length']))
        cfg['data']['chunk_shift'] = eval_chunk_shift
    smoothing_window = cfg['data'].get('eval_smoothing_window')

    # Inference-time overrides. Backbone/model size is fixed by the checkpoint
    # weights and is never changed here; only chunk overlap (stride), per-frame
    # smoothing, and input resolution can be safely overridden at predict time.
    if mode is not None:
        from feral.presets import infer_chunk_shift, infer_smoothing_window
        new_shift = infer_chunk_shift(mode, cfg['data']['chunk_length'])
        if new_shift is not None:
            logger.info("--mode %s: chunk_shift %s -> %s (%.0f%% overlap)",
                        mode, cfg['data']['chunk_shift'], new_shift,
                        100 * (1 - new_shift / cfg['data']['chunk_length']))
            cfg['data']['chunk_shift'] = new_shift
        new_smoothing = infer_smoothing_window(mode)
        logger.info("--mode %s: eval_smoothing_window %s -> %s",
                    mode, smoothing_window, new_smoothing)
        smoothing_window = new_smoothing
    if resolution is not None:
        logger.info("--resolution %s: resize_to %s -> %s",
                    resolution, cfg['data']['resize_to'], resolution)
        cfg['data']['resize_to'] = resolution
    device = 'cuda'
    video_filenames = find_videos(video_folder)

    # Load model and extract metadata
    model, metadata = load_model_from_checkpoint(
        cfg, device, checkpoint_path, checkpoint=raw, labels_json=label_metadata,
    )
    del raw  # release the CPU weight copy before decoding videos
    class_names = metadata['class_names']
    is_multilabel = metadata['is_multilabel']
    num_classes = len(class_names)

    logger.info("Checkpoint metadata: %d classes, is_multilabel=%s", num_classes, is_multilabel)
    logger.info("Classes: %s", class_names)

    # Build a minimal labels_json for the dataset
    labels_json = build_inference_labels_json(video_filenames, class_names, is_multilabel)

    dataset = ClsDataset(
        partition='inference',
        label_json_dict=labels_json,
        do_aa=False,
        predict_per_item=cfg['predict_per_item'],
        num_classes=num_classes,
        prefix=video_folder,
        resize_to=cfg['data']['resize_to'],
        resize_style=cfg['data'].get('resize_style', 'square'),
        chunk_shift=cfg['data']['chunk_shift'],
        chunk_length=cfg['data']['chunk_length'],
        chunk_step=cfg['data']['chunk_step'],
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn_inference,
    )

    logger.info("Running inference on %d chunks...", len(dataset))
    embedding_writer = None
    if save_embeddings:
        metadata = _embeddings_metadata(checkpoint_path, cfg, class_names, is_multilabel,
                                        video_folder, mode, resolution)
        embedding_writer = EmbeddingWriter(video_folder, save_embeddings, metadata)
    if output is None:
        folder_name = os.path.basename(os.path.normpath(video_folder))
        output = f"inference_{folder_name}.json"

    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    writer = InferenceWriter(video_folder, labels_json['splits']['inference'], num_classes, output,
                             smoothing_window=smoothing_window)
    run_inference(model, loader, is_multilabel=is_multilabel, device=device,
                  prediction_writer=writer, embedding_writer=embedding_writer)
    writer.close()
    if embedding_writer is not None:
        embedding_writer.close()
        logger.info("Embeddings saved to %s", save_embeddings)
    logger.info("Results saved to %s", output)


if __name__ == '__main__':
    from feral.cli import main
    main()
