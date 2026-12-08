import argparse
import importlib.resources
import os
import sys

import yaml

_DEFAULT_CONFIG = importlib.resources.files("feral").joinpath("default_config.yaml")


def _load_default_config():
    """Load and return the packaged default_config.yaml as a dict."""
    with importlib.resources.as_file(_DEFAULT_CONFIG) as cfg_path:
        with open(cfg_path, 'r') as f:
            return yaml.safe_load(f)


# ── shared W&B project ───────────────────────────────────────────────────────

# The community W&B project is reached through a relay that holds the real API key
# and only accepts the calls needed to log a run there. The W&B client still insists
# on a key of 40+ characters, so it gets a placeholder that the relay ignores.
SHARED_WANDB_RELAY = "https://wandb.getferal.ai"
SHARED_WANDB_PLACEHOLDER_KEY = "feral-community-relay-placeholder-not-a-real-key"
SHARED_WANDB_ENTITY = "sposiboh"
SHARED_WANDB_PROJECT = "feral_public"


def _shared_relay_reachable():
    """Return True if the community W&B relay answers its health check."""
    import urllib.request
    # Cloudflare, which hosts the relay, rejects Python's default User-Agent.
    request = urllib.request.Request(SHARED_WANDB_RELAY + "/healthz", headers={"User-Agent": "feral"})
    try:
        urllib.request.urlopen(request, timeout=10).close()
    except OSError:
        return False
    return True


def _use_shared_wandb(cfg):
    """Log this run to the community W&B project, or to stdout only if the relay is down."""
    if not _shared_relay_reachable():
        print(f"Cannot reach the community W&B relay ({SHARED_WANDB_RELAY}); "
              "continuing without W&B, metrics will be printed to stdout only.")
        cfg.pop('wandb', None)
        return
    os.environ['WANDB_BASE_URL'] = SHARED_WANDB_RELAY
    os.environ['WANDB_APP_URL'] = "https://wandb.ai"  # run links should open wandb.ai, not the relay
    os.environ['WANDB_API_KEY'] = SHARED_WANDB_PLACEHOLDER_KEY
    cfg['wandb'] = {'entity': SHARED_WANDB_ENTITY, 'project': SHARED_WANDB_PROJECT}


# ── train ────────────────────────────────────────────────────────────────────

def _cmd_train(args):
    """Run the interactive `feral train` command: build cfg from the default config plus CLI args, optionally apply a --mode preset, configure W&B logging (interactively open/personal/skip, or non-interactively via --no-wandb / --public-wandb), then call train.main(cfg)."""
    from urllib.parse import urlparse
    import wandb
    from feral.train import main as train_main
    from feral.utils import get_random_run_name
    from feral.presets import apply_mode, MODE_HELP

    cfg = _load_default_config()
    if args.mode is not None:
        cfg = apply_mode(cfg, args.mode)
        print(f"Using --mode {args.mode}: {MODE_HELP[args.mode]}")
    cfg['data']['prefix'] = args.video_folder
    cfg['data']['label_json'] = args.label_json_path
    cfg['run_name'] = get_random_run_name()
    if getattr(args, 'output_dir', None):
        cfg['output_dir'] = os.path.abspath(args.output_dir)

    if args.resolution is not None:
        cfg['data']['resize_to'] = args.resolution
        print(f"Using --resolution {args.resolution} (square input)")
    if args.checkpoint is not None:
        cfg['starting_checkpoint'] = args.checkpoint
    if args.part_subsample is not None:
        cfg['data']['part_sample'] = args.part_subsample
    if args.subsample_keep_rare_threshold is not None:
        cfg['data']['subsample_keep_rare_threshold'] = args.subsample_keep_rare_threshold
    if args.gradient_checkpointing:
        cfg['model']['gradient_checkpointing'] = True

    if args.no_wandb:
        print("Skipping W&B (--no-wandb); metrics will be printed to stdout only.")
        cfg.pop('wandb', None)
        train_main(cfg)
        return

    if args.public_wandb:
        print("Logging to the shared public W&B account (--public-wandb); no prompt.")
        _use_shared_wandb(cfg)
        train_main(cfg)
        return

    res = input(
        '\nWeights & Biases logging options:\n'
        '  open     - log to a shared community W&B account (no setup, public)\n'
        '  personal - log to your own W&B project\n'
        '  skip     - no W&B, metrics printed to the command line only\n'
        'Type "open", "personal", or "skip": '
    ).strip().lower()

    if res == "open":
        print("Using shared account")
        _use_shared_wandb(cfg)
    elif res == "personal":
        key = input('Paste your wandb api_key: ').strip()
        wandb.login(key=key)
        link = input("paste link to the project where you want to log your runs: ")
        link = urlparse(link)
        assert link.netloc == 'wandb.ai', f"should be link to wandb.ai, got {link.netloc}"
        parts = [p for p in link.path.split('/') if p]
        assert len(parts) >= 2, f"Expected wandb.ai/<entity>/<project> URL, got: {link.path}"
        entity = parts[0]
        project = parts[1]
        cfg['wandb'] = {'entity': entity, 'project': project}
        print(f"Entity: {entity} project: {project}")
    elif res == "skip":
        print("Skipping W&B; metrics will be printed to stdout only.")
        cfg.pop('wandb', None)
    else:
        raise SystemExit(f'Should be "open", "personal", or "skip". Got {res!r}')

    train_main(cfg)


# ── train-config ─────────────────────────────────────────────────────────────

def _cmd_train_config(args):
    """Run `feral train-config`: load cfg from the given YAML file, log in to W&B if a key is present, then call train.main(cfg)."""
    import wandb
    from feral.train import main as train_main

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    key = cfg.get('wandb', {}).get('key') if cfg.get('wandb') else None
    if key:
        wandb.login(key=key)
    train_main(cfg)


# ── infer ────────────────────────────────────────────────────────────────────

def _cmd_infer(args):
    """Run `feral infer`: dispatch CLI args to run_inference_folder to label every video in a folder from a checkpoint."""
    from feral.inference_folder import run_inference_folder

    run_inference_folder(
        checkpoint_path=args.checkpoint,
        video_folder=args.video_folder,
        output=args.output,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        compile=getattr(args, 'compile', False),
        mode=args.mode,
        resolution=args.resolution,
        save_embeddings=args.save_embeddings,
        labels_json=getattr(args, 'labels_json', None),
    )


# ── reencode ─────────────────────────────────────────────────────────────────

def _cmd_reencode(args):
    """Run `feral reencode`: validate the input dir holds only videos (hidden files are ignored), set up ffmpeg, then re-encode each video into an empty output dir in parallel. Exits non-zero on validation errors or any failed file."""
    from pathlib import Path
    from multiprocessing import Pool
    from feral.files import is_hidden_file
    from feral.reencode_videos import is_video_file, setup_ffmpeg, process_file

    print("FERAL Video Re-encoding Script")
    print("=" * 50)

    # Validate input directory
    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory does not exist: {args.input_dir}")
        sys.exit(1)
    video_paths = []
    for filename in os.listdir(args.input_dir):
        filepath = os.path.join(args.input_dir, filename)
        if is_hidden_file(filepath):
            continue
        if os.path.isfile(filepath) and is_video_file(filepath):
            video_paths.append(filepath)
        else:
            print(f"Input directory must only have videos. Found not video: {filepath}")
            sys.exit(1)
    if not video_paths:
        print("No video files found in input directory.")
        sys.exit(1)
    print(f"Found {len(video_paths)} video files to process")

    # Create output directory
    out_dir = Path(args.output_dir)
    if out_dir.exists():
        if any(out_dir.iterdir()):
            print(f"Directory '{out_dir}' should be empty")
            sys.exit(1)
    else:
        out_dir.mkdir(parents=True)

    # Setup FFmpeg (download if needed)
    ffmpeg_binary = setup_ffmpeg()
    input_files = [(x, args.output_dir, ffmpeg_binary, args.smallest_side) for x in video_paths]

    print(f"Using this ffmpeg path: {ffmpeg_binary}")
    print(f"Using {args.processes} parallel processes")
    print(f"Output directory: {args.output_dir}")
    print(f"Downsizing videos so smallest side <= {args.smallest_side} px (aspect ratio preserved)")
    print("-" * 50)

    # Process files in parallel
    with Pool(processes=args.processes) as pool:
        results = pool.map(process_file, input_files)

    successful = sum(results)
    total = len(input_files)
    print("-" * 50)
    print(f"Processing complete: {successful}/{total} files successful")

    if successful < total:
        print(f"{total - successful} files failed to process")
        sys.exit(1)
    else:
        print("All videos successfully re-encoded for FERAL!")
        print(f"Converted videos are in: {args.output_dir}")


def _emit_diagnostic(report, as_json):
    import json
    print(json.dumps(report, sort_keys=True, indent=None if as_json else 2))
    if not report['ok']:
        raise SystemExit(1)


def _cmd_doctor(args):
    from contextlib import redirect_stdout
    from feral.diagnostics import doctor
    with redirect_stdout(sys.stderr):
        report = doctor()
    _emit_diagnostic(report, args.json)


def _cmd_validate(args):
    from contextlib import redirect_stdout
    from feral.diagnostics import validate_dataset
    with redirect_stdout(sys.stderr):
        report = validate_dataset(args.video_folder, args.label_json_path)
    _emit_diagnostic(report, args.json)


# ── CLI entry point ──────────────────────────────────────────────────────────

def build_parser():
    """Build the CLI parser without parsing arguments or starting a job."""
    parser = argparse.ArgumentParser(prog='feral', description='FERAL: Feature Extraction for Recognition of Animal Locomotion')
    subparsers = parser.add_subparsers(dest='command', required=True)

    for command, handler, help_text in [('doctor', _cmd_doctor, 'Check local dependencies and CUDA'), ('validate', _cmd_validate, 'Validate labels and video frame counts')]:
        diagnostic = subparsers.add_parser(command, help=help_text)
        diagnostic.add_argument('--json', action='store_true', help='Emit one JSON object; exit 0 on success, 1 on failed checks')
        if command == 'validate':
            diagnostic.add_argument('video_folder', help='Folder containing the videos referenced by labels.json')
            diagnostic.add_argument('label_json_path', help='Path to labels.json; checks class IDs, splits, video files and frame counts')
        diagnostic.set_defaults(func=handler)

    # feral train
    p_train = subparsers.add_parser('train', help='Run interactive training pipeline')
    p_train.add_argument('video_folder', help='Path to the folder containing training videos')
    p_train.add_argument('label_json_path', help='Path to the label JSON file')
    p_train.add_argument('--output-dir', help='Write answers/, checkpoints/, and run.json here; use a fresh directory for each run')
    p_train.add_argument('--mode', choices=['lite', 'max', 'rare'], default=None,
                         help='Preset recipe overlay: '
                              'lite (smallest V-JEPA 2.1, full fine-tune, cheapest); '
                              'max (default backbone, 66%% train / 80%% eval overlap + 9-frame smoothing + EMA, best accuracy); '
                              'rare (rare-class robustness: EMA & mixup off + grad-clip + class-weight cap)')
    p_train.add_argument('--resolution', type=int, default=None,
                         help='Square input resolution for training (e.g. 512). Overrides the '
                              'backbone-native default; V-JEPA interpolates positional embeddings.')
    p_train.add_argument('--no-wandb', action='store_true',
                         help='Disable Weights & Biases logging non-interactively; metrics print to stdout only.')
    p_train.add_argument('--public-wandb', action='store_true',
                         help='Log to the shared public W&B account non-interactively (skips the prompt; public).')
    p_train.add_argument('--checkpoint', '-c', default=None,
                         help='Warm-start model weights from a checkpoint with a fresh optimizer '
                              'and schedule; changed target labels get a new classifier. '
                              'Without a train split, use it for evaluation/inference.')
    p_train.add_argument('--part_subsample', type=float, default=None,
                         help='Fraction (0-1) of training samples to keep')
    p_train.add_argument('--subsample_keep_rare_threshold', type=float, default=None,
                         help='Keep all chunks with rare behaviors below this frequency threshold')
    p_train.add_argument('--gradient-checkpointing', action='store_true',
                         help='Enable activation/gradient checkpointing to cut VRAM (~25-30%% slower; '
                              'fits V-JEPA ViT-L in ~9GB at bs4). Not supported for VideoPrism.')
    p_train.set_defaults(func=_cmd_train)

    # feral train-config
    p_train_cfg = subparsers.add_parser('train-config', help='Run training from a YAML config file')
    p_train_cfg.add_argument('config', help='Path to a YAML config file')
    p_train_cfg.set_defaults(func=_cmd_train_config)

    # feral infer
    p_infer = subparsers.add_parser('infer', help='Run inference on a folder of videos')
    p_infer.add_argument('checkpoint', help='Path to a model checkpoint')
    p_infer.add_argument('video_folder', help='Path to folder containing videos')
    p_infer.add_argument('--labels-json', dest='labels_json', default=None,
                         help='Original labels.json for old checkpoints without class metadata; no retraining needed')
    p_infer.add_argument('--output', '-o', default=None,
                         help='Output JSON path (default: inference_<folder_name>.json)')
    p_infer.add_argument('--batch_size', '-b', type=int, default=8, help='Batch size (default: 8)')
    p_infer.add_argument('--num_workers', '-w', type=int, default=-1,
                         help='DataLoader workers (default: -1 = auto, min(16, available CPUs); 0 = main process)')
    p_infer.add_argument('--compile', action='store_true', help='Compile model with torch.compile')
    p_infer.add_argument('--mode', choices=['lite', 'max'], default=None,
                         help='Inference overlap preset (model size is fixed by the checkpoint): '
                              'lite (50%% chunk overlap, faster); max (80%% overlap + 9-frame smoothing, smoother labels, slower).')
    p_infer.add_argument('--resolution', type=int, default=None,
                         help='Override the square input resolution at inference (default: as trained, '
                              'read from the checkpoint).')
    p_infer.add_argument('--save_embeddings', default=None,
                         help='Path to folder to write one {filename}.npz per video with the (frames, hidden_dim) '
                              'attention-pooled per-frame embeddings and a metadata JSON string.')
    p_infer.set_defaults(func=_cmd_infer)

    # feral reencode
    p_reencode = subparsers.add_parser('reencode', help='Re-encode videos for FERAL processing')
    p_reencode.add_argument('input_dir', help='Directory containing input videos')
    p_reencode.add_argument('output_dir', help='Directory for re-encoded videos')
    p_reencode.add_argument('--processes', '-p', type=int, default=4,
                            help='Number of parallel processes (default: 4)')
    p_reencode.add_argument('--smallest-side', '-s', type=int, default=512,
                            help='Downsize videos so their smallest side is at most this value, '
                                 'preserving aspect ratio. Videos already smaller are left as-is. '
                                 '(default: 512)')
    p_reencode.set_defaults(func=_cmd_reencode)

    return parser


def main():
    """Parse CLI arguments, validate their constraints, then run the command."""
    parser = build_parser()

    # Validate cross-arg constraints for train
    args = parser.parse_args()

    if args.command == 'train':
        if args.no_wandb and args.public_wandb:
            parser.error('--no-wandb and --public-wandb are mutually exclusive')
        if not os.path.isdir(args.video_folder):
            parser.error(f"Video folder is not a directory: {args.video_folder}")
        if not os.path.isfile(args.label_json_path):
            parser.error(f"Label JSON path is not a file: {args.label_json_path}")
        if args.checkpoint is not None and not os.path.isfile(args.checkpoint):
            parser.error(f"Checkpoint path is not a file: {args.checkpoint}")
        if args.part_subsample is not None and not (0.0 <= args.part_subsample <= 1.0):
            parser.error(f"--part_subsample must be between 0 and 1, got {args.part_subsample}")
        if args.subsample_keep_rare_threshold is not None:
            if args.part_subsample is None:
                parser.error("--subsample_keep_rare_threshold requires --part_subsample to be set")
            if not (0.0 <= args.subsample_keep_rare_threshold <= 1.0):
                parser.error(f"--subsample_keep_rare_threshold must be between 0 and 1, got {args.subsample_keep_rare_threshold}")

    if args.command == 'infer':
        if not os.path.isfile(args.checkpoint):
            parser.error(f"Checkpoint not found: {args.checkpoint}")
        if not os.path.isdir(args.video_folder):
            parser.error(f"Video folder not found: {args.video_folder}")
        if args.labels_json is not None and not os.path.isfile(args.labels_json):
            parser.error(f"Labels JSON not found: {args.labels_json}")

    if args.command == 'train-config':
        if not os.path.isfile(args.config):
            parser.error(f"Config file not found: {args.config}")

    args.func(args)


if __name__ == '__main__':
    main()
