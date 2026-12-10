"""Command-line entry point for the full PolypGen experiments."""

import argparse
from pathlib import Path


ARCHITECTURES = ("convnext", "deeplab")
CENTRES = ("C3", "C6")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="verify the dataset and create the frozen split")
    train = commands.add_parser("train", help="train or resume one model and centre")
    evaluate = commands.add_parser("evaluate", help="validate and test the four completed runs")
    benchmark = commands.add_parser("benchmark", help="measure GPU forward-pass latency")
    for command in (audit, train, evaluate, benchmark):
        command.add_argument("--data-root", required=True, type=Path, help="PolypGen v3 root")
        command.add_argument("--manifest", required=True, type=Path, help="frozen split JSON path")
    for command in (train, evaluate, benchmark):
        command.add_argument("--run-dir", type=Path, default=Path("runs"), help="checkpoint folder")
        command.add_argument("--benchmark-dir", type=Path, help="pinned PolypGen-Benchmark checkout")
        command.add_argument("--device", default="cuda:0", help="PyTorch device (default: cuda:0)")
    for command in (evaluate, benchmark):
        command.add_argument("--report-dir", type=Path, default=Path("runs/reports"))

    train.add_argument("--architecture", required=True, choices=ARCHITECTURES)
    train.add_argument("--held-out", required=True, choices=CENTRES)
    train.add_argument("--resume", action="store_true", help="resume from the saved checkpoint")
    train.add_argument("--workers", type=int, default=2, help="number of data-loader workers")
    evaluate.add_argument("--save-masks", action="store_true", help="export selected-threshold test masks")
    args = parser.parse_args()
    if args.command == "train" and args.workers < 0:
        train.error("--workers must be nonnegative")
    return args


def main():
    args = parse_args()
    if args.command == "audit":
        from .split import audit_dataset

        audit_dataset(args.data_root, args.manifest)
        return

    import torch

    from .split import load_split
    from .views import build_dataset

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("This command needs a CUDA-enabled PyTorch installation and a GPU.")
    if args.command in ("train", "benchmark") and device.type != "cuda":
        raise ValueError(f"{args.command} uses CUDA")
    runs = (
        ((args.architecture, args.held_out),)
        if args.command == "train"
        else tuple((architecture, centre) for centre in CENTRES for architecture in ARCHITECTURES)
    )
    if any(architecture == "deeplab" for architecture, _ in runs) and not args.benchmark_dir:
        raise ValueError("Pass --benchmark-dir for the DeepLabV3+ baseline.")

    frames, groups, folds, split_hash = load_split(args.data_root, args.manifest)
    datasets = {
        centre: build_dataset(frames, groups, folds, centre)
        for centre in dict.fromkeys(centre for _, centre in runs)
    }
    if args.command == "train":
        from .training import run_full_training

        run_full_training(
            args.architecture, args.held_out, device, datasets[args.held_out], split_hash,
            args.run_dir, args.benchmark_dir, workers=args.workers, resume=args.resume,
        )
    else:
        from .evaluation import evaluate_runs, profile_runs

        common = (args, runs, frames, groups, folds, datasets, split_hash, device)
        if args.command == "evaluate":
            evaluate_runs(*common)
        else:
            profile_runs(*common)


if __name__ == "__main__":
    main()
