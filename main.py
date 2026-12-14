"""Command-line entry point for IntS² experiments."""

import argparse
import json
import math
import random
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from ints2 import IntS2
from ints2.data import class_order, load_protocols, load_splits
from ints2.engine import run


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description="IntS2 | CLIP-based class-incremental learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    cli.add_argument(
        "--config", default="cifar_0_10", help="protocol name in configs/protocols.csv"
    )
    cli.add_argument("--list-configs", action="store_true", help="list protocol names and exit")
    cli.add_argument(
        "--data-root", type=Path, default=Path("data"), help="parent of dataset folders"
    )
    cli.add_argument("--download", action="store_true", help="download CIFAR-100 if missing")
    cli.add_argument(
        "--check-data", action="store_true", help="print class mappings without loading CLIP"
    )
    cli.add_argument(
        "--output-dir", type=Path, default=Path("results"), help="directory for JSON reports"
    )
    cli.add_argument(
        "--pretrained", default="laion400m_e32", help="OpenCLIP tag or local ViT-B-16 checkpoint"
    )
    cli.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cpu or cuda[:index]",
    )
    cli.add_argument("--workers", type=int, default=0, help="data loader workers")
    cli.add_argument("--seed", type=int, default=1, help="PyTorch training and loader seed")
    cli.add_argument("--order-seed", type=int, help="override the protocol class order seed")
    cli.add_argument("--mode", choices=IntS2.MODES, default="full", help="inference variant")
    cli.add_argument(
        "--epochs", type=int, default=5, help="adaptation epochs on task 1, zero to skip"
    )
    cli.add_argument("--lr", type=float, default=1e-6, help="effective initial SGD learning rate")
    cli.add_argument(
        "--batch-size",
        type=int,
        default=argparse.SUPPRESS,
        help="override the adaptation batch size (64 in all supplied protocols)",
    )
    cli.add_argument(
        "--cca-batch-size", type=int, default=64, help="statistics and evaluation batch size"
    )
    cli.add_argument("--rff-dim", type=int, default=6144, help="number of random Fourier features")
    cli.add_argument("--rff-seed", type=int, default=0, help="random feature seed")
    cli.add_argument("--sigma", type=float, default=1.0, help="random feature bandwidth")
    cli.add_argument("--gamma", type=float, default=0.01, help="trace-scaled ridge coefficient")
    cli.add_argument(
        "--eta", type=float, default=0.99, help="retained squared canonical correlation energy"
    )
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    protocols = load_protocols()
    if args.list_configs:
        print("name  dataset  initial  increment  order_seed  batch_size")
        for name, protocol in protocols.items():
            print(name, *asdict(protocol).values())
        return
    if args.config not in protocols:
        cli.error(f"Unknown configuration {args.config!r}. See --list-configs.")
    protocol = protocols[args.config]
    if args.order_seed is not None:
        protocol = replace(protocol, order_seed=args.order_seed)
    if hasattr(args, "batch_size"):
        protocol = replace(protocol, batch_size=args.batch_size)
    if args.workers < 0 or args.epochs < 0 or args.rff_dim < 1:
        cli.error("Workers and epochs must be nonnegative and the feature dimension positive.")
    if min(protocol.batch_size, args.cca_batch_size) < 2:
        cli.error("Batch sizes must be at least two.")
    if (
        not all(0 < v < math.inf for v in (args.lr, args.gamma, args.sigma))
        or not 0 < args.eta <= 1
    ):
        cli.error("Use positive finite lr, gamma and sigma, and 0 < eta <= 1.")
    if not all(0 <= v < 2**32 for v in (args.seed, args.rff_seed, protocol.order_seed)):
        cli.error("Use integer seeds in [0, 2^32).")

    try:
        train, test, labels, templates = load_splits(
            args.data_root, protocol.dataset, args.download
        )
    except (OSError, RuntimeError, ValueError) as exc:
        cli.error(f"{exc} Check --data-root and the dataset instructions in README.md.")
    order = class_order(len(labels), protocol.order_seed)
    ends = protocol.boundaries(len(labels))
    print(
        f"{protocol.dataset}: {len(train)} train, {len(test)} test, {len(ends)} tasks", flush=True
    )
    if args.check_data:
        for i, (folder, label) in enumerate(zip(train.classes, labels)):
            print(f"{i:03d}  {folder} -> {label}")
        print("Cumulative number of classes:", ends)
        return

    import open_clip
    import torchvision

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA is unavailable. Install a GPU build of PyTorch or use --device cpu.")
    if device.type not in {"cuda", "cpu"}:
        cli.error("Use --device cpu or --device cuda[:index].")
    random.seed(1993)
    np.random.seed(1993)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Loading ViT-B-16 on {device} | {args.mode} | RFF dimension {args.rff_dim}", flush=True)
    model = open_clip.create_model("ViT-B-16", pretrained=args.pretrained)
    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    head = IntS2(
        rff_dim=args.rff_dim,
        gamma=args.gamma,
        eta=args.eta,
        sigma=args.sigma,
        rff_seed=args.rff_seed,
        device=device,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir / f"{args.config}_{args.mode}_{stamp}.json"
    report = {
        "config": args.config,
        "protocol": asdict(protocol),
        "class_order": order,
        "settings": {
            key: value
            for key, value in vars(args).items()
            if key
            not in {"data_root", "output_dir", "config", "order_seed", "batch_size", "pretrained"}
        },
        "backbone": "ViT-B-16",
        "pretrained": Path(args.pretrained).name,
        "versions": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "open_clip_torch": open_clip.__version__,
            "numpy": np.__version__,
        },
        "stages": [],
    }
    print(f"Report: {output}", flush=True)
    for metrics in run(
        model,
        tokenizer,
        head,
        protocol,
        train,
        test,
        labels,
        templates,
        order,
        epochs=args.epochs,
        lr=args.lr,
        cca_batch_size=args.cca_batch_size,
        workers=args.workers,
        mode=args.mode,
    ):
        report["stages"].append(metrics)
        report["avg"], report["last"] = metrics["avg"], metrics["top1"]
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"Task {metrics['task']:02d}/{len(ends)} | {metrics['seen_classes']} classes | "
            f"Top-1 {metrics['top1']:.2f}% | Avg {metrics['avg']:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
