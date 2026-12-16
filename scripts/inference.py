"""Run label-free inference on ordered SPE product views."""
import argparse
from pathlib import Path
import sys

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.edit_flows.inference import DATA, CHECKPOINT, predict


def parse_args(evaluate=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/inference.yaml"))
    p.add_argument("--split", choices=["dev1000", "test"], default="dev1000")
    p.add_argument("--n-runs", type=int, default=9,
                   help="每个产品的独立采样次数（正式设置为 9）")
    p.add_argument("--n-steps", type=int, default=100,
                   help="采样时间步数（默认 100）")
    p.add_argument("--n-children", type=int, default=2,
                   help="每步采样的子候选数 M（默认 2）")
    p.add_argument("--child-selection-backend", choices=["auto", "cpu"], default="auto",
                   help="auto 在输入设备上执行任意 M 的张量选择；cpu 使用 CPU 参考实现")
    p.add_argument("--checkpoint", default=str(CHECKPOINT))
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vocab", type=Path)
    p.add_argument("--products", type=Path, help="Pre-tokenized product views")
    p.add_argument("--augmentation", type=int, default=20)
    p.add_argument("--max-products", type=int)
    p.add_argument("--record-performance", action="store_true")
    if evaluate:
        from evaluation.ranking import AGGREGATION_MODES, DEFAULT_AGGREGATION
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--aggregation-mode", choices=AGGREGATION_MODES, default=DEFAULT_AGGREGATION)
        p.add_argument("--metrics-output", type=Path)
        p.add_argument("--targets", type=Path)
        p.add_argument("--score-only", action="store_true")
    config = p.parse_known_args()[0].config
    settings = yaml.safe_load(config.read_text())["inference"]
    allowed = {"split", "data_dir", "checkpoint", "device", "n_runs", "n_children",
               "n_steps", "child_selection_backend", "vocab", "products", "seed", "augmentation"}
    if settings.keys() - allowed:
        p.error(f"Unknown inference settings: {settings.keys() - allowed}")
    p.set_defaults(**settings)
    args = p.parse_args()
    if args.split not in ("dev1000", "test"):
        p.error("Expected dev1000 or test")
    if args.augmentation < 1:
        p.error("Expected positive augmentation")
    if evaluate:
        if args.products and not args.targets:
            p.error("Custom --products requires matching --targets for evaluation")
        if args.max_products is not None and (
            args.max_products <= 0 or args.max_products % args.augmentation
        ):
            p.error("--max-products must cover complete reactions")
    return args


def run(args):
    src = args.products or args.data_dir / args.split / (
        "src.txt" if args.split == "dev1000" else "src-test.txt")
    return predict(
        src, args.output, args.checkpoint, vocab=args.vocab or args.data_dir / "example.vocab.src",
        n_runs=args.n_runs, n_children=args.n_children, child_selection_backend=args.child_selection_backend,
        n_steps=args.n_steps, device=args.device, max_products=args.max_products,
        record_performance=args.record_performance, seed=args.seed, augmentation=args.augmentation,
    )


if __name__ == "__main__":
    run(parse_args())
