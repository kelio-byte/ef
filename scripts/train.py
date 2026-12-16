"""Train the insert/delete Edit Flow."""
import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.edit_flows.training.runner import initialize_distributed, destroy_distributed, run_training


def parse_args() -> argparse.Namespace:
    """作用：定义并解析训练命令行参数。输入：命令行配置路径、设备和 checkpoint 选项。输出：参数对象。"""
    parser = argparse.ArgumentParser(description="Train Edit Flows for retrosynthesis")
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Single-process device. Under torchrun with --device cuda, each rank is automatically pinned to its LOCAL_RANK GPU.",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Resume from checkpoint (.pt path)"
    )
    parser.add_argument(
        "--save_dir", type=str, default=None, help="Override save directory"
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help="Use this exact checkpoint/log directory without dataset or timestamp suffix",
    )
    parser.add_argument(
        "--keep_checkpoints",
        type=int,
        default=None,
        help="Max checkpoints to keep (default: training config)",
    )
    return parser.parse_args()


def main() -> None:
    """作用：初始化分布式运行环境并启动训练。输入：命令行参数。输出：完成训练后释放通信资源。"""
    args = parse_args()
    context = initialize_distributed(args.device)
    try:
        run_training(args, context)
    finally:
        destroy_distributed(context)


if __name__ == "__main__":
    main()
