"""Evaluate existing predictions, optionally generating them first."""
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.inference import parse_args, run
from evaluation.metrics import score
from tools.edit_flows.utils.files import sha256


def main():
    args = parse_args(evaluate=True)
    tgt = args.targets or args.data_dir / args.split / (
        "tgt.txt" if args.split == "dev1000" else "tgt-test.txt")
    if not args.score_only:
        run(args)
    elif args.targets is None:
        src = args.data_dir / args.split / ("src.txt" if args.split == "dev1000" else "src-test.txt")
        meta = json.loads((Path(args.output) / "sampling_metadata.json").read_text())
        if meta.get("products_sha256") and meta["products_sha256"] != sha256(src):
            raise ValueError("Input fingerprint differs; check --split/--data-dir or supply --targets")
    score(
        Path(args.output) / "predictions.txt", tgt, args.workers,
        aggregation_mode=args.aggregation_mode, output=args.metrics_output,
    )


if __name__ == "__main__":
    main()
