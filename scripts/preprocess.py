#!/usr/bin/env python3
"""Copy a tokenized dataset and rebuild canonical insertion/deletion alignments.

Tokenization, vocabulary, row order, and evaluation subsets are preserved byte
for byte. Only the train/val/test *_aligned_{src,tgt}.txt files are regenerated.
This CPU-only command publishes the destination after full verification.
"""

import argparse
import json
import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.edit_flows.data.preprocess import prepare
from tools.edit_flows.data.spe import (
    DEFAULT_SOURCE_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_CODES_PATH, SPLITS,
    preprocess, finalize_existing,
)


def spe_args(parser):
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--codes", type=Path, default=DEFAULT_CODES_PATH)
    parser.add_argument(
        "--merges",
        type=int,
        default=500,
        help="Use only the first K merge rules; -1 uses the complete codes file",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="Parallel SPE tokenization workers; 1 preserves historical serial behavior",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Process only the first N paired lines per selected split",
    )
    parser.add_argument(
        "--cache-reset-interval",
        type=int,
        default=50_000,
        help="Clear SmilesPE's complete-SMILES cache periodically; 0 disables",
    )
    parser.add_argument(
        "--finalize-existing",
        action="store_true",
        help=(
            "Validate existing unaligned output and write its vocabulary/metadata "
            "without re-tokenizing (interrupted-build recovery)"
        ),
    )


def run_spe(args):
    builder = finalize_existing if args.finalize_existing else preprocess
    metadata = builder(
        args.source_dir,
        args.output_dir,
        args.codes,
        splits=args.splits,
        merges=args.merges,
        num_workers=args.num_workers,
        max_lines=args.max_lines,
        cache_reset_interval=args.cache_reset_interval,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


def main():
    root = argparse.ArgumentParser(description="SPE tokenization or insert/delete alignment")
    commands = root.add_subparsers(dest="mode", required=True)
    spe_args(commands.add_parser("spe", help="Tokenize global SMILES with SPE"))
    parser = commands.add_parser("align", help="Build insert/delete alignments", description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    parser.add_argument("--reference-insdel", type=Path)
    argv = sys.argv[1:]
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv.insert(0, "align")  # Existing --source/--output invocations.
    args = root.parse_args(argv)
    if args.mode == "spe":
        return run_spe(args)
    prepare(args.source, args.output, args.workers, args.reference_insdel)


if __name__ == "__main__":
    main()
