#!/usr/bin/env python3
"""Copy a tokenized dataset and rebuild canonical insertion/deletion alignments.

Tokenization, vocabulary, row order, and evaluation subsets are preserved byte
for byte. Only the train/val/test *_aligned_{src,tgt}.txt files are regenerated.
This CPU-only command publishes the destination after full verification.
"""

from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import zip_longest
import json
from multiprocessing import Pool
import os
from pathlib import Path
import shutil
import time
import uuid

from tools.edit_flows.utils.files import sha256

GAP = "<GAP>"
SPLITS = ("train", "val", "test")


def align(src, tgt):
    """Minimum unit-cost edits, tracing from the ends: match > delete > insert."""
    n, m = len(src), len(tgt)
    dp = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i in range(1, n + 1):
        row, previous = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            row[j] = (
                previous[j - 1]
                if src[i - 1] == tgt[j - 1]
                else min(previous[j], row[j - 1]) + 1
            )
    a, b = [], []
    i, j = n, m
    while i or j:
        if i and j and src[i - 1] == tgt[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            a.append(src[i - 1])
            b.append(tgt[j - 1])
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            a.append(src[i - 1])
            b.append(GAP)
            i -= 1
        else:
            if not j or dp[i][j] != dp[i][j - 1] + 1:
                raise ValueError("Invalid insertion/deletion traceback")
            a.append(GAP)
            b.append(tgt[j - 1])
            j -= 1
    return a[::-1], b[::-1]


def validate_alignment(src, tgt, a, b, *, allow_substitutions=False):
    if len(a) != len(b):
        raise ValueError("Aligned source/target lengths differ")
    if [x for x in a if x != GAP] != src or [x for x in b if x != GAP] != tgt:
        raise ValueError("Removing GAP does not reconstruct the original tokens")
    for x, y in zip(a, b):
        if x == y == GAP:
            raise ValueError("Double-GAP column")
        if not allow_substitutions and x != y and x != GAP and y != GAP:
            raise ValueError("Substitution column in insertion/deletion alignment")


def lcs_length(src, tgt):
    """Independent bit-parallel LCS check of the generated minimum edit cost."""
    masks = {}
    for j, token in enumerate(tgt):
        masks[token] = masks.get(token, 0) | (1 << j)
    state = 0
    for token in src:
        matches = masks.get(token, 0) | state
        state = matches & ~(matches - ((state << 1) | 1))
    return state.bit_count()


def aligned_names(split):
    return (f"{split}/{split}_aligned_src.txt", f"{split}/{split}_aligned_tgt.txt")


def records(source, split):
    paths = [source / split / f"{side}-{split}.txt" for side in ("src", "tgt")]
    old_paths = [source / name for name in aligned_names(split)]
    if any(p.exists() for p in old_paths):
        if not all(p.is_file() for p in old_paths):
            raise ValueError(f"Incomplete original alignments: {split}")
        paths.extend(old_paths)
    with ExitStack() as stack:
        streams = [stack.enter_context(p.open()) for p in paths]
        for line_no, row in enumerate(zip_longest(*streams), 1):
            if any(line is None for line in row):
                raise ValueError(f"Line-count mismatch in {split} at row {line_no}")
            yield (split, line_no, *row)


def process_record(record):
    split, line_no, src_line, tgt_line, *old_lines = record
    try:
        src, tgt = src_line.split(), tgt_line.split()
        if GAP in src or GAP in tgt:
            raise ValueError("Unaligned input contains GAP")
        a, b = align(src, tgt)
        validate_alignment(src, tgt, a, b)
        insertions, deletions = a.count(GAP), b.count(GAP)
        stats = {
            "pairs": 1,
            "matches": len(a) - insertions - deletions,
            "new_insertions": insertions,
            "new_deletions": deletions,
            "new_edit_cost_total": insertions + deletions,
        }
        if old_lines:
            old_a, old_b = [line.split() for line in old_lines]
            validate_alignment(src, tgt, old_a, old_b, allow_substitutions=True)
            stats.update(
                changed_pairs=int((a, b) != (old_a, old_b)),
                original_edit_cost_total=sum(x != y for x, y in zip(old_a, old_b)),
                original_substitutions=sum(
                    x != y and x != GAP and y != GAP for x, y in zip(old_a, old_b)
                ),
            )
        return " ".join(a) + "\n", " ".join(b) + "\n", len(a), stats
    except ValueError as error:
        raise ValueError(f"{split} row {line_no}: {error}") from error


def verify_split(destination, split):
    paths = [destination / split / f"{side}-{split}.txt" for side in ("src", "tgt")]
    paths.extend(destination / name for name in aligned_names(split))
    count = 0
    with ExitStack() as stack:
        streams = [stack.enter_context(p.open()) for p in paths]
        for line_no, row in enumerate(zip_longest(*streams), 1):
            if any(line is None for line in row):
                raise ValueError(f"Output line-count mismatch: {split} row {line_no}")
            src, tgt, a, b = [line.split() for line in row]
            validate_alignment(src, tgt, a, b)
            cost = a.count(GAP) + b.count(GAP)
            if cost != len(src) + len(tgt) - 2 * lcs_length(src, tgt):
                raise ValueError(f"Non-minimum edit cost: {split} row {line_no}")
            count += 1
    return count


def verify_reference(reference, samples=1024):
    """Check deterministic tie handling against the existing insdel validation."""
    split = "val"
    src_path = reference / split / "src-val.txt"
    with src_path.open() as stream:
        total = sum(1 for _ in stream)
    if not total:
        raise ValueError("Reference validation split is empty")
    selected = {0, total - 1} | {i * total // samples for i in range(samples)}
    matched = 0
    for record in records(reference, split):
        if record[1] - 1 not in selected:
            continue
        if len(record) != 6:
            raise ValueError("Reference has no existing alignment files")
        a, b, _, _ = process_record(record)
        if (a.split(), b.split()) != (record[4].split(), record[5].split()):
            raise ValueError(f"Reference traceback differs: row {record[1]}")
        matched += 1
    return {"dataset": str(reference), "split": split, "matched_rows": matched}


def prepare(source, output, workers, reference=None):
    source, output = source.resolve(), output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Destination already exists: {output}")
    if source == output.resolve() or source in output.resolve().parents:
        raise ValueError("Destination must be outside the source dataset")
    if workers < 1:
        raise ValueError("workers must be positive")
    reference_check = verify_reference(reference.resolve()) if reference else None
    if reference_check:
        print(f"Canonical reference verified: {reference_check}", flush=True)
    splits = [split for split in SPLITS if (source / split).is_dir()]
    if not splits:
        raise ValueError("No train/val/test splits found")
    for split in splits:
        for side in ("src", "tgt"):
            if not (source / split / f"{side}-{split}.txt").is_file():
                raise FileNotFoundError(f"Missing {split}/{side}-{split}.txt")
    if not (source / "example.vocab.src").is_file():
        raise FileNotFoundError(source / "example.vocab.src")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.building-{uuid.uuid4().hex[:8]}")
    staging.mkdir()
    started = time.monotonic()
    regenerated = {name for split in splits for name in aligned_names(split)}
    metadata = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(source),
        "output_dataset": str(output),
        "alignment": "minimum unit-cost edit distance using only match, insertion, deletion; no substitutions",
        "traceback_priority": "match, delete, insert (while tracing from the sequence ends)",
        "generator": str(Path(__file__).resolve()),
        "generator_sha256": sha256(__file__),
        "num_workers": workers,
        "canonical_reference_check": reference_check,
        "source_file_sha256": {},
        "preserved_file_sha256": {},
        "splits": {},
    }
    try:
        source_files = sorted(
            p for p in source.rglob("*")
            if p.is_file() and not any(
                part in {".ipynb_checkpoints", "__pycache__"}
                for part in p.relative_to(source).parts
            )
        )
        for path in source_files:
            relative = path.relative_to(source).as_posix()
            digest = sha256(path)
            metadata["source_file_sha256"][relative] = digest
            if relative in regenerated:
                continue
            dest = staging / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)
            if sha256(dest) != digest:
                raise ValueError(f"Copy checksum mismatch: {relative}")
            metadata["preserved_file_sha256"][relative] = digest
        with Pool(processes=workers) as pool:
            for split in splits:
                split_started = time.monotonic()
                counts, increases, max_length = Counter(), Counter(), 0
                paths = [staging / name for name in aligned_names(split)]
                print(f"Aligning {split} with {workers} CPU workers", flush=True)
                with paths[0].open("w") as fa, paths[1].open("w") as fb:
                    for a, b, length, stats in pool.imap(
                        process_record, records(source, split), chunksize=512
                    ):
                        fa.write(a)
                        fb.write(b)
                        counts.update(stats)
                        max_length = max(max_length, length)
                        if "original_edit_cost_total" in stats:
                            increases[stats["new_edit_cost_total"] - stats["original_edit_cost_total"]] += 1
                        if counts["pairs"] % 100000 == 0:
                            print(f"  {split}: {counts['pairs']:,} pairs", flush=True)
                if not counts["pairs"]:
                    raise ValueError(f"Empty split: {split}")
                counts["max_alignment_length"] = max_length
                print(f"Verifying every saved {split} pair and its LCS edit cost", flush=True)
                verified = verify_split(staging, split)
                if verified != counts["pairs"]:
                    raise ValueError(f"Verification count mismatch: {split}")
                info = {
                    "counts": dict(counts),
                    "new_mean_edit_cost": counts["new_edit_cost_total"] / verified,
                    "verified_pairs": verified,
                    "seconds": time.monotonic() - split_started,
                    "output": {
                        p.name: {"sha256": sha256(p), "bytes": p.stat().st_size, "lines": verified}
                        for p in paths
                    },
                }
                if increases:
                    info["original_mean_edit_cost"] = counts["original_edit_cost_total"] / verified
                    info["edit_cost_increase_distribution"] = dict(sorted(increases.items()))
                metadata["splits"][split] = info
                print(f"Completed {split}: {verified:,} pairs; {info['seconds']:.1f}s", flush=True)
        for relative, digest in metadata["source_file_sha256"].items():
            if sha256(source / relative) != digest:
                raise ValueError(f"Source changed during preparation: {relative}")
        metadata["verification"] = {
            "all_pairs_checked": True,
            "aligned_lengths_match": True,
            "removing_gap_reconstructs_original_tokens": True,
            "no_double_gap_or_substitution_columns": True,
            "minimum_cost_independently_checked_by_bit_parallel_lcs": True,
            "copied_files_byte_identical": True,
            "source_hashes_unchanged_after_generation": True,
        }
        metadata["seconds"] = time.monotonic() - started
        metadata["status"] = "completed"
        (staging / "alignment_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Destination appeared during preparation: {output}")
        staging.rename(output)
    except BaseException:
        # Only this invocation's private staging directory is removed.
        shutil.rmtree(staging)
        raise
    print(f"Published verified dataset: {output}", flush=True)
    return metadata
