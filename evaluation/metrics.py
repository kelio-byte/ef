"""用途：默认按增强视图等权投票计算逆合成 Top-k 和 Invalid 指标。
输入：候选预测文件、目标文件及对应采样元数据。
输出：view-support 与候选频次 Top-k、Oracle、Invalid、正确 view 率及 Top-1 分组 view 率。
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import tempfile
from tools.molecule_analysis.smiles import canonicalize_smiles_clear_map
from .ranking import (
    AGGREGATION_MODES, DEFAULT_AGGREGATION, TIE_BREAKS, rank_candidates,
)
from tools.edit_flows.utils.files import sha256


def aggregate_canonical_predictions(canonical, truth, augmentation, n_runs,
                                    aggregation_mode=DEFAULT_AGGREGATION):
    """Summarize canonical candidates once under both voting protocols.

    Top-1 cohorts use each protocol's own reaction ranking. Their view-rate
    denominators are all views in the corresponding reaction cohort. An empty
    cohort has a null rate, with zero counts retained explicitly.
    """
    if aggregation_mode not in AGGREGATION_MODES:
        raise ValueError(f"Unknown aggregation mode: {aggregation_mode}")
    for name, value in (("augmentation", augmentation), ("n_runs", n_runs)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    count = len(truth)
    lines_per_reaction = augmentation * n_runs
    if not count or len(canonical) != count * lines_per_reaction:
        raise ValueError("Canonical predictions must cover complete reaction/view/run blocks")
    if any(not target[0] for target in truth):
        raise ValueError("An evaluation target cannot be canonicalized")
    modes = list(dict.fromkeys(("view_support", "raw_frequency", aggregation_mode)))
    ranks = {mode: [] for mode in modes}
    oracle_by_reaction, invalid1_by_reaction, invalid_rate_by_reaction = [], [], []
    correct_view_counts = []
    correct_candidate_counts = []
    invalid_candidates = invalid1 = 0
    for reaction, target in enumerate(truth):
        block = canonical[reaction * lines_per_reaction:(reaction + 1) * lines_per_reaction]
        views = [block[index * n_runs:(index + 1) * n_runs] for index in range(augmentation)]
        correct_views = sum(any(candidate[0] == target[0] for candidate in view) for view in views)
        correct_view_counts.append(correct_views)
        correct_candidate_counts.append(sum(candidate[0] == target[0] for candidate in block))
        oracle_by_reaction.append(correct_views > 0)
        invalid = [sum(not view[run][0] for view in views) for run in range(n_runs)]
        invalid1 += invalid[0]
        invalid1_by_reaction.append(invalid[0] / augmentation)
        reaction_invalid = sum(invalid)
        invalid_candidates += reaction_invalid
        invalid_rate_by_reaction.append(reaction_invalid / lines_per_reaction)
        for mode in modes:
            ranked, _ = rank_candidates(views, mode)
            found = next((index + 1 for index, candidate in enumerate(ranked[:10])
                          if candidate[0] == target[0]), None)
            ranks[mode].append(found)
    aggregation_metrics = {}
    for mode in modes:
        mode_ranks = ranks[mode]
        hits = [sum(rank is not None and rank <= k for rank in mode_ranks) for k in range(1, 11)]
        cohorts = {}
        for cohort, want_hit in (("top1_hit", True), ("top1_miss", False)):
            indices = [index for index, rank in enumerate(mode_ranks) if (rank == 1) == want_hit]
            denominator = len(indices) * augmentation
            numerator = sum(correct_view_counts[index] for index in indices)
            cohorts[cohort] = {"reaction_count": len(indices), "view_count": denominator,
                               "correct_view_count": numerator,
                               "correct_view_rate_percent": 100 * numerator / denominator if denominator else None}
        aggregation_metrics[mode] = {
            "aggregation_mode": mode, "aggregation_tie_break": TIE_BREAKS[mode],
            "top_k_accuracy_percent": {str(k + 1): 100 * value / count for k, value in enumerate(hits)},
            "top_k_hits": hits, "target_ranks": mode_ranks, "top1_view_cohorts": cohorts,
        }
    primary = aggregation_metrics[aggregation_mode]
    view_count = count * augmentation
    correct_view_count = sum(correct_view_counts)
    correct_candidate_count = sum(correct_candidate_counts)
    return {
        "metrics_version": 2,
        "reaction_count": count,
        "top_k_accuracy_percent": primary["top_k_accuracy_percent"],
        "top_k_hits": primary["top_k_hits"],
        "oracle_any_percent": 100 * sum(oracle_by_reaction) / count,
        "invalid_rate_percent": 100 * invalid_candidates / len(canonical),
        "invalid_candidate_count": invalid_candidates,
        "candidate_count": len(canonical),
        "correct_candidate_count": correct_candidate_count,
        "correct_candidate_rate_percent": 100 * correct_candidate_count / len(canonical),
        "correct_candidate_counts_by_reaction": correct_candidate_counts,
        "invalid_at_1_percent": 100 * invalid1 / view_count,
        "target_ranks": primary["target_ranks"],
        "oracle_any_by_reaction": oracle_by_reaction,
        "invalid_rate_by_reaction": invalid_rate_by_reaction,
        "invalid_at_1_by_reaction": invalid1_by_reaction,
        "aggregation_mode": aggregation_mode,
        "aggregation_tie_break": TIE_BREAKS[aggregation_mode],
        "score_alpha": 1.0 if aggregation_mode == "legacy_best_rank" else None,
        "augmentation": augmentation,
        "n_runs": n_runs,
        "beam_size": n_runs,
        "view_count": view_count,
        "correct_view_count": correct_view_count,
        "correct_view_rate_percent": 100 * correct_view_count / view_count,
        "correct_view_counts_by_reaction": correct_view_counts,
        "top1_view_cohorts": primary["top1_view_cohorts"],
        "top1_hit_view_rate_percent": primary["top1_view_cohorts"]["top1_hit"]["correct_view_rate_percent"],
        "top1_miss_view_rate_percent": primary["top1_view_cohorts"]["top1_miss"]["correct_view_rate_percent"],
        "view_support_top_k_accuracy_percent": aggregation_metrics["view_support"]["top_k_accuracy_percent"],
        "raw_frequency_top_k_accuracy_percent": aggregation_metrics["raw_frequency"]["top_k_accuracy_percent"],
        "aggregation_metrics": aggregation_metrics,
        "metric_definitions": {
            "correct_view_rate_percent": "100 * views with at least one complete canonical target match / all views",
            "correct_candidate_rate_percent": "100 * raw candidate slots matching the complete canonical target / all raw candidate slots, including repeated and invalid candidates",
            "top1_hit_view_rate_percent": "100 * correct views in primary-ranking Top-1-hit reactions / all views in those reactions",
            "top1_miss_view_rate_percent": "100 * correct views in primary-ranking Top-1-miss reactions / all views in those reactions",
            "cohorts_by_ranking": "aggregation_metrics stores each ranking's own Top-1 cohorts, including numerator and denominator",
            "empty_cohort_rate": "null when the cohort contains zero views",
            "invalid_rate_percent": "100 * invalid raw candidate slots / all raw candidate slots, including repeated candidates",
            "oracle_any_percent": "100 * reactions with a correct candidate in any view/run / all reactions",
            "raw_frequency_top_k_accuracy_percent": "Rank by raw candidate count descending, then view support descending, then canonical SMILES ascending",
        },
    }


def compact_score_summary(result):
    """Keep cohort counts and both rankings visible without printing long arrays."""
    hidden = {"target_ranks", "oracle_any_by_reaction", "invalid_rate_by_reaction",
              "invalid_at_1_by_reaction", "correct_view_counts_by_reaction",
              "correct_candidate_counts_by_reaction"}
    def compact(value):
        if isinstance(value, dict):
            return {key: compact(item) for key, item in value.items() if key not in hidden}
        return value
    return compact(result)


def score(predictions, targets, workers=8, aggregation_mode=DEFAULT_AGGREGATION, output=None):
    """输出两种排名、正确候选率、正确view率及Top-1分组view率。"""
    if aggregation_mode not in AGGREGATION_MODES:
        raise ValueError(f"Unknown aggregation mode: {aggregation_mode}")
    pred_path = Path(predictions)
    if output is None:
        output = pred_path.with_name("metrics.json")
        if output.exists():
            previous = json.loads(output.read_text())
            if previous.get("aggregation_mode") != aggregation_mode:
                output = pred_path.with_name(f"metrics_{aggregation_mode}.json")
    else:
        output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to replace {output}; specify a new metrics path")
    prediction_lines = pred_path.read_text().splitlines()
    target_lines = Path(targets).read_text().splitlines()
    meta_path = pred_path.with_name("sampling_metadata.json")
    if not meta_path.exists():
        raise FileNotFoundError("Sampling metadata required")
    meta = json.loads(meta_path.read_text())
    n_runs = meta.get("n_runs")
    n_children = meta.get("n_children")
    augmentation = meta.get("augmentation", 20)
    if not isinstance(n_runs, int) or isinstance(n_runs, bool) or n_runs < 1:
        raise ValueError("Sampling metadata must contain a positive integer n_runs")
    if n_children is not None and (
        not isinstance(n_children, int)
        or isinstance(n_children, bool)
        or n_children < 1
    ):
        raise ValueError("Sampling metadata n_children must be a positive integer")
    if (
        not isinstance(augmentation, int)
        or isinstance(augmentation, bool)
        or augmentation < 1
    ):
        raise ValueError("Sampling metadata must contain a positive augmentation")
    lines_per_reaction = augmentation * n_runs
    if not prediction_lines or len(prediction_lines) % lines_per_reaction:
        raise ValueError(
            f"Predictions must have {lines_per_reaction} lines per complete reaction"
        )
    count = len(prediction_lines) // lines_per_reaction
    if len(target_lines) % augmentation or len(target_lines) < count * augmentation:
        raise ValueError(
            f"Targets must cover complete {augmentation}-augmentation blocks"
        )
    n_products = meta.get("n_products")
    if (
        not isinstance(n_products, int)
        or isinstance(n_products, bool)
        or n_products < 1
        or n_products * n_runs != len(prediction_lines)
        or meta.get("outputs_per_product") != n_runs
        or n_products % augmentation != 0
    ):
        raise ValueError("Prediction layout disagrees with metadata")
    if meta["predictions_sha256"] != sha256(pred_path):
        raise ValueError("Predictions changed since sampling")
    strings = ["".join(x.strip().split(" ")) for x in prediction_lines]
    target_strings = ["".join(line.strip().split(" "))
                      for line in target_lines[:count * augmentation]]
    # Deduplication only avoids repeated parsing; the original candidate slots
    # below remain intact for frequency votes and Invalid denominators.
    unique = list(dict.fromkeys(strings + target_strings))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parsed = list(pool.map(canonicalize_smiles_clear_map, unique, chunksize=64))
    canonical_by_string = dict(zip(unique, parsed))
    canonical = [canonical_by_string[text] for text in strings]
    target_values = [canonical_by_string[text] for text in target_strings]
    truth = [target_values[index * augmentation] for index in range(count)]
    if any(not target[0] for target in truth):
        raise ValueError("An evaluation target cannot be canonicalized")
    if any(target[0] != truth[index // augmentation][0]
           for index, target in enumerate(target_values)):
        raise ValueError("Augmentation views within a reaction must share the complete canonical target")
    result = aggregate_canonical_predictions(canonical, truth, augmentation, n_runs, aggregation_mode)
    result.update(n_children=n_children, predictions_sha256=sha256(pred_path), targets_sha256=sha256(targets))
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + output.name + ".", dir=output.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(result, indent=2) + "\n")
        os.link(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(json.dumps(compact_score_summary(result), indent=2))
    return result
