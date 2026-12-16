"""Order-invariant candidate voting; explicit legacy scoring for comparisons."""

from collections import Counter

from dataclasses import dataclass

from tools.molecule_analysis.smiles import canonicalize_smiles_clear_map


DEFAULT_AGGREGATION = "view_support"
AGGREGATION_MODES = ("view_support", "raw_frequency", "legacy_best_rank")
TIE_BREAKS = {
    "view_support": "view count descending; raw count descending; canonical SMILES ascending",
    "raw_frequency": "raw count descending; view count descending; canonical SMILES ascending",
    "legacy_best_rank": "best unique position; reciprocal-position sum; first occurrence",
}


def _rank_candidates(prediction, aggregation_mode=DEFAULT_AGGREGATION):
    """Return canonical candidates in ranked order and invalid counts per run.

    Each augmentation view contributes at most one vote per molecule in the
    default mode. No sampling run index is used for ranking. Invalid counts
    retain all original slots, including duplicates.
    """
    if aggregation_mode not in AGGREGATION_MODES:
        raise ValueError(f"Unknown aggregation mode: {aggregation_mode}")
    if not prediction or not prediction[0]:
        raise ValueError("prediction must contain at least one candidate")
    width = len(prediction[0])
    if any(len(view) != width for view in prediction):
        raise ValueError("All augmentation views must have the same run count")
    if aggregation_mode == "legacy_best_rank":
        scores, invalid = compute_rank(prediction, beam_size=width)
        return sorted(scores, key=scores.get, reverse=True), invalid, scores

    raw_counts, view_counts = Counter(), Counter()
    representatives = {}
    invalid = [0] * width
    for view in prediction:
        present = set()
        for run, candidate in enumerate(view):
            molecule = candidate[0]
            if not molecule:
                invalid[run] += 1
                continue
            raw_counts[molecule] += 1
            present.add(molecule)
            representatives.setdefault(molecule, candidate)
        view_counts.update(present)
    primary, secondary = (
        (view_counts, raw_counts) if aggregation_mode == "view_support"
        else (raw_counts, view_counts)
    )
    molecules = sorted(raw_counts, key=lambda c: (-primary[c], -secondary[c], c))
    return [representatives[c] for c in molecules], invalid, {
        representatives[c]: (view_counts[c], raw_counts[c]) for c in molecules
    }


def rank_candidates(prediction, aggregation_mode=DEFAULT_AGGREGATION):
    ranked, invalid, _ = _rank_candidates(prediction, aggregation_mode)
    return ranked, invalid


@dataclass(frozen=True)
class Candidate:
    smiles: str
    max_frag: str
    view_support: int
    raw_frequency: int
    legacy_score: float | None = None


def rank_views(views, aggregation_mode=DEFAULT_AGGREGATION):
    """Rank raw global predictions [view][run]. No reference or file access."""
    canonical = [[canonicalize_smiles_clear_map("".join(row.split())) for row in view]
                 for view in views]
    ranked, invalid, scores = _rank_candidates(canonical, aggregation_mode)
    legacy = aggregation_mode == "legacy_best_rank"
    counts = _rank_candidates(canonical)[2] if legacy else scores
    return [Candidate(*pair, *counts[pair], scores[pair] if legacy else None)
            for pair in ranked], invalid


def _deduplicate_valid(candidates):
    """作用：按原顺序去除无效或重复候选。输入：规范化候选列表。输出：去重后的有效列表。"""
    deduplicated = []
    seen = set()
    for candidate in candidates:
        if candidate[0] == "" or candidate in seen:
            continue
        seen.add(candidate)
        deduplicated.append(candidate)
    return deduplicated


def compute_rank(prediction, alpha=1.0, beam_size=None):
    """作用：聚合增强视图中的候选排名。输入：各视图预测、alpha 和 beam 大小。输出：候选得分字典及各名次无效率。"""
    if not prediction or not prediction[0]:
        raise ValueError("prediction must contain at least one candidate")
    if beam_size is None:
        beam_size = len(prediction[0])
    valid_score = [
        [k for k in range(len(prediction[j]))] for j in range(len(prediction))
    ]
    invalid_rates = [0 for k in range(len(prediction[0]))]
    rank = {}
    highest = {}
    for j in range(len(prediction)):
        for k in range(len(prediction[j])):
            if prediction[j][k][0] == "":
                valid_score[j][k] = beam_size + 1
                invalid_rates[k] += 1
        de_error = [
            i[0]
            for i in sorted(
                list(zip(prediction[j], valid_score[j])), key=lambda x: x[1]
            )
            if i[0][0] != ""
        ]
        unique_prediction = _deduplicate_valid(de_error)
        for k, data in enumerate(unique_prediction):
            if data in rank:
                rank[data] += 1 / (alpha * k + 1)
            else:
                rank[data] = 1 / (alpha * k + 1)
            if data in highest:
                highest[data] = min(k, highest[data])
            else:
                highest[data] = k
    for key in rank.keys():
        rank[key] += highest[key] * -100000000.0
    return (rank, invalid_rates)
