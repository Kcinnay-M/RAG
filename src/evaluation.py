from typing import Dict, List, Optional
from src.datamodels import (AnsweredQuestion, MinimalSearchResults,
                            MinimalSource, RagDataset, StudentSearchResults)


def compute_iou(source_a: MinimalSource, source_b: MinimalSource) -> float:
    """Compute the 1D character-span Intersection over Union (IoU).

    Args:
        source_a: First source location (ground truth or predicted).
        source_b: Second source location (ground truth or predicted).

    Returns:
        IoU score in [0.0, 1.0]. Returns 0.0 if file paths differ or if
        spans do not overlap.
    """
    if source_a.file_path != source_b.file_path:
        return 0.0

    inter_start = max(
        source_a.first_character_index,
        source_b.first_character_index,
    )
    inter_end = min(
        source_a.last_character_index,
        source_b.last_character_index,
    )
    intersection = max(0, inter_end - inter_start)
    if intersection == 0:
        return 0.0

    len_a = max(
        0,
        source_a.last_character_index - source_a.first_character_index,
    )
    len_b = max(
        0,
        source_b.last_character_index - source_b.first_character_index,
    )
    union = len_a + len_b - intersection
    if union <= 0:
        return 0.0

    return intersection / union


def compute_question_recall(
    ground_truth_sources: List[MinimalSource],
    retrieved_sources: List[MinimalSource],
    k: int,
    iou_threshold: float = 0.05,
) -> float:
    """Compute recall@k for a single question.

    Args:
        ground_truth_sources: Expected reference sources for the question.
        retrieved_sources: Ranked list of retrieved sources.
        k: Maximum number of top retrieved sources to consider.
        iou_threshold: Strict minimum IoU required to count as a match.

    Returns:
        Fraction of ground-truth sources matched within the top-k results.
    """
    if not ground_truth_sources or k <= 0:
        return 0.0

    top_k = retrieved_sources[:k]
    found = 0
    for gt_src in ground_truth_sources:
        if any(
            compute_iou(gt_src, pred_src) > iou_threshold
            for pred_src in top_k
        ):
            found += 1

    return found / len(ground_truth_sources)


def validate_context_lengths(
    student_results: StudentSearchResults,
    max_context_length: int = 2000,
) -> int:
    """Count retrieved sources exceeding the maximum allowed length.

    Args:
        student_results: Parsed student search results payload.
        max_context_length: Maximum permitted character span length.

    Returns:
        Total number of sources strictly longer than max_context_length.
    """
    violations = 0
    for item in student_results.search_results:
        for src in item.retrieved_sources:
            span = src.last_character_index - src.first_character_index
            if span > max_context_length or span < 0:
                violations += 1
    return violations


def evaluate_search_results(
    student_results: StudentSearchResults,
    dataset: RagDataset,
    k_values: Optional[List[int]] = None,
    iou_threshold: float = 0.05,
) -> Dict[int, float]:
    """Compute macro-averaged recall@k across an answered dataset.

    Args:
        student_results: Parsed student search predictions.
        dataset: Ground-truth dataset containing AnsweredQuestion entries.
        k_values: Cutoffs to evaluate. Defaults to standard cutoffs up to k.
        iou_threshold: Strict minimum IoU required for a source match.

    Returns:
        Dictionary mapping each cutoff k to its average recall@k in [0.0, 1.0].
    """
    gt_by_id: Dict[str, AnsweredQuestion] = {
        q.question_id: q
        for q in dataset.rag_questions
        if isinstance(q, AnsweredQuestion)
    }

    if not gt_by_id:
        return {}

    pred_by_id: Dict[str, MinimalSearchResults] = {
        res.question_id: res
        for res in student_results.search_results
    }

    max_k = max(0, student_results.k)
    if k_values is None:
        cutoffs = [c for c in (1, 3, 5, 10) if c <= max_k]
        if max_k > 0 and max_k not in cutoffs:
            cutoffs.append(max_k)
        cutoffs.sort()
    else:
        cutoffs = sorted({c for c in k_values if c > 0})

    recalls: Dict[int, float] = {}
    for cutoff in cutoffs:
        scores: List[float] = []
        for q_id, gt_question in gt_by_id.items():
            if not gt_question.sources:
                continue
            pred = pred_by_id.get(q_id)
            retrieved = pred.retrieved_sources if pred is not None else []
            scores.append(
                compute_question_recall(
                    ground_truth_sources=gt_question.sources,
                    retrieved_sources=retrieved,
                    k=cutoff,
                    iou_threshold=iou_threshold,
                )
            )
        recalls[cutoff] = sum(scores) / len(scores) if scores else 0.0

    return recalls
