"""Pure aggregation, conclusion decision, and late-takedown impact adjudication logic."""

from __future__ import annotations

from dataclasses import dataclass

from news_vector_rollup.eval_selection.contracts import (
    SELECTION_METRICS,
    CandidateScorecard,
    QueryEvidence,
    SelectionRule,
    scorecard_attr_for_metric,
)


@dataclass(frozen=True)
class ConclusionDecision:
    """Outcome of applying a SelectionRule to candidate scorecards."""

    status: str
    selection_metric: str
    winner_candidate_id: str | None
    margin_over_runner_up: float | None
    rationale: str


def build_scorecards(
    candidate_ids: list[str],
    evidence: list[QueryEvidence],
) -> list[CandidateScorecard]:
    """Aggregate per-candidate metric means over safely evaluated queries only.

    Queries whose relevant set was emptied by compliance takedowns (TRAP-43 guard)
    are excluded from every mean and counted separately, never fabricated as 0/1.
    """
    scorecards: list[CandidateScorecard] = []
    for cid in candidate_ids:
        rows = [e for e in evidence if e.candidate_id == cid]
        evaluated = [e for e in rows if not e.metrics.get("empty_relevant_guard")]
        guarded = len(rows) - len(evaluated)

        def _mean(key: str) -> float | None:
            vals = [e.metrics[key] for e in evaluated if e.metrics.get(key) is not None]
            if not vals:
                return None
            return sum(vals) / float(len(vals))

        scorecards.append(
            CandidateScorecard(
                candidate_id=cid,
                evaluated_query_count=len(evaluated),
                guarded_query_count=guarded,
                mean_precision_at_k=_mean("precision_at_k"),
                mean_recall_at_k=_mean("recall_at_k"),
                mean_ndcg_at_k=_mean("ndcg_at_k"),
                mean_mrr=_mean("mrr"),
                suppressed_takedown_hits=sum(e.suppressed_takedown_hits for e in rows),
            )
        )
    return scorecards


def decide_conclusion(
    scorecards: list[CandidateScorecard],
    rule: SelectionRule,
) -> ConclusionDecision:
    """Pick the winning candidate by the requested metric with safe fallbacks.

    If the requested metric has no decidable value on any candidate (e.g. every
    query hit the TRAP-43 empty-relevant guard), fall back through the remaining
    metrics in fixed order; if none is decidable, refuse to fabricate a winner.
    Ties within rule.tie_tolerance are broken deterministically by candidate_id.
    """
    requested = rule.metric if rule.metric in SELECTION_METRICS else SELECTION_METRICS[0]
    fallback_note = ""
    if requested != rule.metric:
        fallback_note = f"非法指标 {rule.metric}，按默认 {requested} 判定；"
    metric_order = [requested] + [m for m in SELECTION_METRICS if m != requested]

    chosen_metric: str | None = None
    scored: list[tuple[CandidateScorecard, float]] = []
    for metric in metric_order:
        attr = scorecard_attr_for_metric(metric)
        pairs = [(sc, getattr(sc, attr)) for sc in scorecards]
        decidable = [(sc, v) for sc, v in pairs if v is not None]
        if decidable:
            chosen_metric = metric
            scored = decidable  # type: ignore[assignment]
            if metric != requested:
                fallback_note = f"请求指标 {requested} 无可判定值，回退至 {metric}；"
            break

    if chosen_metric is None or not scored:
        return ConclusionDecision(
            status="no_decidable_metrics",
            selection_metric=requested,
            winner_candidate_id=None,
            margin_over_runner_up=None,
            rationale="所有候选在全部查询上均无可判定指标（相关集为空或被合规摘除清空），不伪造选型结论",
        )

    scored.sort(key=lambda kv: (-kv[1], kv[0].candidate_id))
    winner, winner_val = scored[0]
    margin: float | None = None
    status = "decided"
    tie_note = ""
    if len(scored) > 1:
        runner, runner_val = scored[1]
        margin = winner_val - runner_val
        if margin <= rule.tie_tolerance:
            status = "tie_broken_deterministic"
            tie_note = (
                f"；与 {runner.candidate_id} 差值 {margin:.6f} 不超过容差 "
                f"{rule.tie_tolerance}，按 candidate_id 字典序确定性裁定"
            )

    rationale = (
        f"{fallback_note}按 {chosen_metric} 均值排序："
        + ", ".join(f"{sc.candidate_id}={val:.6f}" for sc, val in scored)
        + f"；胜出 {winner.candidate_id}{tie_note}"
    )
    return ConclusionDecision(
        status=status,
        selection_metric=chosen_metric,
        winner_candidate_id=winner.candidate_id,
        margin_over_runner_up=margin,
        rationale=rationale,
    )


def compute_affected_scope(
    evidence: list[QueryEvidence],
    newly_blocked: set[str],
) -> dict[str, object]:
    """Locate judged (sample, candidate) pairs touched by newly blocked articles.

    A pair is affected when a newly taken-down article appears either in its
    ranked hits (已判候选被摘除) or in its still-active relevant annotations
    (漏召回口径被污染). Annotations already excluded at judge time are stable.
    """
    if not newly_blocked:
        return {"affected_pairs": [], "affected_sample_names": [], "affected_candidate_ids": []}

    pairs: list[dict[str, object]] = []
    sample_names: set[str] = set()
    candidate_ids: set[str] = set()
    for row in evidence:
        touched_hits = sorted(newly_blocked & set(row.ranked_article_ids))
        touched_annotations = sorted(newly_blocked & set(row.adjusted_relevant_ids))
        if not touched_hits and not touched_annotations:
            continue
        pairs.append(
            {
                "sample_name": row.sample_name,
                "candidate_id": row.candidate_id,
                "touched_hit_ids": touched_hits,
                "touched_annotation_ids": touched_annotations,
                "judged_at_watermark": row.query_watermark,
            }
        )
        sample_names.add(row.sample_name)
        candidate_ids.add(row.candidate_id)
    return {
        "affected_pairs": pairs,
        "affected_sample_names": sorted(sample_names),
        "affected_candidate_ids": sorted(candidate_ids),
    }
