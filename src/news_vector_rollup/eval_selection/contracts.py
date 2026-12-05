"""Data contracts for batch evaluation, selection conclusions, and takedown adjudication."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from news_vector_rollup.core.segment_db import RollupError, compute_payload_checksum
from news_vector_rollup.dual_index_search.contracts import FusionConfig

SELECTION_METRICS: tuple[str, ...] = ("ndcg_at_k", "recall_at_k", "precision_at_k", "mrr")

_METRIC_TO_SCORECARD_ATTR: dict[str, str] = {
    "precision_at_k": "mean_precision_at_k",
    "recall_at_k": "mean_recall_at_k",
    "ndcg_at_k": "mean_ndcg_at_k",
    "mrr": "mean_mrr",
}


class EvalBatchConflictError(RollupError):
    """Raised when a batch_id is reused with a different evaluation request (TRAP-67)."""

    error_code = "EVAL_BATCH_CONFLICT"
    http_status = 409


class EvalBatchNotFoundError(RollupError):
    """Raised when reading back or adjudicating an unknown evaluation batch."""

    error_code = "EVAL_BATCH_NOT_FOUND"
    http_status = 404


def scorecard_attr_for_metric(metric: str) -> str:
    return _METRIC_TO_SCORECARD_ATTR[metric]


@dataclass(frozen=True)
class EvalSample:
    """One annotated query sample used as batch evaluation input."""

    name: str
    query_text: str
    query_vector: list[float] | None
    top_k: int
    relevant_article_ids: list[str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalSample:
        raw_vec = data.get("query_vector")
        rel = data.get("relevant_article_ids") or []
        return cls(
            name=str(data.get("name", "")).strip(),
            query_text=str(data.get("query_text", "")).strip(),
            query_vector=[float(x) for x in raw_vec] if raw_vec is not None else None,
            top_k=max(1, int(data.get("top_k", 5))),
            relevant_article_ids=[str(x) for x in rel],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "query_text": self.query_text,
            "query_vector": self.query_vector,
            "top_k": self.top_k,
            "relevant_article_ids": list(self.relevant_article_ids),
        }


@dataclass(frozen=True)
class CandidateSpec:
    """One retrieval candidate (fusion configuration) under selection."""

    candidate_id: str
    fusion: FusionConfig
    note: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateSpec:
        fusion_raw = data.get("fusion") or {}
        return cls(
            candidate_id=str(data.get("candidate_id", "")).strip(),
            fusion=FusionConfig(
                strategy=str(fusion_raw.get("strategy", "rrf_calibrated")),
                rrf_k=int(fusion_raw.get("rrf_k", 60)),
                lexical_weight=float(fusion_raw.get("lexical_weight", 0.48)),
                vector_weight=float(fusion_raw.get("vector_weight", 0.52)),
            ),
            note=str(data.get("note", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "fusion": self.fusion.to_dict(),
            "note": self.note,
        }


@dataclass(frozen=True)
class SelectionRule:
    """Decision rule: primary metric plus deterministic tie-breaking tolerance."""

    metric: str = "ndcg_at_k"
    tie_tolerance: float = 1e-9

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SelectionRule:
        data = data or {}
        return cls(
            metric=str(data.get("metric", "ndcg_at_k")),
            tie_tolerance=float(data.get("tie_tolerance", 1e-9)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"metric": self.metric, "tie_tolerance": self.tie_tolerance}


@dataclass(frozen=True)
class BatchEvalRequest:
    """Idempotent batch evaluation request keyed by batch_id (TRAP-67)."""

    batch_id: str
    samples: list[EvalSample]
    candidates: list[CandidateSpec]
    rule: SelectionRule = field(default_factory=SelectionRule)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchEvalRequest:
        return cls(
            batch_id=str(data.get("batch_id", "")).strip(),
            samples=[EvalSample.from_dict(s) for s in data.get("samples") or []],
            candidates=[CandidateSpec.from_dict(c) for c in data.get("candidates") or []],
            rule=SelectionRule.from_dict(data.get("rule")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "samples": [s.to_dict() for s in self.samples],
            "candidates": [c.to_dict() for c in self.candidates],
            "rule": self.rule.to_dict(),
        }

    def request_hash(self) -> str:
        return compute_payload_checksum(self.to_dict())


@dataclass(frozen=True)
class QueryEvidence:
    """Per-(sample, candidate) judged evidence bound to a takedown watermark."""

    sample_name: str
    candidate_id: str
    query_watermark: int
    pinned_segment_ids: list[str]
    original_relevant_ids: list[str]
    blocked_annotation_ids: list[str]
    adjusted_relevant_ids: list[str]
    ranked_article_ids: list[str]
    suppressed_takedown_hits: int
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_name": self.sample_name,
            "candidate_id": self.candidate_id,
            "query_watermark": self.query_watermark,
            "pinned_segment_ids": list(self.pinned_segment_ids),
            "original_relevant_ids": list(self.original_relevant_ids),
            "blocked_annotation_ids": list(self.blocked_annotation_ids),
            "adjusted_relevant_ids": list(self.adjusted_relevant_ids),
            "ranked_article_ids": list(self.ranked_article_ids),
            "suppressed_takedown_hits": self.suppressed_takedown_hits,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QueryEvidence:
        return cls(
            sample_name=str(data["sample_name"]),
            candidate_id=str(data["candidate_id"]),
            query_watermark=int(data["query_watermark"]),
            pinned_segment_ids=[str(x) for x in data["pinned_segment_ids"]],
            original_relevant_ids=[str(x) for x in data["original_relevant_ids"]],
            blocked_annotation_ids=[str(x) for x in data["blocked_annotation_ids"]],
            adjusted_relevant_ids=[str(x) for x in data["adjusted_relevant_ids"]],
            ranked_article_ids=[str(x) for x in data["ranked_article_ids"]],
            suppressed_takedown_hits=int(data["suppressed_takedown_hits"]),
            metrics=dict(data["metrics"]),
        )


@dataclass(frozen=True)
class CandidateScorecard:
    """Aggregated per-candidate metrics over safely evaluated queries."""

    candidate_id: str
    evaluated_query_count: int
    guarded_query_count: int
    mean_precision_at_k: float | None
    mean_recall_at_k: float | None
    mean_ndcg_at_k: float | None
    mean_mrr: float | None
    suppressed_takedown_hits: int

    def to_dict(self) -> dict[str, Any]:
        def _r(v: float | None) -> float | None:
            return None if v is None else round(v, 6)

        return {
            "candidate_id": self.candidate_id,
            "evaluated_query_count": self.evaluated_query_count,
            "guarded_query_count": self.guarded_query_count,
            "mean_precision_at_k": _r(self.mean_precision_at_k),
            "mean_recall_at_k": _r(self.mean_recall_at_k),
            "mean_ndcg_at_k": _r(self.mean_ndcg_at_k),
            "mean_mrr": _r(self.mean_mrr),
            "suppressed_takedown_hits": self.suppressed_takedown_hits,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateScorecard:
        return cls(
            candidate_id=str(data["candidate_id"]),
            evaluated_query_count=int(data["evaluated_query_count"]),
            guarded_query_count=int(data["guarded_query_count"]),
            mean_precision_at_k=data.get("mean_precision_at_k"),
            mean_recall_at_k=data.get("mean_recall_at_k"),
            mean_ndcg_at_k=data.get("mean_ndcg_at_k"),
            mean_mrr=data.get("mean_mrr"),
            suppressed_takedown_hits=int(data["suppressed_takedown_hits"]),
        )


@dataclass(frozen=True)
class EvalConclusion:
    """Immutable, versioned selection conclusion (TRAP-71: never updated in place)."""

    conclusion_id: str
    batch_id: str
    version: int
    supersedes_conclusion_id: str | None
    status: str
    selection_metric: str
    winner_candidate_id: str | None
    margin_over_runner_up: float | None
    scorecards: list[CandidateScorecard]
    pinned_generation_id: int
    pinned_segment_ids: list[str]
    snapshot_digest: str
    watermark_start: int
    watermark_final: int
    rationale: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "conclusion_id": self.conclusion_id,
            "batch_id": self.batch_id,
            "version": self.version,
            "supersedes_conclusion_id": self.supersedes_conclusion_id,
            "status": self.status,
            "selection_metric": self.selection_metric,
            "winner_candidate_id": self.winner_candidate_id,
            "margin_over_runner_up": self.margin_over_runner_up,
            "scorecards": [s.to_dict() for s in self.scorecards],
            "pinned_generation_id": self.pinned_generation_id,
            "pinned_segment_ids": list(self.pinned_segment_ids),
            "snapshot_digest": self.snapshot_digest,
            "watermark_start": self.watermark_start,
            "watermark_final": self.watermark_final,
            "rationale": self.rationale,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalConclusion:
        return cls(
            conclusion_id=str(data["conclusion_id"]),
            batch_id=str(data["batch_id"]),
            version=int(data["version"]),
            supersedes_conclusion_id=data.get("supersedes_conclusion_id"),
            status=str(data["status"]),
            selection_metric=str(data["selection_metric"]),
            winner_candidate_id=data.get("winner_candidate_id"),
            margin_over_runner_up=data.get("margin_over_runner_up"),
            scorecards=[CandidateScorecard.from_dict(s) for s in data["scorecards"]],
            pinned_generation_id=int(data["pinned_generation_id"]),
            pinned_segment_ids=[str(x) for x in data["pinned_segment_ids"]],
            snapshot_digest=str(data["snapshot_digest"]),
            watermark_start=int(data["watermark_start"]),
            watermark_final=int(data["watermark_final"]),
            rationale=str(data["rationale"]),
            created_at=float(data["created_at"]),
        )


@dataclass(frozen=True)
class TakedownAdjudication:
    """System adjudication record for late takedowns touching judged candidates."""

    adjudication_id: str
    batch_id: str
    previous_watermark: int
    current_watermark: int
    newly_blocked_article_ids: list[str]
    affected_pairs: list[dict[str, Any]]
    affected_sample_names: list[str]
    affected_candidate_ids: list[str]
    decision: str
    new_conclusion_id: str | None
    supersedes_conclusion_id: str | None
    applicability: str
    rescored_evidence: list[QueryEvidence]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "adjudication_id": self.adjudication_id,
            "batch_id": self.batch_id,
            "previous_watermark": self.previous_watermark,
            "current_watermark": self.current_watermark,
            "newly_blocked_article_ids": list(self.newly_blocked_article_ids),
            "affected_scope": {
                "affected_pairs": list(self.affected_pairs),
                "affected_sample_names": list(self.affected_sample_names),
                "affected_candidate_ids": list(self.affected_candidate_ids),
            },
            "decision": self.decision,
            "new_conclusion_id": self.new_conclusion_id,
            "supersedes_conclusion_id": self.supersedes_conclusion_id,
            "applicability": self.applicability,
            "rescored_evidence": [e.to_dict() for e in self.rescored_evidence],
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TakedownAdjudication:
        scope = data.get("affected_scope") or {}
        return cls(
            adjudication_id=str(data["adjudication_id"]),
            batch_id=str(data["batch_id"]),
            previous_watermark=int(data["previous_watermark"]),
            current_watermark=int(data["current_watermark"]),
            newly_blocked_article_ids=[str(x) for x in data["newly_blocked_article_ids"]],
            affected_pairs=[dict(p) for p in scope.get("affected_pairs", [])],
            affected_sample_names=[str(x) for x in scope.get("affected_sample_names", [])],
            affected_candidate_ids=[str(x) for x in scope.get("affected_candidate_ids", [])],
            decision=str(data["decision"]),
            new_conclusion_id=data.get("new_conclusion_id"),
            supersedes_conclusion_id=data.get("supersedes_conclusion_id"),
            applicability=str(data["applicability"]),
            rescored_evidence=[QueryEvidence.from_dict(e) for e in data.get("rescored_evidence", [])],
            created_at=float(data["created_at"]),
        )


@dataclass(frozen=True)
class BatchEvalReport:
    """Immutable baseline batch report pinned to one content snapshot (TRAP-61)."""

    batch_id: str
    request_hash: str
    status: str
    pinned_generation_id: int
    pinned_segment_ids: list[str]
    pinned_segment_checksums: dict[str, str]
    snapshot_digest: str
    watermark_start: int
    watermark_final: int
    live_generation_at_end: int
    held_pinned_snapshot: bool
    sample_count: int
    candidate_count: int
    evidence: list[QueryEvidence]
    scorecards: list[CandidateScorecard]
    conclusion_id: str
    rescore_log: list[dict[str, Any]]
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "request_hash": self.request_hash,
            "status": self.status,
            "pinned_generation_id": self.pinned_generation_id,
            "pinned_segment_ids": list(self.pinned_segment_ids),
            "pinned_segment_checksums": dict(self.pinned_segment_checksums),
            "snapshot_digest": self.snapshot_digest,
            "watermark_start": self.watermark_start,
            "watermark_final": self.watermark_final,
            "live_generation_at_end": self.live_generation_at_end,
            "held_pinned_snapshot": self.held_pinned_snapshot,
            "sample_count": self.sample_count,
            "candidate_count": self.candidate_count,
            "evidence": [e.to_dict() for e in self.evidence],
            "scorecards": [s.to_dict() for s in self.scorecards],
            "conclusion_id": self.conclusion_id,
            "rescore_log": list(self.rescore_log),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BatchEvalReport:
        return cls(
            batch_id=str(data["batch_id"]),
            request_hash=str(data["request_hash"]),
            status=str(data["status"]),
            pinned_generation_id=int(data["pinned_generation_id"]),
            pinned_segment_ids=[str(x) for x in data["pinned_segment_ids"]],
            pinned_segment_checksums={str(k): str(v) for k, v in data["pinned_segment_checksums"].items()},
            snapshot_digest=str(data["snapshot_digest"]),
            watermark_start=int(data["watermark_start"]),
            watermark_final=int(data["watermark_final"]),
            live_generation_at_end=int(data["live_generation_at_end"]),
            held_pinned_snapshot=bool(data["held_pinned_snapshot"]),
            sample_count=int(data["sample_count"]),
            candidate_count=int(data["candidate_count"]),
            evidence=[QueryEvidence.from_dict(e) for e in data["evidence"]],
            scorecards=[CandidateScorecard.from_dict(s) for s in data["scorecards"]],
            conclusion_id=str(data["conclusion_id"]),
            rescore_log=[dict(r) for r in data["rescore_log"]],
            created_at=float(data["created_at"]),
        )
