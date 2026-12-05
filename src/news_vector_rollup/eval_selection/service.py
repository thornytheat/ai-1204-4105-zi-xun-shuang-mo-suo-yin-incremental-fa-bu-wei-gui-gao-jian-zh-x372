"""Service facade for idempotent batch evaluation, selection conclusions, and adjudication."""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from news_vector_rollup.core.segment_db import (
    SegmentStore,
    ValidationError,
    compute_payload_checksum,
)
from news_vector_rollup.dual_index_search.contracts import DualSearchQuery
from news_vector_rollup.dual_index_search.service import DualIndexSearchService
from news_vector_rollup.eval_selection.adjudicator import (
    build_scorecards,
    compute_affected_scope,
    decide_conclusion,
)
from news_vector_rollup.eval_selection.contracts import (
    BatchEvalReport,
    BatchEvalRequest,
    EvalBatchConflictError,
    EvalBatchNotFoundError,
    EvalConclusion,
    QueryEvidence,
    TakedownAdjudication,
)
from news_vector_rollup.eval_selection.evidence_store import (
    EvalEvidenceStore,
    verify_payload_row,
)
from news_vector_rollup.rollup_journal.service import RollupJournalService
from news_vector_rollup.takedown_barrier.service import TakedownBarrierService


class EvalSelectionService:
    """Runs pinned-snapshot batch evaluation and issues re-readable selection conclusions.

    Guarantees:
    - TRAP-61: all queries in a batch are judged against the content snapshot
      (generation + segment ids + checksums) pinned at batch start; content
      published mid-run never leaks into unprocessed queries.
    - TRAP-63: takedowns arriving mid-run are applied per query immediately and
      swept uniformly at finalization, so taken-down articles enter neither
      hits nor missed-recall denominators.
    - TRAP-67: batch_id + request_hash idempotency; retries replay stored
      artifacts without adding samples or conclusions.
    - TRAP-71: issued conclusions are insert-only; late takedowns touching
      judged candidates produce an adjudication record and a new conclusion
      version, leaving the baseline intact for read-back.
    """

    def __init__(
        self,
        store: SegmentStore,
        search_service: DualIndexSearchService,
        barrier_service: TakedownBarrierService,
        journal_service: RollupJournalService,
    ) -> None:
        self.store = store
        self.search = search_service
        self.barrier = barrier_service
        self.journal = journal_service
        self.evidence = EvalEvidenceStore(store)

    # ------------------------------------------------------------- validation

    @staticmethod
    def _validate_request(request: BatchEvalRequest) -> None:
        if not request.batch_id:
            raise ValidationError("batch_id must be non-empty")
        if not request.samples:
            raise ValidationError("samples must be a non-empty list")
        if not request.candidates:
            raise ValidationError("candidates must be a non-empty list")
        sample_names = [s.name for s in request.samples]
        if any(not n for n in sample_names) or len(set(sample_names)) != len(sample_names):
            raise ValidationError("sample names must be non-empty and unique")
        candidate_ids = [c.candidate_id for c in request.candidates]
        if any(not c for c in candidate_ids) or len(set(candidate_ids)) != len(candidate_ids):
            raise ValidationError("candidate_ids must be non-empty and unique")
        if request.rule.metric not in ("precision_at_k", "recall_at_k", "ndcg_at_k", "mrr"):
            raise ValidationError(
                f"Unsupported selection metric: {request.rule.metric}",
                {"metric": request.rule.metric},
            )

    # ---------------------------------------------------------------- judging

    def _judge_sample(
        self,
        request: BatchEvalRequest,
        sample_name: str,
        candidate_id: str,
        pinned_segment_ids: list[str],
    ) -> QueryEvidence:
        sample = next(s for s in request.samples if s.name == sample_name)
        candidate = next(c for c in request.candidates if c.candidate_id == candidate_id)
        barrier = self.barrier.get_snapshot()
        blocked = set(barrier.blocked_article_ids)
        adjusted = [a for a in sample.relevant_article_ids if a not in blocked]
        blocked_annotations = [a for a in sample.relevant_article_ids if a in blocked]
        query = DualSearchQuery(
            query_text=sample.query_text,
            query_vector=sample.query_vector,
            top_k=sample.top_k,
            relevant_article_ids=adjusted,
        )
        response = self.search.search(
            query,
            segment_ids=pinned_segment_ids,
            fusion_override=candidate.fusion,
            blocked_ids_override=blocked,
        )
        assert response.evaluation is not None
        return QueryEvidence(
            sample_name=sample.name,
            candidate_id=candidate.candidate_id,
            query_watermark=barrier.takedown_watermark,
            pinned_segment_ids=list(pinned_segment_ids),
            original_relevant_ids=list(sample.relevant_article_ids),
            blocked_annotation_ids=blocked_annotations,
            adjusted_relevant_ids=adjusted,
            ranked_article_ids=[h.article_id for h in response.hits],
            suppressed_takedown_hits=response.suppressed_takedown_hits,
            metrics=response.evaluation.to_dict(),
        )

    def _rescore_affected(
        self,
        *,
        evidence: list[QueryEvidence],
        request: BatchEvalRequest,
        pinned_segment_ids: list[str],
        target_watermark: int,
    ) -> tuple[list[QueryEvidence], list[dict[str, Any]]]:
        """TRAP-63: re-judge rows whose takedown view is stale at target watermark."""
        blocked_at_target = set(
            self.barrier.get_snapshot(up_to_watermark=target_watermark).blocked_article_ids
        )
        merged: list[QueryEvidence] = []
        rescore_log: list[dict[str, Any]] = []
        for row in evidence:
            if row.query_watermark >= target_watermark:
                merged.append(row)
                continue
            blocked_then = set(
                self.barrier.get_snapshot(up_to_watermark=row.query_watermark).blocked_article_ids
            )
            newly_blocked = blocked_at_target - blocked_then
            touched = newly_blocked & (set(row.ranked_article_ids) | set(row.adjusted_relevant_ids))
            if not touched:
                merged.append(row)
                continue
            rejudged = self._judge_sample(request, row.sample_name, row.candidate_id, pinned_segment_ids)
            merged.append(rejudged)
            rescore_log.append(
                {
                    "sample_name": row.sample_name,
                    "candidate_id": row.candidate_id,
                    "judged_at_watermark": row.query_watermark,
                    "rescored_at_watermark": rejudged.query_watermark,
                    "newly_blocked_article_ids": sorted(newly_blocked),
                    "touched_article_ids": sorted(touched),
                }
            )
        return merged, rescore_log

    # -------------------------------------------------------------- run batch

    def run_batch(
        self,
        request: BatchEvalRequest,
        *,
        on_sample_completed: Callable[[int, str], None] | None = None,
    ) -> dict[str, Any]:
        self._validate_request(request)
        request_hash = request.request_hash()
        existing = self.evidence.get_batch_row(request.batch_id)
        if existing is not None:
            if existing["request_hash"] != request_hash:
                raise EvalBatchConflictError(
                    f"batch_id {request.batch_id} already exists with a different request",
                    {"batch_id": request.batch_id, "stored_request_hash": existing["request_hash"]},
                )
            return self._replay_response(existing)

        overview = self.journal.get_overview()
        pinned_segment_ids = list(overview.active_segment_ids)
        if not pinned_segment_ids:
            raise ValidationError("No active segments available for batch evaluation")
        segment_rows = {r["segment_id"]: r for r in self.store.list_segments()}
        pinned_checksums = {sid: str(segment_rows[sid]["checksum"]) for sid in pinned_segment_ids}
        watermark_start = self.barrier.get_snapshot().takedown_watermark
        snapshot_digest = compute_payload_checksum(
            {
                "generation_id": overview.active_generation_id,
                "segment_ids": pinned_segment_ids,
                "segment_checksums": pinned_checksums,
            }
        )

        evidence: list[QueryEvidence] = []
        for idx, sample in enumerate(request.samples):
            for candidate in request.candidates:
                evidence.append(self._judge_sample(request, sample.name, candidate.candidate_id, pinned_segment_ids))
            if on_sample_completed is not None:
                on_sample_completed(idx, sample.name)

        # TRAP-63 finalization sweep: apply late takedowns uniformly before concluding.
        watermark_final = self.barrier.get_snapshot().takedown_watermark
        evidence, rescore_log = self._rescore_affected(
            evidence=evidence,
            request=request,
            pinned_segment_ids=pinned_segment_ids,
            target_watermark=watermark_final,
        )

        candidate_ids = [c.candidate_id for c in request.candidates]
        scorecards = build_scorecards(candidate_ids, evidence)
        decision = decide_conclusion(scorecards, request.rule)
        created_at = time.time()
        conclusion = EvalConclusion(
            conclusion_id=f"{request.batch_id}#c1",
            batch_id=request.batch_id,
            version=1,
            supersedes_conclusion_id=None,
            status=decision.status,
            selection_metric=decision.selection_metric,
            winner_candidate_id=decision.winner_candidate_id,
            margin_over_runner_up=decision.margin_over_runner_up,
            scorecards=scorecards,
            pinned_generation_id=overview.active_generation_id,
            pinned_segment_ids=pinned_segment_ids,
            snapshot_digest=snapshot_digest,
            watermark_start=watermark_start,
            watermark_final=watermark_final,
            rationale=decision.rationale,
            created_at=created_at,
        )
        live_generation_at_end = self.journal.get_overview().active_generation_id
        report = BatchEvalReport(
            batch_id=request.batch_id,
            request_hash=request_hash,
            status="concluded",
            pinned_generation_id=overview.active_generation_id,
            pinned_segment_ids=pinned_segment_ids,
            pinned_segment_checksums=pinned_checksums,
            snapshot_digest=snapshot_digest,
            watermark_start=watermark_start,
            watermark_final=watermark_final,
            live_generation_at_end=live_generation_at_end,
            held_pinned_snapshot=True,
            sample_count=len(request.samples),
            candidate_count=len(request.candidates),
            evidence=evidence,
            scorecards=scorecards,
            conclusion_id=conclusion.conclusion_id,
            rescore_log=rescore_log,
            created_at=created_at,
        )
        self.evidence.insert_batch(request=request, report=report, conclusion=conclusion)
        return {
            "replay": False,
            "report": report.to_dict(),
            "conclusion": conclusion.to_dict(),
        }

    def _replay_response(self, batch_row: dict[str, Any]) -> dict[str, Any]:
        report = json.loads(batch_row["report_json"])
        report_verified = compute_payload_checksum(report) == batch_row["report_checksum"]
        conclusion_row = self.evidence.get_conclusion_row(batch_row["current_conclusion_id"])
        conclusion: dict[str, Any] | None = None
        conclusion_verified = False
        if conclusion_row is not None:
            conclusion, conclusion_verified = verify_payload_row(conclusion_row)
        return {
            "replay": True,
            "report": report,
            "report_checksum_verified": report_verified,
            "conclusion": conclusion,
            "conclusion_checksum_verified": conclusion_verified,
            "note": "同一批次重试：未新增样本或结论，返回已留存基线与当前有效结论",
        }

    # ------------------------------------------------------------- adjudicate

    def _current_evidence(self, report: BatchEvalReport) -> list[QueryEvidence]:
        """Baseline evidence with every persisted adjudication's rescoring applied."""
        merged = list(report.evidence)
        for adj_row in self.evidence.list_adjudication_rows(report.batch_id):
            payload, _ = verify_payload_row(adj_row)
            adjudication = TakedownAdjudication.from_dict(payload)
            replacement = {(e.sample_name, e.candidate_id): e for e in adjudication.rescored_evidence}
            if replacement:
                merged = [replacement.get((e.sample_name, e.candidate_id), e) for e in merged]
        return merged

    def adjudicate_late_takedowns(self, batch_id: str) -> dict[str, Any]:
        """TRAP-71: adjudicate takedowns arriving after the baseline conclusion.

        Computes the affected scope over the current best evidence, re-judges
        only the touched (sample, candidate) pairs against the pinned snapshot,
        and issues a new conclusion version when the impact is material. The
        baseline report and earlier conclusions are never modified.
        """
        batch_row = self.evidence.get_batch_row(batch_id)
        if batch_row is None:
            raise EvalBatchNotFoundError(
                f"Evaluation batch not found: {batch_id}",
                {"batch_id": batch_id},
            )
        report = BatchEvalReport.from_dict(json.loads(batch_row["report_json"]))
        request = BatchEvalRequest.from_dict(json.loads(batch_row["request_json"]))
        last_watermark = int(batch_row["watermark_final"])
        current_watermark = self.barrier.get_snapshot().takedown_watermark
        if current_watermark <= last_watermark:
            return {
                "batch_id": batch_id,
                "decision": "no_new_takedowns",
                "persisted": False,
                "current_watermark": current_watermark,
                "current_conclusion_id": batch_row["current_conclusion_id"],
            }

        adjudication_id = f"adj_{batch_id}_wm{current_watermark}"
        existing_adj = self.evidence.get_adjudication_row(adjudication_id)
        if existing_adj is not None:
            payload, verified = verify_payload_row(existing_adj)
            return {"replay": True, "persisted": True, "adjudication": payload, "checksum_verified": verified}

        blocked_now = set(self.barrier.get_snapshot(up_to_watermark=current_watermark).blocked_article_ids)
        blocked_then = set(self.barrier.get_snapshot(up_to_watermark=last_watermark).blocked_article_ids)
        newly_blocked = blocked_now - blocked_then

        merged_evidence = self._current_evidence(report)
        scope = compute_affected_scope(merged_evidence, newly_blocked)
        previous_conclusion_row = self.evidence.get_conclusion_row(batch_row["current_conclusion_id"])
        if previous_conclusion_row is None:
            raise EvalBatchNotFoundError(
                f"Current conclusion missing for batch {batch_id}",
                {"batch_id": batch_id, "conclusion_id": batch_row["current_conclusion_id"]},
            )
        previous_payload, _ = verify_payload_row(previous_conclusion_row)
        previous_conclusion = EvalConclusion.from_dict(previous_payload)
        created_at = time.time()

        affected_pairs = scope["affected_pairs"]
        if not affected_pairs:
            adjudication = TakedownAdjudication(
                adjudication_id=adjudication_id,
                batch_id=batch_id,
                previous_watermark=last_watermark,
                current_watermark=current_watermark,
                newly_blocked_article_ids=sorted(newly_blocked),
                affected_pairs=[],
                affected_sample_names=[],
                affected_candidate_ids=[],
                decision="no_impact",
                new_conclusion_id=None,
                supersedes_conclusion_id=None,
                applicability=(
                    f"水位 {last_watermark}→{current_watermark} 的新摘除未触及任何已判候选或有效标注，"
                    f"结论 {previous_conclusion.conclusion_id} 继续适用于全批次"
                ),
                rescored_evidence=[],
                created_at=created_at,
            )
            self.evidence.persist_adjudication(
                adjudication=adjudication,
                conclusion=None,
                new_watermark_final=current_watermark,
                new_current_conclusion_id=previous_conclusion.conclusion_id,
            )
            return {"replay": False, "persisted": True, "adjudication": adjudication.to_dict()}

        affected_keys = {(p["sample_name"], p["candidate_id"]) for p in affected_pairs}  # type: ignore[misc]
        rescored = [
            self._judge_sample(request, sample_name, candidate_id, report.pinned_segment_ids)
            for sample_name, candidate_id in sorted(affected_keys)
        ]
        replacement = {(e.sample_name, e.candidate_id): e for e in rescored}
        merged_evidence = [replacement.get((e.sample_name, e.candidate_id), e) for e in merged_evidence]

        candidate_ids = [c.candidate_id for c in request.candidates]
        scorecards = build_scorecards(candidate_ids, merged_evidence)
        decision = decide_conclusion(scorecards, request.rule)
        new_conclusion = EvalConclusion(
            conclusion_id=f"{batch_id}#c{previous_conclusion.version + 1}",
            batch_id=batch_id,
            version=previous_conclusion.version + 1,
            supersedes_conclusion_id=previous_conclusion.conclusion_id,
            status=decision.status,
            selection_metric=decision.selection_metric,
            winner_candidate_id=decision.winner_candidate_id,
            margin_over_runner_up=decision.margin_over_runner_up,
            scorecards=scorecards,
            pinned_generation_id=report.pinned_generation_id,
            pinned_segment_ids=report.pinned_segment_ids,
            snapshot_digest=report.snapshot_digest,
            watermark_start=report.watermark_start,
            watermark_final=current_watermark,
            rationale=decision.rationale,
            created_at=created_at,
        )
        winner_changed = new_conclusion.winner_candidate_id != previous_conclusion.winner_candidate_id
        decision_name = "conclusion_updated" if winner_changed else "conclusion_reaffirmed"
        applicability = (
            f"新结论 {new_conclusion.conclusion_id} 自水位 {current_watermark} 起适用于本批次全部 "
            f"{report.sample_count} 条查询的选型判读（受影响 {len(scope['affected_sample_names'])} 条已按最新摘除水位重判）；"
            f"基准结论 {previous_conclusion.conclusion_id} 保持原数留档，可回读比对"
        )
        adjudication = TakedownAdjudication(
            adjudication_id=adjudication_id,
            batch_id=batch_id,
            previous_watermark=last_watermark,
            current_watermark=current_watermark,
            newly_blocked_article_ids=sorted(newly_blocked),
            affected_pairs=list(affected_pairs),  # type: ignore[arg-type]
            affected_sample_names=list(scope["affected_sample_names"]),  # type: ignore[arg-type]
            affected_candidate_ids=list(scope["affected_candidate_ids"]),  # type: ignore[arg-type]
            decision=decision_name,
            new_conclusion_id=new_conclusion.conclusion_id,
            supersedes_conclusion_id=previous_conclusion.conclusion_id,
            applicability=applicability,
            rescored_evidence=rescored,
            created_at=created_at,
        )
        self.evidence.persist_adjudication(
            adjudication=adjudication,
            conclusion=new_conclusion,
            new_watermark_final=current_watermark,
            new_current_conclusion_id=new_conclusion.conclusion_id,
        )
        return {
            "replay": False,
            "persisted": True,
            "adjudication": adjudication.to_dict(),
            "new_conclusion": new_conclusion.to_dict(),
        }

    # -------------------------------------------------------------- read-back

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        batch_row = self.evidence.get_batch_row(batch_id)
        if batch_row is None:
            raise EvalBatchNotFoundError(
                f"Evaluation batch not found: {batch_id}",
                {"batch_id": batch_id},
            )
        report = json.loads(batch_row["report_json"])
        report_verified = compute_payload_checksum(report) == batch_row["report_checksum"]
        conclusion_row = self.evidence.get_conclusion_row(batch_row["current_conclusion_id"])
        conclusion: dict[str, Any] | None = None
        conclusion_verified = False
        if conclusion_row is not None:
            conclusion, conclusion_verified = verify_payload_row(conclusion_row)
        adjudication_rows = self.evidence.list_adjudication_rows(batch_id)
        adjudications = []
        for row in adjudication_rows:
            payload, verified = verify_payload_row(row)
            adjudications.append(
                {
                    "adjudication_id": row["adjudication_id"],
                    "decision": payload["decision"],
                    "current_watermark": payload["current_watermark"],
                    "new_conclusion_id": payload["new_conclusion_id"],
                    "checksum_verified": verified,
                }
            )
        return {
            "batch_id": batch_id,
            "status": batch_row["status"],
            "watermark_start": batch_row["watermark_start"],
            "watermark_final": batch_row["watermark_final"],
            "report": report,
            "report_checksum_verified": report_verified,
            "current_conclusion_id": batch_row["current_conclusion_id"],
            "current_conclusion": conclusion,
            "current_conclusion_checksum_verified": conclusion_verified,
            "conclusion_version_count": len(self.evidence.list_conclusion_rows(batch_id)),
            "adjudications": adjudications,
        }

    def list_batches(self) -> dict[str, Any]:
        rows = self.evidence.list_batch_rows()
        return {
            "batches": [
                {
                    "batch_id": r["batch_id"],
                    "status": r["status"],
                    "pinned_generation_id": r["pinned_generation_id"],
                    "watermark_start": r["watermark_start"],
                    "watermark_final": r["watermark_final"],
                    "current_conclusion_id": r["current_conclusion_id"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        }

    def list_conclusions(self, batch_id: str) -> dict[str, Any]:
        if self.evidence.get_batch_row(batch_id) is None:
            raise EvalBatchNotFoundError(
                f"Evaluation batch not found: {batch_id}",
                {"batch_id": batch_id},
            )
        conclusions = []
        for row in self.evidence.list_conclusion_rows(batch_id):
            payload, verified = verify_payload_row(row)
            conclusions.append(
                {
                    "conclusion_id": row["conclusion_id"],
                    "version": row["version"],
                    "status": payload["status"],
                    "winner_candidate_id": payload["winner_candidate_id"],
                    "supersedes_conclusion_id": payload["supersedes_conclusion_id"],
                    "watermark_final": payload["watermark_final"],
                    "checksum_verified": verified,
                    "payload": payload,
                }
            )
        return {"batch_id": batch_id, "conclusions": conclusions}

    def list_adjudications(self, batch_id: str) -> dict[str, Any]:
        if self.evidence.get_batch_row(batch_id) is None:
            raise EvalBatchNotFoundError(
                f"Evaluation batch not found: {batch_id}",
                {"batch_id": batch_id},
            )
        adjudications = []
        for row in self.evidence.list_adjudication_rows(batch_id):
            payload, verified = verify_payload_row(row)
            payload = dict(payload)
            payload["checksum_verified"] = verified
            adjudications.append(payload)
        return {"batch_id": batch_id, "adjudications": adjudications}
