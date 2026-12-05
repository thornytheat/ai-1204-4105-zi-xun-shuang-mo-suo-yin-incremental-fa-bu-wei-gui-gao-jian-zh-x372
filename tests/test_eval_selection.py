"""Unit tests for M8 eval_selection (TRAP-61/63/67/71 batch evaluation & adjudication)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from news_vector_rollup.api import serve_request
from news_vector_rollup.cli import RollupRuntime, run_eval_scenario
from news_vector_rollup.eval_selection import (
    BatchEvalRequest,
    EvalBatchConflictError,
    EvalBatchNotFoundError,
)


def _article(
    article_id: str,
    title: str,
    body: str,
    channel: str,
    embedding: list[float],
    ts: int = 1764820000,
) -> dict[str, object]:
    return {
        "article_id": article_id,
        "version": 1,
        "title": title,
        "body": body,
        "channel": channel,
        "publish_ts": ts,
        "effective_from": ts,
        "effective_to": ts + 86400,
        "hot_score": 90.0,
        "embedding": embedding,
    }


def _samples() -> list[dict[str, object]]:
    return [
        {
            "name": "q_fin",
            "query_text": "央行 降准 银行 流动性",
            "query_vector": [0.9, 0.4, -0.1, 0.2, 0.0, 0.6, -0.2, 0.3],
            "top_k": 4,
            "relevant_article_ids": ["fin-1", "fin-2", "fin-3"],
        },
        {
            "name": "q_tech",
            "query_text": "INT8 量化 向量 检索",
            "query_vector": [-0.3, 0.85, 0.7, -0.1, 0.5, 0.0, 0.45, -0.25],
            "top_k": 4,
            "relevant_article_ids": ["tech-1"],
        },
    ]


def _candidates() -> list[dict[str, object]]:
    return [
        {
            "candidate_id": "cand_balanced",
            "fusion": {"strategy": "rrf_calibrated", "rrf_k": 60, "lexical_weight": 0.48, "vector_weight": 0.52},
        },
        {
            "candidate_id": "cand_lexical",
            "fusion": {"strategy": "rrf_calibrated", "rrf_k": 60, "lexical_weight": 0.8, "vector_weight": 0.2},
        },
    ]


def _request(batch_id: str = "b1") -> BatchEvalRequest:
    return BatchEvalRequest.from_dict(
        {
            "batch_id": batch_id,
            "samples": _samples(),
            "candidates": _candidates(),
            "rule": {"metric": "ndcg_at_k"},
        }
    )


class TestEvalSelection(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.runtime = RollupRuntime(root / "eval.db", root / "snaps")
        articles = [
            _article(
                "fin-1",
                "央行降准释放银行流动性",
                "央行宣布下调存款准备金率，银行体系流动性合理充裕。",
                "finance",
                [0.9, 0.4, -0.1, 0.2, 0.0, 0.6, -0.2, 0.3],
            ),
            _article(
                "fin-2",
                "沪深两市成交额突破 银行领涨",
                "受降准消息刺激，银行与券商板块资金净流入显著。",
                "finance",
                [0.8, 0.45, -0.12, 0.22, 0.05, 0.58, -0.18, 0.28],
            ),
            _article(
                "fin-3",
                "银行辟谣暂停房贷传闻",
                "银行公告称个人住房贷款按既有政策正常受理。",
                "finance",
                [0.82, 0.43, -0.11, 0.21, 0.02, 0.6, -0.19, 0.3],
            ),
            _article(
                "tech-1",
                "INT8 量化向量检索引擎发布",
                "新一代检索引擎支持 INT8 量化向量与倒排混合索引。",
                "tech",
                [-0.3, 0.85, 0.7, -0.1, 0.5, 0.0, 0.45, -0.25],
            ),
        ]
        self.runtime.publish_batch(articles, segment_id="seg_delta_01")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ----------------------------------------------------------- baseline run

    def test_batch_run_issues_re_readable_conclusion(self) -> None:
        result = self.runtime.eval_selection.run_batch(_request())
        self.assertFalse(result["replay"])
        report = result["report"]
        conclusion = result["conclusion"]
        self.assertEqual(report["status"], "concluded")
        self.assertEqual(report["pinned_segment_ids"], ["seg_delta_01"])
        self.assertEqual(conclusion["conclusion_id"], "b1#c1")
        self.assertIsNotNone(conclusion["winner_candidate_id"])
        self.assertEqual(len(report["evidence"]), 4)  # 2 samples x 2 candidates
        for row in report["evidence"]:
            self.assertEqual(row["pinned_segment_ids"], ["seg_delta_01"])

        readback = self.runtime.eval_selection.get_batch("b1")
        self.assertTrue(readback["report_checksum_verified"])
        self.assertTrue(readback["current_conclusion_checksum_verified"])
        self.assertEqual(readback["current_conclusion_id"], "b1#c1")
        conclusions = self.runtime.eval_selection.list_conclusions("b1")["conclusions"]
        self.assertEqual(len(conclusions), 1)
        self.assertTrue(conclusions[0]["checksum_verified"])

    # ------------------------------------------------------------- TRAP-67

    def test_trap67_retry_same_batch_replays_without_new_artifacts(self) -> None:
        first = self.runtime.eval_selection.run_batch(_request())
        second = self.runtime.eval_selection.run_batch(_request())
        self.assertTrue(second["replay"])
        self.assertEqual(first["report"], second["report"])
        self.assertEqual(len(self.runtime.eval_selection.list_conclusions("b1")["conclusions"]), 1)
        self.assertEqual(len(self.runtime.eval_selection.list_batches()["batches"]), 1)

        conflicting = BatchEvalRequest.from_dict(
            {"batch_id": "b1", "samples": _samples()[:1], "candidates": _candidates()}
        )
        with self.assertRaises(EvalBatchConflictError) as ctx:
            self.runtime.eval_selection.run_batch(conflicting)
        self.assertEqual(ctx.exception.error_code, "EVAL_BATCH_CONFLICT")

    # ------------------------------------------------------------- TRAP-63

    def test_trap63_mid_run_takedown_swept_from_hits_and_missed_recall(self) -> None:
        def hook(idx: int, _name: str) -> None:
            if idx == 0:
                self.runtime.barrier.record_takedown("fin-3", reason="late_correction", severity="P1")

        result = self.runtime.eval_selection.run_batch(_request(), on_sample_completed=hook)
        report = result["report"]
        q1_rows = [e for e in report["evidence"] if e["sample_name"] == "q_fin"]
        self.assertEqual(len(q1_rows), 2)
        for row in q1_rows:
            self.assertEqual(row["blocked_annotation_ids"], ["fin-3"])
            self.assertEqual(row["adjusted_relevant_ids"], ["fin-1", "fin-2"])
            self.assertNotIn("fin-3", row["ranked_article_ids"])
            self.assertEqual(row["metrics"]["relevant_count"], 2)
        rescored = [r for r in report["rescore_log"] if r["sample_name"] == "q_fin"]
        self.assertEqual(len(rescored), 2)  # both candidates re-judged at final watermark
        for entry in rescored:
            self.assertEqual(entry["newly_blocked_article_ids"], ["fin-3"])
            self.assertEqual(entry["rescored_at_watermark"], report["watermark_final"])

    # ------------------------------------------------------------- TRAP-61

    def test_trap61_mid_run_publish_does_not_leak_into_unprocessed_queries(self) -> None:
        def hook(idx: int, _name: str) -> None:
            if idx == 0:
                self.runtime.publish_batch(
                    [
                        _article(
                            "new-1",
                            "央行盘中再次降准 流动性充裕",
                            "央行盘中公告再次降准，银行间流动性充裕。",
                            "finance",
                            [0.91, 0.42, -0.1, 0.21, 0.01, 0.62, -0.2, 0.31],
                            ts=1764830000,
                        )
                    ],
                    segment_id="seg_delta_02",
                )

        result = self.runtime.eval_selection.run_batch(_request(), on_sample_completed=hook)
        report = result["report"]
        self.assertTrue(report["held_pinned_snapshot"])
        self.assertGreater(report["live_generation_at_end"], report["pinned_generation_id"])
        for row in report["evidence"]:
            self.assertEqual(row["pinned_segment_ids"], ["seg_delta_01"])
            self.assertNotIn("new-1", row["ranked_article_ids"])

    # ------------------------------------------------------------- TRAP-71

    def test_trap71_post_conclusion_takedown_adjudicated_with_new_version(self) -> None:
        first = self.runtime.eval_selection.run_batch(_request())
        baseline_report = first["report"]
        c1_before = self.runtime.eval_selection.list_conclusions("b1")["conclusions"][0]

        self.runtime.barrier.record_takedown("fin-1", reason="legal_hold", severity="LEGAL")
        outcome = self.runtime.eval_selection.adjudicate_late_takedowns("b1")
        self.assertTrue(outcome["persisted"])
        adjudication = outcome["adjudication"]
        self.assertIn(adjudication["decision"], {"conclusion_updated", "conclusion_reaffirmed"})
        self.assertEqual(adjudication["newly_blocked_article_ids"], ["fin-1"])
        self.assertIn("q_fin", adjudication["affected_scope"]["affected_sample_names"])
        self.assertEqual(adjudication["new_conclusion_id"], "b1#c2")
        self.assertEqual(adjudication["supersedes_conclusion_id"], "b1#c1")
        self.assertTrue(adjudication["rescored_evidence"])

        # 基准报告与基准结论保持原数，可回读比对。
        readback = self.runtime.eval_selection.get_batch("b1")
        self.assertEqual(readback["report"], baseline_report)
        self.assertEqual(readback["current_conclusion_id"], "b1#c2")
        self.assertTrue(readback["report_checksum_verified"])
        conclusions = self.runtime.eval_selection.list_conclusions("b1")["conclusions"]
        self.assertEqual(len(conclusions), 2)
        self.assertEqual(conclusions[0]["payload"], c1_before["payload"])
        self.assertEqual(conclusions[1]["payload"]["supersedes_conclusion_id"], "b1#c1")
        self.assertEqual(conclusions[1]["payload"]["watermark_final"], 1)

    def test_adjudication_without_impact_keeps_conclusion_and_is_idempotent(self) -> None:
        self.runtime.eval_selection.run_batch(_request())
        self.runtime.barrier.record_takedown("ghost-1", reason="unrelated_quarantine", severity="P2")

        outcome = self.runtime.eval_selection.adjudicate_late_takedowns("b1")
        self.assertTrue(outcome["persisted"])
        self.assertEqual(outcome["adjudication"]["decision"], "no_impact")
        self.assertIsNone(outcome["adjudication"]["new_conclusion_id"])
        self.assertEqual(len(self.runtime.eval_selection.list_conclusions("b1")["conclusions"]), 1)
        self.assertEqual(len(self.runtime.eval_selection.list_adjudications("b1")["adjudications"]), 1)

        again = self.runtime.eval_selection.adjudicate_late_takedowns("b1")
        self.assertEqual(again["decision"], "no_new_takedowns")
        self.assertFalse(again["persisted"])
        self.assertEqual(len(self.runtime.eval_selection.list_adjudications("b1")["adjudications"]), 1)

    def test_adjudicate_unknown_batch_raises_not_found(self) -> None:
        with self.assertRaises(EvalBatchNotFoundError):
            self.runtime.eval_selection.adjudicate_late_takedowns("nope")
        with self.assertRaises(EvalBatchNotFoundError):
            self.runtime.eval_selection.get_batch("nope")

    # ------------------------------------------------- TRAP-43 guard in batch

    def test_empty_relevant_after_takedown_uses_guard_without_fabrication(self) -> None:
        def hook(idx: int, _name: str) -> None:
            if idx == 0:
                self.runtime.barrier.record_takedown("tech-1", reason="quarantine", severity="P1")

        result = self.runtime.eval_selection.run_batch(_request(), on_sample_completed=hook)
        report = result["report"]
        q2_rows = [e for e in report["evidence"] if e["sample_name"] == "q_tech"]
        for row in q2_rows:
            self.assertEqual(row["adjusted_relevant_ids"], [])
            self.assertTrue(row["metrics"]["empty_relevant_guard"])
            self.assertIsNone(row["metrics"]["recall_at_k"])
            self.assertIsNone(row["metrics"]["ndcg_at_k"])
        for scorecard in report["scorecards"]:
            self.assertEqual(scorecard["guarded_query_count"], 1)
            self.assertEqual(scorecard["evaluated_query_count"], 1)
        self.assertIn(result["conclusion"]["status"], {"decided", "tie_broken_deterministic"})
        self.assertIsNotNone(result["conclusion"]["winner_candidate_id"])

    # --------------------------------------------------------------- HTTP API

    def test_http_api_eval_flow(self) -> None:
        body = json.dumps({"batch_id": "api-b1", "samples": _samples(), "candidates": _candidates()}).encode("utf-8")
        status, created = serve_request(self.runtime, "POST", "/api/eval/batch", body)
        self.assertEqual(status, 200)
        self.assertFalse(created["replay"])

        status, replayed = serve_request(self.runtime, "POST", "/api/eval/batch", body)
        self.assertEqual(status, 200)
        self.assertTrue(replayed["replay"])

        conflict_body = json.dumps(
            {"batch_id": "api-b1", "samples": _samples()[:1], "candidates": _candidates()}
        ).encode("utf-8")
        status, conflict = serve_request(self.runtime, "POST", "/api/eval/batch", conflict_body)
        self.assertEqual(status, 409)
        self.assertEqual(conflict["error_code"], "EVAL_BATCH_CONFLICT")

        status, readback = serve_request(self.runtime, "GET", "/api/eval/batches/api-b1")
        self.assertEqual(status, 200)
        self.assertTrue(readback["report_checksum_verified"])

        status, batches = serve_request(self.runtime, "GET", "/api/eval/batches")
        self.assertEqual(status, 200)
        self.assertEqual([b["batch_id"] for b in batches["batches"]], ["api-b1"])

        td_body = json.dumps({"article_id": "fin-1", "reason": "legal_hold", "severity": "LEGAL"}).encode("utf-8")
        status, _ = serve_request(self.runtime, "POST", "/api/takedown", td_body)
        self.assertEqual(status, 200)

        status, adj = serve_request(self.runtime, "POST", "/api/eval/batches/api-b1/adjudicate")
        self.assertEqual(status, 200)
        self.assertIn(adj["adjudication"]["decision"], {"conclusion_updated", "conclusion_reaffirmed"})

        status, conclusions = serve_request(self.runtime, "GET", "/api/eval/batches/api-b1/conclusions")
        self.assertEqual(status, 200)
        self.assertEqual(len(conclusions["conclusions"]), 2)

        status, adjudications = serve_request(self.runtime, "GET", "/api/eval/batches/api-b1/adjudications")
        self.assertEqual(status, 200)
        self.assertEqual(len(adjudications["adjudications"]), 1)
        self.assertTrue(adjudications["adjudications"][0]["checksum_verified"])

        status, missing = serve_request(self.runtime, "GET", "/api/eval/batches/unknown")
        self.assertEqual(status, 404)
        self.assertEqual(missing["error_code"], "EVAL_BATCH_NOT_FOUND")

    # -------------------------------------------------------------- CLI demo

    def test_eval_demo_scenario_full_selection_lifecycle(self) -> None:
        result = run_eval_scenario()
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["new_article_leaked_into_hits"])
        self.assertTrue(result["held_pinned_snapshot"])
        self.assertGreater(result["live_generation_at_end"], 0)
        self.assertEqual(len(result["rescore_log"]), 4)  # q1 x 4 candidates re-judged
        self.assertTrue(result["replay_returned_without_new_artifacts"])
        self.assertEqual(result["conclusion_versions_after_replay"], 1)
        self.assertEqual(
            result["conclusion_versions"],
            ["sel-demo-20261205#c1", "sel-demo-20261205#c2"],
        )
        self.assertTrue(result["readback_report_checksum_verified"])
        self.assertTrue(result["conclusion_checksums_verified"])
        adjudication = result["adjudication"]["adjudication"]
        self.assertIn(adjudication["decision"], {"conclusion_updated", "conclusion_reaffirmed"})
        self.assertIn(
            "finance_liquidity_rumor_check",
            adjudication["affected_scope"]["affected_sample_names"],
        )


if __name__ == "__main__":
    unittest.main()
