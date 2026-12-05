"""SQLite WAL persistence for batch evaluation artifacts (module-owned tables).

Baseline reports and conclusions are INSERT-only: issued numbers are never
mutated in place (TRAP-71). Corrections arrive as new conclusion versions plus
adjudication records, each carrying a SHA-256 checksum verified on read-back.
"""

from __future__ import annotations

import json
import time
from typing import Any

from news_vector_rollup.core.segment_db import SegmentStore, compute_payload_checksum
from news_vector_rollup.eval_selection.contracts import (
    BatchEvalReport,
    BatchEvalRequest,
    EvalConclusion,
    TakedownAdjudication,
)


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


class EvalEvidenceStore:
    """Persists eval batches, versioned conclusions, and adjudication records."""

    def __init__(self, store: SegmentStore) -> None:
        self.store = store
        self._init_schema()

    def _init_schema(self) -> None:
        with self.store.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS eval_batches (
                    batch_id TEXT PRIMARY KEY,
                    request_hash TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pinned_generation_id INTEGER NOT NULL,
                    watermark_start INTEGER NOT NULL,
                    watermark_final INTEGER NOT NULL,
                    current_conclusion_id TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    report_checksum TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS eval_conclusions (
                    conclusion_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_eval_conclusions_batch
                    ON eval_conclusions (batch_id, version);
                CREATE TABLE IF NOT EXISTS eval_adjudications (
                    adjudication_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    trigger_watermark INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_eval_adjudications_batch
                    ON eval_adjudications (batch_id, trigger_watermark);
                """
            )

    # ------------------------------------------------------------------ batches

    def get_batch_row(self, batch_id: str) -> dict[str, Any] | None:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_batch_rows(self) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_batches ORDER BY created_at ASC, batch_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def insert_batch(
        self,
        *,
        request: BatchEvalRequest,
        report: BatchEvalReport,
        conclusion: EvalConclusion,
    ) -> None:
        report_payload = report.to_dict()
        conclusion_payload = conclusion.to_dict()
        now = time.time()
        with self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT INTO eval_batches (
                        batch_id, request_hash, request_json, status, pinned_generation_id,
                        watermark_start, watermark_final, current_conclusion_id,
                        report_json, report_checksum, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        report.batch_id,
                        report.request_hash,
                        _canonical(request.to_dict()),
                        report.status,
                        report.pinned_generation_id,
                        report.watermark_start,
                        report.watermark_final,
                        conclusion.conclusion_id,
                        _canonical(report_payload),
                        compute_payload_checksum(report_payload),
                        report.created_at,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO eval_conclusions (
                        conclusion_id, batch_id, version, payload_json, checksum, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conclusion.conclusion_id,
                        conclusion.batch_id,
                        conclusion.version,
                        _canonical(conclusion_payload),
                        compute_payload_checksum(conclusion_payload),
                        conclusion.created_at,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    # -------------------------------------------------------------- conclusions

    def get_conclusion_row(self, conclusion_id: str) -> dict[str, Any] | None:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_conclusions WHERE conclusion_id = ?",
                (conclusion_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_conclusion_rows(self, batch_id: str) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_conclusions WHERE batch_id = ? ORDER BY version ASC",
                (batch_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ----------------------------------------------------------- adjudications

    def get_adjudication_row(self, adjudication_id: str) -> dict[str, Any] | None:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM eval_adjudications WHERE adjudication_id = ?",
                (adjudication_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_adjudication_rows(self, batch_id: str) -> list[dict[str, Any]]:
        with self.store.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM eval_adjudications
                WHERE batch_id = ?
                ORDER BY trigger_watermark ASC, created_at ASC, adjudication_id ASC
                """,
                (batch_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def persist_adjudication(
        self,
        *,
        adjudication: TakedownAdjudication,
        conclusion: EvalConclusion | None,
        new_watermark_final: int,
        new_current_conclusion_id: str,
    ) -> None:
        """Atomically store the adjudication, any new conclusion, and the batch pointer."""
        adj_payload = adjudication.to_dict()
        now = time.time()
        with self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                if conclusion is not None:
                    con_payload = conclusion.to_dict()
                    conn.execute(
                        """
                        INSERT INTO eval_conclusions (
                            conclusion_id, batch_id, version, payload_json, checksum, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            conclusion.conclusion_id,
                            conclusion.batch_id,
                            conclusion.version,
                            _canonical(con_payload),
                            compute_payload_checksum(con_payload),
                            conclusion.created_at,
                        ),
                    )
                conn.execute(
                    """
                    INSERT INTO eval_adjudications (
                        adjudication_id, batch_id, trigger_watermark, payload_json, checksum, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        adjudication.adjudication_id,
                        adjudication.batch_id,
                        adjudication.current_watermark,
                        _canonical(adj_payload),
                        compute_payload_checksum(adj_payload),
                        adjudication.created_at,
                    ),
                )
                conn.execute(
                    """
                    UPDATE eval_batches
                    SET watermark_final = ?, current_conclusion_id = ?, updated_at = ?
                    WHERE batch_id = ?
                    """,
                    (new_watermark_final, new_current_conclusion_id, now, adjudication.batch_id),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise


def verify_payload_row(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Parse a stored payload and verify its SHA-256 checksum for read-back."""
    payload = json.loads(row["payload_json"])
    return payload, compute_payload_checksum(payload) == row["checksum"]
