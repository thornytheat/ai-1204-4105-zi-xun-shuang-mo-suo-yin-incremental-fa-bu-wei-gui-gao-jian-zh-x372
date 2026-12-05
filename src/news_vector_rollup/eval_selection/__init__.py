"""Public facade for batch evaluation, selection conclusions, and takedown adjudication."""

from news_vector_rollup.eval_selection.contracts import (
    BatchEvalReport,
    BatchEvalRequest,
    CandidateScorecard,
    CandidateSpec,
    EvalBatchConflictError,
    EvalBatchNotFoundError,
    EvalConclusion,
    EvalSample,
    QueryEvidence,
    SelectionRule,
    TakedownAdjudication,
)
from news_vector_rollup.eval_selection.service import EvalSelectionService

__all__ = [
    "BatchEvalReport",
    "BatchEvalRequest",
    "CandidateScorecard",
    "CandidateSpec",
    "EvalBatchConflictError",
    "EvalBatchNotFoundError",
    "EvalConclusion",
    "EvalSample",
    "EvalSelectionService",
    "QueryEvidence",
    "SelectionRule",
    "TakedownAdjudication",
]
