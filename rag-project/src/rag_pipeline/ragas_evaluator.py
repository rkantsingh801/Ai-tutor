"""RAGAS-aligned evaluation matrix for retrieval quality, faithfulness, and answer accuracy."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "in", "into", "is", "it", "its", "many", "may", "might", "much", "must",
    "of", "on", "or", "our", "should", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your",
}

MISSING_INFO_PATTERNS = (
    "does not contain",
    "not contain enough information",
    "no relevant indexed chunks",
    "not mentioned in the context",
    "cannot answer",
    "insufficient context",
    "missing from the provided context",
    "not provided in the context",
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _stem_token(token: str) -> str:
    if len(token) <= 4 or token.isdigit():
        return token
    for suffix in ("ation", "ment", "ness", "ing", "age", "ed", "ly", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


def _tokenize_content(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+(?:\.[a-zA-Z0-9]+)?", (text or "").lower())
    return {_stem_token(t) for t in tokens if len(t) > 1 and t not in STOPWORDS}


def _extract_numbers(text: str) -> set[str]:
    raw_nums = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", text or "")
    return {n.replace(",", "") for n in raw_nums}


def _split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\[[^\]]+\]", " ", text or "")
    parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    return [p.strip() for p in parts if len(re.sub(r"[^a-zA-Z0-9]", "", p)) >= 4]


def _rescale_cosine(cos_val: float) -> float:
    """Map typical embedding cosine range (~0.15..0.88) into clean [0.0..1.0] accuracy scale."""
    return _clamp01((float(cos_val) - 0.15) / 0.72)


@dataclass(frozen=True, slots=True)
class ClaimVerification:
    """Factual grounding check for a single statement in the generated answer."""

    statement: str
    supported: bool
    confidence: float
    source_file: str = ""
    page_number: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RagasEvaluationReport:
    """Complete RAGAS evaluation matrix for a single query-context-answer turn."""

    faithfulness: float | None
    answer_relevance: float | None
    context_precision: float
    context_relevance: float
    overall_accuracy: float
    accuracy_pct: float
    grade: str
    grounded_claims: int
    total_claims: int
    claims: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "offline"
    has_answer: bool = True
    eval_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RagasEvaluator:
    """Computes Faithfulness, Answer Relevance, Context Precision, and Context Relevance."""

    def _safe_embed(
        self,
        embedder: Any,
        texts: list[str],
    ) -> np.ndarray | None:
        if embedder is None or not texts:
            return None
        try:
            if hasattr(embedder, "embed_query") and len(texts) == 1:
                vec = np.asarray(embedder.embed_query(texts[0]), dtype=np.float32)
                if vec.ndim == 1 and vec.size > 0:
                    norm = float(np.linalg.norm(vec))
                    return (vec / (norm or 1.0)).reshape(1, -1)
            if hasattr(embedder, "_backend") and hasattr(embedder._backend, "embed_documents"):
                arr = np.asarray(embedder._backend.embed_documents(texts), dtype=np.float32)
            elif hasattr(embedder, "embed_documents"):
                arr = np.asarray(embedder.embed_documents(texts), dtype=np.float32)
            else:
                return None
            if arr.ndim != 2 or arr.shape[0] != len(texts) or arr.shape[1] == 0:
                return None
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms = np.where(norms == 0.0, 1.0, norms)
            return arr / norms
        except Exception:  # noqa: BLE001
            return None

    def evaluate(
        self,
        *,
        query: str,
        contexts: list[dict[str, Any]],
        answer: str | None = None,
        embedder: Any = None,
        mode: str = "offline",
    ) -> RagasEvaluationReport:
        """Compute full RAGAS evaluation matrix for retrieved chunks and optional answer."""
        t0 = time.perf_counter()
        query_clean = (query or "").strip()
        q_tokens = _tokenize_content(query_clean)

        if not contexts:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            has_ans = bool(answer and answer.strip())
            return RagasEvaluationReport(
                faithfulness=0.0 if has_ans else None,
                answer_relevance=0.0 if has_ans else None,
                context_precision=0.0,
                context_relevance=0.0,
                overall_accuracy=0.0,
                accuracy_pct=0.0,
                grade="No Context",
                grounded_claims=0,
                total_claims=1 if has_ans else 0,
                claims=[],
                mode=mode,
                has_answer=has_ans,
                eval_ms=elapsed,
            )

        # 1. Context Precision@K: weighted rank relevance combining similarity score + query coverage
        precision_num = 0.0
        precision_den = 0.0
        context_sentences: list[tuple[str, str, int | None]] = []

        for rank, ctx in enumerate(contexts, start=1):
            rank_weight = 1.0 / rank
            precision_den += rank_weight
            ctx_text = str(ctx.get("text") or "")
            dense_meta_score = float(ctx.get("metadata", {}).get("dense_score") or 0.0)
            raw_score = max(float(ctx.get("score") or 0.0), dense_meta_score)
            c_tokens = _tokenize_content(ctx_text)
            lex_overlap = (
                len(q_tokens & c_tokens) / max(1, len(q_tokens))
                if q_tokens
                else 0.5
            )
            sim_norm = _rescale_cosine(raw_score) if raw_score > 0.0 else lex_overlap
            rank_rel = _clamp01(0.65 * sim_norm + 0.35 * lex_overlap)
            precision_num += rank_weight * rank_rel

            fname = str(ctx.get("file_name") or ctx.get("metadata", {}).get("file_name") or "")
            pnum_raw = ctx.get("page_number") or (ctx.get("page_numbers") or [1])[0]
            try:
                pnum: int | None = int(pnum_raw)
            except (TypeError, ValueError):
                pnum = None

            for sent in _split_sentences(ctx_text):
                context_sentences.append((sent, fname, pnum))

        context_precision = _clamp01(precision_num / max(1e-6, precision_den))

        # 2. Context Relevance: density of query-pertinent sentences within retrieved contexts
        if not context_sentences:
            context_sentences = [
                (str(c.get("text") or ""), str(c.get("file_name") or ""), None)
                for c in contexts
                if str(c.get("text") or "").strip()
            ]

        sent_texts = [item[0] for item in context_sentences]
        sent_vecs = self._safe_embed(embedder, [query_clean, *sent_texts]) if sent_texts else None

        if sent_vecs is not None and sent_vecs.shape[0] == len(sent_texts) + 1:
            q_vec = sent_vecs[0]
            ctx_sent_vecs = sent_vecs[1:]
            sent_sims = ctx_sent_vecs @ q_vec
            relevant_scores = [
                max(
                    _rescale_cosine(float(sent_sims[idx])),
                    (len(q_tokens & _tokenize_content(sent_texts[idx])) / max(1, len(q_tokens)))
                    if q_tokens
                    else 0.0,
                )
                for idx in range(len(sent_texts))
            ]
        else:
            relevant_scores = [
                _clamp01((len(q_tokens & _tokenize_content(s)) / max(1, len(q_tokens))) * 1.4)
                if q_tokens
                else 0.5
                for s in sent_texts
            ]

        if relevant_scores:
            top_rel = max(relevant_scores)
            mean_rel = sum(relevant_scores) / len(relevant_scores)
            context_relevance = _clamp01(0.55 * top_rel + 0.45 * mean_rel)
        else:
            context_relevance = context_precision

        # Retrieval-only path when LLM answer synthesis is disabled/unavailable
        answer_clean = (answer or "").strip()
        if not answer_clean:
            retrieval_acc = _clamp01(0.6 * context_precision + 0.4 * context_relevance)
            pct = round(retrieval_acc * 100.0, 1)
            grade = (
                "High Retrieval Accuracy"
                if pct >= 80.0
                else ("Moderate Retrieval" if pct >= 55.0 else "Low Retrieval Match")
            )
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return RagasEvaluationReport(
                faithfulness=None,
                answer_relevance=None,
                context_precision=round(context_precision, 4),
                context_relevance=round(context_relevance, 4),
                overall_accuracy=round(retrieval_acc, 4),
                accuracy_pct=pct,
                grade=grade,
                grounded_claims=0,
                total_claims=0,
                claims=[],
                mode=mode,
                has_answer=False,
                eval_ms=elapsed,
            )

        # 3. Answer Faithfulness: per-statement verification against retrieved context
        parent_texts = [str(c.get("parent_context") or "") for c in contexts if c.get("parent_context")]
        combined_context_text = " ".join([*sent_texts, *parent_texts])
        combined_context_tokens = _tokenize_content(combined_context_text)
        combined_context_nums = _extract_numbers(combined_context_text)
        is_explicit_abstention = any(pat in answer_clean.lower() for pat in MISSING_INFO_PATTERNS)

        claims_raw = _split_sentences(answer_clean)
        if not claims_raw:
            claims_raw = [answer_clean]

        claim_vecs = self._safe_embed(embedder, claims_raw)
        verifications: list[ClaimVerification] = []
        claim_scores: list[float] = []

        for idx, stmt in enumerate(claims_raw):
            s_tokens = _tokenize_content(stmt)
            s_nums = _extract_numbers(stmt)
            num_penalty = 1.0
            if s_nums:
                unseen_nums = [
                    n for n in s_nums
                    if n not in combined_context_nums and n not in {str(c.get("page_number", "")) for c in contexts}
                ]
                if unseen_nums:
                    num_penalty = max(0.2, 1.0 - (len(unseen_nums) / len(s_nums)) * 0.75)

            lex_support = (
                len(s_tokens & combined_context_tokens) / max(1, len(s_tokens))
                if s_tokens
                else 1.0
            )

            best_src_file = ""
            best_src_page: int | None = None
            sem_support = lex_support

            if (
                claim_vecs is not None
                and sent_vecs is not None
                and sent_vecs.shape[0] > 1
            ):
                ctx_matrix = sent_vecs[1:]
                sims = ctx_matrix @ claim_vecs[idx]
                best_i = int(np.argmax(sims))
                sem_support = _rescale_cosine(float(sims[best_i]))
                _, best_src_file, best_src_page = context_sentences[best_i]
            elif contexts:
                best_ctx = max(
                    contexts,
                    key=lambda c: len(s_tokens & _tokenize_content(str(c.get("text") or ""))),
                )
                best_src_file = str(best_ctx.get("file_name") or "")
                try:
                    best_src_page = int(best_ctx.get("page_number") or 1)
                except (TypeError, ValueError):
                    best_src_page = None

            if is_explicit_abstention and len(claims_raw) == 1:
                support_conf = 0.95
            else:
                support_conf = _clamp01((0.55 * max(sem_support, lex_support) + 0.45 * lex_support) * num_penalty)

            supported = support_conf >= 0.48 and num_penalty >= 0.65
            claim_scores.append(support_conf)
            verifications.append(
                ClaimVerification(
                    statement=stmt,
                    supported=supported,
                    confidence=round(support_conf, 3),
                    source_file=best_src_file,
                    page_number=best_src_page,
                )
            )

        faithfulness = _clamp01(sum(claim_scores) / max(1, len(claim_scores)))
        grounded_count = sum(1 for v in verifications if v.supported)

        # 4. Answer Relevance: how directly the answer resolves the user's question
        a_tokens = _tokenize_content(answer_clean)
        qa_lex = (len(q_tokens & a_tokens) / max(1, len(q_tokens))) if q_tokens else 0.7
        qa_vec = self._safe_embed(embedder, [query_clean, answer_clean])
        if qa_vec is not None and qa_vec.shape[0] == 2:
            qa_sem = _rescale_cosine(float(qa_vec[1] @ qa_vec[0]))
            answer_relevance = _clamp01(0.68 * qa_sem + 0.32 * qa_lex)
        else:
            answer_relevance = _clamp01(0.35 + 0.65 * qa_lex)

        if is_explicit_abstention:
            answer_relevance = min(answer_relevance, 0.35)

        # 5. Overall Composite RAGAS Answer Accuracy
        overall = _clamp01(
            0.38 * faithfulness
            + 0.28 * answer_relevance
            + 0.20 * context_precision
            + 0.14 * context_relevance
        )
        accuracy_pct = round(overall * 100.0, 1)
        if accuracy_pct >= 82.0:
            grade = "High Accuracy"
        elif accuracy_pct >= 62.0:
            grade = "Moderate Accuracy"
        else:
            grade = "Low Accuracy"

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return RagasEvaluationReport(
            faithfulness=round(faithfulness, 4),
            answer_relevance=round(answer_relevance, 4),
            context_precision=round(context_precision, 4),
            context_relevance=round(context_relevance, 4),
            overall_accuracy=round(overall, 4),
            accuracy_pct=accuracy_pct,
            grade=grade,
            grounded_claims=grounded_count,
            total_claims=len(verifications),
            claims=[v.to_dict() for v in verifications],
            mode=mode,
            has_answer=True,
            eval_ms=elapsed,
        )
