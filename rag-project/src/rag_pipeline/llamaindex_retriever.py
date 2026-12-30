"""LlamaIndex retrieval, embedding adapters, and hybrid Offline/Online RAG query service."""

from __future__ import annotations

import math
import os
import re
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from llama_index.core import PromptTemplate, QueryBundle
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import ResponseMode, get_response_synthesizer
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, TextNode

from .config import RAGPipelineConfig
from .embedder import EmbeddingBackend
from .model_registry import ModelRegistry, load_gemini_api_key
from .pipeline import RAGIngestionPipeline
from .ragas_evaluator import RagasEvaluator

DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"

RAG_QA_PROMPT = PromptTemplate(
    "You are an authoritative, strictly factual Retrieval-Augmented Generation assistant.\n"
    "Rules:\n"
    "1. Answer the user question using ONLY facts explicitly stated in the provided context.\n"
    "2. Copy all numbers, currency amounts, percentages, time durations, and conditions VERBATIM.\n"
    "3. Cite exact source file names and page numbers inline (e.g., [policy.pdf, p.2]).\n"
    "4. Do NOT speculate, extrapolate, or invent external details. If context is insufficient, state clearly what is missing.\n\n"
    "Context:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Grounded Answer: "
)

CORRECTIVE_QA_PROMPT = PromptTemplate(
    "Your previous draft contained unverified or unsupported details.\n"
    "Rewrite the answer using ONLY the exact facts, numbers, and conditions verified in the Context below.\n"
    "Remove any statement not directly backed by the Context and cite [file, p.X] inline.\n\n"
    "Flagged unverified claims to remove or correct:\n{flagged_claims}\n\n"
    "Verified Context:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Verified Grounded Answer: "
)

_QUERY_FILLER_RE = re.compile(
    r"^(?:can you |could you |please |tell me |explain |what is |what are |how much |how many |does |do |is |are )+",
    re.IGNORECASE,
)
_SYNONYM_EXPANSIONS = {
    "max": "maximum",
    "min": "minimum",
    "med": "medical",
    "docs": "documents",
    "doc": "document",
    "amt": "amount",
    "hospital": "hospitalization",
    "coverage": "cover covered limit benefit",
    "cost": "fee price expense",
    "fees": "fee charge",
}


def expand_query_variants(query: str) -> list[str]:
    """Produce original + focused rewritten/expanded query variants for higher recall."""
    clean = re.sub(r"\s+", " ", (query or "").strip())
    if not clean:
        return []
    variants = [clean]
    stripped = _QUERY_FILLER_RE.sub("", clean).strip(" ?!.")
    tokens = stripped.lower().split()
    expanded_tokens: list[str] = []
    for tok in tokens:
        expanded_tokens.append(tok)
        clean_tok = re.sub(r"[^a-z0-9]", "", tok)
        if clean_tok in _SYNONYM_EXPANSIONS:
            expanded_tokens.append(_SYNONYM_EXPANSIONS[clean_tok])
    rewritten = " ".join(dict.fromkeys(expanded_tokens)).strip()
    if rewritten and rewritten.lower() != clean.lower():
        variants.append(rewritten)
    return variants


class CrossEncoderReranker:
    """Two-stage local cross-encoder reranker backed by FastEmbed TextCrossEncoder."""

    def __init__(
        self,
        model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
        cache_dir: str | None = None,
        rerank_fn: Callable[[str, list[str]], list[float]] | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH") or "/tmp/fastembed_cache"
        self._rerank_fn = rerank_fn
        self._encoder: Any = None
        self._load_attempted = False
        self._lock = threading.Lock()

    def _has_local_cache(self) -> bool:
        cache_path = Path(self._cache_dir)
        if not cache_path.is_dir():
            return False
        slug = self._model_name.split("/")[-1].lower()
        return any(slug in p.name.lower() for p in cache_path.iterdir() if p.is_dir())

    def _get_encoder(self) -> Any:
        if self._encoder is not None or self._load_attempted:
            return self._encoder
        with self._lock:
            if self._encoder is not None or self._load_attempted:
                return self._encoder
            self._load_attempted = True
            if not self._has_local_cache():
                return None
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._encoder = TextCrossEncoder(
                    model_name=self._model_name,
                    cache_dir=self._cache_dir,
                )
            except Exception:  # noqa: BLE001
                self._encoder = None
        return self._encoder

    def score_pairs(self, query: str, docs: list[str]) -> list[float] | None:
        if not docs:
            return []
        if self._rerank_fn is not None:
            raw_scores = list(self._rerank_fn(query, docs))
            return [round(1.0 / (1.0 + math.exp(-float(s) * 0.45)), 4) for s in raw_scores]

        encoder = self._get_encoder()
        if encoder is None:
            return None
        try:
            logits = list(encoder.rerank(query, docs))
            return [round(1.0 / (1.0 + math.exp(-float(s) * 0.45)), 4) for s in logits]
        except Exception:  # noqa: BLE001
            return None


def _slugify_model(model_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id.strip().lower()).strip("_")
    return cleaned or "default"


def resolve_store_dir(base_store_dir: Path, embedding_model: str) -> Path:
    """Isolate vector stores by embedding model dimension/namespace while preserving default path."""
    normalized = (embedding_model or DEFAULT_FASTEMBED_MODEL).strip()
    if normalized == DEFAULT_FASTEMBED_MODEL:
        return base_store_dir
    return base_store_dir / "collections" / _slugify_model(normalized)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr if norm == 0.0 else (arr / norm)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return arr / norms


class LlamaIndexEmbeddingAdapter:
    """Bridges any LlamaIndex BaseEmbedding to RAGIngestionPipeline's EmbeddingBackend protocol."""

    def __init__(self, llama_embed_model: BaseEmbedding, normalize: bool = True) -> None:
        self._embed_model = llama_embed_model
        self._normalize = normalize

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors: list[list[float]] = []
        for idx in range(0, len(texts), max(1, batch_size)):
            batch = texts[idx : idx + max(1, batch_size)]
            vectors.extend(self._embed_model.get_text_embedding_batch(batch))
        arr = np.asarray(vectors, dtype=np.float32)
        return _l2_normalize(arr) if self._normalize else arr

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.asarray(self._embed_model.get_query_embedding(query), dtype=np.float32)
        return _l2_normalize(vec) if self._normalize else vec


class LocalFaissLlamaRetriever(BaseRetriever):
    """Two-stage hybrid LlamaIndex BaseRetriever (FAISS + FTS5 BM25 + Cross-Encoder + Parent Context)."""

    def __init__(
        self,
        pipeline: RAGIngestionPipeline,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        super().__init__()
        self._pipeline = pipeline
        self._top_k = max(1, int(top_k))
        self._filters = filters or None
        self._reranker = reranker
        self.last_nodes: list[NodeWithScore] = []

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        cfg = self._pipeline.config
        variants = expand_query_variants(query_bundle.query_str) or [query_bundle.query_str]
        candidate_k = max(self._top_k * 4, 15)

        merged_by_id: dict[str, Any] = {}
        for v_idx, q_variant in enumerate(variants):
            hits = self._pipeline.search(
                q_variant,
                top_k=candidate_k,
                filters=self._filters,
                hybrid=cfg.enable_hybrid_search,
                candidate_k=candidate_k,
            )
            penalty = 1.0 if v_idx == 0 else 0.94
            for h in hits:
                adj_score = round(float(h.score) * penalty, 4)
                existing = merged_by_id.get(h.chunk_id)
                if existing is None or adj_score > existing[0]:
                    merged_by_id[h.chunk_id] = (adj_score, h)

        candidates = [item[1] for item in sorted(merged_by_id.values(), key=lambda x: x[0], reverse=True)][:candidate_k]

        if candidates and cfg.enable_reranker and self._reranker is not None:
            ce_scores = self._reranker.score_pairs(
                query_bundle.query_str,
                [c.text for c in candidates],
            )
            if ce_scores is not None and len(ce_scores) == len(candidates):
                min_ce = min(ce_scores)
                max_ce = max(ce_scores)
                span_ce = max(1e-6, max_ce - min_ce)
                # Guard: if English MS-MARCO gives near-zero logits to all candidates (e.g. Urdu/formulas),
                # avoid letting it overrule dense semantic ranking.
                ce_weight = 0.0 if max_ce < 0.15 else 0.35
                reranked: list[tuple[float, Any]] = []
                for hit, ce_prob in zip(candidates, ce_scores):
                    ce_norm = (ce_prob - min_ce) / span_ce if max_ce > min_ce else ce_prob
                    base_score = float(hit.score)
                    rank_key = (1.0 - ce_weight) * base_score + ce_weight * ce_norm
                    calibrated_score = round(
                        min(0.99, max(base_score, (1.0 - ce_weight * 0.5) * base_score + (ce_weight * 0.5) * ce_norm)),
                        4,
                    )
                    meta = dict(hit.metadata or {})
                    meta["rerank_score"] = ce_prob
                    meta["rerank_norm"] = round(ce_norm, 4)
                    hit_copy = replace(hit, score=calibrated_score, metadata=meta)
                    reranked.append((rank_key, hit_copy))
                reranked.sort(key=lambda pair: pair[0], reverse=True)
                candidates = [pair[1] for pair in reranked]

        # Score threshold filtering (always keep at least top hit if weakly relevant > 0.05)
        min_score = float(getattr(cfg, "min_relevance_score", 0.22))
        if candidates:
            filtered = [c for c in candidates if float(c.score) >= min_score]
            if not filtered and float(candidates[0].score) >= 0.05:
                filtered = [candidates[0]]
            candidates = filtered[: self._top_k]

        nodes: list[NodeWithScore] = []
        use_parent = bool(getattr(cfg, "enable_parent_context", True))
        for rank_i, res in enumerate(candidates):
            res_meta = dict(res.metadata or {})
            page_nums = list(res.page_numbers or (1,))
            chunk_idx = int(res_meta.get("chunk_index", 0) or 0)
            parent_text = res.text
            if use_parent and (rank_i < 2 or len(res.text) < 420):
                stitched = self._pipeline.vector_store.get_parent_context(
                    res.document_id,
                    chunk_idx,
                    window=1,
                    max_chars=780,
                )
                if stitched:
                    parent_text = stitched

            metadata = {
                **res_meta,
                "chunk_id": res.chunk_id,
                "document_id": res.document_id,
                "file_name": res_meta.get("file_name", ""),
                "file_type": res_meta.get("file_type", ""),
                "page_numbers": page_nums,
                "page_number": int(page_nums[0]) if page_nums else 1,
                "chunk_index": chunk_idx,
                "source": res_meta.get("source", "upload"),
                "created_date": res_meta.get("created_date", ""),
                "token_count": int(res_meta.get("token_count", 0) or 0),
                "char_count": int(res_meta.get("char_count", len(res.text)) or 0),
                "child_text": res.text,
                "parent_context": parent_text,
            }
            node = TextNode(
                id_=res.chunk_id,
                text=parent_text,
                metadata=metadata,
            )
            nodes.append(NodeWithScore(node=node, score=float(res.score)))
        self.last_nodes = nodes
        return nodes


def build_llamaindex_embedding(
    mode: str,
    embedding_model: str,
    *,
    registry: ModelRegistry,
    cache_dir: str | None = None,
) -> BaseEmbedding:
    """Instantiate a LlamaIndex BaseEmbedding for Offline (FastEmbed/Ollama) or Online (Gemini)."""
    resolved_mode = (mode or "offline").strip().lower()
    model_name = (embedding_model or "").strip()

    if resolved_mode == "online":
        from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

        api_key = load_gemini_api_key(config_dir=registry.config_dir)
        if not api_key:
            raise RuntimeError(
                "Gemini API key not found. Add your key to config/api-key.txt or set GEMINI_API_KEY."
            )
        target = model_name or "gemini-embedding-001"
        return GoogleGenAIEmbedding(model_name=target, api_key=api_key)

    target = model_name or DEFAULT_FASTEMBED_MODEL
    snapshot = registry.discover()
    ollama_ids = {
        m["id"]
        for m in snapshot.get("models", {}).get("all", [])
        if m.get("provider") == "ollama"
    }
    if target in ollama_ids or (":" in target and "/" not in target):
        from llama_index.embeddings.ollama import OllamaEmbedding

        return OllamaEmbedding(
            model_name=target,
            base_url=registry.ollama_base_url,
        )

    from llama_index.embeddings.fastembed import FastEmbedEmbedding

    resolved_cache = cache_dir or os.environ.get("FASTEMBED_CACHE_PATH") or "/tmp/fastembed_cache"
    return FastEmbedEmbedding(model_name=target, cache_dir=resolved_cache)


def build_llamaindex_llm(
    mode: str,
    llm_model: str,
    *,
    registry: ModelRegistry,
    temperature: float = 0.1,
) -> BaseLLM:
    """Instantiate a LlamaIndex BaseLLM for Offline (Ollama) or Online (Gemini)."""
    resolved_mode = (mode or "offline").strip().lower()
    model_name = (llm_model or "").strip()
    if not model_name:
        raise ValueError("No LLM model specified for answer synthesis.")

    if resolved_mode == "online":
        from llama_index.llms.google_genai import GoogleGenAI

        api_key = load_gemini_api_key(config_dir=registry.config_dir)
        if not api_key:
            raise RuntimeError(
                "Gemini API key not found. Add your key to config/api-key.txt or set GEMINI_API_KEY."
            )
        return GoogleGenAI(model=model_name, api_key=api_key, temperature=temperature)

    from llama_index.llms.ollama import Ollama

    return Ollama(
        model=model_name,
        base_url=registry.ollama_base_url,
        temperature=temperature,
        context_window=3072,
        request_timeout=240.0,
        keep_alive="15m",
        additional_kwargs={"num_predict": 220, "num_ctx": 3072},
    )


def _node_to_result_dict(node_with_score: NodeWithScore) -> dict[str, Any]:
    meta = dict(node_with_score.node.metadata or {})
    full_text = node_with_score.node.get_content() if hasattr(node_with_score.node, "get_content") else ""
    child_text = str(meta.get("child_text") or full_text)
    page_numbers = meta.get("page_numbers") or [int(meta.get("page_number", 1) or 1)]
    return {
        "chunk_id": meta.get("chunk_id") or node_with_score.node.node_id,
        "document_id": meta.get("document_id", ""),
        "score": round(float(node_with_score.score or 0.0), 4),
        "text": child_text,
        "parent_context": str(meta.get("parent_context") or full_text),
        "page_numbers": list(page_numbers),
        "metadata": meta,
        "file_name": meta.get("file_name", ""),
        "file_type": meta.get("file_type", ""),
        "page_number": int(page_numbers[0]) if page_numbers else 1,
        "chunk_index": int(meta.get("chunk_index", 0) or 0),
        "source": meta.get("source", "upload"),
        "created_date": meta.get("created_date", ""),
        "token_count": int(meta.get("token_count", 0) or 0),
        "char_count": int(meta.get("char_count", len(child_text)) or 0),
    }


class LlamaIndexRAGService:
    """Manages per-model FAISS vector namespaces and LlamaIndex retrieval + RAG generation."""

    def __init__(
        self,
        *,
        base_config: RAGPipelineConfig,
        registry: ModelRegistry,
        default_embedding_backend: EmbeddingBackend | None = None,
        embedding_factory: Callable[[str, str], BaseEmbedding] | None = None,
        llm_factory: Callable[[str, str], BaseLLM] | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.base_config = base_config
        self.registry = registry
        self._default_embedding_backend = default_embedding_backend
        self._embedding_factory = embedding_factory or (
            lambda mode, model_id: build_llamaindex_embedding(mode, model_id, registry=self.registry)
        )
        self._llm_factory = llm_factory or (
            lambda mode, model_id: build_llamaindex_llm(mode, model_id, registry=self.registry)
        )
        self._reranker = reranker or CrossEncoderReranker(model_name=base_config.reranker_model)
        self._pipelines: dict[tuple[str, str], RAGIngestionPipeline] = {}
        self._lock = threading.RLock()
        self._evaluator = RagasEvaluator()

    def resolve_embedding_model(self, mode: str, embedding_model: str | None = None) -> str:
        resolved_mode = (mode or "offline").strip().lower()
        if embedding_model and embedding_model.strip():
            return embedding_model.strip()
        if resolved_mode == "online":
            snapshot = self.registry.discover()
            return snapshot["defaults"]["online"]["embedding_model"]
        return self.base_config.embedding_model or DEFAULT_FASTEMBED_MODEL

    def get_pipeline(
        self,
        *,
        mode: str = "offline",
        embedding_model: str | None = None,
    ) -> tuple[RAGIngestionPipeline, str, str]:
        resolved_mode = (mode or "offline").strip().lower()
        if resolved_mode not in ("offline", "online"):
            resolved_mode = "offline"
        resolved_model = self.resolve_embedding_model(resolved_mode, embedding_model)

        cache_key = (
            "default" if (self._default_embedding_backend is not None and resolved_model == self.base_config.embedding_model) else resolved_mode,
            resolved_model,
        )
        with self._lock:
            existing = self._pipelines.get(cache_key)
            if existing is not None:
                return existing, resolved_mode, resolved_model

            store_dir = resolve_store_dir(self.base_config.vector_store_dir, resolved_model)
            pipeline_cfg = replace(
                self.base_config,
                embedding_model=resolved_model,
                vector_store_dir=store_dir,
            )

            if self._default_embedding_backend is not None and resolved_model == self.base_config.embedding_model:
                backend: EmbeddingBackend = self._default_embedding_backend
            else:
                llama_emb = self._embedding_factory(resolved_mode, resolved_model)
                backend = LlamaIndexEmbeddingAdapter(llama_emb, normalize=pipeline_cfg.normalize_embeddings)

            pipeline = RAGIngestionPipeline(config=pipeline_cfg, embedding_backend=backend)
            self._pipelines[cache_key] = pipeline
            return pipeline, resolved_mode, resolved_model

    def ingest(
        self,
        payload: dict[str, Any],
        *,
        mode: str = "offline",
        embedding_model: str | None = None,
    ) -> dict[str, Any]:
        pipeline, resolved_mode, resolved_model = self.get_pipeline(
            mode=mode,
            embedding_model=embedding_model,
        )
        summary = pipeline.ingest_document(payload)
        return {
            "summary": summary.to_dict(),
            "stats": pipeline.get_stats(),
            "mode": resolved_mode,
            "embedding_model": resolved_model,
        }

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "offline",
        embedding_model: str | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[NodeWithScore]:
        pipeline, _, _ = self.get_pipeline(mode=mode, embedding_model=embedding_model)
        retriever = LocalFaissLlamaRetriever(
            pipeline,
            top_k=top_k,
            filters=filters,
            reranker=self._reranker,
        )
        return retriever.retrieve(QueryBundle(query))

    def query(
        self,
        query: str,
        *,
        mode: str = "offline",
        embedding_model: str | None = None,
        llm_model: str | None = None,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        generate_answer: bool = True,
    ) -> dict[str, Any]:
        pipeline, resolved_mode, resolved_emb = self.get_pipeline(
            mode=mode,
            embedding_model=embedding_model,
        )
        retriever = LocalFaissLlamaRetriever(
            pipeline,
            top_k=top_k,
            filters=filters,
            reranker=self._reranker,
        )

        answer: str | None = None
        answer_error: str | None = None
        llm_used: str | None = None
        llm_instance: BaseLLM | None = None
        nodes: list[NodeWithScore]

        target_llm = (llm_model or "").strip()
        if generate_answer and not target_llm:
            snapshot = self.registry.discover()
            target_llm = snapshot["defaults"].get(resolved_mode, {}).get("llm_model", "")

        if generate_answer and target_llm:
            try:
                llm_instance = self._llm_factory(resolved_mode, target_llm)
                synthesizer = get_response_synthesizer(
                    llm=llm_instance,
                    response_mode=ResponseMode.COMPACT,
                    text_qa_template=RAG_QA_PROMPT,
                )
                query_engine = RetrieverQueryEngine(
                    retriever=retriever,
                    response_synthesizer=synthesizer,
                )
                response = query_engine.query(query)
                nodes = list(response.source_nodes or retriever.last_nodes)
                if nodes:
                    answer = str(response).strip()
                else:
                    answer = "No relevant indexed chunks found for this query in the selected vector store."
                llm_used = target_llm
            except Exception as exc:  # noqa: BLE001
                answer_error = str(exc)
                nodes = retriever.last_nodes or retriever.retrieve(QueryBundle(query))
        else:
            nodes = retriever.retrieve(QueryBundle(query))

        results = [_node_to_result_dict(node) for node in nodes]
        ragas_report = self._evaluator.evaluate(
            query=query,
            contexts=results,
            answer=answer,
            embedder=pipeline._embedder,  # noqa: SLF001
            mode=resolved_mode,
        )

        guardrail_applied = False
        if (
            pipeline.config.enable_faithfulness_guardrail
            and llm_instance is not None
            and answer
            and results
            and not answer_error
            and (
                ragas_report.faithfulness is not None
                and ragas_report.faithfulness < 0.65
                and ragas_report.grounded_claims < ragas_report.total_claims
            )
        ):
            flagged = [
                f"- {c['statement']}"
                for c in ragas_report.claims
                if not c.get("supported")
            ]
            if flagged:
                try:
                    context_str = "\n\n".join(
                        f"[{r.get('file_name', 'doc')}, p.{r.get('page_number', 1)}]\n"
                        f"{r.get('parent_context') or r.get('text', '')}"
                        for r in results
                    )
                    prompt_text = CORRECTIVE_QA_PROMPT.format(
                        flagged_claims="\n".join(flagged),
                        context_str=context_str,
                        query_str=query,
                    )
                    retry_raw = str(llm_instance.complete(prompt_text)).strip()
                    if retry_raw:
                        retry_report = self._evaluator.evaluate(
                            query=query,
                            contexts=results,
                            answer=retry_raw,
                            embedder=pipeline._embedder,  # noqa: SLF001
                            mode=resolved_mode,
                        )
                        if retry_report.overall_accuracy > ragas_report.overall_accuracy:
                            answer = retry_raw
                            ragas_report = retry_report
                            guardrail_applied = True
                except Exception:  # noqa: BLE001
                    pass

        return {
            "framework": "llamaindex",
            "mode": resolved_mode,
            "embedding_model": resolved_emb,
            "llm_model": llm_used or (target_llm or None),
            "answer": answer,
            "answer_error": answer_error,
            "guardrail_applied": guardrail_applied,
            "ragas": ragas_report.to_dict(),
            "results": results,
            "count": len(results),
            "stats": pipeline.get_stats(),
        }

    def list_documents(self, *, mode: str = "offline", embedding_model: str | None = None) -> list[dict[str, Any]]:
        pipeline, _, _ = self.get_pipeline(mode=mode, embedding_model=embedding_model)
        return pipeline.vector_store.list_documents()

    def delete_document(
        self,
        document_id: str,
        *,
        mode: str = "offline",
        embedding_model: str | None = None,
    ) -> dict[str, Any]:
        pipeline, _, resolved_emb = self.get_pipeline(mode=mode, embedding_model=embedding_model)
        deleted = pipeline.delete_document(document_id)
        return {
            "deleted_chunks": deleted,
            "embedding_model": resolved_emb,
            "stats": pipeline.get_stats(),
        }

    def get_stats(self, *, mode: str = "offline", embedding_model: str | None = None) -> dict[str, Any]:
        pipeline, _, _ = self.get_pipeline(mode=mode, embedding_model=embedding_model)
        return pipeline.get_stats()

    def close(self) -> None:
        with self._lock:
            for pipeline in self._pipelines.values():
                try:
                    pipeline.close()
                except Exception:  # noqa: BLE001
                    pass
            self._pipelines.clear()
