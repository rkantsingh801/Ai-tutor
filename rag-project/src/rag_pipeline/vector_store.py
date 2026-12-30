"""Stage D: Persistent local vector database combining FAISS and SQLite."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.rag_pipeline.exceptions import VectorStoreError
from src.rag_pipeline.models import CleanedDocument, ExtractedDocument, SearchResult, TextChunk


class LocalVectorStore:
    """Thread-safe persistent FAISS + SQLite vector store for RAG chunks."""

    def __init__(self, store_dir: Path) -> None:
        self._store_dir = Path(store_dir).resolve()
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self._store_dir / "faiss.index"
        self._db_path = self._store_dir / "metadata.db"
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

        self._index: faiss.IndexIDMap2 | None = None
        self._dimension: int | None = None
        self._load_or_sync_index()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    total_pages INTEGER NOT NULL,
                    created_date TEXT NOT NULL,
                    source TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    ingested_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    vector_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chunk_id TEXT NOT NULL UNIQUE,
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    page_numbers_json TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    word_count INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(document_id)"
            )
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    document_id UNINDEXED,
                    text
                )
                """
            )
            fts_count = self._conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            chunk_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if chunk_count > 0 and fts_count == 0:
                self._conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, document_id, text)
                    SELECT chunk_id, document_id, text FROM chunks
                    """
                )

    def _load_or_sync_index(self) -> None:
        if self._index_path.exists():
            loaded = faiss.read_index(str(self._index_path))
            if not isinstance(loaded, faiss.IndexIDMap2):
                loaded = faiss.IndexIDMap2(loaded)
            self._index = loaded
            self._dimension = int(loaded.d)

    def _ensure_index(self, dimension: int) -> faiss.IndexIDMap2:
        if self._index is None:
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
            self._dimension = dimension
            return self._index
        if self._dimension != dimension:
            raise VectorStoreError(
                f"Embedding dimension mismatch: store expects {self._dimension}, got {dimension}."
            )
        return self._index

    def _persist_index(self) -> None:
        if self._index is None:
            if self._index_path.exists():
                self._index_path.unlink()
            return
        tmp_path = self._store_dir / f"faiss.index.tmp.{os.getpid()}"
        faiss.write_index(self._index, str(tmp_path))
        os.replace(tmp_path, self._index_path)

    def _remove_document_vectors(self, document_id: str) -> int:
        rows = self._conn.execute(
            "SELECT vector_id FROM chunks WHERE document_id = ?",
            (document_id,),
        ).fetchall()
        if not rows:
            self._conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
            return 0

        vector_ids = np.array([int(row["vector_id"]) for row in rows], dtype=np.int64)
        if self._index is not None and vector_ids.size > 0:
            selector = faiss.IDSelectorArray(vector_ids)
            self._index.remove_ids(selector)

        self._conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (document_id,))
        self._conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        self._conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return int(vector_ids.size)

    def upsert_document(
        self,
        document: CleanedDocument | ExtractedDocument,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
    ) -> int:
        """Atomically replace any prior vectors for document_id and store new chunks."""
        if len(chunks) == 0:
            with self._lock:
                with self._conn:
                    self._remove_document_vectors(document.document_id)
                self._persist_index()
            return 0

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise VectorStoreError(
                f"Expected ({len(chunks)}, dim) embeddings, got {vectors.shape}."
            )

        dim = int(vectors.shape[1])
        ingested_at = datetime.now(timezone.utc).isoformat()

        with self._lock:
            index = self._ensure_index(dim)
            with self._conn:
                self._remove_document_vectors(document.document_id)
                self._conn.execute(
                    """
                    INSERT INTO documents (
                        document_id, file_name, file_type, total_pages,
                        created_date, source, metadata_json, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document.document_id,
                        document.file_name,
                        document.file_type,
                        document.metadata.total_pages,
                        document.metadata.created_date,
                        document.metadata.source,
                        json.dumps(document.metadata.to_dict(), ensure_ascii=False),
                        ingested_at,
                    ),
                )

                assigned_ids: list[int] = []
                for chunk in chunks:
                    cursor = self._conn.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, document_id, chunk_index, text,
                            page_numbers_json, char_count, word_count, metadata_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk.chunk_id,
                            chunk.document_id,
                            chunk.chunk_index,
                            chunk.text,
                            json.dumps(list(chunk.page_numbers)),
                            chunk.char_count,
                            chunk.word_count,
                            json.dumps(chunk.metadata, ensure_ascii=False),
                        ),
                    )
                    if cursor.lastrowid is None:
                        raise VectorStoreError("SQLite did not return a vector_id rowid.")
                    assigned_ids.append(int(cursor.lastrowid))
                    searchable_text = (
                        f"{chunk.metadata['contextual_prefix']} {chunk.text}"
                        if chunk.metadata.get("contextual_prefix")
                        else chunk.text
                    )
                    self._conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, document_id, text) VALUES (?, ?, ?)",
                        (chunk.chunk_id, chunk.document_id, searchable_text),
                    )

            id_array = np.asarray(assigned_ids, dtype=np.int64)
            index.add_with_ids(np.ascontiguousarray(vectors), id_array)
            self._persist_index()
            return len(chunks)

    def _matching_vector_ids(self, filters: dict[str, Any]) -> np.ndarray:
        sql = (
            "SELECT c.vector_id, c.metadata_json, c.page_numbers_json "
            "FROM chunks c JOIN documents d ON c.document_id = d.document_id"
        )
        where_clauses: list[str] = []
        params: list[Any] = []
        column_map = {
            "document_id": "d.document_id",
            "file_name": "d.file_name",
            "file_type": "d.file_type",
            "source": "d.source",
            "created_date": "d.created_date",
        }
        extra_filters: dict[str, Any] = {}
        for key, value in filters.items():
            if key in column_map:
                where_clauses.append(f"{column_map[key]} = ?")
                params.append(value)
            else:
                extra_filters[key] = value

        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)

        rows = self._conn.execute(sql, params).fetchall()
        matched_ids: list[int] = []
        for row in rows:
            if extra_filters:
                meta = json.loads(row["metadata_json"])
                page_nums = json.loads(row["page_numbers_json"])
                matches = True
                for key, expected in extra_filters.items():
                    if key == "page_number":
                        if expected not in page_nums:
                            matches = False
                            break
                    elif meta.get(key) != expected:
                        matches = False
                        break
                if not matches:
                    continue
            matched_ids.append(int(row["vector_id"]))

        return np.asarray(matched_ids, dtype=np.int64)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Return the top_k most similar chunks with optional metadata filtering."""
        if top_k <= 0:
            raise VectorStoreError("top_k must be greater than 0.")

        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return []
            if q.shape[1] != self._dimension:
                raise VectorStoreError(
                    f"Query dimension {q.shape[1]} does not match index dimension {self._dimension}."
                )

            if filters:
                candidate_ids = self._matching_vector_ids(filters)
                if candidate_ids.size == 0:
                    return []
                k = min(top_k, int(candidate_ids.size))
                selector = faiss.IDSelectorArray(candidate_ids)
                params = faiss.SearchParameters(sel=selector)
                scores, ids = self._index.search(q, k, params=params)
            else:
                k = min(top_k, int(self._index.ntotal))
                scores, ids = self._index.search(q, k)

            valid_pairs = [
                (int(vid), float(score))
                for vid, score in zip(ids[0], scores[0])
                if int(vid) != -1
            ]
            if not valid_pairs:
                return []

            placeholders = ",".join("?" for _ in valid_pairs)
            rows = self._conn.execute(
                f"""
                SELECT vector_id, chunk_id, document_id, text, page_numbers_json, metadata_json
                FROM chunks WHERE vector_id IN ({placeholders})
                """,
                [vid for vid, _ in valid_pairs],
            ).fetchall()
            row_map = {int(row["vector_id"]): row for row in rows}

            results: list[SearchResult] = []
            for vid, score in valid_pairs:
                row = row_map.get(vid)
                if row is None:
                    continue
                results.append(
                    SearchResult(
                        chunk_id=str(row["chunk_id"]),
                        document_id=str(row["document_id"]),
                        score=score,
                        text=str(row["text"]),
                        page_numbers=tuple(json.loads(row["page_numbers_json"])),
                        metadata=json.loads(row["metadata_json"]),
                    )
                )
            return results

    def keyword_search(
        self,
        query_text: str,
        top_k: int = 15,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """BM25 lexical search over indexed chunks using SQLite FTS5."""
        tokens = [
            tok for tok in re.findall(r"[a-zA-Z0-9]+", (query_text or "").lower())
            if len(tok) > 1
        ]
        if not tokens or top_k <= 0:
            return []
        unique_tokens = list(dict.fromkeys(tokens))[:16]
        fts_expr = " OR ".join(f'"{tok}"' for tok in unique_tokens)

        with self._lock:
            allowed_vids: set[int] | None = None
            if filters:
                matched_arr = self._matching_vector_ids(filters)
                if matched_arr.size == 0:
                    return []
                allowed_vids = set(matched_arr.tolist())

            limit = max(top_k * 3, top_k) if allowed_vids is not None else top_k
            try:
                rows = self._conn.execute(
                    """
                    SELECT c.vector_id, c.chunk_id, c.document_id, c.text,
                           c.page_numbers_json, c.metadata_json,
                           bm25(chunks_fts) AS bm25_rank
                    FROM chunks_fts f
                    JOIN chunks c ON c.chunk_id = f.chunk_id
                    WHERE chunks_fts MATCH ?
                    ORDER BY bm25_rank ASC
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
            except sqlite3.Error:
                return []

            results: list[SearchResult] = []
            for row in rows:
                vid = int(row["vector_id"])
                if allowed_vids is not None and vid not in allowed_vids:
                    continue
                bm25_neg = abs(float(row["bm25_rank"] or 0.0))
                norm_score = round(bm25_neg / (bm25_neg + 3.0), 4)
                results.append(
                    SearchResult(
                        chunk_id=str(row["chunk_id"]),
                        document_id=str(row["document_id"]),
                        score=norm_score,
                        text=str(row["text"]),
                        page_numbers=tuple(json.loads(row["page_numbers_json"])),
                        metadata=json.loads(row["metadata_json"]),
                    )
                )
                if len(results) >= top_k:
                    break
            return results

    def hybrid_search(
        self,
        query_text: str,
        query_vector: np.ndarray,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        candidate_k: int = 20,
    ) -> list[SearchResult]:
        """Fuse dense FAISS cosine similarity + SQLite FTS5 BM25 via RRF."""
        pool_k = max(top_k, candidate_k)
        dense_hits = self.search(query_vector, top_k=pool_k, filters=filters)
        bm25_hits = self.keyword_search(query_text, top_k=pool_k, filters=filters)

        by_chunk: dict[str, SearchResult] = {}
        dense_rank: dict[str, int] = {}
        dense_score: dict[str, float] = {}
        bm25_rank: dict[str, int] = {}
        bm25_score: dict[str, float] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            by_chunk[hit.chunk_id] = hit
            dense_rank[hit.chunk_id] = rank
            dense_score[hit.chunk_id] = max(0.0, min(1.0, float(hit.score)))

        for rank, hit in enumerate(bm25_hits, start=1):
            by_chunk.setdefault(hit.chunk_id, hit)
            bm25_rank[hit.chunk_id] = rank
            bm25_score[hit.chunk_id] = max(0.0, min(1.0, float(hit.score)))

        if not by_chunk:
            return []

        rrf_k = 60.0
        scored: list[tuple[float, SearchResult]] = []
        max_rrf = (1.0 / (rrf_k + 1.0)) * 2.0
        for cid, hit in by_chunk.items():
            rrf = 0.0
            if cid in dense_rank:
                rrf += 1.0 / (rrf_k + dense_rank[cid])
            if cid in bm25_rank:
                rrf += 1.0 / (rrf_k + bm25_rank[cid])
            rrf_norm = min(1.0, rrf / max_rrf)
            d_sim = dense_score.get(cid, 0.0)
            b_sim = bm25_score.get(cid, 0.0)
            if cid not in dense_score and b_sim < 0.22:
                continue
            anchor = d_sim if cid in dense_score else round(b_sim * 0.72, 4)
            boost = (0.06 * b_sim + 0.05 * rrf_norm) if cid in dense_score else 0.0
            rank_key = 0.72 * d_sim + 0.14 * b_sim + 0.14 * rrf_norm
            blended = round(max(0.0, min(0.99, anchor + boost)), 4)
            meta = dict(hit.metadata)
            meta["dense_score"] = round(d_sim, 4)
            meta["bm25_score"] = round(b_sim, 4)
            meta["rrf_score"] = round(rrf_norm, 4)
            scored.append(
                (
                    rank_key,
                    SearchResult(
                        chunk_id=hit.chunk_id,
                        document_id=hit.document_id,
                        score=blended,
                        text=hit.text,
                        page_numbers=hit.page_numbers,
                        metadata=meta,
                    ),
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def get_parent_context(
        self,
        document_id: str,
        chunk_index: int,
        window: int = 1,
        max_chars: int = 1200,
    ) -> str:
        """Assemble a small-to-big parent context window from adjacent chunks."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT chunk_index, text
                FROM chunks
                WHERE document_id = ? AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index ASC
                """,
                (document_id, max(0, chunk_index - window), chunk_index + window),
            ).fetchall()
            if not rows:
                return ""
            parts: list[str] = []
            total = 0
            for row in rows:
                t = str(row["text"] or "").strip()
                if not t:
                    continue
                if total + len(t) > max_chars and parts:
                    break
                parts.append(t)
                total += len(t) + 2
            return "\n\n".join(parts)

    def delete_document(self, document_id: str) -> int:
        """Delete a document and all its vectors from the local store."""
        with self._lock:
            with self._conn:
                removed = self._remove_document_vectors(document_id)
            self._persist_index()
            return removed

    def list_documents(self) -> list[dict[str, Any]]:
        """List all indexed documents and their chunk counts."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT d.document_id, d.file_name, d.file_type, d.total_pages,
                       d.created_date, d.source, d.ingested_at,
                       COUNT(c.vector_id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON d.document_id = c.document_id
                GROUP BY d.document_id
                ORDER BY d.ingested_at DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]

    def get_stats(self) -> dict[str, Any]:
        """Return summary statistics for the local vector database."""
        with self._lock:
            doc_count = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            return {
                "vector_store_dir": str(self._store_dir),
                "total_documents": int(doc_count),
                "total_chunks": int(chunk_count),
                "embedding_dimension": self._dimension,
                "index_size_vectors": int(self._index.ntotal) if self._index else 0,
            }

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
