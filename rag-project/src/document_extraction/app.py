"""Flask backend integrating Stage A extraction with Stage B-D RAG pipeline."""

from __future__ import annotations

import base64
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from src.document_extraction.config import ExtractionConfig, configure_logging
from src.document_extraction.exceptions import DataDirectoryError
from src.document_extraction.pdf_extractor import PDFExtractor
from src.rag_pipeline.character_engine import (
    CharacterManager,
    estimate_visemes_from_text,
    extract_viseme_timeline_from_wav,
)
from src.rag_pipeline.chunker import IntelligentChunker
from src.rag_pipeline.cleaner import TextCleaner
from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.embedder import EmbeddingBackend
from src.rag_pipeline.exceptions import RAGPipelineError
from src.rag_pipeline.llamaindex_retriever import LlamaIndexRAGService
from src.rag_pipeline.model_registry import ModelRegistry, load_gemini_api_key
from src.rag_pipeline.models import ExtractedDocument
from src.rag_pipeline.pipeline import RAGIngestionPipeline
from src.rag_pipeline.ragas_evaluator import RagasEvaluator
from src.rag_pipeline.voice_engine import VoiceSynthesisService


def _build_file_inventory(extractor: PDFExtractor) -> list[dict[str, Any]]:
    """Return sorted metadata entries for all supported files currently in data/."""
    data_dir = extractor.data_dir.resolve()
    entries: list[dict[str, Any]] = []
    for file_path in extractor.scan_supported_files():
        stat = file_path.stat()
        rel_name = file_path.resolve().relative_to(data_dir).as_posix()
        entries.append(
            {
                "name": rel_name,
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
            }
        )
    return entries


def _resolve_in_data_dir(data_dir: Path, relative_name: str) -> Path | None:
    """Resolve a user-supplied relative filename strictly within data_dir."""
    if not relative_name:
        return None
    base = data_dir.resolve()
    candidate = (base / relative_name).resolve()
    if not candidate.is_relative_to(base) or candidate == base:
        return None
    return candidate


def _document_id_for_file(filename: str, files: list[dict[str, Any]]) -> str:
    """Return a deterministic sequential document_id (e.g. doc_001) from inventory."""
    for idx, entry in enumerate(files, start=1):
        if entry.get("name") == filename:
            return f"doc_{idx:03d}"
    return "doc_001"


def _parse_int_param(
    raw_value: Any, default: int, minimum: int, maximum: int
) -> int:
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def _run_pipeline_stages(
    doc_payload: dict[str, Any],
    rag_pipeline: RAGIngestionPipeline,
    base_config: RAGPipelineConfig,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
    auto_index: bool = True,
) -> dict[str, Any]:
    """Execute Cleaning, Chunking, and optional Embedding + Vector DB Storage with timings."""
    document = ExtractedDocument.from_dict(doc_payload)

    t0 = time.perf_counter()
    cleaner = TextCleaner(remove_repeated_headers=base_config.remove_repeated_headers)
    cleaned = cleaner.clean_document(document)
    cleaning_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    chunker = IntelligentChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
    )
    chunks = chunker.chunk_document(cleaned)
    chunking_ms = (time.perf_counter() - t1) * 1000.0

    chunk_lengths = [c.char_count for c in chunks]
    cleaned_preview = "\n\n".join(
        f"[Page {p.page_number}]\n{p.text}" for p in cleaned.pages
    )

    embedding_info: dict[str, Any] = {
        "status": "skipped",
        "model_name": rag_pipeline.config.embedding_model,
        "dimension": None,
        "vectors_generated": 0,
        "normalized": base_config.normalize_embeddings,
        "elapsed_ms": 0.0,
        "sample_vectors": [],
    }
    storage_info: dict[str, Any] = {
        "status": "skipped",
        "chunks_stored": 0,
        "elapsed_ms": 0.0,
        "stats": rag_pipeline.get_stats(),
    }

    if auto_index and chunks:
        t2 = time.perf_counter()
        vectors = rag_pipeline._embedder.embed_chunks(chunks)  # noqa: SLF001
        embedding_ms = (time.perf_counter() - t2) * 1000.0
        dim = int(vectors.shape[1]) if vectors.ndim == 2 and vectors.size else 0
        embedding_info = {
            "status": "completed",
            "model_name": rag_pipeline.config.embedding_model,
            "dimension": dim,
            "vectors_generated": len(chunks),
            "normalized": base_config.normalize_embeddings,
            "elapsed_ms": round(embedding_ms, 2),
            "sample_vectors": [
                {
                    "chunk_id": chunks[i].chunk_id,
                    "preview": [round(float(v), 5) for v in vectors[i][:8]],
                }
                for i in range(min(10, len(chunks)))
            ],
        }

        t3 = time.perf_counter()
        stored = rag_pipeline.vector_store.upsert_document(cleaned, chunks, vectors)
        storage_ms = (time.perf_counter() - t3) * 1000.0
        storage_info = {
            "status": "completed",
            "chunks_stored": stored,
            "elapsed_ms": round(storage_ms, 2),
            "stats": rag_pipeline.get_stats(),
        }
    elif auto_index and not chunks:
        rag_pipeline.delete_document(document.document_id)
        storage_info["stats"] = rag_pipeline.get_stats()

    reduction_pct = (
        round(
            (
                (cleaned.original_char_count - cleaned.cleaned_char_count)
                / cleaned.original_char_count
            )
            * 100.0,
            2,
        )
        if cleaned.original_char_count > 0
        else 0.0
    )

    return {
        "document_id": document.document_id,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "auto_indexed": auto_index,
        "cleaning": {
            "status": "completed",
            "original_chars": cleaned.original_char_count,
            "cleaned_chars": cleaned.cleaned_char_count,
            "reduction_pct": reduction_pct,
            "pages_kept": len(cleaned.pages),
            "elapsed_ms": round(cleaning_ms, 2),
            "cleaned_text": cleaned_preview,
        },
        "chunking": {
            "status": "completed",
            "chunk_count": len(chunks),
            "avg_chunk_chars": round(sum(chunk_lengths) / len(chunk_lengths), 1)
            if chunk_lengths
            else 0.0,
            "min_chunk_chars": min(chunk_lengths) if chunk_lengths else 0,
            "max_chunk_chars": max(chunk_lengths) if chunk_lengths else 0,
            "elapsed_ms": round(chunking_ms, 2),
            "chunks": [c.to_dict() for c in chunks],
        },
        "embedding": embedding_info,
        "storage": storage_info,
    }


def create_app(
    config: ExtractionConfig | None = None,
    rag_config: RAGPipelineConfig | None = None,
    embedding_backend: EmbeddingBackend | None = None,
    model_registry: ModelRegistry | None = None,
    embedding_factory: Any = None,
    llm_factory: Any = None,
    voice_service: VoiceSynthesisService | None = None,
    character_manager: CharacterManager | None = None,
) -> Flask:
    """Create and configure the unified Flask application for the RAG pipeline."""
    app_config = config or ExtractionConfig.from_env()
    app_config.data_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(
        logs_dir=app_config.logs_dir,
        level=app_config.log_level,
    )
    extractor = PDFExtractor(config=app_config, logger=logger)

    if rag_config is None:
        env_vs_dir = os.getenv("RAG_VECTOR_STORE_DIR")
        default_vs_dir = (
            Path(env_vs_dir).resolve()
            if env_vs_dir
            else (
                app_config.project_root / "vector_store"
                if app_config.data_dir == (app_config.project_root / "data")
                else app_config.logs_dir.parent / "vector_store"
            )
        )
        base_rag = RAGPipelineConfig.from_env()
        resolved_rag_config = RAGPipelineConfig(
            project_root=app_config.project_root,
            vector_store_dir=default_vs_dir,
            logs_dir=app_config.logs_dir,
            chunk_size=base_rag.chunk_size,
            chunk_overlap=base_rag.chunk_overlap,
            min_chunk_size=base_rag.min_chunk_size,
            embedding_model=base_rag.embedding_model,
            embedding_batch_size=base_rag.embedding_batch_size,
            normalize_embeddings=base_rag.normalize_embeddings,
            remove_repeated_headers=base_rag.remove_repeated_headers,
            enable_hybrid_search=base_rag.enable_hybrid_search,
            enable_reranker=base_rag.enable_reranker,
            reranker_model=base_rag.reranker_model,
            min_relevance_score=base_rag.min_relevance_score,
            enable_parent_context=base_rag.enable_parent_context,
            enable_faithfulness_guardrail=base_rag.enable_faithfulness_guardrail,
            log_level=app_config.log_level,
        )
    else:
        resolved_rag_config = rag_config

    registry = model_registry or ModelRegistry(
        config_dir=os.getenv("CONFIG_DIR") or (app_config.project_root / "config"),
        voices_dir=os.getenv("VOICE_MODELS_DIR") or (app_config.project_root / "models" / "voices"),
    )
    active_voice_service = voice_service or VoiceSynthesisService(
        voices_dir=registry.voices_dir,
        api_key_loader=lambda: load_gemini_api_key(config_dir=registry.config_dir),
    )
    active_char_manager = character_manager or CharacterManager(
        characters_dir=app_config.static_dir / "characters",
        face_model_path=app_config.project_root / "models" / "face" / "face_landmarker.task",
    )
    rag_service = LlamaIndexRAGService(
        base_config=resolved_rag_config,
        registry=registry,
        default_embedding_backend=embedding_backend,
        embedding_factory=embedding_factory,
        llm_factory=llm_factory,
    )
    rag_pipeline, _, _ = rag_service.get_pipeline(
        mode="offline",
        embedding_model=resolved_rag_config.embedding_model,
    )

    app = Flask(
        __name__,
        template_folder=str(app_config.templates_dir),
        static_folder=str(app_config.static_dir),
    )
    app.config["MAX_CONTENT_LENGTH"] = app_config.max_upload_bytes
    app.config["EXTRACTION_CONFIG"] = app_config
    app.config["RAG_PIPELINE"] = rag_pipeline
    app.config["RAG_SERVICE"] = rag_service
    app.config["MODEL_REGISTRY"] = registry
    app.config["VOICE_SERVICE"] = active_voice_service
    app.config["CHARACTER_MANAGER"] = active_char_manager

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge) -> tuple[Response, int]:
        logger.warning(
            "Rejected upload exceeding %d MB limit.", app_config.max_upload_size_mb
        )
        return (
            jsonify(
                {
                    "error": (
                        f"Uploaded file exceeds the {app_config.max_upload_size_mb} MB limit."
                    )
                }
            ),
            413,
        )

    @app.get("/")
    def index() -> str:
        files = _build_file_inventory(extractor)
        selected_name = request.args.get("file", "").strip()
        initial_result: dict[str, Any] | None = None
        initial_document: dict[str, Any] | None = None

        if selected_name:
            target = _resolve_in_data_dir(app_config.data_dir, selected_name)
            if target is not None and target.exists():
                extraction_result = extractor.extract_file_safe(target)
                initial_result = extraction_result.to_dict()
                doc_id = _document_id_for_file(extraction_result.filename, files)
                initial_document = extraction_result.to_document_dict(
                    document_id=doc_id, source="data"
                )

        model_inventory = registry.discover()
        char_list = active_char_manager.list_characters()
        default_char_id = "ramakant" if any(c["id"] == "ramakant" for c in char_list) else (char_list[0]["id"] if char_list else "")
        initial_rig: dict[str, Any] | None = None
        if default_char_id:
            try:
                initial_rig = active_char_manager.get_rig(default_char_id)
            except KeyError:
                initial_rig = None

        return render_template(
            "index.html",
            files=files,
            initial_result=initial_result,
            initial_document=initial_document,
            vector_stats=rag_pipeline.get_stats(),
            indexed_documents=rag_pipeline.vector_store.list_documents(),
            model_inventory=model_inventory,
            characters=char_list,
            initial_rig=initial_rig,
            default_character_id=default_char_id,
            rag_defaults={
                "chunk_size": resolved_rag_config.chunk_size,
                "chunk_overlap": resolved_rag_config.chunk_overlap,
                "min_chunk_size": resolved_rag_config.min_chunk_size,
                "embedding_model": resolved_rag_config.embedding_model,
                "default_mode": model_inventory.get("recommended_mode", "offline"),
            },
            max_upload_mb=app_config.max_upload_size_mb,
        )

    @app.get("/api/models")
    def list_available_models() -> tuple[Response, int]:
        """Auto-detect local Ollama/FastEmbed models and available Cloud Gemini models."""
        refresh = request.args.get("refresh", "0").strip().lower() in {"1", "true", "yes"}
        remote = request.args.get("remote", "1" if refresh else "0").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        inventory = registry.discover(
            force_refresh=refresh,
            fetch_remote_gemini=remote,
        )
        return jsonify(inventory), 200

    @app.post("/upload")
    def upload_and_extract() -> tuple[Response, int]:
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            return jsonify({"error": "Please select a file to upload."}), 400

        safe_name = secure_filename(uploaded.filename)
        allowed = {ext.lower() for ext in app_config.allowed_extensions}
        suffix = Path(safe_name).suffix.lower()
        if not safe_name or suffix not in allowed:
            logger.warning("Rejected unsupported upload: %s", uploaded.filename)
            return (
                jsonify(
                    {
                        "error": (
                            f"Unsupported file type '{suffix or 'unknown'}'. "
                            "Upload a supported document, spreadsheet, presentation, "
                            "image, video, audio, XML/HTML, or ZIP archive."
                        )
                    }
                ),
                400,
            )

        destination = app_config.data_dir / safe_name
        try:
            uploaded.save(destination)
            logger.info("Saved uploaded file to '%s'.", destination)
        except OSError as exc:
            logger.exception("Failed to save uploaded file '%s': %s", safe_name, exc)
            return jsonify({"error": f"Failed to store file in data/: {exc}"}), 500

        extraction_result = extractor.extract_file_safe(destination)
        files = _build_file_inventory(extractor)
        doc_id = _document_id_for_file(extraction_result.filename, files)
        return (
            jsonify(
                {
                    "result": extraction_result.to_dict(),
                    "document": extraction_result.to_document_dict(
                        document_id=doc_id, source="upload"
                    ),
                    "files": files,
                }
            ),
            200,
        )

    @app.get("/extract")
    def extract_existing() -> tuple[Response, int]:
        filename = request.args.get("file", "").strip()
        target = _resolve_in_data_dir(app_config.data_dir, filename)
        if target is None or not target.exists():
            return jsonify({"error": "Requested file was not found in data/."}), 404

        extraction_result = extractor.extract_file_safe(target)
        files = _build_file_inventory(extractor)
        doc_id = _document_id_for_file(extraction_result.filename, files)
        return (
            jsonify(
                {
                    "result": extraction_result.to_dict(),
                    "document": extraction_result.to_document_dict(
                        document_id=doc_id, source="data"
                    ),
                }
            ),
            200,
        )

    @app.post("/scan")
    def scan_all_pdfs() -> tuple[Response, int]:
        try:
            report = extractor.extract_all()
        except DataDirectoryError as exc:
            logger.error("Data directory scan error: %s", exc)
            return jsonify({"error": str(exc)}), 500

        return jsonify(report.to_summary_dict()), 200

    @app.post("/api/pipeline/run")
    def run_full_pipeline() -> tuple[Response, int]:
        """Run Extract -> Clean -> Chunk -> Embed -> Vector DB Store in a single request."""
        files = _build_file_inventory(extractor)
        target_path: Path | None = None
        source_kind = "data"

        uploaded = request.files.get("file")
        if uploaded is not None and uploaded.filename:
            safe_name = secure_filename(uploaded.filename)
            allowed = {ext.lower() for ext in app_config.allowed_extensions}
            suffix = Path(safe_name).suffix.lower()
            if not safe_name or suffix not in allowed:
                return (
                    jsonify(
                        {
                            "error": (
                                f"Unsupported file type '{suffix or 'unknown'}'."
                            )
                        }
                    ),
                    400,
                )
            destination = app_config.data_dir / safe_name
            try:
                uploaded.save(destination)
                target_path = destination
                source_kind = "upload"
                files = _build_file_inventory(extractor)
            except OSError as exc:
                return jsonify({"error": f"Failed to store file in data/: {exc}"}), 500
        else:
            req_json = request.get_json(silent=True) or {}
            filename = (
                request.form.get("filename")
                or req_json.get("filename")
                or ""
            ).strip()
            target_path = _resolve_in_data_dir(app_config.data_dir, filename)
            if target_path is None or not target_path.exists():
                return jsonify({"error": "Please upload a file or select an existing file in data/."}), 404

        req_json = request.get_json(silent=True) or {}
        chunk_size = _parse_int_param(
            request.form.get("chunk_size", req_json.get("chunk_size")),
            resolved_rag_config.chunk_size,
            100,
            4000,
        )
        chunk_overlap = _parse_int_param(
            request.form.get("chunk_overlap", req_json.get("chunk_overlap")),
            resolved_rag_config.chunk_overlap,
            0,
            max(0, chunk_size - 1),
        )
        raw_auto = request.form.get("auto_index", req_json.get("auto_index", True))
        auto_index = (
            raw_auto
            if isinstance(raw_auto, bool)
            else str(raw_auto).strip().lower() not in {"0", "false", "no", "off"}
        )
        mode = str(request.form.get("mode", req_json.get("mode", "offline"))).strip().lower()
        embedding_model = str(
            request.form.get("embedding_model", req_json.get("embedding_model", ""))
        ).strip() or None

        try:
            active_pipeline, resolved_mode, resolved_emb_model = rag_service.get_pipeline(
                mode=mode,
                embedding_model=embedding_model,
            )
        except (RuntimeError, ValueError, RAGPipelineError) as exc:
            logger.error("Failed to initialize '%s' embedding pipeline: %s", mode, exc)
            return jsonify({"error": str(exc)}), 400

        extract_start = time.perf_counter()
        extraction_result = extractor.extract_file_safe(
            target_path, vision_mode=resolved_mode
        )
        extract_ms = round((time.perf_counter() - extract_start) * 1000.0, 2)

        doc_id = _document_id_for_file(extraction_result.filename, files)
        document_payload = extraction_result.to_document_dict(
            document_id=doc_id, source=source_kind
        )

        if not extraction_result.is_success:
            return (
                jsonify(
                    {
                        "result": extraction_result.to_dict(),
                        "document": document_payload,
                        "extraction_ms": extract_ms,
                        "pipeline": None,
                        "mode": resolved_mode,
                        "embedding_model": resolved_emb_model,
                        "files": files,
                        "indexed_documents": active_pipeline.vector_store.list_documents(),
                    }
                ),
                200,
            )

        try:
            pipeline_payload = _run_pipeline_stages(
                doc_payload=document_payload,
                rag_pipeline=active_pipeline,
                base_config=active_pipeline.config,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                min_chunk_size=min(active_pipeline.config.min_chunk_size, chunk_size),
                auto_index=auto_index,
            )
        except (RAGPipelineError, RuntimeError, ValueError) as exc:
            logger.error("RAG pipeline failed for '%s': %s", extraction_result.filename, exc)
            return jsonify({"error": str(exc)}), 500

        return (
            jsonify(
                {
                    "result": extraction_result.to_dict(),
                    "document": document_payload,
                    "extraction_ms": extract_ms,
                    "pipeline": pipeline_payload,
                    "mode": resolved_mode,
                    "embedding_model": resolved_emb_model,
                    "files": files,
                    "indexed_documents": active_pipeline.vector_store.list_documents(),
                }
            ),
            200,
        )

    @app.post("/api/pipeline/search")
    def search_vector_db() -> tuple[Response, int]:
        """Retrieve relevant chunks and synthesize a grounded answer via LlamaIndex."""
        payload = request.get_json(silent=True) or {}
        query = str(payload.get("query", "")).strip()
        if not query:
            return jsonify({"error": "Please enter a search query."}), 400

        top_k = _parse_int_param(payload.get("top_k"), 5, 1, 25)
        raw_filters = payload.get("filters") or {}
        filters = {
            k: v
            for k, v in raw_filters.items()
            if isinstance(k, str) and v not in (None, "")
        }
        mode = str(payload.get("mode", "offline")).strip().lower()
        embedding_model = str(payload.get("embedding_model", "")).strip() or None
        llm_model = str(payload.get("llm_model", "")).strip() or None
        raw_generate = payload.get("generate_answer", True)
        generate_answer = (
            raw_generate
            if isinstance(raw_generate, bool)
            else str(raw_generate).strip().lower() not in {"0", "false", "no", "off"}
        )

        t0 = time.perf_counter()
        try:
            rag_response = rag_service.query(
                query=query,
                mode=mode,
                embedding_model=embedding_model,
                llm_model=llm_model,
                top_k=top_k,
                filters=filters or None,
                generate_answer=generate_answer,
            )
        except (RAGPipelineError, RuntimeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return (
            jsonify(
                {
                    "query": query,
                    "top_k": top_k,
                    "elapsed_ms": elapsed_ms,
                    **rag_response,
                }
            ),
            200,
        )

    @app.get("/api/pipeline/documents")
    def list_indexed_documents() -> tuple[Response, int]:
        """List all documents currently stored in the active embedding vector store."""
        mode = request.args.get("mode", "offline").strip().lower()
        embedding_model = request.args.get("embedding_model", "").strip() or None
        try:
            active_pipeline, resolved_mode, resolved_emb = rag_service.get_pipeline(
                mode=mode,
                embedding_model=embedding_model,
            )
        except (RAGPipelineError, RuntimeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return (
            jsonify(
                {
                    "mode": resolved_mode,
                    "embedding_model": resolved_emb,
                    "documents": active_pipeline.vector_store.list_documents(),
                    "stats": active_pipeline.get_stats(),
                }
            ),
            200,
        )

    @app.delete("/api/pipeline/documents/<document_id>")
    def delete_indexed_document(document_id: str) -> tuple[Response, int]:
        """Remove a document and its embeddings from the active embedding vector store."""
        mode = request.args.get("mode", "offline").strip().lower()
        embedding_model = request.args.get("embedding_model", "").strip() or None
        try:
            active_pipeline, resolved_mode, resolved_emb = rag_service.get_pipeline(
                mode=mode,
                embedding_model=embedding_model,
            )
        except (RAGPipelineError, RuntimeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        removed = active_pipeline.delete_document(document_id)
        return (
            jsonify(
                {
                    "document_id": document_id,
                    "mode": resolved_mode,
                    "embedding_model": resolved_emb,
                    "removed_vectors": removed,
                    "documents": active_pipeline.vector_store.list_documents(),
                    "stats": active_pipeline.get_stats(),
                }
            ),
            200,
        )

    @app.post("/api/voice/synthesize")
    def synthesize_voice_answer() -> tuple[Response, int]:
        """Synthesize natural/professional Men or Women speech for an answer."""
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        if not text:
            return jsonify({"error": "Please provide answer text to synthesize speech."}), 400

        mode = str(payload.get("mode", "offline")).strip().lower()
        gender = str(payload.get("gender", "men")).strip().lower()
        tone = str(payload.get("tone", "professional")).strip().lower()
        voice_model = str(payload.get("voice_model", "")).strip() or None
        response_format = str(
            payload.get("response_format", request.args.get("format", "audio"))
        ).strip().lower()

        try:
            synth = active_voice_service.synthesize(
                text=text,
                mode=mode,
                gender=gender,
                tone=tone,
                voice_model=voice_model,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503

        if response_format == "json":
            if synth.mime_type == "audio/wav":
                timeline = extract_viseme_timeline_from_wav(synth.audio_bytes, fps=60)
            else:
                approx_ms = max(1200, int(len(text.split()) * 420))
                timeline = estimate_visemes_from_text(text, duration_ms=approx_ms, fps=60)
            return (
                jsonify(
                    {
                        "audio_base64": base64.b64encode(synth.audio_bytes).decode("ascii"),
                        "mime_type": synth.mime_type,
                        "provider": synth.provider,
                        "voice_model": synth.voice_model,
                        "gender": synth.gender,
                        "tone": synth.tone,
                        "mode": synth.mode,
                        **timeline,
                    }
                ),
                200,
            )

        resp = Response(synth.audio_bytes, status=200, mimetype=synth.mime_type)
        resp.headers["X-Voice-Provider"] = synth.provider
        resp.headers["X-Voice-Model"] = synth.voice_model
        resp.headers["X-Voice-Gender"] = synth.gender
        resp.headers["X-Voice-Tone"] = synth.tone
        resp.headers["X-Voice-Mode"] = synth.mode
        return resp, 200

    @app.get("/api/characters")
    def list_characters_route() -> tuple[Response, int]:
        """List registered talking-head portrait characters (including Ramakant)."""
        chars = active_char_manager.list_characters()
        default_id = "ramakant" if any(c["id"] == "ramakant" for c in chars) else (chars[0]["id"] if chars else "")
        return jsonify({"characters": chars, "default_character_id": default_id}), 200

    @app.get("/api/characters/<char_id>/rig")
    def get_character_rig_route(char_id: str) -> tuple[Response, int]:
        """Return landmark triangulation & blend anchors for the requested character."""
        try:
            rig = active_char_manager.get_rig(char_id)
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        profile = active_char_manager.get_character(char_id)
        return (
            jsonify(
                {
                    "character": profile.to_dict() if profile else None,
                    "rig": rig,
                }
            ),
            200,
        )

    @app.post("/api/characters/upload")
    def upload_character_photo() -> tuple[Response, int]:
        """Register a custom user photo as an animated talking-head character."""
        photo = request.files.get("file")
        if photo is None or not photo.filename:
            return jsonify({"error": "Please upload a portrait photo (JPG, PNG, WEBP)."}), 400
        ext = Path(photo.filename).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            return jsonify({"error": "Unsupported image format. Upload JPG, PNG, or WEBP."}), 400

        name = str(request.form.get("name", "")).strip() or Path(photo.filename).stem
        gender = str(request.form.get("gender", "men")).strip().lower()
        tone = str(request.form.get("tone", "professional")).strip().lower()
        result = active_char_manager.register_custom_character(
            name=name,
            image_bytes=photo.read(),
            ext=ext,
            gender=gender,
            tone=tone,
        )
        return (
            jsonify(
                {
                    **result,
                    "characters": active_char_manager.list_characters(),
                }
            ),
            200,
        )

    @app.post("/api/pipeline/evaluate")
    def evaluate_rag_answer() -> tuple[Response, int]:
        """Compute RAGAS evaluation matrix for a given query, answer, and contexts."""
        payload = request.get_json(silent=True) or {}
        query = str(payload.get("query", "")).strip()
        if not query:
            return jsonify({"error": "Please provide a query string to evaluate."}), 400
        answer = payload.get("answer")
        raw_contexts = payload.get("contexts") or []
        contexts = [
            c if isinstance(c, dict) else {"text": str(c)}
            for c in raw_contexts
        ]
        mode = str(payload.get("mode", "offline")).strip().lower()
        embedding_model = str(payload.get("embedding_model", "")).strip() or None
        embedder = None
        try:
            active_pipeline, resolved_mode, _ = rag_service.get_pipeline(
                mode=mode,
                embedding_model=embedding_model,
            )
            embedder = active_pipeline._embedder  # noqa: SLF001
        except (RAGPipelineError, RuntimeError, ValueError):
            resolved_mode = mode

        evaluator = RagasEvaluator()
        report = evaluator.evaluate(
            query=query,
            contexts=contexts,
            answer=str(answer) if answer is not None else None,
            embedder=embedder,
            mode=resolved_mode,
        )
        return jsonify({"ragas": report.to_dict()}), 200

    return app


def main() -> None:
    """Launch the Flask development server for the Document Extraction UI."""
    config = ExtractionConfig.from_env()
    logger = configure_logging(logs_dir=config.logs_dir, level=config.log_level)
    app = create_app(config=config)
    logger.info(
        "Starting Document Extraction UI at http://%s:%d",
        config.host,
        config.port,
    )
    app.run(host=config.host, port=config.port, debug=False)


if __name__ == "__main__":
    main()
