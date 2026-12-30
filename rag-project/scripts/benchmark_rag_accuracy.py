"""Golden RAGAS accuracy benchmark across multi-format policy, technical, and table docs."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_pipeline.config import RAGPipelineConfig
from src.rag_pipeline.llamaindex_retriever import LlamaIndexRAGService
from src.rag_pipeline.model_registry import ModelRegistry

GOLDEN_CORPUS: list[dict[str, Any]] = [
    {
        "document_id": "golden_travel_policy",
        "file_name": "global_travel_shield_2026.pdf",
        "file_type": "pdf",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "# Section 1: Emergency Medical & Hospitalization\n"
                    "Policy Clause MED-401 covers emergency hospitalization, ICU charges, and "
                    "medical evacuation up to USD 50000 per insured trip.\n\n"
                    "Emergency dental pain relief due to acute injury is capped at USD 1500.\n\n"
                    "# Section 2: Flight & Baggage Protection\n"
                    "Clause FLT-205 reimburses documented meals and hotel lodging if a flight is "
                    "delayed by more than 6 hours, up to USD 400 total."
                ),
            },
            {
                "page_number": 2,
                "text": (
                    "# Section 3: Benefit Limits Summary Table\n"
                    "| Benefit Category | Maximum Limit | Deductible |\n"
                    "| --- | --- | --- |\n"
                    "| Emergency Hospitalization | USD 50000 | USD 100 |\n"
                    "| Flight Delay (> 6 hrs) | USD 400 | USD 0 |\n"
                    "| Checked Baggage Loss | USD 1200 | USD 50 |\n\n"
                    "# Section 4: Exclusions\n"
                    "Pre-existing untreated chronic cardiac conditions and hazardous extreme "
                    "mountain climbing above 5500 meters are strictly excluded from coverage."
                ),
            },
        ],
        "metadata": {"total_pages": 2, "created_date": "2026-12-12", "source": "golden"},
    },
    {
        "document_id": "golden_hr_policy",
        "file_name": "employee_leave_handbook.docx",
        "file_type": "docx",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "# Annual & Sick Leave Rules\n"
                    "Full-time employees accrue 22 paid annual vacation days per calendar year and "
                    "10 paid sick leave days. Unused vacation up to 5 days may carry forward.\n\n"
                    "# Remote Work Stipend\n"
                    "Hybrid engineering staff receive a quarterly home-office stipend of USD 350 "
                    "for ergonomic chairs, monitors, or high-speed fiber internet."
                ),
            }
        ],
        "metadata": {"total_pages": 1, "created_date": "2026-12-12", "source": "golden"},
    },
]

GOLDEN_QUERIES: list[dict[str, str]] = [
    {
        "query": "What is the maximum limit and clause code for emergency hospitalization?",
        "expected_terms": "MED-401 50000",
    },
    {
        "query": "After how many hours of flight delay are meals reimbursed under FLT-205?",
        "expected_terms": "6 400",
    },
    {
        "query": "What is the deductible and max limit for checked baggage loss?",
        "expected_terms": "1200 50",
    },
    {
        "query": "How many paid annual vacation days do full-time employees get per year?",
        "expected_terms": "22",
    },
    {
        "query": "What is the quarterly remote work home-office stipend amount?",
        "expected_terms": "350",
    },
    {
        "query": "Are hazardous mountain climbing activities above 5500 meters covered?",
        "expected_terms": "excluded 5500",
    },
]


def run_benchmark(mode: str = "offline", llm_model: str | None = None, embedding_model: str | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = RAGPipelineConfig(
            project_root=root,
            vector_store_dir=root / "vector_store",
            logs_dir=root / "logs",
            chunk_size=450,
            chunk_overlap=90,
            min_chunk_size=60,
            enable_hybrid_search=True,
            enable_reranker=True,
            enable_parent_context=True,
            enable_faithfulness_guardrail=True,
        )
        registry = ModelRegistry(config_dir=PROJECT_ROOT / "config")
        service = LlamaIndexRAGService(base_config=cfg, registry=registry)
        try:
            for doc in GOLDEN_CORPUS:
                service.ingest(doc, mode=mode, embedding_model=embedding_model)

            rows: list[dict[str, Any]] = []
            for item in GOLDEN_QUERIES:
                out = service.query(
                    item["query"],
                    mode=mode,
                    embedding_model=embedding_model,
                    llm_model=llm_model,
                    top_k=4,
                    generate_answer=True,
                )
                r = out["ragas"]
                rows.append(
                    {
                        "query": item["query"],
                        "accuracy_pct": r["accuracy_pct"],
                        "faithfulness": r["faithfulness"],
                        "answer_relevance": r["answer_relevance"],
                        "context_precision": r["context_precision"],
                        "context_relevance": r["context_relevance"],
                        "guardrail_applied": out.get("guardrail_applied", False),
                        "answer": (out.get("answer") or "")[:140],
                    }
                )

            mean_acc = round(sum(r["accuracy_pct"] for r in rows) / len(rows), 2)
            mean_faith = round(sum(float(r["faithfulness"] or 0.0) for r in rows) / len(rows) * 100.0, 2)
            mean_ans_rel = round(sum(float(r["answer_relevance"] or 0.0) for r in rows) / len(rows) * 100.0, 2)
            mean_ctx_prec = round(sum(float(r["context_precision"] or 0.0) for r in rows) / len(rows) * 100.0, 2)
            mean_ctx_rel = round(sum(float(r["context_relevance"] or 0.0) for r in rows) / len(rows) * 100.0, 2)
            return {
                "mode": mode,
                "embedding_model": embedding_model or ("gemini-embedding-001" if mode == "online" else cfg.embedding_model),
                "llm_model": llm_model or "auto",
                "overall_accuracy_pct": mean_acc,
                "mean_faithfulness_pct": mean_faith,
                "mean_answer_relevance_pct": mean_ans_rel,
                "mean_context_precision_pct": mean_ctx_prec,
                "mean_context_relevance_pct": mean_ctx_rel,
                "cases": rows,
            }
        finally:
            service.close()


if __name__ == "__main__":
    selected_mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    selected_llm = sys.argv[2] if len(sys.argv) > 2 else None
    report = run_benchmark(mode=selected_mode, llm_model=selected_llm)
    print(json.dumps(report, indent=2))
