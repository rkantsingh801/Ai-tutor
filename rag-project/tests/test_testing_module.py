"""Tests for the independent performance testing module (testing/testing.py)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import docx
import pymupdf as fitz
from PIL import Image

from src.document_extraction.config import ExtractionConfig
from src.document_extraction.pdf_extractor import PDFExtractor
from testing.testing import create_testing_app


class TestingModuleTests(unittest.TestCase):
    """End-to-end tests for testing/testing.py UI, metrics, and JSON reports."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        repo_root = Path(__file__).resolve().parents[1]
        self.uploads_dir = root / "uploads"
        self.reports_dir = root / "reports"
        self.config = ExtractionConfig(
            project_root=repo_root,
            data_dir=root / "data",
            logs_dir=root / "logs",
        )

        class _StubOCR:
            def readtext(self, *_args: object, **_kwargs: object) -> list[object]:
                return [
                    ([[10, 10], [120, 10], [120, 35], [10, 35]], "Image Sample Text", 0.95)
                ]

        engine = PDFExtractor(
            config=self.config,
            ocr_reader=_StubOCR(),
            image_describer=lambda _path: "",
        )
        self.app = create_testing_app(
            uploads_dir=self.uploads_dir,
            reports_dir=self.reports_dir,
            config=self.config,
            engine=engine,
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_ui_serves_and_benchmarks_txt_pdf_docx_csv_image(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn(b"Document Extraction Performance Tester", home.data)

        # 1. TXT with duplicate line to verify percentage < 100%
        txt_bytes = b"Unique line one.\nUnique line one.\nSecond line."
        txt_resp = self.client.post(
            "/api/extract",
            data={"file": (io.BytesIO(txt_bytes), "sample.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(txt_resp.status_code, 200)
        txt_data = txt_resp.get_json()
        self.assertEqual(txt_data["status"], "Success")
        self.assertEqual(txt_data["file_extension"], ".txt")
        self.assertEqual(txt_data["original_content_chars"], len(txt_bytes.decode("utf-8")))
        expected_pct = round(
            (txt_data["extracted_text_chars"] / txt_data["original_content_chars"]) * 100.0,
            2,
        )
        self.assertEqual(txt_data["extraction_percentage"], expected_pct)
        self.assertTrue((self.reports_dir / txt_data["report_filename"]).exists())
        self.assertTrue((self.reports_dir / txt_data["document_filename"]).exists())

        doc_json = json.loads(
            (self.reports_dir / txt_data["document_filename"]).read_text(encoding="utf-8")
        )
        self.assertEqual(
            set(doc_json.keys()),
            {"document_id", "file_name", "file_type", "pages", "metadata"},
        )
        self.assertEqual(doc_json["document_id"], "doc_001")
        self.assertEqual(doc_json["file_name"], "sample.txt")
        self.assertEqual(doc_json["file_type"], "txt")
        self.assertEqual(len(doc_json["pages"]), 1)
        self.assertEqual(set(doc_json["pages"][0].keys()), {"page_number", "text"})
        self.assertEqual(doc_json["pages"][0]["page_number"], 1)
        self.assertEqual(doc_json["pages"][0]["text"], txt_data["extracted_text"])
        self.assertEqual(
            set(doc_json["metadata"].keys()),
            {"total_pages", "created_date", "source"},
        )
        self.assertEqual(doc_json["metadata"]["total_pages"], 1)
        self.assertEqual(doc_json["metadata"]["source"], "upload")
        self.assertRegex(doc_json["metadata"]["created_date"], r"^\d{4}-\d{2}-\d{2}$")

        # 2. PDF
        pdf_buf = io.BytesIO()
        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "Benchmark PDF Content")
        doc.save(pdf_buf)
        doc.close()
        pdf_buf.seek(0)
        pdf_resp = self.client.post(
            "/api/extract",
            data={"file": (pdf_buf, "bench.pdf")},
            content_type="multipart/form-data",
        )
        pdf_data = pdf_resp.get_json()
        self.assertEqual(pdf_data["status"], "Success")
        self.assertIn("Benchmark PDF Content", pdf_data["extracted_text"])
        self.assertEqual(
            pdf_data["extraction_percentage"],
            round(
                (pdf_data["extracted_text_chars"] / pdf_data["original_content_chars"]) * 100.0,
                2,
            ),
        )

        # 3. DOCX
        docx_buf = io.BytesIO()
        word_doc = docx.Document()
        word_doc.add_paragraph("DOCX Benchmark Line")
        word_doc.save(docx_buf)
        docx_buf.seek(0)
        docx_resp = self.client.post(
            "/api/extract",
            data={"file": (docx_buf, "bench.docx")},
            content_type="multipart/form-data",
        )
        docx_data = docx_resp.get_json()
        self.assertEqual(docx_data["status"], "Success")
        self.assertIn("DOCX Benchmark Line", docx_data["extracted_text"])

        # 4. CSV
        csv_resp = self.client.post(
            "/api/extract",
            data={"file": (io.BytesIO(b"a,b\n1,2\n"), "data.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(csv_resp.get_json()["status"], "Success")

        # 5. Image with optional reference text
        img_buf = io.BytesIO()
        Image.new("RGB", (120, 60), color=(255, 255, 255)).save(img_buf, format="PNG")
        img_buf.seek(0)
        img_resp = self.client.post(
            "/api/extract",
            data={
                "file": (img_buf, "img.png"),
                "reference_text": "Image Sample Text",
            },
            content_type="multipart/form-data",
        )
        img_data = img_resp.get_json()
        self.assertEqual(img_data["status"], "Success")
        self.assertEqual(img_data["extraction_percentage"], 100.0)

        # Verify reports endpoint
        reports_resp = self.client.get("/api/reports")
        self.assertEqual(reports_resp.status_code, 200)
        self.assertEqual(len(reports_resp.get_json()["reports"]), 5)

    def test_failed_extractions_record_error_and_report(self) -> None:
        bad_resp = self.client.post(
            "/api/extract",
            data={"file": (io.BytesIO(b"MZ"), "bad.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_resp.status_code, 200)
        bad_data = bad_resp.get_json()
        self.assertEqual(bad_data["status"], "Failed")
        self.assertIn("Unsupported file extension", bad_data["error_details"])

        saved_report = json.loads(
            (self.reports_dir / bad_data["report_filename"]).read_text(encoding="utf-8")
        )
        self.assertEqual(saved_report["status"], "Failed")

        corrupt_pdf = self.client.post(
            "/api/extract",
            data={"file": (io.BytesIO(b"not a pdf"), "broken.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(corrupt_pdf.get_json()["status"], "Failed")


if __name__ == "__main__":
    unittest.main()
