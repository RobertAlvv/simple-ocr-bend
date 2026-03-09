import pytest
import io
import cv2
import numpy as np
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from app.main import app
from app.services.ocr_service import OcrResult
from app.services.invoice_parser import ParsedInvoice


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestHealthCheck:

    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"
        assert "version" in data


class TestScanInvoiceValidation:

    def test_rejects_pdf_mime_type(self, client):
        response = client.post(
            "/api/scan-invoice",
            files={"file": ("invoice.pdf", b"fake pdf", "application/pdf")}
        )
        assert response.status_code == 400
        assert "tipo" in response.json()["detail"].lower() or \
               "type" in response.json()["detail"].lower()

    def test_rejects_invalid_image_bytes(self, client):
        response = client.post(
            "/api/scan-invoice",
            files={"file": ("invoice.jpg", b"not_an_image_bytes", "image/jpeg")}
        )
        assert response.status_code == 400

    def test_rejects_missing_file(self, client):
        response = client.post("/api/scan-invoice")
        assert response.status_code == 422  # Unprocessable Entity


class TestScanInvoiceSuccess:

    def test_returns_200_with_valid_image(self, client, sample_invoice_image_bytes):
        mock_ocr_result = OcrResult(
            raw_text="Supermercados Nacional\nRNC: 101234567\nTotal: 1770.00",
            lines=[],
            overall_confidence=0.91,
        )
        mock_parsed = ParsedInvoice(
            supplier="Supermercados Nacional",
            rnc="101234567",
            date="15/03/2024",
            subtotal=1500.00,
            tax=270.00,
            total=1770.00,
        )

        with patch("app.api.routes.invoice.get_ocr_service") as mock_ocr_svc, \
             patch("app.api.routes.invoice.get_invoice_parser") as mock_parser_svc:

            mock_ocr_svc.return_value.extract_text.return_value = mock_ocr_result
            mock_parser_svc.return_value.parse.return_value = mock_parsed

            response = client.post(
                "/api/scan-invoice",
                files={"file": ("invoice.jpg", sample_invoice_image_bytes, "image/jpeg")}
            )

        assert response.status_code == 200

    def test_response_has_required_fields(self, client, sample_invoice_image_bytes):
        mock_ocr_result = OcrResult(raw_text="test", lines=[], overall_confidence=0.9)
        mock_parsed = ParsedInvoice(
            supplier="Test S.A.", rnc="123456789",
            date="01/01/2024", subtotal=100.0,
            tax=18.0, total=118.0,
        )

        with patch("app.api.routes.invoice.get_ocr_service") as mock_ocr, \
             patch("app.api.routes.invoice.get_invoice_parser") as mock_parser:

            mock_ocr.return_value.extract_text.return_value = mock_ocr_result
            mock_parser.return_value.parse.return_value = mock_parsed

            response = client.post(
                "/api/scan-invoice",
                files={"file": ("invoice.jpg", sample_invoice_image_bytes, "image/jpeg")}
            )

        data = response.json()
        required_fields = ["id", "supplier", "rnc", "date",
                           "subtotal", "tax", "total",
                           "raw_text", "confidence", "status"]
        for field in required_fields:
            assert field in data, f"Campo faltante en respuesta: {field}"

    def test_response_id_is_uuid_format(self, client, sample_invoice_image_bytes):
        import re
        mock_ocr_result = OcrResult(raw_text="test", lines=[], overall_confidence=0.9)
        mock_parsed = ParsedInvoice()

        with patch("app.api.routes.invoice.get_ocr_service") as mock_ocr, \
             patch("app.api.routes.invoice.get_invoice_parser") as mock_parser:

            mock_ocr.return_value.extract_text.return_value = mock_ocr_result
            mock_parser.return_value.parse.return_value = mock_parsed

            response = client.post(
                "/api/scan-invoice",
                files={"file": ("invoice.jpg", sample_invoice_image_bytes, "image/jpeg")}
            )

        uuid_pattern = r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
        assert re.match(uuid_pattern, response.json()["id"])

    def test_status_processed_when_confidence_above_zero(self, client, sample_invoice_image_bytes):
        mock_ocr_result = OcrResult(raw_text="test", lines=[], overall_confidence=0.85)
        mock_parsed = ParsedInvoice()

        with patch("app.api.routes.invoice.get_ocr_service") as mock_ocr, \
             patch("app.api.routes.invoice.get_invoice_parser") as mock_parser:

            mock_ocr.return_value.extract_text.return_value = mock_ocr_result
            mock_parser.return_value.parse.return_value = mock_parsed

            response = client.post(
                "/api/scan-invoice",
                files={"file": ("invoice.jpg", sample_invoice_image_bytes, "image/jpeg")}
            )

        assert response.json()["status"] == "Processed"


class TestScanInvoiceV2:

    def test_v2_returns_enriched_response(self, client, sample_invoice_image_bytes):
        mock_ocr_result = OcrResult(
            raw_text="Supermercados Nacional\nRNC: 101234567",
            lines=[], overall_confidence=0.91,
        )
        mock_parsed = ParsedInvoice(
            supplier="Supermercados Nacional",
            rnc="101234567",
            date="2024-03-15",
            subtotal=1500.00,
            tax=270.00,
            total=1770.00,
        )

        with patch("app.api.routes.invoice.get_ocr_service") as mock_ocr, \
             patch("app.api.routes.invoice.get_invoice_parser") as mock_parser:

            mock_ocr.return_value.extract_text.return_value = mock_ocr_result
            mock_parser.return_value.parse.return_value = mock_parsed

            response = client.post(
                "/api/scan-invoice-v2",
                files={"file": ("invoice.jpg", sample_invoice_image_bytes, "image/jpeg")}
            )

        assert response.status_code == 200
        data = response.json()
        assert "success" in data
        assert "data" in data
        assert "processing_time_ms" in data
        assert "ocr_confidence_avg" in data

        # Nested structure
        assert "proveedor" in data["data"]
        assert "montos" in data["data"]
        assert "fecha_emision" in data["data"]

        # Backward compat flat fields
        assert "supplier" in data
        assert "rnc" in data
        assert "total" in data


class TestOcrDebug:

    def test_debug_endpoint_returns_base64(self, client, sample_invoice_image_bytes):
        mock_ocr_result = OcrResult(
            raw_text="test debug",
            lines=[{
                "text": "test", "confidence": 0.9,
                "bbox": [[10, 10], [100, 10], [100, 40], [10, 40]],
            }],
            overall_confidence=0.9,
        )

        with patch("app.api.routes.invoice.get_ocr_service") as mock_ocr:
            mock_ocr.return_value.extract_text.return_value = mock_ocr_result

            response = client.post(
                "/api/ocr/debug",
                files={"file": ("invoice.jpg", sample_invoice_image_bytes, "image/jpeg")}
            )

        assert response.status_code == 200
        data = response.json()
        assert "preprocessed_image_base64" in data
        assert "debug_image_base64" in data
        assert "ocr_lines" in data
        assert "raw_text" in data
        assert len(data["preprocessed_image_base64"]) > 100  # Base64 is non-trivial
