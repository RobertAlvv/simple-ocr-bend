import pytest
import numpy as np
import cv2
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="session")
def test_client():
    """Cliente de prueba FastAPI reutilizable en toda la sesión."""
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def sample_invoice_image_bytes() -> bytes:
    """Genera una imagen de factura simulada con texto usando OpenCV."""
    img = np.ones((800, 600, 3), dtype=np.uint8) * 255  # fondo blanco

    lines = [
        ("Supermercados Nacional S.A.", (50, 60),  0.8),
        ("RNC: 101234567",              (50, 110), 0.7),
        ("Fecha: 15/03/2024",           (50, 160), 0.7),
        ("Subtotal: RD$ 1,500.00",      (50, 300), 0.6),
        ("ITBIS: RD$ 270.00",           (50, 350), 0.6),
        ("Total: RD$ 1,770.00",         (50, 400), 0.8),
    ]

    for text, pos, scale in lines:
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), 2, cv2.LINE_AA)

    _, buffer = cv2.imencode('.jpg', img)
    return buffer.tobytes()


@pytest.fixture(scope="session")
def sample_invoice_image_path(tmp_path_factory, sample_invoice_image_bytes) -> str:
    """Guarda la imagen simulada en disco y retorna su path."""
    path = tmp_path_factory.mktemp("fixtures") / "invoice_sample.jpg"
    path.write_bytes(sample_invoice_image_bytes)
    return str(path)


@pytest.fixture
def mock_ocr_result():
    """OcrResult simulado con bboxes realistas para una factura 800x600."""
    from app.services.ocr_service import OcrResult
    return OcrResult(
        raw_text="""Supermercados Nacional S.A.
RNC: 101234567
Fecha: 15/03/2024
Subtotal: RD$ 1,500.00
ITBIS: RD$ 270.00
Total: RD$ 1,770.00""",
        lines=[
            {
                "text": "Supermercados Nacional S.A.",
                "confidence": 0.95,
                "bbox": [[50, 35], [430, 35], [430, 65], [50, 65]],
            },
            {
                "text": "RNC: 101234567",
                "confidence": 0.92,
                "bbox": [[50, 85], [280, 85], [280, 115], [50, 115]],
            },
            {
                "text": "Fecha: 15/03/2024",
                "confidence": 0.91,
                "bbox": [[50, 135], [300, 135], [300, 165], [50, 165]],
            },
            {
                "text": "Subtotal: RD$ 1,500.00",
                "confidence": 0.89,
                "bbox": [[50, 275], [370, 275], [370, 305], [50, 305]],
            },
            {
                "text": "ITBIS: RD$ 270.00",
                "confidence": 0.88,
                "bbox": [[50, 325], [320, 325], [320, 355], [50, 355]],
            },
            {
                "text": "Total: RD$ 1,770.00",
                "confidence": 0.90,
                "bbox": [[50, 375], [340, 375], [340, 405], [50, 405]],
            },
        ],
        overall_confidence=0.91,
    )


@pytest.fixture
def mock_ocr_result_spatial():
    """OcrResult con anclas y valores en bboxes SEPARADOS (para test espacial)."""
    from app.services.ocr_service import OcrResult
    return OcrResult(
        raw_text="RNC\n101234567\nFecha\n15/03/2024\nSubtotal\n1,500.00\nITBIS\n270.00\nTotal\n1,770.00",
        lines=[
            {
                "text": "RNC",
                "confidence": 0.95,
                "bbox": [[50, 85], [100, 85], [100, 115], [50, 115]],
            },
            {
                "text": "101234567",
                "confidence": 0.93,
                "bbox": [[120, 85], [250, 85], [250, 115], [120, 115]],
            },
            {
                "text": "Fecha",
                "confidence": 0.91,
                "bbox": [[50, 135], [130, 135], [130, 165], [50, 165]],
            },
            {
                "text": "15/03/2024",
                "confidence": 0.90,
                "bbox": [[150, 135], [300, 135], [300, 165], [150, 165]],
            },
            {
                "text": "Subtotal",
                "confidence": 0.89,
                "bbox": [[50, 275], [170, 275], [170, 305], [50, 305]],
            },
            {
                "text": "1,500.00",
                "confidence": 0.88,
                "bbox": [[200, 275], [330, 275], [330, 305], [200, 305]],
            },
            {
                "text": "ITBIS",
                "confidence": 0.88,
                "bbox": [[50, 325], [130, 325], [130, 355], [50, 355]],
            },
            {
                "text": "270.00",
                "confidence": 0.87,
                "bbox": [[200, 325], [310, 325], [310, 355], [200, 355]],
            },
            {
                "text": "Total",
                "confidence": 0.92,
                "bbox": [[50, 375], [140, 375], [140, 405], [50, 405]],
            },
            {
                "text": "1,770.00",
                "confidence": 0.91,
                "bbox": [[200, 375], [340, 375], [340, 405], [200, 405]],
            },
        ],
        overall_confidence=0.90,
    )
