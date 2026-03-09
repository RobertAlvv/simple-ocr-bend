"""Servicio OCR usando PaddleOCR para extracción de texto de imágenes."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

# Desactivar chequeo de conectividad de PaddleX al importar paddleocr
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

if TYPE_CHECKING:
    from paddleocr import PaddleOCR

logger = logging.getLogger(__name__)


@dataclass
class OcrResult:
    """Resultado de la extracción OCR de una imagen."""

    raw_text: str = ""
    lines: list[dict] = field(default_factory=list)
    overall_confidence: float = 0.0


class OcrService:
    """Servicio singleton que encapsula PaddleOCR."""

    _instance: OcrService | None = None

    def __init__(self) -> None:
        from paddleocr import PaddleOCR

        logger.info("Inicializando PaddleOCR (lang='es', use_angle_cls=True, use_textline_orientation=True)...")
        self._ocr: PaddleOCR = PaddleOCR(
            use_angle_cls=True,
            use_textline_orientation=True,
            lang="es",
        )
        logger.info("PaddleOCR inicializado correctamente.")

    @classmethod
    def get_instance(cls) -> OcrService:
        """Retorna la instancia singleton del servicio OCR."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def extract_text(self, image: np.ndarray) -> OcrResult:
        """Ejecuta OCR sobre una imagen preprocesada.

        Args:
            image: Imagen como np.ndarray (escala de grises o color).

        Returns:
            OcrResult con el texto extraído, líneas individuales y confianza.

        Raises:
            RuntimeError: Si PaddleOCR falla durante el procesamiento.
        """
        try:
            result = self._ocr.ocr(image, cls=True)
        except Exception as e:
            raise RuntimeError(f"Error en OCR: {e}") from e

        # PaddleOCR retorna None o lista vacía si no detecta texto
        if not result or not result[0]:
            return OcrResult(raw_text="", lines=[], overall_confidence=0.0)

        lines: list[dict] = []
        texts: list[str] = []
        confidences: list[float] = []

        for line in result[0]:
            bbox = line[0]
            text = line[1][0]
            confidence = float(line[1][1])

            lines.append({
                "text": text,
                "confidence": confidence,
                "bbox": bbox,
            })
            texts.append(text)

            # Solo considerar líneas con confianza >= 0.5 para el promedio
            if confidence >= 0.5:
                confidences.append(confidence)

        raw_text = "\n".join(texts)
        overall_confidence = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )

        return OcrResult(
            raw_text=raw_text,
            lines=lines,
            overall_confidence=round(overall_confidence, 4),
        )


def get_ocr_service() -> OcrService:
    """Retorna la instancia singleton del servicio OCR.

    Usada en el lifespan de FastAPI para warm-up del modelo.
    """
    return OcrService.get_instance()
