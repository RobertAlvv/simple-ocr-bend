"""Extracción de campos de factura por proximidad espacial de bboxes OCR.

Usa las coordenadas de bounding box de PaddleOCR para asociar etiquetas
(anclas) con sus valores adyacentes, eliminando la confusión de campos
que ocurre con extracción puramente basada en texto plano.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ── Definición de anclas ─────────────────────────────────────────────

ANCHOR_DEFINITIONS: dict[str, list[str]] = {
    "rnc": ["rnc", "r.n.c", "nit", "ruc", "cédula", "cedula", "nif"],
    "ncf": ["ncf", "n.c.f", "comprobante", "no. comprobante", "no.comprobante"],
    "fecha": ["fecha", "date", "emisión", "emision", "emitido"],
    "total": ["total", "total a pagar", "monto total", "gran total"],
    "subtotal": ["subtotal", "sub-total", "sub total", "neto"],
    "impuesto": ["itbis", "iva", "igv", "impuesto", "tax", "i.t.b.i.s"],
    "proveedor": ["razón social", "razon social", "nombre", "empresa", "emisor"],
}

# Aplanar todas las anclas para detección rápida
_ALL_ANCHOR_TEXTS: set[str] = set()
for _variants in ANCHOR_DEFINITIONS.values():
    _ALL_ANCHOR_TEXTS.update(v.lower() for v in _variants)

# Tolerancias de búsqueda (px)
_Y_TOLERANCE_RIGHT = 15   # banda Y para buscar a la derecha
_X_TOLERANCE_BELOW = 30   # banda X para buscar debajo


@dataclass
class OcrBox:
    """Representa un texto OCR con su posición espacial."""

    text: str
    confidence: float
    bbox: list[list[float]]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    cx: float = 0.0
    cy: float = 0.0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0

    def __post_init__(self) -> None:
        if self.bbox and len(self.bbox) >= 4:
            xs = [p[0] for p in self.bbox]
            ys = [p[1] for p in self.bbox]
            self.x_min = min(xs)
            self.x_max = max(xs)
            self.y_min = min(ys)
            self.y_max = max(ys)
            self.cx = (self.x_min + self.x_max) / 2
            self.cy = (self.y_min + self.y_max) / 2


@dataclass
class ExtractedField:
    """Campo extraído con metadatos de confianza y origen."""

    value: str
    confidence: float
    bbox: list[list[float]]
    inferred: bool = False  # True si no se encontró por ancla directa


def _is_anchor_text(text: str) -> bool:
    """Verifica si un texto es una etiqueta ancla conocida."""
    clean = text.lower().strip().rstrip(":")
    return clean in _ALL_ANCHOR_TEXTS


def _euclidean_distance(box1: OcrBox, box2: OcrBox) -> float:
    """Distancia euclidiana entre centros de dos bboxes."""
    return math.sqrt((box1.cx - box2.cx) ** 2 + (box1.cy - box2.cy) ** 2)


def _extract_inline_value(text: str, anchor_variant: str) -> str | None:
    """Extrae valor que está en la misma línea que el ancla.

    Ejemplo: 'RNC: 101234567' → '101234567'
    """
    lower = text.lower()
    idx = lower.find(anchor_variant.lower())
    if idx == -1:
        return None

    remainder = text[idx + len(anchor_variant):].strip()
    # Limpiar separadores comunes
    remainder = remainder.lstrip(":").lstrip("#").lstrip("-").strip()

    if not remainder:
        return None

    return remainder


def _find_matching_anchor(text: str) -> tuple[str, str] | None:
    """Busca qué campo ancla coincide con el texto.

    Prefiere la variante más larga para evitar que 'total' coincida con 'subtotal'.

    Returns:
        Tuple (field_name, matched_variant) o None.
    """
    lower = text.lower().strip()
    best_match: tuple[str, str] | None = None
    best_len = 0

    for field_name, variants in ANCHOR_DEFINITIONS.items():
        for variant in variants:
            if variant.lower() in lower and len(variant) > best_len:
                best_match = (field_name, variant)
                best_len = len(variant)

    return best_match


def _parse_boxes(ocr_lines: list[dict]) -> list[OcrBox]:
    """Convierte líneas OCR crudas a objetos OcrBox."""
    boxes: list[OcrBox] = []
    for line in ocr_lines:
        bbox = line.get("bbox", [])
        if not bbox or not isinstance(bbox, list) or len(bbox) < 4:
            continue
        boxes.append(OcrBox(
            text=line.get("text", ""),
            confidence=line.get("confidence", 0.0),
            bbox=bbox,
        ))
    return boxes


def extract_fields_by_spatial_proximity(
    ocr_lines: list[dict],
    image_shape: tuple[int, ...] | None = None,
) -> dict[str, ExtractedField]:
    """Extrae campos de factura usando proximidad espacial de bboxes.

    Estrategia:
    1. Identificar bboxes que contienen texto ancla (e.g., "RNC", "Total").
    2. Para cada ancla, buscar el valor asociado:
       a. Primero: valor inline (misma línea, después del ancla).
       b. Segundo: bbox más cercano a la DERECHA (misma banda Y ± tolerancia).
       c. Tercero: bbox más cercano DEBAJO (misma banda X ± tolerancia).
    3. El valor candidato no puede ser otra ancla.

    Args:
        ocr_lines: Lista de dicts con {text, confidence, bbox}.
        image_shape: Tupla (height, width, ...) de la imagen original.

    Returns:
        Dict field_name → ExtractedField.
    """
    boxes = _parse_boxes(ocr_lines)
    if not boxes:
        return {}

    results: dict[str, ExtractedField] = {}

    for anchor_box in boxes:
        match = _find_matching_anchor(anchor_box.text)
        if not match:
            continue

        field_name, matched_variant = match

        # Si ya encontramos este campo, mantener el de mayor confianza
        if field_name in results and results[field_name].confidence >= anchor_box.confidence:
            continue

        # ── Intentar valor inline ────────────────────────────────────
        inline_val = _extract_inline_value(anchor_box.text, matched_variant)
        if inline_val:
            results[field_name] = ExtractedField(
                value=inline_val,
                confidence=anchor_box.confidence,
                bbox=anchor_box.bbox,
                inferred=False,
            )
            continue

        # ── Buscar a la DERECHA (misma banda Y) ─────────────────────
        candidates_right: list[tuple[float, OcrBox]] = []
        for other in boxes:
            if other is anchor_box:
                continue
            if _is_anchor_text(other.text):
                continue
            # Mismo rango Y (± tolerancia)
            if abs(other.cy - anchor_box.cy) > _Y_TOLERANCE_RIGHT:
                continue
            # Debe estar a la derecha
            if other.x_min <= anchor_box.x_max:
                continue
            dist = _euclidean_distance(anchor_box, other)
            candidates_right.append((dist, other))

        if candidates_right:
            candidates_right.sort(key=lambda x: x[0])
            best = candidates_right[0][1]
            results[field_name] = ExtractedField(
                value=best.text.strip(),
                confidence=best.confidence,
                bbox=best.bbox,
                inferred=False,
            )
            continue

        # ── Fallback: buscar DEBAJO (misma banda X) ─────────────────
        candidates_below: list[tuple[float, OcrBox]] = []
        for other in boxes:
            if other is anchor_box:
                continue
            if _is_anchor_text(other.text):
                continue
            # Mismo rango X (± tolerancia)
            if abs(other.cx - anchor_box.cx) > _X_TOLERANCE_BELOW:
                continue
            # Debe estar debajo
            if other.y_min <= anchor_box.y_max:
                continue
            dist = _euclidean_distance(anchor_box, other)
            candidates_below.append((dist, other))

        if candidates_below:
            candidates_below.sort(key=lambda x: x[0])
            best = candidates_below[0][1]
            results[field_name] = ExtractedField(
                value=best.text.strip(),
                confidence=best.confidence,
                bbox=best.bbox,
                inferred=False,
            )

    return results
