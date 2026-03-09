"""Parser de facturas para extraer campos estructurados del texto OCR.

Incluye dos estrategias:
  - RegexInvoiceParser: (legacy) extracción por regex sobre texto plano.
  - SpatialInvoiceParser: (nuevo) extracción espacial por bbox con fallback regex.
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from app.services.field_normalizers import (
    normalize_amount,
    normalize_date,
    normalize_tax_id,
    validate_amounts,
)
from app.services.ocr_service import OcrResult
from app.services.spatial_extractor import (
    ExtractedField,
    extract_fields_by_spatial_proximity,
)

logger = logging.getLogger(__name__)


@dataclass
class FieldWithConfidence:
    """Un campo extraído con su valor y puntuación de confianza."""

    value: object = None
    confidence: float = 0.0
    raw: str | None = None
    ocr_corrected: bool = False
    inferred: bool = False


@dataclass
class ParsedInvoice:
    """Datos estructurados extraídos de una factura."""

    supplier: str | None = None
    rnc: str | None = None
    date: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None

    # Campos extendidos (v2)
    numero_comprobante: str | None = None
    rnc_detail: dict | None = None  # {value, type, valid, ocr_corrected}
    extraction_warnings: list[str] = field(default_factory=list)
    field_confidences: dict[str, FieldWithConfidence] = field(default_factory=dict)


class InvoiceParserStrategy(ABC):
    """Interfaz abstracta para estrategias de parsing de facturas."""

    @abstractmethod
    def parse(self, ocr_result: OcrResult) -> ParsedInvoice:
        """Extrae campos estructurados de un resultado OCR."""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# RegexInvoiceParser — legacy, mantenido para backward compatibility
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class RegexInvoiceParser(InvoiceParserStrategy):
    """Parser basado en regex y heurísticas para facturas dominicanas."""

    _SUPPLIER_SKIP_KEYWORDS = [
        "RNC", "ITBIS", "Total", "Subtotal", "Fecha", "Factura", "$", "RD",
    ]

    def parse(self, ocr_result: OcrResult) -> ParsedInvoice:
        """Extrae campos de factura usando regex sobre el texto OCR."""
        text = ocr_result.raw_text
        lines = ocr_result.lines

        return ParsedInvoice(
            rnc=self._extract_rnc(text),
            supplier=self._extract_supplier(lines),
            date=self._extract_date(text),
            subtotal=self._extract_amount(
                text,
                ["Subtotal", "Sub-Total", "Sub Total", "SUBTOTAL"],
            ),
            tax=self._extract_amount(
                text,
                ["ITBIS", "IVA", "Impuesto", "TAX", r"I\.T\.B\.I\.S"],
            ),
            total=self._extract_total(text),
        )

    @staticmethod
    def _extract_rnc(text: str) -> str | None:
        """Extrae RNC del texto plano."""
        match = re.search(r"RNC[:\s#]*(\d{9})", text, re.IGNORECASE)
        if match:
            return match.group(1)
        match = re.search(r"\b(\d{9})\b", text)
        if match:
            return match.group(1)
        return None

    @classmethod
    def _extract_supplier(cls, lines: list[dict]) -> str | None:
        """Extrae nombre del proveedor de las primeras líneas."""
        candidates = lines[:5]
        for line in candidates:
            if line.get("confidence", 0) < 0.6:
                continue
            text = line.get("text", "").strip()
            if not text:
                continue
            if re.fullmatch(r"[\d\s.,/$-]+", text):
                continue
            if any(kw.lower() in text.lower() for kw in cls._SUPPLIER_SKIP_KEYWORDS):
                continue
            return text
        return None

    @staticmethod
    def _extract_date(text: str) -> str | None:
        """Extrae fecha con regex."""
        patterns = [
            r"\b(\d{2}[/-]\d{2}[/-]\d{4})\b",
            r"\b(\d{4}-\d{2}-\d{2})\b",
            r"Fecha[:\s]*(\d{2}[/-]\d{2}[/-]\d{4})",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    @classmethod
    def _extract_amount(cls, text: str, keywords: list[str]) -> float | None:
        """Extrae un monto asociado a keywords."""
        joined = "|".join(keywords)
        pattern = (
            rf"(?:{joined})"
            r"[:\s$RD]*"
            r"([0-9]+(?:[,\.][0-9]{1,3})*(?:[,\.][0-9]{2})?)"
        )
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return normalize_amount(match.group(1))
        return None

    @classmethod
    def _extract_total(cls, text: str) -> float | None:
        """Busca todos los matches de Total y retorna el último."""
        keywords = ["Total", "TOTAL", "Monto Total", "Importe Total"]
        joined = "|".join(keywords)
        pattern = (
            rf"(?:{joined})"
            r"[:\s$RD]*"
            r"([0-9]+(?:[,\.][0-9]{1,3})*(?:[,\.][0-9]{2})?)"
        )
        matches = list(re.finditer(pattern, text, re.IGNORECASE))
        if matches:
            return normalize_amount(matches[-1].group(1))
        return None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SpatialInvoiceParser — extracción por bbox + fallback regex
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class SpatialInvoiceParser(InvoiceParserStrategy):
    """Parser que usa coordenadas bbox para asociar anclas con valores."""

    _CONFIDENCE_PENALTY_INFERRED = 0.15
    _CONFIDENCE_PENALTY_OCR_CORRECTED = 0.10

    def __init__(self) -> None:
        self._regex_fallback = RegexInvoiceParser()

    def parse(self, ocr_result: OcrResult) -> ParsedInvoice:
        """Extrae campos por proximidad espacial, con fallback regex."""
        spatial = extract_fields_by_spatial_proximity(ocr_result.lines)

        # Fallback regex para campos no encontrados espacialmente
        regex_result = self._regex_fallback.parse(ocr_result)

        result = ParsedInvoice()
        fc: dict[str, FieldWithConfidence] = {}

        # ── RNC ──────────────────────────────────────────────────────
        result.rnc, fc["rnc"] = self._resolve_rnc(spatial, regex_result)

        # ── NCF / Número de comprobante ──────────────────────────────
        result.numero_comprobante, fc["numero_comprobante"] = (
            self._resolve_ncf(spatial)
        )

        # ── Proveedor ────────────────────────────────────────────────
        result.supplier, fc["proveedor"] = self._resolve_supplier(
            spatial, regex_result, ocr_result.lines,
        )

        # ── Fecha ────────────────────────────────────────────────────
        result.date, fc["fecha"] = self._resolve_date(spatial, regex_result)

        # ── Montos ───────────────────────────────────────────────────
        result.subtotal, fc["subtotal"] = self._resolve_amount(
            spatial, "subtotal", regex_result.subtotal,
        )
        result.tax, fc["impuesto"] = self._resolve_amount(
            spatial, "impuesto", regex_result.tax,
        )
        result.total, fc["total"] = self._resolve_amount(
            spatial, "total", regex_result.total,
        )

        # ── Validación cruzada ───────────────────────────────────────
        result.extraction_warnings = validate_amounts(
            result.subtotal, result.tax, result.total,
        )

        result.field_confidences = fc
        return result

    # ── Resolución de campos individuales ────────────────────────────

    def _resolve_rnc(
        self,
        spatial: dict[str, ExtractedField],
        regex_result: ParsedInvoice,
    ) -> tuple[str | None, FieldWithConfidence]:
        """Resuelve RNC desde spatial o regex, normalizando."""
        raw = None
        confidence = 0.0
        inferred = False

        if "rnc" in spatial:
            raw = spatial["rnc"].value
            confidence = spatial["rnc"].confidence
            inferred = spatial["rnc"].inferred
        elif regex_result.rnc:
            raw = regex_result.rnc
            confidence = 0.70  # lower confidence for regex fallback
            inferred = True

        if not raw:
            return None, FieldWithConfidence()

        normalized = normalize_tax_id(raw, "DO")
        ocr_corrected = normalized.get("ocr_corrected", False)

        # Ajustar confianza
        adj_conf = confidence
        if inferred:
            adj_conf -= self._CONFIDENCE_PENALTY_INFERRED
        if ocr_corrected:
            adj_conf -= self._CONFIDENCE_PENALTY_OCR_CORRECTED
        adj_conf = max(0.0, round(adj_conf, 4))

        result_val = normalized.get("value")
        return result_val, FieldWithConfidence(
            value=result_val,
            confidence=adj_conf,
            raw=raw,
            ocr_corrected=ocr_corrected,
            inferred=inferred,
        )

    def _resolve_ncf(
        self, spatial: dict[str, ExtractedField],
    ) -> tuple[str | None, FieldWithConfidence]:
        """Resuelve NCF/número de comprobante desde spatial."""
        if "ncf" not in spatial:
            return None, FieldWithConfidence()

        sf = spatial["ncf"]
        return sf.value, FieldWithConfidence(
            value=sf.value,
            confidence=round(sf.confidence, 4),
            raw=sf.value,
            inferred=sf.inferred,
        )

    def _resolve_supplier(
        self,
        spatial: dict[str, ExtractedField],
        regex_result: ParsedInvoice,
        ocr_lines: list[dict],
    ) -> tuple[str | None, FieldWithConfidence]:
        """Resuelve proveedor desde spatial, regex, o primera línea."""
        if "proveedor" in spatial:
            sf = spatial["proveedor"]
            return sf.value, FieldWithConfidence(
                value=sf.value,
                confidence=round(sf.confidence, 4),
                raw=sf.value,
                inferred=sf.inferred,
            )

        if regex_result.supplier:
            return regex_result.supplier, FieldWithConfidence(
                value=regex_result.supplier,
                confidence=0.65,
                raw=regex_result.supplier,
                inferred=True,
            )

        return None, FieldWithConfidence()

    def _resolve_date(
        self,
        spatial: dict[str, ExtractedField],
        regex_result: ParsedInvoice,
    ) -> tuple[str | None, FieldWithConfidence]:
        """Resuelve fecha y normaliza a ISO 8601."""
        raw = None
        confidence = 0.0
        inferred = False

        if "fecha" in spatial:
            raw = spatial["fecha"].value
            confidence = spatial["fecha"].confidence
            inferred = spatial["fecha"].inferred
        elif regex_result.date:
            raw = regex_result.date
            confidence = 0.70
            inferred = True

        if not raw:
            return None, FieldWithConfidence()

        normalized = normalize_date(raw)
        return normalized or raw, FieldWithConfidence(
            value=normalized or raw,
            confidence=max(0.0, round(
                confidence - (self._CONFIDENCE_PENALTY_INFERRED if inferred else 0),
                4,
            )),
            raw=raw,
            inferred=inferred,
        )

    def _resolve_amount(
        self,
        spatial: dict[str, ExtractedField],
        field_name: str,
        regex_fallback: float | None,
    ) -> tuple[float | None, FieldWithConfidence]:
        """Resuelve un monto desde spatial o fallback regex."""
        if field_name in spatial:
            sf = spatial[field_name]
            val = normalize_amount(sf.value)
            if val is not None:
                return val, FieldWithConfidence(
                    value=val,
                    confidence=round(sf.confidence, 4),
                    raw=sf.value,
                    inferred=sf.inferred,
                )

        if regex_fallback is not None:
            return regex_fallback, FieldWithConfidence(
                value=regex_fallback,
                confidence=0.65,
                raw=str(regex_fallback),
                inferred=True,
            )

        return None, FieldWithConfidence()


def get_invoice_parser() -> InvoiceParserStrategy:
    """Retorna la estrategia de parsing activa (SpatialInvoiceParser)."""
    return SpatialInvoiceParser()
