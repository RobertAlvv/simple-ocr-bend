from uuid import uuid4

from pydantic import BaseModel, ConfigDict


class OcrLine(BaseModel):
    """Una línea de texto detectada por OCR con su confianza y coordenadas."""

    text: str
    confidence: float
    bbox: list[list[float]]


class InvoiceScanResponse(BaseModel):
    """Respuesta estructurada del escaneo de una factura (v1 — backward compat)."""

    id: str = None  # type: ignore[assignment]
    image_path: str | None = None
    raw_text: str | None = None
    supplier: str | None = None
    rnc: str | None = None
    date: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    confidence: float | None = None
    status: str = "Pending"

    model_config = ConfigDict(from_attributes=True)

    def __init__(self, **data):
        if "id" not in data or data["id"] is None:
            data["id"] = str(uuid4())
        super().__init__(**data)


# ── Modelos enriquecidos (v2) ────────────────────────────────────────

class FieldResult(BaseModel):
    """Un campo extraído con su confianza."""

    value: object = None
    confidence: float = 0.0


class TaxIdResult(BaseModel):
    """RNC/NIT/RFC con validación."""

    value: str | None = None
    confidence: float = 0.0
    valid: bool = False


class ProveedorResult(BaseModel):
    """Datos del proveedor extraídos."""

    nombre: FieldResult = FieldResult()
    rnc: TaxIdResult = TaxIdResult()


class MontosResult(BaseModel):
    """Montos de la factura."""

    subtotal: FieldResult = FieldResult()
    impuesto: FieldResult = FieldResult()
    total: FieldResult = FieldResult()


class InvoiceDataV2(BaseModel):
    """Datos estructurados de la factura (v2)."""

    numero_comprobante: FieldResult = FieldResult()
    fecha_emision: FieldResult = FieldResult()
    proveedor: ProveedorResult = ProveedorResult()
    montos: MontosResult = MontosResult()


class EnrichedInvoiceResponse(BaseModel):
    """Respuesta enriquecida del escaneo (v2) con confianza por campo."""

    success: bool = True
    data: InvoiceDataV2 = InvoiceDataV2()
    extraction_warnings: list[str] = []
    ocr_confidence_avg: float = 0.0
    processing_time_ms: float = 0.0

    # Backward compat — campos planos también presentes
    id: str = None  # type: ignore[assignment]
    image_path: str | None = None
    raw_text: str | None = None
    supplier: str | None = None
    rnc: str | None = None
    date: str | None = None
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    confidence: float | None = None
    status: str = "Pending"

    model_config = ConfigDict(from_attributes=True)

    def __init__(self, **data):
        if "id" not in data or data["id"] is None:
            data["id"] = str(uuid4())
        super().__init__(**data)


class DebugResponse(BaseModel):
    """Respuesta del endpoint de debug con imágenes base64."""

    preprocessed_image_base64: str
    debug_image_base64: str
    ocr_lines: list[dict]
    raw_text: str


class ErrorResponse(BaseModel):
    """Modelo de error estándar para respuestas de la API."""

    detail: str
    code: str
