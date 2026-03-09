"""Endpoints de procesamiento de facturas."""

import base64
import logging
import time

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import settings
from app.models.invoice import (
    DebugResponse,
    EnrichedInvoiceResponse,
    FieldResult,
    InvoiceDataV2,
    InvoiceScanResponse,
    MontosResult,
    ProveedorResult,
    TaxIdResult,
)
from app.services.image_processor import preprocess_image
from app.services.invoice_parser import get_invoice_parser
from app.services.ocr_service import get_ocr_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["invoice"])

ALLOWED_MIME_TYPES = ["image/jpeg", "image/png", "image/jpg"]


def _validate_upload(file: UploadFile, image_bytes: bytes) -> None:
    """Valida tipo MIME y tamaño del archivo subido."""
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Tipo de archivo no permitido. Use JPEG o PNG",
        )
    if len(image_bytes) > settings.max_file_size_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"Archivo excede el tamaño máximo de {settings.MAX_FILE_SIZE_MB}MB",
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# v1 — backward compatible
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@router.post("/scan-invoice", response_model=InvoiceScanResponse)
async def scan_invoice(file: UploadFile = File(...)):
    """Procesa una imagen de factura y retorna datos estructurados (v1)."""
    image_bytes = await file.read()
    _validate_upload(file, image_bytes)

    try:
        try:
            processed_image = preprocess_image(image_bytes)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        try:
            ocr_result = get_ocr_service().extract_text(processed_image)
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))

        parsed = get_invoice_parser().parse(ocr_result)
        status = "Processed" if ocr_result.overall_confidence > 0 else "Failed"

        return InvoiceScanResponse(
            image_path=file.filename,
            raw_text=ocr_result.raw_text,
            supplier=parsed.supplier,
            rnc=parsed.rnc,
            date=parsed.date,
            subtotal=parsed.subtotal,
            tax=parsed.tax,
            total=parsed.total,
            confidence=ocr_result.overall_confidence,
            status=status,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error interno procesando factura")
        raise HTTPException(
            status_code=500, detail="Error interno del servidor"
        ) from e


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# v2 — respuesta enriquecida con confianza por campo
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@router.post("/scan-invoice-v2", response_model=EnrichedInvoiceResponse)
async def scan_invoice_v2(file: UploadFile = File(...)):
    """Procesa una factura y retorna datos enriquecidos con confianza por campo."""
    t0 = time.perf_counter()
    image_bytes = await file.read()
    _validate_upload(file, image_bytes)

    try:
        try:
            processed_image = preprocess_image(image_bytes)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        try:
            ocr_result = get_ocr_service().extract_text(processed_image)
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))

        parsed = get_invoice_parser().parse(ocr_result)
        fc = parsed.field_confidences

        status = "Processed" if ocr_result.overall_confidence > 0 else "Failed"
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        # Construir response v2
        rnc_detail = parsed.rnc_detail or {}
        rnc_fc = fc.get("rnc")
        impuesto_fc = fc.get("impuesto")

        data = InvoiceDataV2(
            numero_comprobante=FieldResult(
                value=parsed.numero_comprobante,
                confidence=fc.get("numero_comprobante", _empty_fc()).confidence,
            ),
            fecha_emision=FieldResult(
                value=parsed.date,
                confidence=fc.get("fecha", _empty_fc()).confidence,
            ),
            proveedor=ProveedorResult(
                nombre=FieldResult(
                    value=parsed.supplier,
                    confidence=fc.get("proveedor", _empty_fc()).confidence,
                ),
                rnc=TaxIdResult(
                    value=parsed.rnc,
                    confidence=fc.get("rnc", _empty_fc()).confidence,
                    valid=rnc_detail.get("valid", False) if isinstance(rnc_detail, dict) else False,
                ),
            ),
            montos=MontosResult(
                subtotal=FieldResult(
                    value=parsed.subtotal,
                    confidence=fc.get("subtotal", _empty_fc()).confidence,
                ),
                impuesto=FieldResult(
                    value=parsed.tax,
                    confidence=(impuesto_fc.confidence if impuesto_fc else 0.0),
                ),
                total=FieldResult(
                    value=parsed.total,
                    confidence=fc.get("total", _empty_fc()).confidence,
                ),
            ),
        )

        return EnrichedInvoiceResponse(
            success=True,
            data=data,
            extraction_warnings=parsed.extraction_warnings,
            ocr_confidence_avg=ocr_result.overall_confidence,
            processing_time_ms=elapsed_ms,
            # Backward compat flat fields
            image_path=file.filename,
            raw_text=ocr_result.raw_text,
            supplier=parsed.supplier,
            rnc=parsed.rnc,
            date=parsed.date,
            subtotal=parsed.subtotal,
            tax=parsed.tax,
            total=parsed.total,
            confidence=ocr_result.overall_confidence,
            status=status,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error interno procesando factura v2")
        raise HTTPException(
            status_code=500, detail="Error interno del servidor"
        ) from e


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Debug — devuelve imagen preprocesada + bboxes
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@router.post("/ocr/debug", response_model=DebugResponse)
async def ocr_debug(file: UploadFile = File(...)):
    """Endpoint de diagnóstico: devuelve imagen preprocesada y bboxes dibujados."""
    image_bytes = await file.read()
    _validate_upload(file, image_bytes)

    try:
        try:
            processed_image = preprocess_image(image_bytes)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        # Encode preprocessed image
        _, buf = cv2.imencode(".jpg", processed_image)
        preprocessed_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        try:
            ocr_result = get_ocr_service().extract_text(processed_image)
        except RuntimeError as e:
            raise HTTPException(status_code=500, detail=str(e))

        # Draw bboxes on image
        if len(processed_image.shape) == 2:
            debug_img = cv2.cvtColor(processed_image, cv2.COLOR_GRAY2BGR)
        else:
            debug_img = processed_image.copy()

        for line in ocr_result.lines:
            bbox = line.get("bbox", [])
            text = line.get("text", "")
            conf = line.get("confidence", 0)
            if bbox and len(bbox) >= 4:
                pts = np.array(bbox, dtype=np.int32)
                color = (0, 255, 0) if conf >= 0.7 else (0, 165, 255)
                cv2.polylines(debug_img, [pts], True, color, 2)
                # Label
                label = f"{text[:30]} ({conf:.2f})"
                origin = (int(bbox[0][0]), max(0, int(bbox[0][1]) - 5))
                cv2.putText(
                    debug_img, label, origin,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
                )

        _, dbuf = cv2.imencode(".jpg", debug_img)
        debug_b64 = base64.b64encode(dbuf.tobytes()).decode("utf-8")

        return DebugResponse(
            preprocessed_image_base64=preprocessed_b64,
            debug_image_base64=debug_b64,
            ocr_lines=ocr_result.lines,
            raw_text=ocr_result.raw_text,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error en endpoint debug OCR")
        raise HTTPException(
            status_code=500, detail="Error interno del servidor"
        ) from e


def _empty_fc():
    """Helper: retorna un FieldWithConfidence-like con confidence=0."""
    from app.services.invoice_parser import FieldWithConfidence
    return FieldWithConfidence()
