# simple_ocr_bend

API backend para extracción de datos de facturas dominicanas mediante OCR.  
Construido con **FastAPI + PaddleOCR + OpenCV**.

---

## Características

- **Extracción v1** (campos planos) y **v2** (enriquecida con confianza por campo)
- Pipeline de preprocesamiento de imágenes de 5 pasos (perspectiva, skew, resolución, CLAHE, denoising)
- Extracción espacial por proximidad de bounding boxes (no solo regex)
- Normalización de RNC/NIT/RFC con corrección de errores OCR
- Normalización de montos (formatos US, EU, RD$) y fechas (ISO 8601)
- Validación cruzada automática de montos (subtotal + impuesto ≈ total)
- Endpoint de diagnóstico con imágenes preprocesadas en base64
- 118 tests unitarios y de integración

---

## Setup Local (sin Docker)

### Requisitos
- Python 3.11+
- pip

### Instalación
```bash
git clone <repo>
cd simple_ocr_bend
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows
pip install -r requirements.txt
cp .env.example .env
```

### Correr en desarrollo
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

---

## Setup con Docker (recomendado)

```bash
cp .env.example .env
docker-compose up --build
```

La primera vez descarga los modelos PaddleOCR (~150MB).  
Los modelos se cachean en el volumen `paddle_models` para no re-descargarse en rebuilds.

---

## Endpoints

### GET /health

```bash
curl http://localhost:8000/health
# {"status": "ok", "version": "1.0.0"}
```

### POST /api/scan-invoice (v1)

Recibe una imagen de factura y retorna datos estructurados planos.

**Request**
```
Content-Type: multipart/form-data
Campo: file (image/jpeg o image/png, máximo 10MB)
```

**Ejemplo con curl**
```bash
curl -X POST http://localhost:8000/api/scan-invoice \
  -F "file=@factura.jpg" \
  -H "accept: application/json"
```

**Response 200**
```json
{
  "id":         "550e8400-e29b-41d4-a716-446655440000",
  "image_path": "factura.jpg",
  "raw_text":   "Supermercados Nacional S.A.\nRNC: 101234567\n...",
  "supplier":   "Supermercados Nacional S.A.",
  "rnc":        "101234567",
  "date":       "15/03/2024",
  "subtotal":   1500.00,
  "tax":        270.00,
  "total":      1770.00,
  "confidence": 0.91,
  "status":     "Processed"
}
```

### POST /api/scan-invoice-v2 (v2 — enriquecida)

Misma entrada que v1. Retorna datos enriquecidos con confianza por campo, validación de RNC, NCF, y warnings.

```bash
curl -X POST http://localhost:8000/api/scan-invoice-v2 \
  -F "file=@factura.jpg" \
  -H "accept: application/json"
```

**Response 200**
```json
{
  "success": true,
  "data": {
    "numero_comprobante": { "value": "B0100000001", "confidence": 0.88 },
    "fecha_emision":      { "value": "2024-03-15",  "confidence": 0.91 },
    "proveedor": {
      "nombre": { "value": "Supermercados Nacional S.A.", "confidence": 0.95 },
      "rnc":    { "value": "101234567", "confidence": 0.92, "valid": true }
    },
    "montos": {
      "subtotal":  { "value": 1500.00, "confidence": 0.89 },
      "impuesto":  { "value": 270.00,  "confidence": 0.88 },
      "total":     { "value": 1770.00, "confidence": 0.90 }
    }
  },
  "extraction_warnings": [],
  "ocr_confidence_avg": 0.91,
  "processing_time_ms": 342.5,
  "id":         "550e8400-...",
  "supplier":   "Supermercados Nacional S.A.",
  "rnc":        "101234567",
  "date":       "2024-03-15",
  "subtotal":   1500.00,
  "tax":        270.00,
  "total":      1770.00,
  "confidence": 0.91,
  "status":     "Processed"
}
```

### POST /api/ocr/debug

Endpoint de diagnóstico. Retorna la imagen preprocesada y bounding boxes dibujados en base64.

```bash
curl -X POST http://localhost:8000/api/ocr/debug \
  -F "file=@factura.jpg" \
  -H "accept: application/json"
```

**Response 200**
```json
{
  "preprocessed_image_base64": "...",
  "debug_image_base64": "...",
  "ocr_lines": [...],
  "raw_text": "..."
}
```

### Códigos de error

| Código | Descripción                              |
|--------|------------------------------------------|
| 400    | Tipo de archivo no permitido             |
| 400    | Imagen inválida o corrupta               |
| 400    | Archivo excede tamaño máximo             |
| 422    | Campo `file` faltante en el request      |
| 500    | Error interno del servidor               |

---

## Variables de Entorno

| Variable             | Default          | Descripción                         |
|----------------------|------------------|-------------------------------------|
| HOST                 | 0.0.0.0          | Host del servidor                   |
| PORT                 | 8000             | Puerto del servidor                 |
| DEBUG                | true             | Modo debug                          |
| MAX_FILE_SIZE_MB     | 10               | Tamaño máximo de imagen en MB       |
| ALLOWED_EXTENSIONS   | jpg,jpeg,png     | Extensiones permitidas              |
| OCR_LANG             | es               | Idioma del motor OCR                |

---

## Tests

```bash
# Todos los tests (118 tests)
pytest tests/ -v

# Por módulo
pytest tests/test_api.py -v               # API endpoints (v1, v2, debug)
pytest tests/test_invoice_parser.py -v     # Regex + Spatial parsers
pytest tests/test_field_normalizers.py -v  # Normalización de montos/fechas/RNC
pytest tests/test_spatial_extractor.py -v  # Extracción por bounding box
pytest tests/test_image_processor.py -v    # Pipeline de preprocesamiento

# Con cobertura
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## Swagger UI

Documentación interactiva disponible en:  
`http://localhost:8000/docs`

---

## Arquitectura

```
POST /api/scan-invoice        POST /api/scan-invoice-v2
        │                              │
        ▼                              ▼
image_processor.py   → Pipeline de 5 pasos:
  1. Corrección de perspectiva (bordes del documento)
  2. Corrección de skew (HoughLinesP)
  3. Normalización de resolución (mín 1500px)
  4. Mejora de contraste (CLAHE en canal L)
  5. Reducción de ruido (fastNlMeansDenoising)
        │
        ▼
ocr_service.py       → PaddleOCR (singleton, angle_cls, lang=es)
        │
        ├──▶ spatial_extractor.py   → Asocia anclas a valores por proximidad bbox
        │       (inline → derecha → debajo)
        │
        ├──▶ field_normalizers.py   → Normaliza montos, fechas, RNC
        │       (corrección OCR, validación cruzada)
        │
        ▼
invoice_parser.py    → Strategy pattern:
  ├─ RegexInvoiceParser    (v1 legacy, regex puro)
  └─ SpatialInvoiceParser  (v2, bbox + fallback regex + normalización)
        │
        ▼
InvoiceScanResponse (v1)  /  EnrichedInvoiceResponse (v2)
```

---

## Estructura del Proyecto

```
app/
├── __init__.py
├── main.py                    # FastAPI entrypoint, CORS, lifespan
├── api/
│   └── routes/
│       └── invoice.py         # Endpoints: scan-invoice, scan-invoice-v2, ocr/debug
├── core/
│   └── config.py              # Settings (pydantic-settings + .env)
├── models/
│   └── invoice.py             # Pydantic response models (v1, v2, debug, error)
└── services/
    ├── ocr_service.py         # PaddleOCR singleton wrapper
    ├── image_processor.py     # Pipeline de preprocesamiento (5 pasos)
    ├── invoice_parser.py      # Regex + Spatial parser strategies
    ├── spatial_extractor.py   # Extracción por proximidad de bboxes
    └── field_normalizers.py   # Normalización de montos, fechas, RNC/NIT/RFC
tests/
├── conftest.py                # Fixtures compartidos (TestClient, mock images)
├── test_api.py                # Tests de endpoints (v1, v2, debug, validación)
├── test_image_processor.py    # Tests del pipeline de preprocesamiento
├── test_invoice_parser.py     # Tests de ambos parsers
├── test_spatial_extractor.py  # Tests de extracción espacial
└── test_field_normalizers.py  # Tests de normalización y validación
```
