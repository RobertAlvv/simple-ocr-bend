# simple_ocr_bend

API backend para extracción de datos de facturas dominicanas mediante OCR.
Construido con FastAPI + PaddleOCR + OpenCV.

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
Los modelos se cachean en el volumen `paddle_models`
para no re-descargarse en rebuilds.

---

## Endpoint

### POST /api/scan-invoice

Recibe una imagen de factura y retorna los datos estructurados extraídos.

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

**Códigos de error**
| Código | Descripción                              |
|--------|------------------------------------------|
| 400    | Tipo de archivo no permitido             |
| 400    | Imagen inválida o corrupta               |
| 400    | Archivo excede tamaño máximo             |
| 422    | Campo `file` faltante en el request      |
| 500    | Error interno del servidor               |

### GET /health
```bash
curl http://localhost:8000/health
# {"status": "ok", "version": "1.0.0"}
```

---

## Variables de Entorno

| Variable             | Default   | Descripción                         |
|----------------------|-----------|-------------------------------------|
| HOST                 | 0.0.0.0   | Host del servidor                   |
| PORT                 | 8000      | Puerto del servidor                 |
| DEBUG                | true      | Modo debug                          |
| MAX_FILE_SIZE_MB     | 10        | Tamaño máximo de imagen en MB       |
| ALLOWED_EXTENSIONS   | jpg,jpeg,png | Extensiones permitidas           |
| OCR_LANG             | es        | Idioma del motor OCR                |

---

## Tests

```bash
# Todos los tests
pytest tests/ -v

# Solo tests del parser (sin PaddleOCR)
pytest tests/test_invoice_parser.py -v

# Solo tests de la API (mockeado)
pytest tests/test_api.py -v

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
POST /api/scan-invoice
        │
        ▼
image_processor.py   → preprocesa imagen (grayscale, denoise, binarize, deskew)
        │
        ▼
ocr_service.py       → extrae texto con PaddleOCR (singleton)
        │
        ▼
invoice_parser.py    → parsea campos con regex (estrategia intercambiable)
        │
        ▼
InvoiceScanResponse  → JSON estructurado
```
