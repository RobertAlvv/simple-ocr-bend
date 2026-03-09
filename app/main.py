"""Entry point de la aplicación FastAPI."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.invoice import router as invoice_router
from app.core.config import settings
from app.services.ocr_service import get_ocr_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestiona el ciclo de vida de la aplicación."""
    # Startup: pre-cargar modelo PaddleOCR
    logger.info("Cargando modelo PaddleOCR...")
    get_ocr_service()
    logger.info("Modelo PaddleOCR listo.")
    yield
    # Shutdown: liberar recursos si es necesario
    logger.info("Apagando servicio OCR.")


app = FastAPI(
    title="Simple OCR Backend",
    version="1.0.0",
    description="API para extracción de datos de facturas dominicanas via OCR",
    lifespan=lifespan,
)

# CORS — permitir todo en el MVP
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Registrar routers
app.include_router(invoice_router)


@app.get("/health")
async def health_check():
    """Endpoint de verificación de salud del servicio."""
    return {"status": "ok", "version": "1.0.0"}
