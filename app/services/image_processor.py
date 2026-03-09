"""Preprocesamiento de imágenes con OpenCV para mejorar la precisión del OCR.

Pipeline optimizado para facturas escaneadas y fotografiadas:
  1. Corrección de perspectiva (fotos con ángulo)
  2. Corrección de skew (escaneos inclinados)
  3. Normalización de resolución (mínimo 1500px lado mayor)
  4. Mejora de contraste local con CLAHE (iluminación irregular)
  5. Reducción de ruido sin destruir trazos finos
"""

from __future__ import annotations

import logging
from typing import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Constantes del pipeline ──────────────────────────────────────────

_MIN_RESOLUTION = 1500          # px mínimo en el lado mayor
_SKEW_THRESHOLD_DEG = 0.5       # corregir si |ángulo| > este valor
_CLAHE_CLIP_LIMIT = 2.0
_CLAHE_TILE_SIZE = (8, 8)
_DENOISE_H = 10                 # fuerza del denoising (fastNlMeans)
_PERSPECTIVE_AREA_RATIO = 0.20  # contorno debe cubrir ≥20 % de la imagen


# ── Paso 1: Corrección de perspectiva ────────────────────────────────

def _order_points(pts: np.ndarray) -> np.ndarray:
    """Ordena 4 puntos en sentido: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def _correct_perspective(image: np.ndarray) -> np.ndarray:
    """Detecta bordes del documento y aplica transformación de perspectiva."""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 200)

        # Dilatar para cerrar gaps en bordes
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edged = cv2.dilate(edged, kernel, iterations=2)

        contours, _ = cv2.findContours(
            edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return image

        # Filtrar por área mínima
        img_area = image.shape[0] * image.shape[1]
        min_area = img_area * _PERSPECTIVE_AREA_RATIO

        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for cnt in contours[:5]:
            if cv2.contourArea(cnt) < min_area:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4:
                pts = _order_points(approx.reshape(4, 2).astype("float32"))

                # Calcular dimensiones del rectángulo destino
                w1 = np.linalg.norm(pts[1] - pts[0])
                w2 = np.linalg.norm(pts[2] - pts[3])
                h1 = np.linalg.norm(pts[3] - pts[0])
                h2 = np.linalg.norm(pts[2] - pts[1])
                max_w = int(max(w1, w2))
                max_h = int(max(h1, h2))

                if max_w < 100 or max_h < 100:
                    continue

                dst = np.array(
                    [[0, 0], [max_w - 1, 0],
                     [max_w - 1, max_h - 1], [0, max_h - 1]],
                    dtype="float32",
                )
                matrix = cv2.getPerspectiveTransform(pts, dst)
                warped = cv2.warpPerspective(image, matrix, (max_w, max_h))
                logger.debug("Perspectiva corregida: %dx%d → %dx%d", image.shape[1], image.shape[0], max_w, max_h)
                return warped

        return image
    except Exception as e:
        logger.warning("Corrección de perspectiva falló: %s", e)
        return image


# ── Paso 2: Corrección de skew ───────────────────────────────────────

def _correct_skew(image: np.ndarray) -> np.ndarray:
    """Corrige inclinación usando HoughLinesP para detectar ángulo dominante."""
    try:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Binarizar con Otsu para detectar líneas
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        lines = cv2.HoughLinesP(
            binary, 1, np.pi / 180,
            threshold=100, minLineLength=gray.shape[1] // 8, maxLineGap=10,
        )

        if lines is None or len(lines) < 3:
            return image

        # Calcular ángulos de todas las líneas detectadas
        angles: list[float] = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1
            if abs(dx) < 1:
                continue
            angle = np.degrees(np.arctan2(dy, dx))
            # Solo considerar líneas casi horizontales (±30°)
            if abs(angle) < 30:
                angles.append(angle)

        if not angles:
            return image

        median_angle = float(np.median(angles))

        if abs(median_angle) < _SKEW_THRESHOLD_DEG:
            return image

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)

        # Calcular nuevo tamaño para no recortar esquinas
        cos_a = abs(rotation_matrix[0, 0])
        sin_a = abs(rotation_matrix[0, 1])
        new_w = int(h * sin_a + w * cos_a)
        new_h = int(h * cos_a + w * sin_a)
        rotation_matrix[0, 2] += (new_w - w) / 2
        rotation_matrix[1, 2] += (new_h - h) / 2

        rotated = cv2.warpAffine(
            image, rotation_matrix, (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        logger.debug("Skew corregido: %.2f°", median_angle)
        return rotated
    except Exception as e:
        logger.warning("Corrección de skew falló: %s", e)
        return image


# ── Paso 3: Normalización de resolución ──────────────────────────────

def _normalize_resolution(image: np.ndarray) -> np.ndarray:
    """Escala imagen hasta que el lado mayor sea ≥ _MIN_RESOLUTION px."""
    h, w = image.shape[:2]
    max_dim = max(h, w)
    if max_dim >= _MIN_RESOLUTION:
        return image

    scale = _MIN_RESOLUTION / max_dim
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    logger.debug("Resolución normalizada: %dx%d → %dx%d (scale=%.2f)", w, h, new_w, new_h, scale)
    return resized


# ── Paso 4: Mejora de contraste (CLAHE en canal L) ──────────────────

def _enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Aplica CLAHE al canal L del espacio LAB para compensar iluminación irregular."""
    try:
        if len(image.shape) == 2:
            # Grayscale: aplicar CLAHE directamente
            clahe = cv2.createCLAHE(
                clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILE_SIZE,
            )
            return clahe.apply(image)

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILE_SIZE,
        )
        l_channel = clahe.apply(l_channel)

        merged = cv2.merge([l_channel, a_channel, b_channel])
        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return enhanced
    except Exception as e:
        logger.warning("CLAHE falló: %s", e)
        return image


# ── Paso 5: Reducción de ruido ───────────────────────────────────────

def _denoise(image: np.ndarray) -> np.ndarray:
    """Reducción de ruido sin destruir trazos finos de texto."""
    if len(image.shape) == 2:
        return cv2.fastNlMeansDenoising(image, h=_DENOISE_H)
    return cv2.fastNlMeansDenoisingColored(image, h=_DENOISE_H, hForColorComponents=_DENOISE_H)


# ── Pipeline principal ───────────────────────────────────────────────

def preprocess_invoice_image(image: np.ndarray) -> np.ndarray:
    """Pipeline completo de preprocesamiento para facturas escaneadas/fotografiadas.

    Args:
        image: Imagen BGR (color) como np.ndarray.

    Returns:
        Imagen en escala de grises optimizada para OCR (NO binaria).
    """
    # 1. Corrección de perspectiva
    result = _correct_perspective(image)

    # 2. Corrección de skew
    result = _correct_skew(result)

    # 3. Normalización de resolución
    result = _normalize_resolution(result)

    # 4. Mejora de contraste (CLAHE)
    result = _enhance_contrast(result)

    # 5. Convertir a escala de grises
    if len(result.shape) == 3:
        result = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)

    # 6. Reducción de ruido (sobre grayscale)
    result = cv2.fastNlMeansDenoising(result, h=_DENOISE_H)

    return result


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Decodifica bytes y ejecuta el pipeline de preprocesamiento.

    Args:
        image_bytes: Bytes crudos de la imagen (JPEG, PNG).

    Returns:
        np.ndarray con la imagen procesada lista para OCR (grayscale).

    Raises:
        ValueError: Si los bytes no pueden decodificarse como imagen.
    """
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except cv2.error as e:
        raise ValueError("No se pudo decodificar la imagen") from e

    if img is None:
        raise ValueError("No se pudo decodificar la imagen")

    return preprocess_invoice_image(img)
