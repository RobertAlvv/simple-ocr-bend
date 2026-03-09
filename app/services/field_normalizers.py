"""Funciones de normalización y validación de campos extraídos de facturas.

Incluye normalización de montos, fechas y RNC/NIT/RFC con corrección
de errores comunes de OCR.
"""

from __future__ import annotations

import re
import logging
from typing import Any

logger = logging.getLogger(__name__)

# ── Correcciones OCR de dígitos ──────────────────────────────────────

_OCR_DIGIT_MAP: dict[str, str] = {
    "O": "0",
    "o": "0",
    "l": "1",
    "I": "1",
    "i": "1",
    "S": "5",
    "s": "5",
    "Z": "2",
    "z": "2",
    "B": "8",
    "G": "6",
    "g": "9",
    "D": "0",
}

# ── Mapa de meses en español ────────────────────────────────────────

_MONTH_MAP: dict[str, str] = {
    "enero": "01", "febrero": "02", "marzo": "03", "abril": "04",
    "mayo": "05", "junio": "06", "julio": "07", "agosto": "08",
    "septiembre": "09", "octubre": "10", "noviembre": "11", "diciembre": "12",
    # Abreviaciones
    "ene": "01", "feb": "02", "mar": "03", "abr": "04",
    "may": "05", "jun": "06", "jul": "07", "ago": "08",
    "sep": "09", "oct": "10", "nov": "11", "dic": "12",
    # Inglés
    "january": "01", "february": "02", "march": "03", "april": "04",
    "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "may": "05", "jun": "06", "jul": "07", "aug": "08",
    "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}


# ── Normalización de montos ──────────────────────────────────────────

def normalize_amount(raw: str) -> float | None:
    """Normaliza una cadena de monto de factura a float.

    Elimina símbolos monetarios, detecta formato (europeo vs anglosajón),
    y valida rango razonable.

    Args:
        raw: Cadena cruda del monto (e.g., "RD$ 1,500.00", "1.500,00").

    Returns:
        Float normalizado, o None si no se puede parsear.
    """
    if not raw or not isinstance(raw, str):
        return None

    # Limpiar símbolos monetarios y espacios
    cleaned = raw.strip()
    cleaned = re.sub(r"[RD$€£¥\s]", "", cleaned)
    cleaned = re.sub(r"[a-zA-Z]", "", cleaned)
    cleaned = cleaned.strip()

    if not cleaned:
        return None

    try:
        has_comma = "," in cleaned
        has_dot = "." in cleaned

        if has_comma and has_dot:
            last_comma = cleaned.rfind(",")
            last_dot = cleaned.rfind(".")
            if last_comma > last_dot:
                # Formato europeo: 1.500,00
                cleaned = cleaned.replace(".", "").replace(",", ".")
            else:
                # Formato US: 1,500.00
                cleaned = cleaned.replace(",", "")
        elif has_comma:
            # Podría ser decimal (1234,56) o miles (1,500)
            parts = cleaned.split(",")
            if len(parts) == 2 and len(parts[1]) <= 2:
                # Decimal: 1234,56
                cleaned = cleaned.replace(",", ".")
            else:
                # Miles: 1,500 o 1,234,567
                cleaned = cleaned.replace(",", "")
        # Si solo tiene punto, se asume formato estándar

        result = float(cleaned)

        # Validar rango razonable
        if result <= 0 or result >= 10_000_000:
            return None

        return round(result, 2)
    except (ValueError, TypeError):
        return None


# ── Normalización de fechas ──────────────────────────────────────────

def _fix_ocr_digits_in_date(raw: str) -> str:
    """Corrige caracteres OCR que deberían ser dígitos en posiciones de fecha."""
    result = list(raw)
    for i, ch in enumerate(result):
        if ch in _OCR_DIGIT_MAP and not ch.isdigit():
            # Solo corregir si está en posición que debería ser dígito
            # (adyacente a dígitos o separadores de fecha)
            neighbors_are_digits = False
            if i > 0 and (result[i - 1].isdigit() or result[i - 1] in "/-"):
                neighbors_are_digits = True
            if i < len(result) - 1 and (result[i + 1].isdigit() or result[i + 1] in "/-"):
                neighbors_are_digits = True
            if neighbors_are_digits:
                result[i] = _OCR_DIGIT_MAP[ch]
    return "".join(result)


def normalize_date(raw: str) -> str | None:
    """Normaliza una cadena de fecha a formato ISO 8601 (YYYY-MM-DD).

    Intenta múltiples formatos: numérico, largo español, largo inglés.
    Aplica correcciones de OCR noise antes de parsear.

    Args:
        raw: Cadena cruda de fecha.

    Returns:
        Fecha en formato "YYYY-MM-DD", o None si no se puede parsear.
    """
    if not raw or not isinstance(raw, str):
        return None

    cleaned = raw.strip()

    # Corregir OCR noise en dígitos
    cleaned = _fix_ocr_digits_in_date(cleaned)

    # ── Regex para formato largo español (ANTES de dateutil) ─────
    # "15 de marzo de 2024" / "15 de marzo del 2024"
    pattern_es = r"(\d{1,2})\s+de\s+(\w+)\s+(?:de|del)\s+(\d{4})"
    match = re.search(pattern_es, cleaned, re.IGNORECASE)
    if match:
        day = match.group(1).zfill(2)
        month_name = match.group(2).lower()
        year = match.group(3)
        month = _MONTH_MAP.get(month_name)
        if month and 1990 <= int(year) <= 2040:
            return f"{year}-{month}-{day}"

    # ── Intentar con dateutil (más flexible) ─────────────────────
    try:
        from dateutil import parser as dateutil_parser
        parsed = dateutil_parser.parse(cleaned, dayfirst=True, fuzzy=True)
        # Validar año razonable (1990-2040)
        if 1990 <= parsed.year <= 2040:
            return parsed.strftime("%Y-%m-%d")
    except (ValueError, TypeError, OverflowError):
        pass

    # ── Regex para formatos numéricos comunes ────────────────────
    # dd/mm/yyyy o dd-mm-yyyy
    match = re.search(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", cleaned)
    if match:
        d, m, y = match.group(1), match.group(2), match.group(3)
        if 1990 <= int(y) <= 2040 and 1 <= int(m) <= 12 and 1 <= int(d) <= 31:
            return f"{y}-{m.zfill(2)}-{d.zfill(2)}"

    # yyyy-mm-dd (ya ISO)
    match = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", cleaned)
    if match:
        y, m, d = match.group(1), match.group(2), match.group(3)
        if 1990 <= int(y) <= 2040 and 1 <= int(m) <= 12 and 1 <= int(d) <= 31:
            return f"{y}-{m.zfill(2)}-{d.zfill(2)}"

    return None


# ── Normalización de RNC / NIT / RFC ─────────────────────────────────

# Validación por país
_TAX_ID_RULES: dict[str, dict[str, Any]] = {
    "DO": {
        "lengths": {9: "RNC", 11: "Cédula"},
        "pattern": r"^\d+$",
    },
    "MX": {
        "lengths": {12: "RFC", 13: "RFC"},
        "pattern": r"^[A-Z0-9]+$",
    },
    "CO": {
        "lengths": {9: "NIT", 10: "NIT"},
        "pattern": r"^\d+$",
    },
}


def normalize_tax_id(raw: str, country_hint: str = "DO") -> dict:
    """Normaliza un identificador fiscal (RNC, NIT, RFC) con corrección OCR.

    Args:
        raw: Cadena cruda del identificador.
        country_hint: Código de país ISO 2 para validación.

    Returns:
        Dict con {value, type, valid, ocr_corrected}.
    """
    if not raw or not isinstance(raw, str):
        return {"value": None, "type": None, "valid": False, "ocr_corrected": False}

    # Limpiar separadores
    cleaned = raw.strip()
    cleaned = re.sub(r"[-.\s]", "", cleaned)

    # Aplicar correcciones OCR
    ocr_corrected = False
    corrected_chars: list[str] = []
    for ch in cleaned:
        if ch in _OCR_DIGIT_MAP and not ch.isdigit():
            corrected_chars.append(_OCR_DIGIT_MAP[ch])
            ocr_corrected = True
        else:
            corrected_chars.append(ch)
    cleaned = "".join(corrected_chars)

    # Consultar reglas del país
    rules = _TAX_ID_RULES.get(country_hint.upper(), _TAX_ID_RULES["DO"])
    length_map = rules["lengths"]
    pattern = rules["pattern"]

    # Determinar tipo por longitud
    id_type = length_map.get(len(cleaned))
    valid_pattern = bool(re.match(pattern, cleaned, re.IGNORECASE))
    is_valid = id_type is not None and valid_pattern

    return {
        "value": cleaned if cleaned else None,
        "type": id_type,
        "valid": is_valid,
        "ocr_corrected": ocr_corrected,
    }


# ── Validación cruzada de montos ─────────────────────────────────────

def validate_amounts(
    subtotal: float | None,
    tax: float | None,
    total: float | None,
) -> list[str]:
    """Valida coherencia entre subtotal, impuesto y total.

    Args:
        subtotal: Monto subtotal.
        tax: Monto de impuesto.
        total: Monto total.

    Returns:
        Lista de warnings (vacía si todo coherente).
    """
    warnings: list[str] = []

    if subtotal is not None and tax is not None and total is not None:
        calculated = round(subtotal + tax, 2)
        tolerance = total * 0.02  # 2% de tolerancia
        if abs(calculated - total) > tolerance:
            warnings.append(
                f"Incoherencia de montos: {subtotal} + {tax} = {calculated} ≠ {total} "
                f"(diferencia: {abs(calculated - total):.2f})"
            )

    if total is not None and subtotal is not None:
        if total < subtotal:
            warnings.append(
                f"Total ({total}) es menor que subtotal ({subtotal})"
            )

    if tax is not None and subtotal is not None and subtotal > 0:
        tax_rate = tax / subtotal
        if tax_rate > 0.30:
            warnings.append(
                f"Tasa de impuesto inusualmente alta: {tax_rate:.1%}"
            )

    return warnings
