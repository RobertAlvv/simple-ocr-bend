"""Tests para funciones de normalización de campos de facturas."""

import pytest
from app.services.field_normalizers import (
    normalize_amount,
    normalize_date,
    normalize_tax_id,
    validate_amounts,
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# normalize_amount
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestNormalizeAmount:

    @pytest.mark.parametrize("raw,expected", [
        ("1500.00", 1500.00),
        ("1,500.00", 1500.00),
        ("1.500,00", 1500.00),
        ("1500,00", 1500.00),
        ("RD$ 1,500.00", 1500.00),
        ("$1500.00", 1500.00),
        ("RD$1,770.00", 1770.00),
        ("270.00", 270.00),
        ("€ 1.234,56", 1234.56),
        ("1234", 1234.00),
        ("0.99", 0.99),
    ])
    def test_valid_amounts(self, raw, expected):
        result = normalize_amount(raw)
        assert result == expected, f"normalize_amount({raw!r}) = {result}, expected {expected}"

    @pytest.mark.parametrize("raw", [
        None, "", "abc", "---", "$", "RD$",
    ])
    def test_invalid_amounts_return_none(self, raw):
        assert normalize_amount(raw) is None

    def test_out_of_range_returns_none(self):
        assert normalize_amount("99999999.00") is None

    def test_negative_returns_none(self):
        assert normalize_amount("-100.00") is None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# normalize_date
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestNormalizeDate:

    @pytest.mark.parametrize("raw,expected", [
        ("15/03/2024", "2024-03-15"),
        ("15-03-2024", "2024-03-15"),
        ("2024-03-15", "2024-03-15"),
        ("03/15/2024", "2024-03-15"),
        ("15 de marzo de 2024", "2024-03-15"),
        ("15 de marzo del 2024", "2024-03-15"),
        ("01 de enero de 2023", "2023-01-01"),
    ])
    def test_valid_dates(self, raw, expected):
        result = normalize_date(raw)
        assert result == expected, f"normalize_date({raw!r}) = {result}, expected {expected}"

    @pytest.mark.parametrize("raw", [
        None, "", "sin fecha", "abcdef",
    ])
    def test_invalid_dates_return_none(self, raw):
        assert normalize_date(raw) is None

    def test_ocr_noise_correction(self):
        """'l5/O3/2024' debería corregirse a '15/03/2024'."""
        result = normalize_date("l5/O3/2024")
        assert result == "2024-03-15"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# normalize_tax_id
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestNormalizeTaxId:

    def test_valid_rnc(self):
        result = normalize_tax_id("101234567", "DO")
        assert result["value"] == "101234567"
        assert result["type"] == "RNC"
        assert result["valid"] is True
        assert result["ocr_corrected"] is False

    def test_rnc_with_separators(self):
        result = normalize_tax_id("101-234-567", "DO")
        assert result["value"] == "101234567"
        assert result["valid"] is True

    def test_ocr_correction_O_to_0(self):
        result = normalize_tax_id("1O1234567", "DO")
        assert result["value"] == "101234567"
        assert result["ocr_corrected"] is True

    def test_ocr_correction_l_to_1(self):
        result = normalize_tax_id("l01234567", "DO")
        assert result["value"] == "101234567"
        assert result["ocr_corrected"] is True

    def test_cedula_11_digits(self):
        result = normalize_tax_id("00112345678", "DO")
        assert result["type"] == "Cédula"
        assert result["valid"] is True

    def test_invalid_length(self):
        result = normalize_tax_id("12345", "DO")
        assert result["valid"] is False

    def test_empty_returns_invalid(self):
        result = normalize_tax_id("", "DO")
        assert result["valid"] is False

    def test_mexico_rfc(self):
        result = normalize_tax_id("ABCD123456E1", "MX")
        assert result["type"] == "RFC"

    def test_colombia_nit(self):
        result = normalize_tax_id("123456789", "CO")
        assert result["type"] == "NIT"
        assert result["valid"] is True


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# validate_amounts
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestValidateAmounts:

    def test_coherent_amounts_no_warnings(self):
        warnings = validate_amounts(1500.00, 270.00, 1770.00)
        assert warnings == []

    def test_incoherent_amounts_warns(self):
        warnings = validate_amounts(1500.00, 270.00, 2000.00)
        assert len(warnings) >= 1
        assert "Incoherencia" in warnings[0]

    def test_total_less_than_subtotal_warns(self):
        warnings = validate_amounts(1500.00, 270.00, 1000.00)
        assert any("menor" in w for w in warnings)

    def test_all_none_no_warnings(self):
        warnings = validate_amounts(None, None, None)
        assert warnings == []

    def test_partial_none_no_crash(self):
        warnings = validate_amounts(1500.00, None, 1770.00)
        assert isinstance(warnings, list)

    def test_within_tolerance_no_warning(self):
        """2% tolerance: 1500+270=1770, 1770*1.02=1805.4 → 1800 is within."""
        warnings = validate_amounts(1500.00, 270.00, 1780.00)
        assert warnings == []
