import pytest
from app.services.invoice_parser import (
    RegexInvoiceParser,
    SpatialInvoiceParser,
    get_invoice_parser,
)
from app.services.ocr_service import OcrResult


@pytest.fixture
def parser():
    return RegexInvoiceParser()


@pytest.fixture
def spatial_parser():
    return SpatialInvoiceParser()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# RegexInvoiceParser (legacy — backward compatibility)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class TestRncExtraction:

    def test_rnc_with_keyword(self, parser, mock_ocr_result):
        result = parser.parse(mock_ocr_result)
        assert result.rnc == "101234567"

    def test_rnc_without_keyword(self, parser):
        ocr = OcrResult(
            raw_text="101234567\nAlgún texto",
            lines=[{"text": "101234567", "confidence": 0.9, "bbox": [[0, 0], [100, 0], [100, 30], [0, 30]]}],
            overall_confidence=0.9,
        )
        result = parser.parse(ocr)
        assert result.rnc == "101234567"

    def test_rnc_not_found_returns_none(self, parser):
        ocr = OcrResult(
            raw_text="Sin número de RNC aquí",
            lines=[{"text": "Sin número de RNC aquí", "confidence": 0.9, "bbox": [[0, 0], [200, 0], [200, 30], [0, 30]]}],
            overall_confidence=0.9,
        )
        result = parser.parse(ocr)
        assert result.rnc is None


class TestSupplierExtraction:

    def test_supplier_extracted_from_first_line(self, parser, mock_ocr_result):
        result = parser.parse(mock_ocr_result)
        assert result.supplier == "Supermercados Nacional S.A."

    def test_supplier_skips_low_confidence_lines(self, parser):
        ocr = OcrResult(
            raw_text="Farmacia Carol\nRNC: 101234567",
            lines=[
                {"text": "Farmacia Carol",  "confidence": 0.3, "bbox": [[0, 0], [200, 0], [200, 30], [0, 30]]},
                {"text": "RNC: 101234567",  "confidence": 0.9, "bbox": [[0, 40], [200, 40], [200, 70], [0, 70]]},
            ],
            overall_confidence=0.6,
        )
        result = parser.parse(ocr)
        assert result.supplier != "Farmacia Carol"

    def test_supplier_skips_keyword_lines(self, parser):
        ocr = OcrResult(
            raw_text="ITBIS: 270.00\nColmado Pérez",
            lines=[
                {"text": "ITBIS: 270.00", "confidence": 0.95, "bbox": [[0, 0], [200, 0], [200, 30], [0, 30]]},
                {"text": "Colmado Pérez", "confidence": 0.95, "bbox": [[0, 40], [200, 40], [200, 70], [0, 70]]},
            ],
            overall_confidence=0.95,
        )
        result = parser.parse(ocr)
        assert result.supplier == "Colmado Pérez"


class TestDateExtraction:

    @pytest.mark.parametrize("date_text,expected", [
        ("Fecha: 15/03/2024",  "15/03/2024"),
        ("Fecha: 15-03-2024",  "15-03-2024"),
        ("Fecha: 2024-03-15",  "2024-03-15"),
        ("03/15/2024",         "03/15/2024"),
    ])
    def test_date_formats(self, parser, date_text, expected):
        ocr = OcrResult(
            raw_text=date_text,
            lines=[{"text": date_text, "confidence": 0.9, "bbox": [[0, 0], [200, 0], [200, 30], [0, 30]]}],
            overall_confidence=0.9,
        )
        result = parser.parse(ocr)
        assert result.date == expected

    def test_date_not_found_returns_none(self, parser):
        ocr = OcrResult(
            raw_text="Sin fecha aquí",
            lines=[{"text": "Sin fecha aquí", "confidence": 0.9, "bbox": [[0, 0], [200, 0], [200, 30], [0, 30]]}],
            overall_confidence=0.9,
        )
        result = parser.parse(ocr)
        assert result.date is None


class TestAmountExtraction:

    def test_subtotal_extracted(self, parser, mock_ocr_result):
        result = parser.parse(mock_ocr_result)
        assert result.subtotal == 1500.00

    def test_tax_extracted(self, parser, mock_ocr_result):
        result = parser.parse(mock_ocr_result)
        assert result.tax == 270.00

    def test_total_extracted(self, parser, mock_ocr_result):
        result = parser.parse(mock_ocr_result)
        assert result.total == 1770.00

    def test_total_not_contaminated_by_subtotal(self, parser):
        ocr = OcrResult(
            raw_text="Subtotal: 1,000.00\nTotal: 1,180.00",
            lines=[
                {"text": "Subtotal: 1,000.00", "confidence": 0.9, "bbox": [[0, 0], [200, 0], [200, 30], [0, 30]]},
                {"text": "Total: 1,180.00",    "confidence": 0.9, "bbox": [[0, 40], [200, 40], [200, 70], [0, 70]]},
            ],
            overall_confidence=0.9,
        )
        result = parser.parse(ocr)
        assert result.total == 1180.00
        assert result.subtotal == 1000.00

    @pytest.mark.parametrize("amount_str,expected", [
        ("1,500.00", 1500.00),
        ("1500.00",  1500.00),
        ("1.500,00", 1500.00),
        ("1500,00",  1500.00),
    ])
    def test_amount_normalization(self, parser, amount_str, expected):
        ocr = OcrResult(
            raw_text=f"Total: RD$ {amount_str}",
            lines=[{"text": f"Total: RD$ {amount_str}", "confidence": 0.9, "bbox": [[0, 0], [200, 0], [200, 30], [0, 30]]}],
            overall_confidence=0.9,
        )
        result = parser.parse(ocr)
        assert result.total == expected


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SpatialInvoiceParser (nuevo)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestSpatialParserInlineFields:
    """Test del parser espacial con campos inline (ancla + valor en mismo bbox)."""

    def test_rnc_extracted(self, spatial_parser, mock_ocr_result):
        result = spatial_parser.parse(mock_ocr_result)
        assert result.rnc == "101234567"

    def test_date_normalized_to_iso(self, spatial_parser, mock_ocr_result):
        result = spatial_parser.parse(mock_ocr_result)
        # Debe devolver ISO 8601
        assert result.date == "2024-03-15"

    def test_total_extracted(self, spatial_parser, mock_ocr_result):
        result = spatial_parser.parse(mock_ocr_result)
        assert result.total == 1770.00

    def test_field_confidences_populated(self, spatial_parser, mock_ocr_result):
        result = spatial_parser.parse(mock_ocr_result)
        # Debe tener field_confidences
        assert isinstance(result.field_confidences, dict)
        assert len(result.field_confidences) > 0


class TestSpatialParserSeparateFields:
    """Test del parser espacial con ancla y valor en bboxes SEPARADOS."""

    def test_rnc_from_spatial(self, spatial_parser, mock_ocr_result_spatial):
        result = spatial_parser.parse(mock_ocr_result_spatial)
        assert result.rnc == "101234567"

    def test_amounts_from_spatial(self, spatial_parser, mock_ocr_result_spatial):
        result = spatial_parser.parse(mock_ocr_result_spatial)
        assert result.subtotal == 1500.00
        assert result.tax == 270.00
        assert result.total == 1770.00

    def test_extraction_warnings_coherent(self, spatial_parser, mock_ocr_result_spatial):
        result = spatial_parser.parse(mock_ocr_result_spatial)
        # 1500 + 270 = 1770, should be coherent → no warnings
        assert result.extraction_warnings == []


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# get_invoice_parser
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestGetInvoiceParser:

    def test_returns_spatial_parser(self):
        parser = get_invoice_parser()
        assert isinstance(parser, SpatialInvoiceParser)

    def test_parser_has_parse_method(self):
        parser = get_invoice_parser()
        assert hasattr(parser, 'parse')
        assert callable(parser.parse)
