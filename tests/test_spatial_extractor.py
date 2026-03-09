"""Tests para el extractor de campos por proximidad espacial."""

import pytest
from app.services.spatial_extractor import (
    ExtractedField,
    OcrBox,
    extract_fields_by_spatial_proximity,
    _is_anchor_text,
    _extract_inline_value,
)


class TestOcrBox:

    def test_center_calculation(self):
        box = OcrBox(
            text="test",
            confidence=0.9,
            bbox=[[0, 0], [100, 0], [100, 50], [0, 50]],
        )
        assert box.cx == 50.0
        assert box.cy == 25.0

    def test_empty_bbox(self):
        box = OcrBox(text="test", confidence=0.9, bbox=[])
        assert box.cx == 0.0
        assert box.cy == 0.0


class TestIsAnchorText:

    @pytest.mark.parametrize("text", ["RNC", "rnc", "RNC:", "Fecha", "TOTAL", "ITBIS"])
    def test_known_anchors(self, text):
        assert _is_anchor_text(text) is True

    @pytest.mark.parametrize("text", ["101234567", "1,500.00", "Empresa S.A."])
    def test_non_anchors(self, text):
        assert _is_anchor_text(text) is False


class TestExtractInlineValue:

    def test_rnc_inline(self):
        result = _extract_inline_value("RNC: 101234567", "rnc")
        assert result == "101234567"

    def test_total_inline(self):
        result = _extract_inline_value("Total: RD$ 1,770.00", "total")
        assert result == "RD$ 1,770.00"

    def test_no_value(self):
        result = _extract_inline_value("RNC", "rnc")
        assert result is None


class TestExtractFieldsBySpatialProximity:

    def test_inline_fields_extracted(self, mock_ocr_result):
        """Cuando ancla y valor están en el mismo bbox (e.g. 'RNC: 101234567')."""
        fields = extract_fields_by_spatial_proximity(mock_ocr_result.lines)
        assert "rnc" in fields
        assert "101234567" in fields["rnc"].value

    def test_spatial_right_extraction(self, mock_ocr_result_spatial):
        """Cuando el valor está en un bbox a la DERECHA del ancla."""
        fields = extract_fields_by_spatial_proximity(mock_ocr_result_spatial.lines)

        assert "rnc" in fields
        assert fields["rnc"].value == "101234567"

        assert "fecha" in fields
        assert "15/03/2024" in fields["fecha"].value

    def test_amounts_extracted_spatially(self, mock_ocr_result_spatial):
        """Verifica que montos se extraen por proximidad."""
        fields = extract_fields_by_spatial_proximity(mock_ocr_result_spatial.lines)

        assert "subtotal" in fields
        assert "1,500.00" in fields["subtotal"].value

        assert "impuesto" in fields
        assert "270.00" in fields["impuesto"].value

        assert "total" in fields
        assert "1,770.00" in fields["total"].value

    def test_confidence_preserved(self, mock_ocr_result_spatial):
        fields = extract_fields_by_spatial_proximity(mock_ocr_result_spatial.lines)
        if "rnc" in fields:
            assert fields["rnc"].confidence > 0

    def test_empty_lines_returns_empty(self):
        result = extract_fields_by_spatial_proximity([])
        assert result == {}

    def test_no_bboxes_returns_empty(self):
        lines = [
            {"text": "RNC: 101234567", "confidence": 0.9, "bbox": []},
        ]
        result = extract_fields_by_spatial_proximity(lines)
        assert result == {}

    def test_fallback_below_extraction(self):
        """Cuando el valor está DEBAJO del ancla, no a la derecha."""
        lines = [
            {
                "text": "Total",
                "confidence": 0.92,
                "bbox": [[100, 100], [200, 100], [200, 130], [100, 130]],
            },
            {
                "text": "1,770.00",
                "confidence": 0.90,
                "bbox": [[100, 140], [200, 140], [200, 170], [100, 170]],
            },
        ]
        fields = extract_fields_by_spatial_proximity(lines)
        assert "total" in fields
        assert fields["total"].value == "1,770.00"
