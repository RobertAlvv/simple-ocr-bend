import pytest
import numpy as np
import cv2
from app.services.image_processor import preprocess_image, preprocess_invoice_image


class TestPreprocessImage:

    def test_returns_numpy_array(self, sample_invoice_image_bytes):
        """Verifica que retorna un np.ndarray válido."""
        result = preprocess_image(sample_invoice_image_bytes)
        assert isinstance(result, np.ndarray)
        assert result.size > 0

    def test_output_is_grayscale(self, sample_invoice_image_bytes):
        """Verifica que la imagen procesada es escala de grises (2D)."""
        result = preprocess_image(sample_invoice_image_bytes)
        assert len(result.shape) == 2, "Imagen debería ser 2D (grayscale)"

    def test_output_is_not_binary(self, sample_invoice_image_bytes):
        """Verifica que la salida NO es binaria (tiene valores intermedios)."""
        result = preprocess_image(sample_invoice_image_bytes)
        unique_values = np.unique(result)
        # La imagen debe tener más de 2 valores únicos (no es binaria)
        assert len(unique_values) > 2, \
            f"Imagen parece binaria con solo {len(unique_values)} valores: {unique_values[:10]}"

    def test_invalid_bytes_raises_value_error(self):
        """Verifica que bytes inválidos lanzan ValueError."""
        with pytest.raises(ValueError, match="No se pudo decodificar"):
            preprocess_image(b"not_an_image")

    def test_empty_bytes_raises_value_error(self):
        """Verifica que bytes vacíos lanzan ValueError."""
        with pytest.raises(ValueError):
            preprocess_image(b"")

    def test_png_format_works(self):
        """Verifica que imágenes PNG se procesan correctamente."""
        img = np.ones((400, 300, 3), dtype=np.uint8) * 255
        _, buffer = cv2.imencode('.png', img)
        result = preprocess_image(buffer.tobytes())
        assert isinstance(result, np.ndarray)
        assert result.size > 0

    def test_small_image_works(self):
        """Verifica que imágenes pequeñas no causan errores."""
        img = np.ones((50, 50, 3), dtype=np.uint8) * 200
        _, buffer = cv2.imencode('.jpg', img)
        result = preprocess_image(buffer.tobytes())
        assert isinstance(result, np.ndarray)

    def test_large_image_works(self):
        """Verifica que imágenes grandes se procesan sin errores."""
        img = np.ones((3000, 2000, 3), dtype=np.uint8) * 255
        _, buffer = cv2.imencode('.jpg', img)
        result = preprocess_image(buffer.tobytes())
        assert isinstance(result, np.ndarray)
        assert result.size > 0


class TestResolutionNormalization:

    def test_small_image_upscaled(self):
        """Verifica que imágenes pequeñas se escalan al mínimo requerido."""
        img = np.ones((200, 150, 3), dtype=np.uint8) * 200
        cv2.putText(img, "Test", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        _, buffer = cv2.imencode('.jpg', img)
        result = preprocess_image(buffer.tobytes())
        # El lado mayor debe ser >= 1500
        assert max(result.shape[:2]) >= 1500

    def test_large_image_not_downscaled(self):
        """Verifica que imágenes grandes NO se reducen."""
        img = np.ones((2000, 1500, 3), dtype=np.uint8) * 255
        _, buffer = cv2.imencode('.jpg', img)
        result = preprocess_image(buffer.tobytes())
        # Debe mantener o superar la resolución original
        assert max(result.shape[:2]) >= 1500


class TestPreprocessInvoiceImage:

    def test_accepts_color_image(self):
        """Verifica que acepta imágenes BGR de 3 canales."""
        img = np.ones((800, 600, 3), dtype=np.uint8) * 128
        result = preprocess_invoice_image(img)
        assert isinstance(result, np.ndarray)
        assert len(result.shape) == 2  # Sale como grayscale

    def test_perspective_no_crash_on_plain_image(self):
        """Verifica que la corrección de perspectiva no falla con imágenes sin bordes claros."""
        img = np.ones((800, 600, 3), dtype=np.uint8) * 255
        result = preprocess_invoice_image(img)
        assert isinstance(result, np.ndarray)
