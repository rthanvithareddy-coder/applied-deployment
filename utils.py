import base64
from io import BytesIO
import numpy as np
from PIL import Image, UnidentifiedImageError


def _grid_points(num_samples: int) -> np.ndarray:
    """Return x values uniformly spaced over [-pi, pi) for num_samples points."""
    return np.linspace(-np.pi, np.pi, num_samples, endpoint=False)


def compute_fourier_coeffs(signal: np.ndarray, num_terms: int):
    """Compute classical Fourier Series coefficients for a 1-D signal via numerical integration.

    Uses direct discrete Riemann summation over [-pi, pi) without FFT or DFT.
    """
    if signal.ndim != 1:
        raise ValueError("Signal must be a 1-D array")
    if signal.size == 0:
        raise ValueError("Signal must not be empty")
    if num_terms < 0:
        raise ValueError("num_terms must be non-negative")

    M = signal.size
    x = _grid_points(M)
    dx = (2.0 * np.pi) / M  # uniform spacing over [-pi, pi)

    a0 = (1.0 / np.pi) * np.sum(signal) * dx

    an = np.empty(num_terms, dtype=float)
    bn = np.empty(num_terms, dtype=float)

    for n in range(1, num_terms + 1):
        cos_nx = np.cos(n * x)
        sin_nx = np.sin(n * x)
        an[n - 1] = (1.0 / np.pi) * np.sum(signal * cos_nx) * dx
        bn[n - 1] = (1.0 / np.pi) * np.sum(signal * sin_nx) * dx

    return float(a0), an, bn


def reconstruct_signal(a0: float, an: np.ndarray, bn: np.ndarray, length: int) -> np.ndarray:
    """Reconstruct a 1-D signal from its Fourier Series coefficients."""
    x = _grid_points(length)
    f_hat = (a0 / 2.0) * np.ones_like(x)
    for n, (a_n, b_n) in enumerate(zip(an, bn), start=1):
        f_hat += a_n * np.cos(n * x) + b_n * np.sin(n * x)
    return f_hat


def fourier_approximate_image_rows(image: np.ndarray, num_terms: int) -> np.ndarray:
    """Approximate each row of a 2-D grayscale image using classical Fourier Series.

    Computes the exact same discrete numerical integration formulas for a0, an, bn
    across every row without using FFT, DFT, or DCT.
    """
    if image.ndim != 2:
        raise ValueError("Image must be a 2-D array")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Image must not be empty")
    if num_terms < 0:
        raise ValueError("num_terms must be non-negative")

    rows_f = image.astype(float)
    _, cols = rows_f.shape
    x = _grid_points(cols)
    dx = (2.0 * np.pi) / cols

    # DC term a0 per row
    a0 = (1.0 / np.pi) * np.sum(rows_f, axis=1) * dx
    approx = np.repeat((a0 / 2.0)[:, np.newaxis], cols, axis=1)

    # Harmonic terms n = 1 .. num_terms
    for n in range(1, num_terms + 1):
        cos_nx = np.cos(n * x)
        sin_nx = np.sin(n * x)
        an = (1.0 / np.pi) * (rows_f @ cos_nx) * dx
        bn = (1.0 / np.pi) * (rows_f @ sin_nx) * dx
        approx += np.outer(an, cos_nx) + np.outer(bn, sin_nx)

    return np.clip(approx, 0, 255).astype(np.uint8)


def mean_squared_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Mean Squared Error between two arrays of identical shape."""
    if original.shape != reconstructed.shape:
        raise ValueError("Images must have the same shape for MSE computation")
    return float(np.mean((original.astype(float) - reconstructed.astype(float)) ** 2))


def root_mean_squared_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Root Mean Squared Error between two arrays of identical shape."""
    return float(np.sqrt(mean_squared_error(original, reconstructed)))


def peak_signal_to_noise_ratio(original: np.ndarray, reconstructed: np.ndarray) -> float | None:
    """Peak Signal-to-Noise Ratio (dB) for 8-bit grayscale images. Returns None when MSE is 0."""
    mse_val = mean_squared_error(original, reconstructed)
    if mse_val == 0:
        return None
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse_val))


def load_grayscale_image_bytes(raw_bytes: bytes, max_dim: int = 256) -> dict:
    """Decode raw image bytes into a 2-D grayscale uint8 array, safely capping size for serverless speed."""
    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            gray = img.convert("L")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or unsupported image file: {exc}") from exc

    orig_w, orig_h = gray.size
    if orig_w < 4 or orig_h < 4:
        raise ValueError("Image dimensions must be at least 4x4 pixels.")

    resized = False
    if max(orig_w, orig_h) > max_dim:
        scale = max_dim / float(max(orig_w, orig_h))
        new_w = max(4, int(round(orig_w * scale)))
        new_h = max(4, int(round(orig_h * scale)))
        gray = gray.resize((new_w, new_h), Image.Resampling.LANCZOS)
        resized = True

    arr = np.array(gray, dtype=np.uint8)
    return {
        "array": arr,
        "original_width": orig_w,
        "original_height": orig_h,
        "processed_width": int(arr.shape[1]),
        "processed_height": int(arr.shape[0]),
        "resized": resized,
    }


def array_to_png_bytes(img_array: np.ndarray) -> bytes:
    """Encode a 2-D uint8 NumPy array into PNG bytes."""
    buf = BytesIO()
    Image.fromarray(img_array.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def array_to_png_base64(img_array: np.ndarray) -> str:
    """Encode a 2-D uint8 NumPy array as a base64 PNG data URI."""
    encoded = base64.b64encode(array_to_png_bytes(img_array)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def generate_sample_images() -> dict:
    """Generate built-in 128x128 mathematical grayscale sample images in memory."""
    size = 128
    y, x = np.mgrid[0:size, 0:size]
    xn = np.linspace(-np.pi, np.pi, size, endpoint=False)
    yn = np.linspace(-np.pi, np.pi, size, endpoint=False)
    xx, yy = np.meshgrid(xn, yn)

    grad_wave = 127.5 + 70.0 * np.sin(xx) * np.cos(yy) + 45.0 * (xx / np.pi)
    img_grad = np.clip(grad_wave, 0, 255).astype(np.uint8)

    stripes = 127.5 + 95.0 * np.sin(6.0 * xx + 2.0 * yy) + 25.0 * np.cos(12.0 * xx)
    img_stripes = np.clip(stripes, 0, 255).astype(np.uint8)

    r = np.sqrt(xx**2 + yy**2)
    rings = 127.5 + 110.0 * np.cos(5.0 * r)
    img_rings = np.clip(rings, 0, 255).astype(np.uint8)

    checker = (((x // 16) + (y // 16)) % 2) * 180.0 + 35.0
    img_checker = np.clip(checker, 0, 255).astype(np.uint8)

    return {
        "gradient_wave": {
            "id": "gradient_wave",
            "name": "Smooth Gradient & Wave",
            "description": "Continuous diagonal intensity gradient modulated by sinusoidal waves.",
            "array": img_grad,
        },
        "periodic_stripes": {
            "id": "periodic_stripes",
            "name": "Periodic Stripes Texture",
            "description": "Multi-harmonic diagonal stripe texture ideal for row/column signal analysis.",
            "array": img_stripes,
        },
        "concentric_rings": {
            "id": "concentric_rings",
            "name": "Concentric Rings Pattern",
            "description": "Radial cosine interference pattern with circular symmetry.",
            "array": img_rings,
        },
        "checkerboard": {
            "id": "checkerboard",
            "name": "Geometric Checkerboard",
            "description": "Sharp step edges highlighting smoothness vs fine-detail trade-offs.",
            "array": img_checker,
        },
    }
