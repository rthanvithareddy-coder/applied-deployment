import numpy as np

def _grid_points(num_samples: int):
    """Return x values uniformly spaced over [-π, π) for num_samples points."""
    return np.linspace(-np.pi, np.pi, num_samples, endpoint=False)

def compute_fourier_coeffs(signal: np.ndarray, num_terms: int):
    """Compute Fourier series coefficients for a 1‑D signal.

    Parameters
    ----------
    signal: np.ndarray
        Input signal values (real numbers). Length defines the sampling grid.
    num_terms: int
        Number of sine/cosine term pairs to compute (N in the series).

    Returns
    -------
    a0: float
        Constant term (multiplied by 1/2 in reconstruction).
    an: np.ndarray
        Cosine coefficients of shape (num_terms,).
    bn: np.ndarray
        Sine coefficients of shape (num_terms,).
    """
    if signal.ndim != 1:
        raise ValueError("Signal must be a 1‑D array")
    if signal.size == 0:
        raise ValueError("Signal must not be empty")
    if num_terms < 0:
        raise ValueError("num_terms must be non‑negative")

    M = signal.size
    x = _grid_points(M)
    dx = (2.0 * np.pi) / M  # uniform spacing over [-π, π)

    # a0 term
    a0 = (1.0 / np.pi) * np.sum(signal) * dx

    # Allocate arrays for an, bn
    an = np.empty(num_terms, dtype=float)
    bn = np.empty(num_terms, dtype=float)

    for n in range(1, num_terms + 1):
        cos_nx = np.cos(n * x)
        sin_nx = np.sin(n * x)
        an[n - 1] = (1.0 / np.pi) * np.sum(signal * cos_nx) * dx
        bn[n - 1] = (1.0 / np.pi) * np.sum(signal * sin_nx) * dx

    return a0, an, bn

def reconstruct_signal(a0: float, an: np.ndarray, bn: np.ndarray, length: int):
    """Reconstruct a signal from its Fourier coefficients.

    Parameters
    ----------
    a0, an, bn: as returned by ``compute_fourier_coeffs``.
    length: int
        Desired number of samples (should match original signal length).
    """
    x = _grid_points(length)
    f_hat = a0 / 2.0 * np.ones_like(x)
    for n, (a_n, b_n) in enumerate(zip(an, bn), start=1):
        f_hat += a_n * np.cos(n * x) + b_n * np.sin(n * x)
    return f_hat

def fourier_approximate_image_rows(image: np.ndarray, num_terms: int):
    """Approximate each row of a 2‑D grayscale image using Fourier series.

    Parameters
    ----------
    image: np.ndarray
        2‑D array with dtype uint8 (0‑255).
    num_terms: int
        Number of Fourier terms per row.

    Returns
    -------
    approx: np.ndarray
        Approximated image with the same shape as ``image`` and dtype uint8.
    """
    if image.ndim != 2:
        raise ValueError("Image must be a 2‑D array")

    rows, cols = image.shape
    approx = np.empty_like(image, dtype=float)
    for r in range(rows):
        a0, an, bn = compute_fourier_coeffs(image[r, :].astype(float), num_terms)
        approx[r, :] = reconstruct_signal(a0, an, bn, cols)
    # Clip to valid pixel range and convert back to uint8
    approx = np.clip(approx, 0, 255).astype(np.uint8)
    return approx

def mean_squared_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Mean squared error between two images of identical shape."""
    if original.shape != reconstructed.shape:
        raise ValueError("Images must have the same shape for MSE computation")
    return float(np.mean((original.astype(float) - reconstructed.astype(float)) ** 2))
