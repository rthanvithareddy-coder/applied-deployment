from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np

from utils import (
    array_to_png_base64,
    array_to_png_bytes,
    compute_fourier_coeffs,
    fourier_approximate_image_rows,
    generate_sample_images,
    load_grayscale_image_bytes,
    mean_squared_error,
    peak_signal_to_noise_ratio,
    reconstruct_signal,
    root_mean_squared_error,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Image Pattern Analysis Using Fourier Series Approximation",
    description=(
        "Applied Mathematics platform using classical sine and cosine Fourier Series "
        "computed via numerical integration (no FFT, DFT, DCT, OpenCV, or ML)."
    ),
    version="2.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

SAMPLES = generate_sample_images()
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB safety limit


async def _resolve_image_input(
    file: Optional[UploadFile],
    sample_id: Optional[str],
) -> dict:
    """Resolve either an uploaded image file or a built-in sample image into a grayscale array dict."""
    if file is not None and file.filename:
        raw = await file.read()
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="Image file exceeds the 8 MB upload limit.")
        try:
            meta = load_grayscale_image_bytes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        meta["source_name"] = file.filename
        return meta

    if sample_id and sample_id in SAMPLES:
        arr = SAMPLES[sample_id]["array"]
        return {
            "array": arr,
            "original_width": int(arr.shape[1]),
            "original_height": int(arr.shape[0]),
            "processed_width": int(arr.shape[1]),
            "processed_height": int(arr.shape[0]),
            "resized": False,
            "source_name": SAMPLES[sample_id]["name"],
        }

    raise HTTPException(
        status_code=400,
        detail="Please upload a valid image (PNG, JPG, BMP) or choose a built-in sample image.",
    )


@app.get("/")
async def read_root():
    """Serve the main single-page web application."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Frontend index.html is missing.")
    return FileResponse(str(index_path))


@app.get("/health")
@app.get("/api/health")
async def health_check():
    """Health-check endpoint for local verification and Vercel monitoring."""
    return {
        "status": "ok",
        "service": "Image Pattern Analysis Using Fourier Series Approximation",
        "methodology": "Classical Fourier Series (Sine & Cosine Numerical Integration)",
        "uses_fft_or_dft": False,
    }


@app.get("/api/samples")
async def list_samples():
    """Return built-in grayscale sample images with previews."""
    items = []
    for sample in SAMPLES.values():
        arr = sample["array"]
        items.append(
            {
                "id": sample["id"],
                "name": sample["name"],
                "description": sample["description"],
                "width": int(arr.shape[1]),
                "height": int(arr.shape[0]),
                "preview_png": array_to_png_base64(arr),
            }
        )
    return {"samples": items}


@app.post("/api/inspect-image")
async def inspect_image(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
):
    """Validate and inspect an uploaded or sample image, returning grayscale dimensions and preview."""
    meta = await _resolve_image_input(file, sample_id)
    arr = meta["array"]
    rows, cols = arr.shape
    max_terms = max(1, min(100, (cols - 1) // 2))
    return {
        "source_name": meta["source_name"],
        "original_width": meta["original_width"],
        "original_height": meta["original_height"],
        "processed_width": meta["processed_width"],
        "processed_height": meta["processed_height"],
        "resized": meta["resized"],
        "total_pixels": int(rows * cols),
        "mean_intensity": round(float(np.mean(arr)), 2),
        "min_intensity": int(np.min(arr)),
        "max_intensity": int(np.max(arr)),
        "max_terms": max_terms,
        "preview_png": array_to_png_base64(arr),
    }


@app.post("/api/app1/approximate")
async def app1_approximate(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    num_terms: int = Form(default=15),
    inspect_row: Optional[int] = Form(default=None),
):
    """Application 1: Row-by-row Fourier Series image approximation, error metrics, and curve."""
    meta = await _resolve_image_input(file, sample_id)
    img = meta["array"]
    rows, cols = img.shape
    max_terms = max(1, min(100, (cols - 1) // 2))
    n_terms = max(0, min(num_terms, max_terms))
    row_idx = rows // 2 if inspect_row is None else max(0, min(inspect_row, rows - 1))

    approx = fourier_approximate_image_rows(img, n_terms)
    diff_map = np.abs(img.astype(float) - approx.astype(float)).astype(np.uint8)

    mse_val = mean_squared_error(img, approx)
    rmse_val = root_mean_squared_error(img, approx)
    psnr_val = peak_signal_to_noise_ratio(img, approx)

    # Compute Fourier coefficients and convergence curve for the inspected row
    row_signal = img[row_idx, :].astype(float)
    a0_r, an_r, bn_r = compute_fourier_coeffs(row_signal, n_terms)

    sample_counts = sorted({t for t in [0, 1, 2, 5, 10, 20, 35, max_terms, n_terms] if t <= max_terms})
    curve_mse = []
    for t in sample_counts:
        a0_t, an_t, bn_t = compute_fourier_coeffs(row_signal, t)
        rec_t = reconstruct_signal(a0_t, an_t, bn_t, cols)
        curve_mse.append(round(float(np.mean((row_signal - rec_t) ** 2)), 4))

    return {
        "source_name": meta["source_name"],
        "original_width": meta["original_width"],
        "original_height": meta["original_height"],
        "processed_width": meta["processed_width"],
        "processed_height": meta["processed_height"],
        "resized": meta["resized"],
        "total_pixels": int(rows * cols),
        "mean_intensity": round(float(np.mean(img)), 2),
        "num_terms": n_terms,
        "max_terms": max_terms,
        "inspect_row": row_idx,
        "mse": round(mse_val, 4),
        "rmse": round(rmse_val, 4),
        "psnr": None if psnr_val is None else round(psnr_val, 3),
        "a0": round(a0_r, 4),
        "an": [round(float(v), 4) for v in an_r],
        "bn": [round(float(v), 4) for v in bn_r],
        "curve_n": sample_counts,
        "curve_mse": curve_mse,
        "original_png": array_to_png_base64(img),
        "reconstructed_png": array_to_png_base64(approx),
        "error_map_png": array_to_png_base64(diff_map),
    }


@app.post("/api/download-png")
async def download_reconstructed_png(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    num_terms: int = Form(default=15),
    prefix: str = Form(default="fourier_reconstructed"),
):
    """Return the reconstructed grayscale image directly as a downloadable PNG stream."""
    meta = await _resolve_image_input(file, sample_id)
    img = meta["array"]
    _, cols = img.shape
    max_terms = max(1, min(100, (cols - 1) // 2))
    n_terms = max(0, min(num_terms, max_terms))

    approx = fourier_approximate_image_rows(img, n_terms)
    png_bytes = array_to_png_bytes(approx)
    safe_prefix = "".join(ch for ch in prefix if ch.isalnum() or ch in ("_", "-")) or "fourier"
    filename = f"{safe_prefix}_{n_terms}terms.png"

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/app2/texture")
async def app2_texture_analysis(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    orientation: str = Form(default="row"),
    index: Optional[int] = Form(default=None),
    num_terms: int = Form(default=15),
):
    """Application 2: Analyze a row or column slice of a texture image using Fourier Series."""
    meta = await _resolve_image_input(file, sample_id)
    tex_img = meta["array"]
    rows, cols = tex_img.shape

    orient = orientation.strip().lower()
    if orient not in ("row", "column"):
        raise HTTPException(status_code=400, detail="Orientation must be 'row' or 'column'.")

    max_index = rows - 1 if orient == "row" else cols - 1
    slice_idx = max_index // 2 if index is None else max(0, min(index, max_index))
    signal = tex_img[slice_idx, :] if orient == "row" else tex_img[:, slice_idx]

    sig_len = len(signal)
    max_terms = max(1, min(100, (sig_len - 1) // 2))
    n_terms = max(0, min(num_terms, max_terms))

    a0, an, bn = compute_fourier_coeffs(signal.astype(float), n_terms)
    recon = reconstruct_signal(a0, an, bn, sig_len)

    sig_f = signal.astype(float)
    sig_mse = float(np.mean((sig_f - recon) ** 2))
    sig_rmse = float(np.sqrt(sig_mse))
    sig_max_err = float(np.max(np.abs(sig_f - recon)))

    dominant_n = None
    dominant_amp = None
    if len(an) > 0:
        mags = np.sqrt(an**2 + bn**2)
        dominant_n = int(np.argmax(mags)) + 1
        dominant_amp = round(float(mags[dominant_n - 1]), 3)

    return {
        "source_name": meta["source_name"],
        "processed_width": cols,
        "processed_height": rows,
        "orientation": orient,
        "index": slice_idx,
        "max_index": max_index,
        "signal_length": sig_len,
        "num_terms": n_terms,
        "max_terms": max_terms,
        "signal_mse": round(sig_mse, 4),
        "signal_rmse": round(sig_rmse, 4),
        "max_abs_error": round(sig_max_err, 3),
        "dc_mean": round(a0 / 2.0, 3),
        "a0": round(a0, 4),
        "an": [round(float(v), 4) for v in an],
        "bn": [round(float(v), 4) for v in bn],
        "dominant_harmonic": dominant_n,
        "dominant_amplitude": dominant_amp,
        "original_signal": [round(float(v), 3) for v in sig_f],
        "reconstructed_signal": [round(float(v), 3) for v in recon],
        "texture_png": array_to_png_base64(tex_img),
    }


@app.post("/api/app3/enhance")
async def app3_enhance(
    file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    num_terms: int = Form(default=18),
):
    """Application 3: Compare smoothness vs fine-detail preservation across Fourier term levels."""
    meta = await _resolve_image_input(file, sample_id)
    img = meta["array"]
    rows, cols = img.shape
    max_terms = max(1, min(100, (cols - 1) // 2))
    n_terms = max(0, min(num_terms, max_terms))

    low_n = max(1, min(5, max_terms))
    high_n = max(n_terms, min(max_terms, max(35, n_terms * 2)))

    recon_sel = fourier_approximate_image_rows(img, n_terms)
    recon_low = fourier_approximate_image_rows(img, low_n)
    recon_high = fourier_approximate_image_rows(img, high_n)

    def _metrics(rec: np.ndarray, terms_used: int) -> dict:
        p_val = peak_signal_to_noise_ratio(img, rec)
        return {
            "terms": terms_used,
            "mse": round(mean_squared_error(img, rec), 4),
            "rmse": round(root_mean_squared_error(img, rec), 4),
            "psnr": None if p_val is None else round(p_val, 3),
            "png": array_to_png_base64(rec),
        }

    return {
        "source_name": meta["source_name"],
        "processed_width": cols,
        "processed_height": rows,
        "max_terms": max_terms,
        "original_png": array_to_png_base64(img),
        "selected": _metrics(recon_sel, n_terms),
        "low": _metrics(recon_low, low_n),
        "high": _metrics(recon_high, high_n),
    }


@app.post("/api/theory/demo")
async def theory_convergence_demo(
    waveform: str = Form(default="square"),
    length: int = Form(default=120),
    num_terms: int = Form(default=7),
):
    """Interactive 1-D Fourier Series convergence demonstration for the Mathematical Theory section."""
    m = max(40, min(240, length))
    max_n = min(50, (m - 1) // 2)
    n_terms = max(0, min(num_terms, max_n))

    x_grid = np.linspace(-np.pi, np.pi, m, endpoint=False)
    wf = waveform.strip().lower()
    if wf == "square":
        sig = np.where(np.sin(x_grid) >= 0, 1.0, -1.0)
        label = "Square Wave"
    elif wf == "sawtooth":
        sig = x_grid / np.pi
        label = "Sawtooth Wave"
    elif wf == "composite":
        sig = 0.7 * np.sin(2.0 * x_grid) + 0.5 * np.cos(5.0 * x_grid)
        label = "Composite Sine + Cosine"
    elif wf == "pulse":
        sig = np.where(np.abs(x_grid) < np.pi / 2.0, 1.0, 0.0)
        label = "Step Pulse"
    else:
        raise HTTPException(status_code=400, detail="Unsupported waveform type.")

    a0, an, bn = compute_fourier_coeffs(sig, n_terms)
    recon = reconstruct_signal(a0, an, bn, m)
    mse_val = float(np.mean((sig - recon) ** 2))

    return {
        "waveform": label,
        "length": m,
        "num_terms": n_terms,
        "max_terms": max_n,
        "mse": round(mse_val, 5),
        "a0": round(a0, 4),
        "an": [round(float(v), 4) for v in an],
        "bn": [round(float(v), 4) for v in bn],
        "original_signal": [round(float(v), 4) for v in sig],
        "reconstructed_signal": [round(float(v), 4) for v in recon],
    }
