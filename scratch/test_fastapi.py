import io
import sys
sys.path.insert(0, r"C:\Users\rthan\OneDrive\Desktop\applied")

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from app import app
from utils import compute_fourier_coeffs, reconstruct_signal, fourier_approximate_image_rows

client = TestClient(app)

# 1. Verify top-level app exists and routes respond
r_root = client.get("/")
assert r_root.status_code == 200 and "Fourier Vision Lab" in r_root.text, r_root.status_code

r_health = client.get("/health")
assert r_health.status_code == 200 and r_health.json()["status"] == "ok"
assert r_health.json()["uses_fft_or_dft"] is False

r_api_health = client.get("/api/health")
assert r_api_health.status_code == 200

# 2. Verify static assets
assert client.get("/static/styles.css").status_code == 200
assert client.get("/static/script.js").status_code == 200

# 3. Verify samples
r_samples = client.get("/api/samples")
assert r_samples.status_code == 200
assert len(r_samples.json()["samples"]) == 4

# 4. Verify vectorized fourier_approximate_image_rows matches scalar 1-D row-by-row exact math
test_img = np.tile(np.linspace(0, 255, 32), (16, 1)).astype(np.uint8)
vec_res = fourier_approximate_image_rows(test_img, 7)
for r_idx in range(test_img.shape[0]):
    a0, an, bn = compute_fourier_coeffs(test_img[r_idx].astype(float), 7)
    rec = np.clip(reconstruct_signal(a0, an, bn, 32), 0, 255).astype(np.uint8)
    assert np.array_equal(vec_res[r_idx], rec), f"Mismatch on row {r_idx}"

# 5. Verify image upload (PNG) + App 1 + Download PNG + App 2 + App 3 + Invalid upload
buf = io.BytesIO()
Image.fromarray(test_img).save(buf, format="PNG")
png_bytes = buf.getvalue()

r_insp = client.post("/api/inspect-image", files={"file": ("test.png", png_bytes, "image/png")})
assert r_insp.status_code == 200
assert r_insp.json()["processed_width"] == 32

r_bad = client.post("/api/inspect-image", files={"file": ("bad.png", b"not-an-image", "image/png")})
assert r_bad.status_code == 400

r_app1 = client.post(
    "/api/app1/approximate",
    files={"file": ("test.png", png_bytes, "image/png")},
    data={"num_terms": "10", "inspect_row": "4"},
)
assert r_app1.status_code == 200
j1 = r_app1.json()
assert "mse" in j1 and "rmse" in j1 and "psnr" in j1 and len(j1["an"]) == 10

r_dl = client.post(
    "/api/download-png",
    files={"file": ("test.png", png_bytes, "image/png")},
    data={"num_terms": "10"},
)
assert r_dl.status_code == 200 and r_dl.headers["content-type"] == "image/png"

r_app2 = client.post(
    "/api/app2/texture",
    data={"sample_id": "periodic_stripes", "orientation": "row", "index": "32", "num_terms": "15"},
)
assert r_app2.status_code == 200
j2 = r_app2.json()
assert j2["dominant_harmonic"] == 6

r_app3 = client.post(
    "/api/app3/enhance",
    data={"sample_id": "checkerboard", "num_terms": "18"},
)
assert r_app3.status_code == 200
j3 = r_app3.json()
assert j3["low"]["mse"] > j3["selected"]["mse"] >= j3["high"]["mse"]

r_th = client.post(
    "/api/theory/demo",
    data={"waveform": "square", "length": "120", "num_terms": "7"},
)
assert r_th.status_code == 200 and r_th.json()["mse"] < 0.1

print("ALL FASTAPI & MATH TESTS PASSED!")
