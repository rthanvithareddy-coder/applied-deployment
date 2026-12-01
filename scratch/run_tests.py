import numpy as np, os, sys
sys.path.append(os.getcwd())
from utils import compute_fourier_coeffs, reconstruct_signal, fourier_approximate_image_rows, mean_squared_error
# synthetic gradient image 64x64
a = np.linspace(0, 255, 64, dtype=np.float64)
img = np.tile(a, (64, 1)).astype(np.uint8)
# test with 0 terms
approx0 = fourier_approximate_image_rows(img, 0)
print('MSE 0 terms:', mean_squared_error(img, approx0))
# test with 5 terms
approx5 = fourier_approximate_image_rows(img, 5)
print('MSE 5 terms:', mean_squared_error(img, approx5))
# test with full terms
approx64 = fourier_approximate_image_rows(img, 64)
print('MSE 64 terms:', mean_squared_error(img, approx64))
# texture analysis on a row
row = img[32]
a0, an, bn = compute_fourier_coeffs(row.astype(float), 10)
recon = reconstruct_signal(a0, an, bn, len(row))
print('Row MSE 10 terms:', np.mean((row - recon) ** 2))
