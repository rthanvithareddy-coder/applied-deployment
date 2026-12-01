import numpy as np, sys, os
sys.path.append(os.getcwd())
from utils import compute_fourier_coeffs, reconstruct_signal, fourier_approximate_image_rows, mean_squared_error
# synthetic image 8x8 gradient
img = np.tile(np.arange(8, dtype=np.uint8) * 32, (8, 1))
terms = 5
approx = fourier_approximate_image_rows(img, terms)
mse = mean_squared_error(img, approx)
print('MSE:', mse)
