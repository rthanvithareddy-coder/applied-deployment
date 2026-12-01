# Image Pattern Analysis Using Fourier Series Approximation

An Applied Mathematics & Python interactive web application built with **Streamlit**, **NumPy**, **Matplotlib**, and **Pillow** demonstrating three independent applications of **classical Fourier Series approximation** using sine and cosine terms computed via numerical integration.

> **Mathematical Constraint:** This project exclusively uses classical trigonometric Fourier Series ($a_0, a_n, b_n$) calculated through discrete numerical summation. It strictly avoids FFT, DFT, DCT, OpenCV, Machine Learning, and Deep Learning.

## Applications Included

1. **Application 1 – Image Pattern Approximation**: Reconstructs grayscale images row by row using selected Fourier terms, showing original vs reconstructed images, error heatmap, MSE, RMSE, PSNR, coefficient bar charts, error curve, and downloadable PNG/CSV outputs.
2. **Application 2 – Texture Pattern Analysis**: Extracts a horizontal row or vertical column as a periodic 1-D intensity signal, plots original vs reconstructed signals, visualizes cosine ($a_n$) and sine ($b_n$) coefficients, and highlights dominant periodic harmonics (mathematical visualization, not defect detection).
3. **Application 3 – Image Enhancement Using Fourier Series**: Compares low-order smoothing and higher-order detail preservation across multiple Fourier truncation levels.
4. **Mathematical Theory, How It Works & About Project**: Interactive 1-D waveform convergence demo, step-by-step pipeline overview, and session history export.

## Project Structure

```text
applied/
├── .streamlit/
│   └── config.toml      # Dark theme & headless server configuration
├── app.py               # Main Streamlit UI and interactive visualizations
├── utils.py             # Classical Fourier Series numerical integration & reconstruction
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation & run instructions
```

## Installation & Execution

```bash
pip install -r requirements.txt
streamlit run app.py
```

If `python` or `streamlit` is not on your system `PATH` on Windows, run:

```bash
py -m pip install -r requirements.txt
py -m streamlit run app.py --server.port 8501
```
