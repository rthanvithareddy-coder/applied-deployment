# Image Pattern Analysis Using Fourier Series Approximation

An Applied Mathematics & Python web platform built with **FastAPI**, **NumPy**, **Pillow**, and a responsive **HTML5 / CSS3 / JavaScript** interface, ready for **Vercel** deployment.

> **Mathematical Constraint:** This project exclusively uses classical trigonometric Fourier Series ($a_0, a_n, b_n$) calculated through direct numerical integration (discrete Riemann summation). It strictly excludes FFT, DFT, DCT, OpenCV, Machine Learning, and Deep Learning.

## Applications Included

1. **Application 1 – Image Pattern Approximation**: Row-by-row grayscale reconstruction using selected Fourier terms, original vs reconstructed vs pixel error heatmap, MSE, RMSE, PSNR, Fourier coefficient bars, MSE convergence curve, and PNG/CSV downloads.
2. **Application 2 – Texture Pattern Analysis**: Horizontal row or vertical column 1-D intensity extraction, original/reconstructed/combined plots, cosine ($a_n$) & sine ($b_n$) coefficient spectrum, dominant harmonic detection, and CSV/PNG exports (mathematical visualization, not an automatic defect detector).
3. **Application 3 – Image Enhancement Using Fourier Series**: Visualizes smoothness vs fine-detail preservation across Low, Selected, and Higher Fourier term levels.
4. **Mathematical Theory, How It Works & About/History**: Interactive 1-D waveform convergence demo, step-by-step computational pipeline, and session analysis history export.

## Project Structure

```text
applied/
├── app.py               # FastAPI entrypoint exporting top-level `app` for Vercel
├── utils.py             # Classical Fourier Series numerical integration & image utilities
├── requirements.txt     # Python dependencies (FastAPI, Uvicorn, NumPy, Pillow, python-multipart)
├── static/
│   ├── index.html       # Responsive multi-view single-page frontend
│   ├── styles.css       # Midnight Navy glassmorphic theme
│   └── script.js        # API integration, Canvas charts, drag-and-drop upload & downloads
├── .gitignore
└── README.md
```

## Run Locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

On Windows if `uvicorn` is not on PATH:

```powershell
py -m pip install -r requirements.txt
py -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/`.

## Deploy on Vercel

1. Push changes on branch `main` to `rthanvithareddy-coder/applied-deployment`.
2. In Vercel, trigger a redeployment (Vercel automatically detects `app = FastAPI(...)` in `app.py` and the `/static` mount).
