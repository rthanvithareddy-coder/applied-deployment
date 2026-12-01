import csv
from datetime import datetime
from io import BytesIO, StringIO

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st

from utils import (
    compute_fourier_coeffs,
    fourier_approximate_image_rows,
    mean_squared_error,
    reconstruct_signal,
)

# ---------------------------------------------------------------------------
# Page Configuration (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Image Pattern Analysis Using Fourier Series Approximation",
    page_icon="〰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling & Theme
# ---------------------------------------------------------------------------
PAGES = [
    "Home Dashboard",
    "Image Pattern Approximation",
    "Texture Pattern Analysis",
    "Image Enhancement",
    "Mathematical Theory",
    "How It Works",
    "About Project",
]


def inject_css() -> None:
    """Inject custom Midnight Navy & Electric Blue glassmorphic theme CSS."""
    st.markdown(
        """
        <style>
        /* Main application background */
        .stApp {
            background: radial-gradient(circle at top right, #17233B 0%, #0B1020 55%, #080C18 100%);
            color: #F8FAFC;
        }
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #111A2E 0%, #0B1020 100%);
            border-right: 1px solid rgba(59, 130, 246, 0.22);
        }
        section[data-testid="stSidebar"] * {
            color: #F8FAFC;
        }
        /* Typography */
        h1, h2, h3, h4 {
            color: #F8FAFC !important;
            letter-spacing: -0.01em;
        }
        p, li, label, .stMarkdown {
            color: #CBD5E1;
        }
        /* Glassmorphic cards */
        .glass-card {
            background: rgba(23, 35, 59, 0.78);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(59, 130, 246, 0.25);
            border-radius: 14px;
            padding: 20px 22px;
            margin-bottom: 16px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .glass-card:hover {
            transform: translateY(-2px);
            border-color: rgba(34, 211, 238, 0.5);
        }
        .hero-box {
            background: linear-gradient(135deg, rgba(23, 35, 59, 0.92), rgba(17, 26, 46, 0.96));
            border: 1px solid rgba(139, 92, 246, 0.35);
            border-radius: 18px;
            padding: 28px 30px;
            margin-bottom: 22px;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
        }
        .badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(59, 130, 246, 0.18);
            color: #22D3EE;
            border: 1px solid rgba(34, 211, 238, 0.35);
            margin-bottom: 10px;
        }
        .card-title {
            color: #F8FAFC;
            font-size: 1.12rem;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .card-sub {
            color: #A8B3C7;
            font-size: 0.93rem;
            line-height: 1.5;
        }
        /* Gradient buttons */
        .stButton > button {
            background: linear-gradient(90deg, #3B82F6 0%, #8B5CF6 100%);
            color: #FFFFFF !important;
            border: none;
            border-radius: 10px;
            padding: 0.55rem 1.2rem;
            font-weight: 600;
            box-shadow: 0 4px 14px rgba(59, 130, 246, 0.35);
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            opacity: 0.92;
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(139, 92, 246, 0.45);
        }
        .stDownloadButton > button {
            background: linear-gradient(90deg, #0EA5E9 0%, #3B82F6 100%);
            color: #FFFFFF !important;
            border: none;
            border-radius: 10px;
            font-weight: 600;
        }
        /* Metric cards */
        div[data-testid="stMetric"] {
            background: #17233B;
            border: 1px solid rgba(59, 130, 246, 0.28);
            border-radius: 12px;
            padding: 12px 16px;
        }
        div[data-testid="stMetricLabel"] {
            color: #A8B3C7 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #22D3EE !important;
        }
        /* File uploader & inputs */
        div[data-testid="stFileUploader"] {
            background: rgba(23, 35, 59, 0.6);
            border: 1px dashed rgba(59, 130, 246, 0.45);
            border-radius: 12px;
            padding: 10px;
        }
        hr {
            border-color: rgba(168, 179, 199, 0.16);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Mathematical, Image, Export & Chart Helpers
# ---------------------------------------------------------------------------
def load_image(file) -> np.ndarray:
    """Load an uploaded image file, convert to grayscale, and return 2-D uint8 array."""
    try:
        file.seek(0)
        img = Image.open(file).convert("L")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    arr = np.array(img, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError("Image must have at least 2x2 pixels.")
    return arr


def rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Root Mean Squared Error between two arrays."""
    return float(np.sqrt(mean_squared_error(original, reconstructed)))


def psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB) for 8-bit grayscale images."""
    mse_val = mean_squared_error(original, reconstructed)
    if mse_val == 0:
        return float("inf")
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse_val))


def array_to_png_bytes(img_array: np.ndarray) -> bytes:
    """Encode a 2-D uint8 array as PNG bytes."""
    buf = BytesIO()
    Image.fromarray(img_array.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def fig_to_png_bytes(fig: plt.Figure) -> bytes:
    """Encode a Matplotlib figure as high-DPI PNG bytes."""
    buf = BytesIO()
    fig.savefig(buf, format="PNG", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    return buf.getvalue()


def rows_to_csv_bytes(headers: list, rows: list) -> bytes:
    """Serialize tabular metrics or coefficients to UTF-8 CSV bytes."""
    sio = StringIO()
    writer = csv.writer(sio)
    writer.writerow(headers)
    writer.writerows(rows)
    return sio.getvalue().encode("utf-8")


def style_dark_axes(fig: plt.Figure, ax: plt.Axes) -> None:
    """Apply consistent Midnight Navy & Cyan dark chart styling."""
    fig.patch.set_facecolor("#111A2E")
    ax.set_facecolor("#17233B")
    ax.tick_params(colors="#CBD5E1", labelsize=9)
    ax.xaxis.label.set_color("#E2E8F0")
    ax.yaxis.label.set_color("#E2E8F0")
    ax.title.set_color("#F8FAFC")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, linestyle="--", alpha=0.25, color="#94A3B8")


def plot_signal(
    original: np.ndarray,
    reconstructed: np.ndarray,
    title: str,
    show_original: bool = True,
    show_reconstructed: bool = True,
) -> plt.Figure:
    """Create a dark-themed Matplotlib figure comparing 1-D signals."""
    fig, ax = plt.subplots(figsize=(8, 3.4))
    style_dark_axes(fig, ax)
    if show_original:
        ax.plot(original, label="Original Signal", color="#22D3EE", linewidth=1.8)
    if show_reconstructed:
        ax.plot(reconstructed, label="Fourier Reconstruction", color="#8B5CF6", linewidth=1.8, linestyle="-")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Intensity")
    ax.set_title(title, fontsize=11, fontweight="bold")
    if show_original or show_reconstructed:
        leg = ax.legend(facecolor="#0B1020", edgecolor="#3B82F6", labelcolor="#F8FAFC")
        leg.get_frame().set_alpha(0.85)
    fig.tight_layout()
    return fig


def plot_coefficients(an: np.ndarray, bn: np.ndarray, title: str) -> plt.Figure:
    """Create a grouped bar chart of Fourier cosine (a_n) and sine (b_n) coefficients."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    style_dark_axes(fig, ax)
    n_terms = len(an)
    if n_terms == 0:
        ax.text(
            0.5,
            0.5,
            "0 harmonic terms selected (only DC component a0 / 2 is active).",
            ha="center",
            va="center",
            color="#A8B3C7",
            transform=ax.transAxes,
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
    else:
        indices = np.arange(1, n_terms + 1)
        ax.bar(indices - 0.18, an, width=0.36, label="a_n (Cosine)", color="#3B82F6")
        ax.bar(indices + 0.18, bn, width=0.36, label="b_n (Sine)", color="#22D3EE")
        ax.axhline(0, color="#64748B", linewidth=0.9)
        ax.set_xlabel("Harmonic Index (n)")
        ax.set_ylabel("Coefficient Value")
        ax.set_title(title, fontsize=11, fontweight="bold")
        leg = ax.legend(facecolor="#0B1020", edgecolor="#3B82F6", labelcolor="#F8FAFC")
        leg.get_frame().set_alpha(0.85)
    fig.tight_layout()
    return fig


def plot_error_curve(terms_list: list, mse_list: list, title: str) -> plt.Figure:
    """Plot reconstruction MSE versus number of Fourier terms."""
    fig, ax = plt.subplots(figsize=(8, 3.2))
    style_dark_axes(fig, ax)
    ax.plot(terms_list, mse_list, marker="o", color="#22D3EE", linewidth=2.0, markersize=5)
    ax.fill_between(terms_list, mse_list, color="#3B82F6", alpha=0.15)
    ax.set_xlabel("Number of Fourier Terms (N)")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


@st.cache_data
def get_sample_images() -> dict:
    """Generate built-in 128x128 grayscale sample images mathematically (no external assets)."""
    size = 128
    y, x = np.mgrid[0:size, 0:size]
    xn = np.linspace(-np.pi, np.pi, size, endpoint=False)
    yn = np.linspace(-np.pi, np.pi, size, endpoint=False)
    xx, yy = np.meshgrid(xn, yn)

    # 1. Smooth Gradient + Sinusoidal Wave
    grad_wave = 127.5 + 70.0 * np.sin(xx) * np.cos(yy) + 45.0 * (xx / np.pi)
    img_grad = np.clip(grad_wave, 0, 255).astype(np.uint8)

    # 2. Periodic Stripes Texture
    stripes = 127.5 + 95.0 * np.sin(6.0 * xx + 2.0 * yy) + 25.0 * np.cos(12.0 * xx)
    img_stripes = np.clip(stripes, 0, 255).astype(np.uint8)

    # 3. Concentric Rings Pattern
    r = np.sqrt(xx**2 + yy**2)
    rings = 127.5 + 110.0 * np.cos(5.0 * r)
    img_rings = np.clip(rings, 0, 255).astype(np.uint8)

    # 4. Geometric Checkerboard + Smooth Gradient (tests detail vs smoothness)
    checker = (((x // 16) + (y // 16)) % 2) * 180.0 + 35.0
    img_checker = np.clip(checker, 0, 255).astype(np.uint8)

    return {
        "Smooth Gradient & Wave (128x128)": img_grad,
        "Periodic Stripes Texture (128x128)": img_stripes,
        "Concentric Rings Pattern (128x128)": img_rings,
        "Geometric Checkerboard (128x128)": img_checker,
    }


def choose_image_source(prefix: str, label: str, default_sample_idx: int = 0):
    """Reusable uploader + built-in sample selector returning (img_array, source_name) or (None, None)."""
    samples = get_sample_images()
    sample_names = list(samples.keys())

    col_src1, col_src2 = st.columns([1.2, 1.8])
    with col_src1:
        source_mode = st.radio(
            "Image Input Source",
            ["Upload Image", "Built-in Sample Gallery"],
            key=f"{prefix}_source_mode",
            help="Upload your own PNG/JPG/BMP image or test immediately with a built-in sample.",
        )

    with col_src2:
        if source_mode == "Upload Image":
            uploaded = st.file_uploader(
                label,
                type=["png", "jpg", "jpeg", "bmp"],
                key=f"{prefix}_uploader",
                help="Drag and drop a grayscale or color image (automatically converted to grayscale).",
            )
            if uploaded is not None:
                arr = load_image(uploaded)
                return arr, uploaded.name
            return None, None
        else:
            selected_sample = st.selectbox(
                "Choose a built-in sample image",
                sample_names,
                index=default_sample_idx,
                key=f"{prefix}_sample_select",
            )
            return samples[selected_sample], selected_sample


def record_history(app_name: str, source_name: str, terms: int, mse_val: float, rmse_val: float) -> None:
    """Append an analysis run to session history."""
    st.session_state.history.append(
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Application": app_name,
            "Image": source_name,
            "Terms (N)": terms,
            "MSE": round(mse_val, 3),
            "RMSE": round(rmse_val, 3),
        }
    )


def approximate_image_with_progress(image: np.ndarray, num_terms: int) -> np.ndarray:
    """Compute row-by-row Fourier Series approximation with live progress feedback."""
    rows, cols = image.shape
    approx = np.empty_like(image, dtype=float)
    progress = st.progress(0, text="Computing Fourier Series coefficients row by row...")
    step = max(1, rows // 20)
    for r in range(rows):
        a0, an, bn = compute_fourier_coeffs(image[r, :].astype(float), num_terms)
        approx[r, :] = reconstruct_signal(a0, an, bn, cols)
        if r % step == 0 or r == rows - 1:
            progress.progress((r + 1) / rows, text=f"Reconstructing row {r + 1} of {rows}...")
    progress.empty()
    return np.clip(approx, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Session State & Navigation
# ---------------------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Home Dashboard"
if "nav_radio" not in st.session_state:
    st.session_state.nav_radio = st.session_state.page
if "history" not in st.session_state:
    st.session_state.history = []


def navigate_to(target_page: str) -> None:
    """Callback to switch active page cleanly."""
    st.session_state.page = target_page
    st.session_state.nav_radio = target_page


def on_sidebar_change() -> None:
    st.session_state.page = st.session_state.nav_radio


inject_css()

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding: 8px 0 12px 0;">
            <div style="font-size: 2rem;">〰️</div>
            <div style="font-weight: 700; font-size: 1.05rem; color: #F8FAFC;">Fourier Vision Lab</div>
            <div style="font-size: 0.78rem; color: #22D3EE;">Classical Fourier Series Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.radio(
        "Navigation",
        PAGES,
        key="nav_radio",
        on_change=on_sidebar_change,
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        f"**Session Runs:** `{len(st.session_state.history)}`  \n"
        "<span style='font-size:0.8rem; color:#A8B3C7;'>Pure Sine/Cosine Numerical Integration (No FFT/DFT/OpenCV)</span>",
        unsafe_allow_html=True,
    )
    if st.session_state.history:
        if st.button("Clear Session History", key="clear_hist_sidebar"):
            st.session_state.history = []
            st.rerun()


# ===========================================================================
# PAGE 1: HOME DASHBOARD
# ===========================================================================
if st.session_state.page == "Home Dashboard":
    st.markdown(
        """
        <div class="hero-box">
            <div class="badge">APPLIED MATHEMATICS &amp; IMAGE SIGNAL PROCESSING</div>
            <h1 style="margin:0 0 8px 0; font-size: 2.15rem;">
                Image Pattern Analysis Using Fourier Series Approximation
            </h1>
            <p style="font-size: 1.04rem; color: #CBD5E1; max-width: 820px; margin-bottom: 0;">
                An interactive mathematical platform demonstrating how grayscale image intensities and periodic
                textures can be represented, analyzed, and smoothed using classical sine and cosine
                <strong>Fourier Series</strong> computed via direct numerical integration — with strictly
                <strong>no FFT, DFT, DCT, OpenCV, or Machine Learning</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_hero_left, col_hero_right = st.columns([1.15, 1.35])
    with col_hero_left:
        st.markdown("### Launch Interactive Analysis")
        st.write(
            "Choose an independent mathematical module below to upload your own image or explore "
            "using built-in mathematical test patterns."
        )
        b1, b2 = st.columns(2)
        with b1:
            st.button(
                "Start Analysis (App 1)",
                on_click=navigate_to,
                args=("Image Pattern Approximation",),
                width="stretch",
            )
        with b2:
            st.button(
                "Explore Theory",
                on_click=navigate_to,
                args=("Mathematical Theory",),
                width="stretch",
            )

        st.markdown(
            """
            <div class="glass-card" style="margin-top: 16px;">
                <div class="card-title">Core Mathematical Formula</div>
                <div class="card-sub">
                    Each image row or column is mapped onto <code>[-π, π)</code> and approximated as a truncated
                    trigonometric sum of <code>N</code> harmonics using direct Riemann summation.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"f(x) \approx \frac{a_0}{2} + \sum_{n=1}^{N} \left[ a_n \cos(nx) + b_n \sin(nx) \right]")

    with col_hero_right:
        st.markdown("### Live Visual Preview: Grayscale Reconstruction")
        sample_img = get_sample_images()["Smooth Gradient & Wave (128x128)"]
        approx_5 = fourier_approximate_image_rows(sample_img, 3)
        approx_25 = fourier_approximate_image_rows(sample_img, 20)
        p1, p2, p3 = st.columns(3)
        with p1:
            st.image(sample_img, caption="Original (128x128)", clamp=True, width="stretch")
        with p2:
            st.image(
                approx_5,
                caption=f"N = 3 Terms (MSE: {mean_squared_error(sample_img, approx_5):.1f})",
                clamp=True,
                width="stretch",
            )
        with p3:
            st.image(
                approx_25,
                caption=f"N = 20 Terms (MSE: {mean_squared_error(sample_img, approx_25):.1f})",
                clamp=True,
                width="stretch",
            )

    st.markdown("---")
    st.subheader("Three Independent Fourier Series Applications")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="badge">APPLICATION 1</div>
                <div class="card-title">Image Pattern Approximation</div>
                <div class="card-sub">
                    Convert every image row into a 1-D signal, compute Fourier coefficients, reconstruct
                    row by row, and measure MSE, RMSE &amp; PSNR.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Open Application 1", on_click=navigate_to, args=("Image Pattern Approximation",), width="stretch")

    with c2:
        st.markdown(
            """
            <div class="glass-card">
                <div class="badge">APPLICATION 2</div>
                <div class="card-title">Texture Pattern Analysis</div>
                <div class="card-sub">
                    Extract any row or column as a periodic signal, visualize Fourier harmonics, and
                    inspect how sine/cosine terms encode repeating textures.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Open Application 2", on_click=navigate_to, args=("Texture Pattern Analysis",), width="stretch")

    with c3:
        st.markdown(
            """
            <div class="glass-card">
                <div class="badge">APPLICATION 3</div>
                <div class="card-title">Image Enhancement</div>
                <div class="card-sub">
                    Compare low-order smoothing versus higher-order detail preservation across multiple
                    Fourier truncation levels.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Open Application 3", on_click=navigate_to, args=("Image Enhancement",), width="stretch")

    st.markdown("---")
    o1, o2, o3 = st.columns(3)
    with o1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">Project Objectives</div>
                <div class="card-sub">
                    • Demonstrate 3 independent Fourier Series applications.<br>
                    • Compute coefficients strictly via numerical integration.<br>
                    • Quantify reconstruction accuracy using MSE, RMSE &amp; PSNR.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with o2:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">Key Mathematical Concepts</div>
                <div class="card-sub">
                    • Orthogonal sine &amp; cosine basis functions on <code>[-π, π)</code>.<br>
                    • DC average component <code>a₀/2</code> and harmonic pairs <code>(aₙ, bₙ)</code>.<br>
                    • Convergence &amp; Gibbs oscillation near sharp edges.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with o3:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">Technology Stack</div>
                <div class="card-sub">
                    • <strong>Python 3.11</strong> &amp; <strong>Streamlit</strong> UI<br>
                    • <strong>NumPy</strong> for numerical summation<br>
                    • <strong>Matplotlib</strong> &amp; <strong>Pillow</strong> for visualization
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 2: APPLICATION 1 - IMAGE PATTERN APPROXIMATION
# ===========================================================================
elif st.session_state.page == "Image Pattern Approximation":
    st.header("Application 1 – Image Pattern Approximation")
    st.markdown(
        "Reconstruct a grayscale image row by row using classical Fourier Series sine and cosine "
        "coefficients computed via numerical integration."
    )

    try:
        img, source_name = choose_image_source("app1", "Upload a grayscale or color image (PNG, JPG, BMP)", 0)
    except ValueError as err:
        st.error(str(err))
        img, source_name = None, None

    if img is not None:
        rows, cols = img.shape
        max_terms = max(1, min(100, (cols - 1) // 2))

        st.markdown("---")
        info1, info2, info3, info4 = st.columns(4)
        info1.metric("Width (cols)", f"{cols} px")
        info2.metric("Height (rows)", f"{rows} px")
        info3.metric("Total Pixels", f"{rows * cols:,}")
        info4.metric("Mean Intensity", f"{np.mean(img):.1f}")

        ctrl1, ctrl2 = st.columns([1.4, 1.0])
        with ctrl1:
            preset = st.selectbox(
                "Fourier Term Preset",
                ["Custom (use slider)", "Low Detail (5 terms)", "Medium Detail (15 terms)", "High Detail (30 terms)", f"Maximum ({max_terms} terms)"],
                key="app1_preset",
            )
            default_slider = min(15, max_terms)
            if preset.startswith("Low"):
                selected_terms = min(5, max_terms)
            elif preset.startswith("Medium"):
                selected_terms = min(15, max_terms)
            elif preset.startswith("High"):
                selected_terms = min(30, max_terms)
            elif preset.startswith("Maximum"):
                selected_terms = max_terms
            else:
                selected_terms = None

            slider_terms = st.slider(
                "Number of Fourier terms per row (N)",
                min_value=0,
                max_value=max_terms,
                value=default_slider,
                step=1,
                key="app1_slider",
                help="Higher N retains more high-frequency spatial variations along each row.",
            )
            num_terms = selected_terms if selected_terms is not None else slider_terms

        with ctrl2:
            inspect_row = st.slider(
                "Row index for Fourier coefficient & error profile",
                min_value=0,
                max_value=rows - 1,
                value=rows // 2,
                key="app1_row_idx",
            )
            b_run, b_reset = st.columns(2)
            run_clicked = b_run.button("Run Analysis", key="app1_run", width="stretch")
            if b_reset.button("Clear / Reset", key="app1_reset", width="stretch"):
                st.session_state.pop("app1_result", None)
                st.rerun()

        if run_clicked:
            approx = approximate_image_with_progress(img, num_terms)
            mse_val = mean_squared_error(img, approx)
            rmse_val = rmse(img, approx)
            psnr_val = psnr(img, approx)

            # Quality curve across term counts for the inspected row
            row_sig = img[inspect_row, :].astype(float)
            sample_counts = sorted(set([0, 1, 2, 5, 10, 20, max_terms, num_terms]))
            sample_counts = [t for t in sample_counts if t <= max_terms]
            row_mses = []
            for t in sample_counts:
                a0_t, an_t, bn_t = compute_fourier_coeffs(row_sig, t)
                rec_t = reconstruct_signal(a0_t, an_t, bn_t, cols)
                row_mses.append(float(np.mean((row_sig - rec_t) ** 2)))

            a0_r, an_r, bn_r = compute_fourier_coeffs(row_sig, num_terms)
            st.session_state["app1_result"] = {
                "source": source_name,
                "img": img,
                "approx": approx,
                "terms": num_terms,
                "mse": mse_val,
                "rmse": rmse_val,
                "psnr": psnr_val,
                "row_idx": inspect_row,
                "an": an_r,
                "bn": bn_r,
                "a0": a0_r,
                "curve_n": sample_counts,
                "curve_mse": row_mses,
            }
            record_history("Image Pattern Approximation", source_name, num_terms, mse_val, rmse_val)

        res = st.session_state.get("app1_result")
        if res is not None and res["source"] == source_name:
            st.markdown("---")
            st.subheader("Side-by-Side Image Reconstruction")
            c_orig, c_rec, c_err = st.columns(3)
            with c_orig:
                st.image(res["img"], caption="Original Grayscale Image", clamp=True, width="stretch")
            with c_rec:
                st.image(
                    res["approx"],
                    caption=f"Fourier Reconstructed ({res['terms']} terms)",
                    clamp=True,
                    width="stretch",
                )
            with c_err:
                diff_img = np.abs(res["img"].astype(float) - res["approx"].astype(float)).astype(np.uint8)
                st.image(diff_img, caption="Absolute Pixel Error |Original - Approx|", clamp=True, width="stretch")

            m1, m2, m3 = st.columns(3)
            m1.metric("Mean Squared Error (MSE)", f"{res['mse']:.3f}")
            m2.metric("Root Mean Squared Error (RMSE)", f"{res['rmse']:.3f}")
            psnr_str = "∞ (Exact)" if np.isinf(res["psnr"]) else f"{res['psnr']:.2f} dB"
            m3.metric("Peak Signal-to-Noise Ratio (PSNR)", psnr_str)

            g1, g2 = st.columns(2)
            with g1:
                fig_coeff = plot_coefficients(res["an"], res["bn"], f"Row {res['row_idx']} Fourier Coefficients (a0={res['a0']:.2f})")
                st.pyplot(fig_coeff)
            with g2:
                fig_err = plot_error_curve(res["curve_n"], res["curve_mse"], f"Row {res['row_idx']} Approximation Error vs Terms (N)")
                st.pyplot(fig_err)

            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(
                "Download Reconstructed Image (PNG)",
                data=array_to_png_bytes(res["approx"]),
                file_name=f"fourier_approx_{res['terms']}terms.png",
                mime="image/png",
                width="stretch",
            )
            dl2.download_button(
                "Download Error Curve (PNG)",
                data=fig_to_png_bytes(fig_err),
                file_name=f"approx_error_curve_{res['terms']}terms.png",
                mime="image/png",
                width="stretch",
            )
            dl3.download_button(
                "Download Metrics (CSV)",
                data=rows_to_csv_bytes(
                    ["Image", "Terms", "MSE", "RMSE", "PSNR_dB"],
                    [[res["source"], res["terms"], f"{res['mse']:.4f}", f"{res['rmse']:.4f}", psnr_str]],
                ),
                file_name="app1_metrics.csv",
                mime="text/csv",
                width="stretch",
            )

            plt.close(fig_coeff)
            plt.close(fig_err)

            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-title">Mathematical Conclusion</div>
                    <div class="card-sub">
                        Each row is expanded into a weighted sum of cosine and sine waves over <code>[-π, π)</code>.
                        Increasing the number of Fourier terms <code>N</code> adds higher-frequency harmonics, which
                        systematically decreases MSE and RMSE while sharpening edges and restoring spatial patterns.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.image(img, caption=f"Preview: {source_name}", width=320, clamp=True)
            st.info("Adjust the Fourier term count and click **Run Analysis** to compute the reconstruction.")
    else:
        st.info("Upload a grayscale/color image or select a sample from the Built-in Sample Gallery above.")


# ===========================================================================
# PAGE 3: APPLICATION 2 - TEXTURE PATTERN ANALYSIS
# ===========================================================================
elif st.session_state.page == "Texture Pattern Analysis":
    st.header("Application 2 – Texture Pattern Analysis")
    st.markdown(
        "Inspect a single horizontal row or vertical column of a texture image as a periodic 1-D intensity "
        "signal and visualize how Fourier Series coefficients capture repeating patterns."
    )
    st.warning(
        "**Scope Note:** This is a mathematical visualization and signal decomposition tool, "
        "**not** an automatic defect detection system."
    )

    try:
        tex_img, source_name = choose_image_source("app2", "Upload a grayscale texture image (PNG, JPG, BMP)", 1)
    except ValueError as err:
        st.error(str(err))
        tex_img, source_name = None, None

    if tex_img is not None:
        rows, cols = tex_img.shape
        c_left, c_right = st.columns([1.0, 1.6])
        with c_left:
            st.image(tex_img, caption=f"Texture Preview ({rows}x{cols})", clamp=True, width="stretch")
        with c_right:
            orientation = st.selectbox(
                "Signal Extraction Direction",
                ["Row (Horizontal)", "Column (Vertical)"],
                key="app2_orient",
            )
            max_idx = rows - 1 if orientation.startswith("Row") else cols - 1
            idx = st.slider(
                f"Select {'Row' if orientation.startswith('Row') else 'Column'} Index",
                min_value=0,
                max_value=max_idx,
                value=max_idx // 2,
                key="app2_idx",
            )
            signal = tex_img[idx, :] if orientation.startswith("Row") else tex_img[:, idx]
            max_terms = max(1, min(100, (len(signal) - 1) // 2))
            term_num = st.slider(
                "Number of Fourier Terms (N)",
                min_value=0,
                max_value=max_terms,
                value=min(15, max_terms),
                key="app2_terms",
            )
            b_run, b_reset = st.columns(2)
            run_tex = b_run.button("Run Analysis", key="app2_run", width="stretch")
            if b_reset.button("Clear / Reset", key="app2_reset", width="stretch"):
                st.session_state.pop("app2_result", None)
                st.rerun()

        if run_tex:
            a0, an, bn = compute_fourier_coeffs(signal.astype(float), term_num)
            recon = reconstruct_signal(a0, an, bn, len(signal))
            sig_mse = float(np.mean((signal.astype(float) - recon) ** 2))
            sig_rmse = float(np.sqrt(sig_mse))
            sig_max_err = float(np.max(np.abs(signal.astype(float) - recon)))

            st.session_state["app2_result"] = {
                "source": source_name,
                "orientation": orientation,
                "idx": idx,
                "terms": term_num,
                "signal": signal,
                "recon": recon,
                "a0": a0,
                "an": an,
                "bn": bn,
                "mse": sig_mse,
                "rmse": sig_rmse,
                "max_err": sig_max_err,
            }
            record_history("Texture Pattern Analysis", source_name, term_num, sig_mse, sig_rmse)

        res = st.session_state.get("app2_result")
        if res is not None and res["source"] == source_name:
            st.markdown("---")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Signal MSE", f"{res['mse']:.3f}")
            m2.metric("Signal RMSE", f"{res['rmse']:.3f}")
            m3.metric("Max Abs Error", f"{res['max_err']:.2f}")
            m4.metric("DC Mean (a0 / 2)", f"{res['a0'] / 2.0:.2f}")

            g1, g2 = st.columns(2)
            with g1:
                fig_orig = plot_signal(
                    res["signal"],
                    res["recon"],
                    f"Original {res['orientation']} Signal (Index {res['idx']})",
                    show_original=True,
                    show_reconstructed=False,
                )
                st.pyplot(fig_orig)
            with g2:
                fig_rec = plot_signal(
                    res["signal"],
                    res["recon"],
                    f"Fourier Reconstructed Signal ({res['terms']} Terms)",
                    show_original=False,
                    show_reconstructed=True,
                )
                st.pyplot(fig_rec)

            fig_comb = plot_signal(
                res["signal"],
                res["recon"],
                f"Combined Comparison: Original vs Fourier ({res['terms']} Terms)",
                show_original=True,
                show_reconstructed=True,
            )
            st.pyplot(fig_comb)

            fig_coef = plot_coefficients(
                res["an"],
                res["bn"],
                f"Fourier Coefficients Spectrum (a_n & b_n for {res['terms']} Terms)",
            )
            st.pyplot(fig_coef)

            # Dominant harmonic observation
            if len(res["an"]) > 0:
                mags = np.sqrt(res["an"] ** 2 + res["bn"] ** 2)
                dom_n = int(np.argmax(mags)) + 1
                dom_mag = float(mags[dom_n - 1])
                st.info(
                    f"**Texture Pattern Observation:** Harmonic **n = {dom_n}** has the largest combined "
                    f"amplitude (`√(aₙ² + bₙ²) = {dom_mag:.2f}`), indicating a dominant spatial cycle repeating "
                    f"approximately **{dom_n} times** across this {len(res['signal'])}-pixel slice."
                )

            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(
                "Download Comparison Graph (PNG)",
                data=fig_to_png_bytes(fig_comb),
                file_name=f"texture_comparison_{res['terms']}terms.png",
                mime="image/png",
                width="stretch",
            )
            dl2.download_button(
                "Download Coefficients Graph (PNG)",
                data=fig_to_png_bytes(fig_coef),
                file_name=f"texture_coefficients_{res['terms']}terms.png",
                mime="image/png",
                width="stretch",
            )
            csv_rows = [
                [i, float(res["signal"][i]), round(float(res["recon"][i]), 4)]
                for i in range(len(res["signal"]))
            ]
            dl3.download_button(
                "Download Signal Data (CSV)",
                data=rows_to_csv_bytes(["Sample_Index", "Original_Intensity", "Reconstructed_Intensity"], csv_rows),
                file_name="texture_signal_reconstruction.csv",
                mime="text/csv",
                width="stretch",
            )

            plt.close(fig_orig)
            plt.close(fig_rec)
            plt.close(fig_comb)
            plt.close(fig_coef)

            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-title">How Sine and Cosine Terms Represent Texture</div>
                    <div class="card-sub">
                        Repeating ridges, stripes, or weaves produce strong peaks at specific harmonic indices
                        <code>n</code> in the cosine (<code>aₙ</code>) and sine (<code>bₙ</code>) coefficients.
                        Low-order harmonics capture broad illumination shifts and coarse periodicity, while
                        higher-order harmonics encode sharp transitions and fine texture variations.
                        Remember: this is strictly a mathematical signal visualization, not an automated defect detector.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Select the orientation, slice index, and Fourier terms, then click **Run Analysis**.")
    else:
        st.info("Upload a texture image or select a built-in texture sample above.")


# ===========================================================================
# PAGE 4: APPLICATION 3 - IMAGE ENHANCEMENT USING FOURIER SERIES
# ===========================================================================
elif st.session_state.page == "Image Enhancement":
    st.header("Application 3 – Image Enhancement Using Fourier Series")
    st.markdown(
        "Explore how truncating a Fourier Series controls the trade-off between **image smoothness** "
        "(low-order terms) and **fine-detail / edge preservation** (higher-order terms)."
    )

    try:
        img_enh, source_name = choose_image_source("app3", "Upload a grayscale image for enhancement (PNG, JPG, BMP)", 3)
    except ValueError as err:
        st.error(str(err))
        img_enh, source_name = None, None

    if img_enh is not None:
        rows, cols = img_enh.shape
        max_terms = max(1, min(100, (cols - 1) // 2))

        c_set1, c_set2 = st.columns([1.4, 1.0])
        with c_set1:
            terms = st.slider(
                "Selected Fourier Terms per Row (N)",
                min_value=0,
                max_value=max_terms,
                value=min(18, max_terms),
                key="app3_terms",
                help="Lower N yields smoother output; higher N restores fine edges and rapid variations.",
            )
        with c_set2:
            b_run, b_reset = st.columns(2)
            run_enh = b_run.button("Run Analysis", key="app3_run", width="stretch")
            if b_reset.button("Clear / Reset", key="app3_reset", width="stretch"):
                st.session_state.pop("app3_result", None)
                st.rerun()

        if run_enh:
            recon_sel = approximate_image_with_progress(img_enh, terms)
            low_n = max(1, min(5, max_terms))
            high_n = max(terms, min(max_terms, max(35, terms * 2)))
            recon_low = fourier_approximate_image_rows(img_enh, low_n)
            recon_high = fourier_approximate_image_rows(img_enh, high_n)

            mse_sel = mean_squared_error(img_enh, recon_sel)
            rmse_sel = rmse(img_enh, recon_sel)
            psnr_sel = psnr(img_enh, recon_sel)

            st.session_state["app3_result"] = {
                "source": source_name,
                "img": img_enh,
                "terms": terms,
                "recon": recon_sel,
                "low_n": low_n,
                "recon_low": recon_low,
                "high_n": high_n,
                "recon_high": recon_high,
                "mse": mse_sel,
                "rmse": rmse_sel,
                "psnr": psnr_sel,
            }
            record_history("Image Enhancement", source_name, terms, mse_sel, rmse_sel)

        res = st.session_state.get("app3_result")
        if res is not None and res["source"] == source_name:
            st.markdown("---")
            st.subheader("Original vs Selected Fourier Reconstruction")
            c1, c2 = st.columns(2)
            with c1:
                st.image(res["img"], caption="Original Image", clamp=True, width="stretch")
            with c2:
                st.image(
                    res["recon"],
                    caption=f"Fourier Filtered Image (N = {res['terms']} terms)",
                    clamp=True,
                    width="stretch",
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("MSE", f"{res['mse']:.3f}")
            m2.metric("RMSE", f"{res['rmse']:.3f}")
            psnr_str = "∞ (Exact)" if np.isinf(res["psnr"]) else f"{res['psnr']:.2f} dB"
            m3.metric("PSNR", psnr_str)

            st.subheader("Multi-Level Smoothness vs Fine-Detail Comparison")
            l1, l2, l3 = st.columns(3)
            with l1:
                st.image(
                    res["recon_low"],
                    caption=f"Low Order (N={res['low_n']}) | MSE: {mean_squared_error(res['img'], res['recon_low']):.1f}",
                    clamp=True,
                    width="stretch",
                )
            with l2:
                st.image(
                    res["recon"],
                    caption=f"Selected (N={res['terms']}) | MSE: {res['mse']:.1f}",
                    clamp=True,
                    width="stretch",
                )
            with l3:
                st.image(
                    res["recon_high"],
                    caption=f"Higher Order (N={res['high_n']}) | MSE: {mean_squared_error(res['img'], res['recon_high']):.1f}",
                    clamp=True,
                    width="stretch",
                )

            # Visual comparison chart
            fig_comp, axes = plt.subplots(1, 3, figsize=(11, 3.4))
            fig_comp.patch.set_facecolor("#111A2E")
            for ax, im_data, lbl in zip(
                axes,
                [res["recon_low"], res["recon"], res["recon_high"]],
                [f"Low (N={res['low_n']})", f"Selected (N={res['terms']})", f"High (N={res['high_n']})"],
            ):
                ax.imshow(im_data, cmap="gray", vmin=0, vmax=255)
                ax.set_title(lbl, color="#F8FAFC", fontsize=10)
                ax.axis("off")
            fig_comp.tight_layout()

            dl1, dl2, dl3 = st.columns(3)
            dl1.download_button(
                "Download Reconstructed Image (PNG)",
                data=array_to_png_bytes(res["recon"]),
                file_name=f"enhanced_fourier_{res['terms']}terms.png",
                mime="image/png",
                width="stretch",
            )
            dl2.download_button(
                "Download Multi-Level Comparison (PNG)",
                data=fig_to_png_bytes(fig_comp),
                file_name="enhancement_comparison.png",
                mime="image/png",
                width="stretch",
            )
            dl3.download_button(
                "Download Metrics (CSV)",
                data=rows_to_csv_bytes(
                    ["Image", "Level", "Terms", "MSE", "RMSE"],
                    [
                        [res["source"], "Low", res["low_n"], f"{mean_squared_error(res['img'], res['recon_low']):.4f}", f"{rmse(res['img'], res['recon_low']):.4f}"],
                        [res["source"], "Selected", res["terms"], f"{res['mse']:.4f}", f"{res['rmse']:.4f}"],
                        [res["source"], "High", res["high_n"], f"{mean_squared_error(res['img'], res['recon_high']):.4f}", f"{rmse(res['img'], res['recon_high']):.4f}"],
                    ],
                ),
                file_name="enhancement_metrics.csv",
                mime="text/csv",
                width="stretch",
            )
            plt.close(fig_comp)

            st.markdown(
                """
                <div class="glass-card">
                    <div class="card-title">Understanding the Smoothness vs Detail Trade-Off</div>
                    <div class="card-sub">
                        • <strong>Low-order terms (small N):</strong> Preserve broad brightness structures and smooth
                        out rapid pixel-to-pixel fluctuations, which can suppress high-frequency noise.<br>
                        • <strong>Higher-order terms (large N):</strong> Restore sharp edges, boundaries, and fine textures.<br>
                        • <strong>Important Mathematical Note:</strong> Truncating Fourier Series does <em>not</em>
                        universally improve image quality — removing higher-order terms blurs sharp edges and
                        can introduce ringing oscillations (Gibbs phenomenon) near high-contrast transitions.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.image(img_enh, caption=f"Preview: {source_name}", width=320, clamp=True)
            st.info("Choose the number of Fourier terms and click **Run Analysis** to compare smoothness vs detail.")
    else:
        st.info("Upload an image or pick a built-in sample image above.")


# ===========================================================================
# PAGE 5: MATHEMATICAL THEORY
# ===========================================================================
elif st.session_state.page == "Mathematical Theory":
    st.header("Mathematical Theory – Classical Fourier Series")
    st.markdown(
        "A real-valued signal $f(x)$ defined on $[-\\pi, \\pi)$ can be approximated by a finite "
        "trigonometric series of $N$ sine and cosine harmonics:"
    )

    st.latex(r"f(x) \approx \frac{a_0}{2} + \sum_{n=1}^{N} \left[ a_n \cos(nx) + b_n \sin(nx) \right]")

    c_eq1, c_eq2, c_eq3 = st.columns(3)
    with c_eq1:
        st.markdown("<div class='glass-card'><div class='card-title'>DC Coefficient (a₀)</div></div>", unsafe_allow_html=True)
        st.latex(r"a_0 = \frac{1}{\pi} \int_{-\pi}^{\pi} f(x)\, dx")
    with c_eq2:
        st.markdown("<div class='glass-card'><div class='card-title'>Cosine Coefficients (aₙ)</div></div>", unsafe_allow_html=True)
        st.latex(r"a_n = \frac{1}{\pi} \int_{-\pi}^{\pi} f(x)\cos(nx)\, dx")
    with c_eq3:
        st.markdown("<div class='glass-card'><div class='card-title'>Sine Coefficients (bₙ)</div></div>", unsafe_allow_html=True)
        st.latex(r"b_n = \frac{1}{\pi} \int_{-\pi}^{\pi} f(x)\sin(nx)\, dx")

    st.markdown(
        """
        <div class="glass-card">
            <div class="card-title">Key Concepts Explained</div>
            <div class="card-sub">
                • <strong>Cosine terms aₙ cos(nx):</strong> Symmetric (even) oscillations around x = 0.<br>
                • <strong>Sine terms bₙ sin(nx):</strong> Antisymmetric (odd) oscillations around x = 0.<br>
                • <strong>Number of terms (N):</strong> Controls approximation bandwidth; larger N reduces truncation error.<br>
                • <strong>Numerical Integration:</strong> For M discrete pixel samples spaced by Δx = 2π/M,
                  each integral is evaluated directly via discrete Riemann summation without FFT or DFT.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Interactive 1-D Fourier Series Convergence Demo")
    d1, d2, d3 = st.columns(3)
    with d1:
        waveform = st.selectbox(
            "Test Waveform",
            ["Square Wave", "Sawtooth Wave", "Composite Sine + Cosine", "Step Pulse"],
            key="theory_wave",
        )
    with d2:
        length = st.slider("Sample Points (M)", 40, 200, 120, step=20, key="theory_len")
    with d3:
        max_theory_terms = min(50, (length - 1) // 2)
        term_demo = st.slider("Fourier Terms (N)", 0, max_theory_terms, min(7, max_theory_terms), key="theory_terms")

    x_grid = np.linspace(-np.pi, np.pi, length, endpoint=False)
    if waveform == "Square Wave":
        sig_demo = np.where(np.sin(x_grid) >= 0, 1.0, -1.0)
    elif waveform == "Sawtooth Wave":
        sig_demo = x_grid / np.pi
    elif waveform == "Composite Sine + Cosine":
        sig_demo = 0.7 * np.sin(2 * x_grid) + 0.5 * np.cos(5 * x_grid)
    else:
        sig_demo = np.where(np.abs(x_grid) < np.pi / 2, 1.0, 0.0)

    a0_d, an_d, bn_d = compute_fourier_coeffs(sig_demo, term_demo)
    recon_demo = reconstruct_signal(a0_d, an_d, bn_d, length)
    err_demo = float(np.mean((sig_demo - recon_demo) ** 2))

    st.metric("Approximation MSE", f"{err_demo:.5f}")
    fig_demo = plot_signal(sig_demo, recon_demo, f"{waveform} Approximation with N = {term_demo} Terms")
    st.pyplot(fig_demo)
    fig_demo_coef = plot_coefficients(an_d, bn_d, f"Fourier Coefficients for {waveform} (N = {term_demo})")
    st.pyplot(fig_demo_coef)
    plt.close(fig_demo)
    plt.close(fig_demo_coef)


# ===========================================================================
# PAGE 6: HOW IT WORKS
# ===========================================================================
elif st.session_state.page == "How It Works":
    st.header("How It Works – Step-by-Step Pipeline")
    steps = [
        ("1. Image Ingestion & Grayscale Conversion", "Uploaded PNG/JPG/BMP images or built-in samples are converted into a 2-D uint8 intensity matrix (0–255) using Pillow."),
        ("2. 1-D Signal Mapping onto [-π, π)", "Each image row (or selected texture column) of length M is mapped onto uniformly spaced grid points xₖ = -π + 2πk/M."),
        ("3. Direct Numerical Integration", "Coefficients a₀, aₙ, and bₙ are computed by direct Riemann summation over all M samples using NumPy — strictly avoiding FFT, DFT, or DCT."),
        ("4. Partial-Sum Reconstruction", "The signal is rebuilt using f̂(x) = a₀/2 + Σ [aₙ cos(nx) + bₙ sin(nx)] up to the user-selected term count N."),
        ("5. Error & Visual Evaluation", "Reconstructed images and 1-D slices are compared against the originals using MSE, RMSE, PSNR, and coefficient spectra."),
    ]
    for title, desc in steps:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="card-title">{title}</div>
                <div class="card-sub">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 7: ABOUT PROJECT & SESSION HISTORY
# ===========================================================================
elif st.session_state.page == "About Project":
    st.header("About This Project")
    st.markdown(
        """
        <div class="glass-card">
            <div class="card-title">Image Pattern Analysis Using Fourier Series Approximation</div>
            <div class="card-sub">
                Built as an Applied Mathematics and Python computational project to demonstrate classical
                trigonometric Fourier Series on digital grayscale images.<br><br>
                <strong>Strict Methodological Compliance:</strong><br>
                • Uses <strong>only</strong> classical Fourier Series sine and cosine expansion via numerical integration.<br>
                • Strictly excludes FFT, Fast Fourier Transform, DFT, DCT, OpenCV, Machine Learning, and Deep Learning.<br>
                • Built with Python, NumPy, Matplotlib, Pillow, and Streamlit.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Current Session Analysis History")
    if st.session_state.history:
        st.dataframe(st.session_state.history, width="stretch")
        hist_rows = [
            [h["Time"], h["Application"], h["Image"], h["Terms (N)"], h["MSE"], h["RMSE"]]
            for h in st.session_state.history
        ]
        st.download_button(
            "Download Session History (CSV)",
            data=rows_to_csv_bytes(["Time", "Application", "Image", "Terms", "MSE", "RMSE"], hist_rows),
            file_name="fourier_session_history.csv",
            mime="text/csv",
        )
    else:
        st.info("No analyses have been run yet in this session. Try running one of the three applications!")

# Footer
st.markdown("---")
st.caption("© 2026 – Image Pattern Analysis Using Fourier Series Approximation | Pure Numerical Fourier Series")
