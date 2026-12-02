(() => {
  "use strict";

  const state = {
    samples: [],
    app1: { file: null, sampleId: "gradient_wave", maxTerms: 63, lastData: null },
    app2: { file: null, sampleId: "periodic_stripes", maxTerms: 63, lastData: null },
    app3: { file: null, sampleId: "checkerboard", maxTerms: 63, lastData: null },
    history: [],
  };

  // ---------- Utility Helpers ----------
  function showAlert(msg) {
    const box = document.getElementById("globalAlert");
    const txt = document.getElementById("globalAlertText");
    txt.textContent = msg;
    box.classList.remove("hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function hideAlert() {
    document.getElementById("globalAlert").classList.add("hidden");
  }

  function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function downloadCanvasPng(canvasId, filename) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, filename);
    }, "image/png");
  }

  function downloadCsv(headers, rows, filename) {
    const lines = [headers.join(",")];
    for (const r of rows) {
      lines.push(r.map((cell) => `"${String(cell).replace(/"/g, '""')}"`).join(","));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    downloadBlob(blob, filename);
  }

  function renderLatex() {
    if (!window.katex) return;
    document.querySelectorAll("[data-latex]").forEach((el) => {
      const expr = el.getAttribute("data-latex");
      try {
        window.katex.render(expr, el, { displayMode: true, throwOnError: false });
      } catch (_) {
        // Fallback plain text remains visible
      }
    });
  }

  async function postForm(url, formData) {
    const res = await fetch(url, { method: "POST", body: formData });
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const err = await res.json();
        if (err.detail) detail = err.detail;
      } catch (_) {
        // ignore JSON parse failure
      }
      throw new Error(detail);
    }
    return res.json();
  }

  function buildImageForm(appState) {
    const fd = new FormData();
    if (appState.file) {
      fd.append("file", appState.file);
    } else if (appState.sampleId) {
      fd.append("sample_id", appState.sampleId);
    }
    return fd;
  }

  function addHistory(appName, imageName, terms, mse, rmse) {
    const now = new Date().toLocaleTimeString();
    state.history.unshift({ time: now, appName, imageName, terms, mse, rmse });
    renderHistory();
  }

  function renderHistory() {
    const tbody = document.getElementById("historyBody");
    if (!state.history.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="muted center-cell">No analyses run yet in this session.</td></tr>';
      return;
    }
    tbody.innerHTML = state.history
      .map(
        (h) => `
      <tr>
        <td>${h.time}</td>
        <td>${h.appName}</td>
        <td>${h.imageName}</td>
        <td>${h.terms}</td>
        <td>${Number(h.mse).toFixed(3)}</td>
        <td>${Number(h.rmse).toFixed(3)}</td>
      </tr>`
      )
      .join("");
  }

  // ---------- Navigation ----------
  function switchPage(pageKey) {
    hideAlert();
    document.querySelectorAll(".page").forEach((sec) => sec.classList.remove("active"));
    const target = document.getElementById(`page-${pageKey}`);
    if (target) target.classList.add("active");

    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.page === pageKey);
    });

    const navLinks = document.getElementById("navLinks");
    navLinks.classList.remove("open");
    document.getElementById("navToggle").setAttribute("aria-expanded", "false");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ---------- Canvas Chart Renderers ----------
  function setupCanvas(canvas) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#111A2E";
    ctx.fillRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawGridAndAxes(ctx, w, h, pad, minY, maxY, xLabel, yLabel) {
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    ctx.fillStyle = "#17233B";
    ctx.fillRect(pad.left, pad.top, plotW, plotH);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;
    ctx.font = "11px Inter, Segoe UI, sans-serif";
    ctx.fillStyle = "#CBD5E1";

    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const y = pad.top + (plotH * i) / ticks;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(w - pad.right, y);
      ctx.stroke();

      const val = maxY - ((maxY - minY) * i) / ticks;
      ctx.textAlign = "right";
      ctx.fillText(val.toFixed(1), pad.left - 8, y + 4);
    }

    ctx.strokeStyle = "#475569";
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    ctx.fillStyle = "#E2E8F0";
    ctx.textAlign = "center";
    ctx.fillText(xLabel, pad.left + plotW / 2, h - 8);

    ctx.save();
    ctx.translate(14, pad.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }

  function drawSignalChart(canvasId, orig, recon, { showOrig = true, showRecon = true, xLabel = "Sample Index", yLabel = "Intensity" } = {}) {
    const canvas = document.getElementById(canvasId);
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { top: 28, right: 20, bottom: 36, left: 54 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    const combined = [
      ...(showOrig && orig ? orig : []),
      ...(showRecon && recon ? recon : []),
    ];
    let minY = combined.length ? Math.min(...combined) : 0;
    let maxY = combined.length ? Math.max(...combined) : 1;
    if (Math.abs(maxY - minY) < 1e-6) {
      minY -= 1;
      maxY += 1;
    } else {
      const margin = (maxY - minY) * 0.08;
      minY -= margin;
      maxY += margin;
    }

    drawGridAndAxes(ctx, w, h, pad, minY, maxY, xLabel, yLabel);

    const plotSeries = (arr, color, lineWidth) => {
      if (!arr || !arr.length) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = pad.left + (i / Math.max(1, arr.length - 1)) * plotW;
        const y = pad.top + ((maxY - arr[i]) / (maxY - minY)) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };

    if (showOrig) plotSeries(orig, "#22D3EE", 2.2);
    if (showRecon) plotSeries(recon, "#8B5CF6", 2.2);

    // Legend
    ctx.font = "12px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "left";
    let lx = pad.left + 8;
    if (showOrig) {
      ctx.fillStyle = "#22D3EE";
      ctx.fillRect(lx, 10, 14, 4);
      ctx.fillStyle = "#F8FAFC";
      ctx.fillText("Original", lx + 20, 15);
      lx += 88;
    }
    if (showRecon) {
      ctx.fillStyle = "#8B5CF6";
      ctx.fillRect(lx, 10, 14, 4);
      ctx.fillStyle = "#F8FAFC";
      ctx.fillText("Fourier Reconstruction", lx + 20, 15);
    }
  }

  function drawCoefficientsChart(canvasId, an, bn) {
    const canvas = document.getElementById(canvasId);
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { top: 28, right: 20, bottom: 36, left: 56 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    if (!an || !an.length) {
      drawGridAndAxes(ctx, w, h, pad, -1, 1, "Harmonic Index (n)", "Coefficient");
      ctx.fillStyle = "#A8B3C7";
      ctx.font = "13px Inter, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("0 harmonic terms selected (only DC component a0 / 2 is active).", pad.left + plotW / 2, pad.top + plotH / 2);
      return;
    }

    const allVals = [...an, ...bn, 0];
    let minY = Math.min(...allVals);
    let maxY = Math.max(...allVals);
    if (Math.abs(maxY - minY) < 1e-6) {
      minY -= 1;
      maxY += 1;
    } else {
      const margin = (maxY - minY) * 0.1;
      minY -= margin;
      maxY += margin;
    }

    drawGridAndAxes(ctx, w, h, pad, minY, maxY, "Harmonic Index (n)", "Coefficient");

    const zeroY = pad.top + ((maxY - 0) / (maxY - minY)) * plotH;
    ctx.strokeStyle = "rgba(248, 250, 252, 0.3)";
    ctx.beginPath();
    ctx.moveTo(pad.left, zeroY);
    ctx.lineTo(w - pad.right, zeroY);
    ctx.stroke();

    const n = an.length;
    const groupW = plotW / n;
    const barW = Math.max(2, Math.min(14, groupW * 0.36));

    for (let i = 0; i < n; i++) {
      const cx = pad.left + (i + 0.5) * groupW;
      const yA = pad.top + ((maxY - an[i]) / (maxY - minY)) * plotH;
      const yB = pad.top + ((maxY - bn[i]) / (maxY - minY)) * plotH;

      ctx.fillStyle = "#3B82F6";
      ctx.fillRect(cx - barW - 1, Math.min(zeroY, yA), barW, Math.max(1, Math.abs(zeroY - yA)));

      ctx.fillStyle = "#22D3EE";
      ctx.fillRect(cx + 1, Math.min(zeroY, yB), barW, Math.max(1, Math.abs(zeroY - yB)));
    }

    ctx.font = "12px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.fillStyle = "#3B82F6";
    ctx.fillRect(pad.left + 8, 8, 12, 10);
    ctx.fillStyle = "#F8FAFC";
    ctx.fillText("a_n (Cosine)", pad.left + 25, 17);

    ctx.fillStyle = "#22D3EE";
    ctx.fillRect(pad.left + 125, 8, 12, 10);
    ctx.fillStyle = "#F8FAFC";
    ctx.fillText("b_n (Sine)", pad.left + 142, 17);
  }

  function drawErrorCurveChart(canvasId, ns, mses) {
    const canvas = document.getElementById(canvasId);
    const { ctx, w, h } = setupCanvas(canvas);
    const pad = { top: 26, right: 22, bottom: 38, left: 58 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    let minY = 0;
    let maxY = mses.length ? Math.max(...mses) * 1.1 : 1;
    if (maxY <= 0) maxY = 1;

    drawGridAndAxes(ctx, w, h, pad, minY, maxY, "Fourier Terms (N)", "Row MSE");
    if (!ns.length) return;

    const minX = ns[0];
    const maxX = Math.max(minX + 1, ns[ns.length - 1]);

    ctx.strokeStyle = "#22D3EE";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    const pts = ns.map((nVal, i) => {
      const x = pad.left + ((nVal - minX) / (maxX - minX)) * plotW;
      const y = pad.top + ((maxY - mses[i]) / (maxY - minY)) * plotH;
      return { x, y, nVal };
    });

    pts.forEach((p, i) => {
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.stroke();

    // Area fill
    ctx.fillStyle = "rgba(59, 130, 246, 0.16)";
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pad.top + plotH);
    pts.forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.lineTo(pts[pts.length - 1].x, pad.top + plotH);
    ctx.closePath();
    ctx.fill();

    // Nodes
    ctx.font = "10px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    pts.forEach((p) => {
      ctx.fillStyle = "#8B5CF6";
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#CBD5E1";
      ctx.fillText(String(p.nVal), p.x, pad.top + plotH + 14);
    });
  }

  // ---------- Sample Gallery & Upload Wiring ----------
  function renderSampleStrip(containerId, appKey, onSelected) {
    const container = document.getElementById(containerId);
    container.innerHTML = state.samples
      .map(
        (s) => `
      <button type="button" class="sample-chip ${state[appKey].sampleId === s.id && !state[appKey].file ? "active" : ""}" data-sample="${s.id}">
        <img src="${s.preview_png}" alt="${s.name}" />
        <span>${s.name}</span>
      </button>`
      )
      .join("");

    container.querySelectorAll(".sample-chip").forEach((chip) => {
      chip.addEventListener("click", async () => {
        state[appKey].file = null;
        state[appKey].sampleId = chip.dataset.sample;
        container.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        await onSelected();
      });
    });
  }

  function wireDropzone(appKey, dropId, inputId, browseId, stripId, onFileReady) {
    const drop = document.getElementById(dropId);
    const input = document.getElementById(inputId);
    const browse = document.getElementById(browseId);

    browse.addEventListener("click", (e) => {
      e.stopPropagation();
      input.click();
    });
    drop.addEventListener("click", () => input.click());

    const handleFile = async (file) => {
      if (!file) return;
      state[appKey].file = file;
      state[appKey].sampleId = null;
      document.getElementById(stripId).querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("active"));
      await onFileReady();
    };

    input.addEventListener("change", () => {
      if (input.files && input.files[0]) handleFile(input.files[0]);
    });

    drop.addEventListener("dragover", (e) => {
      e.preventDefault();
      drop.classList.add("dragover");
    });
    drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
    drop.addEventListener("drop", (e) => {
      e.preventDefault();
      drop.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
      }
    });
  }

  // ---------- Image Inspection ----------
  async function inspectForApp(appKey, statusId, callback) {
    try {
      hideAlert();
      const meta = await postForm("/api/inspect-image", buildImageForm(state[appKey]));
      const resizeNote = meta.resized
        ? ` (original ${meta.original_width}x${meta.original_height}, processed ${meta.processed_width}x${meta.processed_height})`
        : ` (${meta.processed_width}x${meta.processed_height})`;
      document.getElementById(statusId).textContent = `Selected: ${meta.source_name}${resizeNote}`;
      state[appKey].maxTerms = meta.max_terms;
      callback(meta);
    } catch (err) {
      showAlert(err.message);
    }
  }

  // ---------- Home Preview ----------
  async function loadHomePreview() {
    try {
      const fdLow = new FormData();
      fdLow.append("sample_id", "gradient_wave");
      fdLow.append("num_terms", "3");
      const fdHigh = new FormData();
      fdHigh.append("sample_id", "gradient_wave");
      fdHigh.append("num_terms", "20");

      const [resLow, resHigh] = await Promise.all([
        postForm("/api/app1/approximate", fdLow),
        postForm("/api/app1/approximate", fdHigh),
      ]);

      document.getElementById("homeOrigImg").src = resLow.original_png;
      document.getElementById("homeLowImg").src = resLow.reconstructed_png;
      document.getElementById("homeLowCap").textContent = `N = 3 Terms (MSE: ${resLow.mse.toFixed(1)})`;
      document.getElementById("homeHighImg").src = resHigh.reconstructed_png;
      document.getElementById("homeHighCap").textContent = `N = 20 Terms (MSE: ${resHigh.mse.toFixed(1)})`;
    } catch (err) {
      showAlert(`Could not load Home preview: ${err.message}`);
    }
  }

  // ---------- App 1 Logic ----------
  async function runApp1() {
    const loading = document.getElementById("app1Loading");
    const results = document.getElementById("app1Results");
    loading.classList.remove("hidden");
    hideAlert();
    try {
      const fd = buildImageForm(state.app1);
      const terms = Number(document.getElementById("app1Terms").value);
      const rowIdx = Number(document.getElementById("app1RowIdx").value);
      fd.append("num_terms", String(terms));
      fd.append("inspect_row", String(rowIdx));

      const data = await postForm("/api/app1/approximate", fd);
      state.app1.lastData = data;

      document.getElementById("app1Mse").textContent = data.mse.toFixed(3);
      document.getElementById("app1Rmse").textContent = data.rmse.toFixed(3);
      document.getElementById("app1Psnr").textContent = data.psnr === null ? "Infinity" : `${data.psnr.toFixed(2)} dB`;
      document.getElementById("app1OrigImg").src = data.original_png;
      document.getElementById("app1ReconImg").src = data.reconstructed_png;
      document.getElementById("app1ReconCap").textContent = `Reconstructed (${data.num_terms} terms)`;
      document.getElementById("app1ErrImg").src = data.error_map_png;
      document.getElementById("app1ChartRow").textContent = String(data.inspect_row);

      drawCoefficientsChart("app1CoeffCanvas", data.an, data.bn);
      drawErrorCurveChart("app1ErrCanvas", data.curve_n, data.curve_mse);
      results.classList.remove("hidden");
      addHistory("Image Pattern Approximation", data.source_name, data.num_terms, data.mse, data.rmse);
    } catch (err) {
      showAlert(err.message);
    } finally {
      loading.classList.add("hidden");
    }
  }

  // ---------- App 2 Logic ----------
  async function runApp2() {
    const loading = document.getElementById("app2Loading");
    const results = document.getElementById("app2Results");
    loading.classList.remove("hidden");
    hideAlert();
    try {
      const fd = buildImageForm(state.app2);
      fd.append("orientation", document.getElementById("app2Orient").value);
      fd.append("index", document.getElementById("app2Idx").value);
      fd.append("num_terms", document.getElementById("app2Terms").value);

      const data = await postForm("/api/app2/texture", fd);
      state.app2.lastData = data;

      document.getElementById("app2Mse").textContent = data.signal_mse.toFixed(3);
      document.getElementById("app2Rmse").textContent = data.signal_rmse.toFixed(3);
      document.getElementById("app2MaxErr").textContent = data.max_abs_error.toFixed(2);
      document.getElementById("app2Dc").textContent = data.dc_mean.toFixed(2);
      document.getElementById("app2TexImg").src = data.texture_png;

      drawSignalChart("app2CombCanvas", data.original_signal, data.reconstructed_signal, { showOrig: true, showRecon: true });
      drawSignalChart("app2OrigCanvas", data.original_signal, data.reconstructed_signal, { showOrig: true, showRecon: false });
      drawSignalChart("app2ReconCanvas", data.original_signal, data.reconstructed_signal, { showOrig: false, showRecon: true });
      drawCoefficientsChart("app2CoefCanvas", data.an, data.bn);

      const obsEl = document.getElementById("app2ObsText");
      if (data.dominant_harmonic !== null) {
        obsEl.textContent = `Dominant harmonic n = ${data.dominant_harmonic} exhibits the highest amplitude (${data.dominant_amplitude}), indicating a periodic pattern repeating ~${data.dominant_harmonic} cycles across this ${data.signal_length}-pixel ${data.orientation}.`;
      } else {
        obsEl.textContent = "0 harmonic terms selected; only the constant DC average intensity (a0 / 2) is shown.";
      }

      results.classList.remove("hidden");
      addHistory("Texture Pattern Analysis", data.source_name, data.num_terms, data.signal_mse, data.signal_rmse);
    } catch (err) {
      showAlert(err.message);
    } finally {
      loading.classList.add("hidden");
    }
  }

  // ---------- App 3 Logic ----------
  async function runApp3() {
    const loading = document.getElementById("app3Loading");
    const results = document.getElementById("app3Results");
    loading.classList.remove("hidden");
    hideAlert();
    try {
      const fd = buildImageForm(state.app3);
      fd.append("num_terms", document.getElementById("app3Terms").value);

      const data = await postForm("/api/app3/enhance", fd);
      state.app3.lastData = data;

      document.getElementById("app3Mse").textContent = data.selected.mse.toFixed(3);
      document.getElementById("app3Rmse").textContent = data.selected.rmse.toFixed(3);
      document.getElementById("app3Psnr").textContent = data.selected.psnr === null ? "Infinity" : `${data.selected.psnr.toFixed(2)} dB`;

      document.getElementById("app3OrigImg").src = data.original_png;
      document.getElementById("app3SelImg").src = data.selected.png;
      document.getElementById("app3SelCap").textContent = `Fourier Filtered (N = ${data.selected.terms})`;

      document.getElementById("app3LowImg").src = data.low.png;
      document.getElementById("app3LowCap").textContent = `Low (N=${data.low.terms}) | MSE: ${data.low.mse.toFixed(1)}`;
      document.getElementById("app3MidImg").src = data.selected.png;
      document.getElementById("app3MidCap").textContent = `Selected (N=${data.selected.terms}) | MSE: ${data.selected.mse.toFixed(1)}`;
      document.getElementById("app3HighImg").src = data.high.png;
      document.getElementById("app3HighCap").textContent = `Higher (N=${data.high.terms}) | MSE: ${data.high.mse.toFixed(1)}`;

      results.classList.remove("hidden");
      addHistory("Image Enhancement", data.source_name, data.selected.terms, data.selected.mse, data.selected.rmse);
    } catch (err) {
      showAlert(err.message);
    } finally {
      loading.classList.add("hidden");
    }
  }

  // ---------- Theory Demo ----------
  async function runTheoryDemo() {
    try {
      const lenEl = document.getElementById("theoryLen");
      const termEl = document.getElementById("theoryTerms");
      const lenVal = Number(lenEl.value);
      const maxTerms = Math.min(50, Math.floor((lenVal - 1) / 2));
      termEl.max = String(maxTerms);
      if (Number(termEl.value) > maxTerms) termEl.value = String(maxTerms);

      document.getElementById("theoryLenVal").textContent = String(lenVal);
      document.getElementById("theoryTermsVal").textContent = termEl.value;

      const fd = new FormData();
      fd.append("waveform", document.getElementById("theoryWave").value);
      fd.append("length", String(lenVal));
      fd.append("num_terms", termEl.value);

      const data = await postForm("/api/theory/demo", fd);
      document.getElementById("theoryMse").textContent = data.mse.toFixed(5);
      document.getElementById("theoryDc").textContent = (data.a0 / 2).toFixed(4);
      drawSignalChart("theorySigCanvas", data.original_signal, data.reconstructed_signal, {
        showOrig: true,
        showRecon: true,
        xLabel: "Sample k in [-pi, pi)",
        yLabel: "Amplitude",
      });
      drawCoefficientsChart("theoryCoefCanvas", data.an, data.bn);
    } catch (err) {
      showAlert(err.message);
    }
  }

  // ---------- Initialization ----------
  async function init() {
    renderLatex();

    document.getElementById("globalAlertClose").addEventListener("click", hideAlert);

    document.getElementById("navToggle").addEventListener("click", () => {
      const nav = document.getElementById("navLinks");
      const open = nav.classList.toggle("open");
      document.getElementById("navToggle").setAttribute("aria-expanded", String(open));
    });

    document.querySelectorAll("[data-page], [data-jump], [data-nav]").forEach((el) => {
      el.addEventListener("click", () => {
        const page = el.dataset.page || el.dataset.jump || el.dataset.nav;
        if (page) switchPage(page);
      });
    });

    // Fetch built-in sample gallery
    try {
      const res = await fetch("/api/samples");
      const json = await res.json();
      state.samples = json.samples || [];
    } catch (err) {
      showAlert(`Failed to initialize sample images: ${err.message}`);
    }

    // Wire sample strips & dropzones
    const updateApp1Meta = (meta) => {
      document.getElementById("app1Width").textContent = `${meta.processed_width} px`;
      document.getElementById("app1Height").textContent = `${meta.processed_height} px`;
      document.getElementById("app1Pixels").textContent = meta.total_pixels.toLocaleString();
      document.getElementById("app1Mean").textContent = String(meta.mean_intensity);

      const tSlider = document.getElementById("app1Terms");
      tSlider.max = String(meta.max_terms);
      if (Number(tSlider.value) > meta.max_terms) tSlider.value = String(meta.max_terms);
      document.getElementById("app1TermsVal").textContent = tSlider.value;

      const rSlider = document.getElementById("app1RowIdx");
      rSlider.max = String(meta.processed_height - 1);
      rSlider.value = String(Math.floor(meta.processed_height / 2));
      document.getElementById("app1RowIdxVal").textContent = rSlider.value;
    };

    const updateApp2Meta = (meta) => {
      const orient = document.getElementById("app2Orient").value;
      const idxSlider = document.getElementById("app2Idx");
      const maxIdx = orient === "row" ? meta.processed_height - 1 : meta.processed_width - 1;
      idxSlider.max = String(maxIdx);
      if (Number(idxSlider.value) > maxIdx) idxSlider.value = String(Math.floor(maxIdx / 2));
      document.getElementById("app2IdxVal").textContent = idxSlider.value;

      const sigLen = orient === "row" ? meta.processed_width : meta.processed_height;
      const maxT = Math.max(1, Math.min(100, Math.floor((sigLen - 1) / 2)));
      const tSlider = document.getElementById("app2Terms");
      tSlider.max = String(maxT);
      if (Number(tSlider.value) > maxT) tSlider.value = String(maxT);
      document.getElementById("app2TermsVal").textContent = tSlider.value;
    };

    const updateApp3Meta = (meta) => {
      const tSlider = document.getElementById("app3Terms");
      tSlider.max = String(meta.max_terms);
      if (Number(tSlider.value) > meta.max_terms) tSlider.value = String(meta.max_terms);
      document.getElementById("app3TermsVal").textContent = tSlider.value;
    };

    renderSampleStrip("app1Samples", "app1", () => inspectForApp("app1", "app1FileStatus", updateApp1Meta));
    renderSampleStrip("app2Samples", "app2", () => inspectForApp("app2", "app2FileStatus", updateApp2Meta));
    renderSampleStrip("app3Samples", "app3", () => inspectForApp("app3", "app3FileStatus", updateApp3Meta));

    wireDropzone("app1", "app1Dropzone", "app1File", "app1Browse", "app1Samples", () =>
      inspectForApp("app1", "app1FileStatus", updateApp1Meta)
    );
    wireDropzone("app2", "app2Dropzone", "app2File", "app2Browse", "app2Samples", () =>
      inspectForApp("app2", "app2FileStatus", updateApp2Meta)
    );
    wireDropzone("app3", "app3Dropzone", "app3File", "app3Browse", "app3Samples", () =>
      inspectForApp("app3", "app3FileStatus", updateApp3Meta)
    );

    // App 1 Controls
    document.getElementById("app1Preset").addEventListener("change", (e) => {
      const val = e.target.value;
      const tSlider = document.getElementById("app1Terms");
      if (val === "max") tSlider.value = tSlider.max;
      else if (val !== "custom") tSlider.value = String(Math.min(Number(val), Number(tSlider.max)));
      document.getElementById("app1TermsVal").textContent = tSlider.value;
    });
    document.getElementById("app1Terms").addEventListener("input", (e) => {
      document.getElementById("app1TermsVal").textContent = e.target.value;
      document.getElementById("app1Preset").value = "custom";
    });
    document.getElementById("app1RowIdx").addEventListener("input", (e) => {
      document.getElementById("app1RowIdxVal").textContent = e.target.value;
    });
    document.getElementById("app1RunBtn").addEventListener("click", runApp1);
    document.getElementById("app1ResetBtn").addEventListener("click", () => {
      document.getElementById("app1Results").classList.add("hidden");
      state.app1.lastData = null;
    });

    // App 1 Downloads
    document.getElementById("app1DlCoeffChart").addEventListener("click", () => downloadCanvasPng("app1CoeffCanvas", "app1_coefficients.png"));
    document.getElementById("app1DlErrChart").addEventListener("click", () => downloadCanvasPng("app1ErrCanvas", "app1_error_curve.png"));
    document.getElementById("app1DlImg").addEventListener("click", async () => {
      try {
        const fd = buildImageForm(state.app1);
        fd.append("num_terms", document.getElementById("app1Terms").value);
        fd.append("prefix", "fourier_approx");
        const res = await fetch("/api/download-png", { method: "POST", body: fd });
        if (!res.ok) throw new Error("Failed to download reconstructed image.");
        downloadBlob(await res.blob(), `fourier_approx_${document.getElementById("app1Terms").value}terms.png`);
      } catch (err) {
        showAlert(err.message);
      }
    });
    document.getElementById("app1DlCsv").addEventListener("click", () => {
      const d = state.app1.lastData;
      if (!d) return;
      downloadCsv(
        ["Image", "Width", "Height", "Terms", "MSE", "RMSE", "PSNR_dB"],
        [[d.source_name, d.processed_width, d.processed_height, d.num_terms, d.mse, d.rmse, d.psnr ?? "Infinity"]],
        "app1_approximation_metrics.csv"
      );
    });

    // App 2 Controls
    document.getElementById("app2Orient").addEventListener("change", () =>
      inspectForApp("app2", "app2FileStatus", updateApp2Meta)
    );
    document.getElementById("app2Idx").addEventListener("input", (e) => {
      document.getElementById("app2IdxVal").textContent = e.target.value;
    });
    document.getElementById("app2Terms").addEventListener("input", (e) => {
      document.getElementById("app2TermsVal").textContent = e.target.value;
    });
    document.getElementById("app2RunBtn").addEventListener("click", runApp2);
    document.getElementById("app2ResetBtn").addEventListener("click", () => {
      document.getElementById("app2Results").classList.add("hidden");
      state.app2.lastData = null;
    });

    // App 2 Downloads
    document.getElementById("app2DlCombChart").addEventListener("click", () => downloadCanvasPng("app2CombCanvas", "texture_comparison.png"));
    document.getElementById("app2DlOrigChart").addEventListener("click", () => downloadCanvasPng("app2OrigCanvas", "texture_original_signal.png"));
    document.getElementById("app2DlReconChart").addEventListener("click", () => downloadCanvasPng("app2ReconCanvas", "texture_reconstructed_signal.png"));
    document.getElementById("app2DlCoefChart").addEventListener("click", () => downloadCanvasPng("app2CoefCanvas", "texture_coefficients.png"));
    document.getElementById("app2DlCsv").addEventListener("click", () => {
      const d = state.app2.lastData;
      if (!d) return;
      const rows = d.original_signal.map((v, i) => [i, v, d.reconstructed_signal[i]]);
      downloadCsv(["Sample_Index", "Original_Intensity", "Reconstructed_Intensity"], rows, "app2_texture_signal.csv");
    });

    // App 3 Controls
    document.getElementById("app3Terms").addEventListener("input", (e) => {
      document.getElementById("app3TermsVal").textContent = e.target.value;
    });
    document.getElementById("app3RunBtn").addEventListener("click", runApp3);
    document.getElementById("app3ResetBtn").addEventListener("click", () => {
      document.getElementById("app3Results").classList.add("hidden");
      state.app3.lastData = null;
    });
    document.getElementById("app3DlImg").addEventListener("click", async () => {
      try {
        const fd = buildImageForm(state.app3);
        fd.append("num_terms", document.getElementById("app3Terms").value);
        fd.append("prefix", "fourier_enhanced");
        const res = await fetch("/api/download-png", { method: "POST", body: fd });
        if (!res.ok) throw new Error("Failed to download enhanced image.");
        downloadBlob(await res.blob(), `fourier_enhanced_${document.getElementById("app3Terms").value}terms.png`);
      } catch (err) {
        showAlert(err.message);
      }
    });
    document.getElementById("app3DlCsv").addEventListener("click", () => {
      const d = state.app3.lastData;
      if (!d) return;
      downloadCsv(
        ["Image", "Level", "Terms", "MSE", "RMSE", "PSNR_dB"],
        [
          [d.source_name, "Low", d.low.terms, d.low.mse, d.low.rmse, d.low.psnr ?? "Infinity"],
          [d.source_name, "Selected", d.selected.terms, d.selected.mse, d.selected.rmse, d.selected.psnr ?? "Infinity"],
          [d.source_name, "High", d.high.terms, d.high.mse, d.high.rmse, d.high.psnr ?? "Infinity"],
        ],
        "app3_enhancement_metrics.csv"
      );
    });

    // Theory controls
    document.getElementById("theoryWave").addEventListener("change", runTheoryDemo);
    document.getElementById("theoryLen").addEventListener("input", runTheoryDemo);
    document.getElementById("theoryTerms").addEventListener("input", runTheoryDemo);

    // History controls
    document.getElementById("clearHistoryBtn").addEventListener("click", () => {
      state.history = [];
      renderHistory();
    });
    document.getElementById("dlHistoryCsv").addEventListener("click", () => {
      if (!state.history.length) return;
      const rows = state.history.map((h) => [h.time, h.appName, h.imageName, h.terms, h.mse, h.rmse]);
      downloadCsv(["Time", "Application", "Image", "Terms", "MSE", "RMSE"], rows, "fourier_session_history.csv");
    });

    // Initial data hydration
    await Promise.all([
      loadHomePreview(),
      inspectForApp("app1", "app1FileStatus", updateApp1Meta),
      inspectForApp("app2", "app2FileStatus", updateApp2Meta),
      inspectForApp("app3", "app3FileStatus", updateApp3Meta),
      runTheoryDemo(),
    ]);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
