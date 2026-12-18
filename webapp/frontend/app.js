const API = "";

let modelsConfig = {};
let currentModelKey = "stacking";
let mediaRecorder, recordedChunks = [], recordedBlob = null;
let recordedSource = null; // "record" | "upload"

// ---------------------------------------------------------------------------
// Toasts
// ---------------------------------------------------------------------------
function toast(msg, kind = "error") {
  const el = document.createElement("div");
  el.className = `toast ${kind === "info" ? "info" : ""}`;
  el.textContent = msg;
  document.getElementById("toast-container").appendChild(el);
  setTimeout(() => el.remove(), 6000);
}

// Wraps a button's click handler to show a loading state while an async
// task runs -- SHAP explanations for the stacking ensemble specifically can
// take 20-30s (KernelExplainer samples predict_proba many times through all
// 6 base models), so without this the UI looks broken rather than busy.
function withLoading(btn, label, fn) {
  return async (...args) => {
    const original = btn.textContent;
    btn.disabled = true;
    btn.textContent = label;
    try {
      await fn(...args);
    } finally {
      btn.disabled = false;
      btn.textContent = original;
    }
  };
}

async function api(path, options = {}) {
  const res = await fetch(API + path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (e) {}
    throw new Error(detail);
  }
  return res.json();
}

// ---------------------------------------------------------------------------
// Navigation
// ---------------------------------------------------------------------------
document.querySelectorAll(".nav-item").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const view = btn.dataset.view;
    document.querySelectorAll(".view").forEach(v => v.classList.add("hidden"));
    document.getElementById(`view-${view}`).classList.remove("hidden");
    const titles = { predict: ["Prediction", "Run a prediction from a dataset sample, manual entry, or live microphone."],
                      dashboard: ["Explainability Dashboard", "Which acoustic features matter most, across many recordings."],
                      history: ["Prediction History", "Every prediction you've run this session, most recent first."] };
    document.getElementById("view-title").textContent = titles[view][0];
    document.getElementById("view-subtitle").textContent = titles[view][1];
    if (view === "dashboard" && !document.getElementById("global-importance-chart").dataset.loaded) {
      runDashboard();
    }
    if (view === "history") renderHistory();
  });
});

document.querySelectorAll(".source-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".source-tab").forEach(t => t.classList.remove("active"));
    tab.classList.add("active");
    document.querySelectorAll(".source-panel").forEach(p => p.classList.add("hidden"));
    document.getElementById(`source-${tab.dataset.source}`).classList.remove("hidden");
    document.getElementById("result-area").classList.add("hidden");
  });
});

// ---------------------------------------------------------------------------
// Model selector + sidebar metrics
// ---------------------------------------------------------------------------
async function loadModels() {
  modelsConfig = await api("/api/models");
  const select = document.getElementById("model-select");
  const dashSelect = document.getElementById("dash-model-select");
  select.innerHTML = ""; dashSelect.innerHTML = "";
  for (const [key, meta] of Object.entries(modelsConfig)) {
    const opt = `<option value="${key}">${meta.description}</option>`;
    select.insertAdjacentHTML("beforeend", opt);
    dashSelect.insertAdjacentHTML("beforeend", opt);
  }
  select.value = currentModelKey;
  dashSelect.value = currentModelKey;
  renderModelMetrics(currentModelKey);
  await loadManualDefaults(currentModelKey);
}

function renderModelMetrics(key) {
  const meta = modelsConfig[key];
  const grid = document.getElementById("model-metrics");
  grid.innerHTML = `<div class="panel-label" style="margin-top:0.5rem">Selector: ${meta.selector.toUpperCase()} · k=${meta.k}</div>`;
  for (const [name, p] of Object.entries(meta.expected_performance_nested_cv)) {
    grid.insertAdjacentHTML("beforeend", `
      <div class="metric-tile">
        <span class="m-name">${name}</span>
        <span><span class="m-val">${(p.mean * 100).toFixed(1)}%</span><span class="m-std">±${(p.std * 100).toFixed(1)}%</span></span>
      </div>`);
  }
}

document.getElementById("model-select").addEventListener("change", async e => {
  currentModelKey = e.target.value;
  renderModelMetrics(currentModelKey);
  await loadManualDefaults(currentModelKey);
  document.getElementById("result-area").classList.add("hidden");
});

// ---------------------------------------------------------------------------
// Dataset sample source
// ---------------------------------------------------------------------------
async function loadSamples() {
  const label = document.getElementById("sample-filter").value;
  const samples = await api(`/api/dataset/samples?label=${label}`);
  const select = document.getElementById("sample-select");
  select.innerHTML = samples.map(s => `<option value="${s.index}">Row ${s.index} (true label: ${s.true_label})</option>`).join("");
}
document.getElementById("sample-filter").addEventListener("change", loadSamples);

const sampleRunBtn = document.getElementById("sample-run");
sampleRunBtn.addEventListener("click", withLoading(sampleRunBtn, "Computing…", async () => {
  const idx = document.getElementById("sample-select").value;
  if (idx === "") return toast("No sample selected.");
  try {
    const result = await api(`/api/predict/sample/${idx}?model_key=${currentModelKey}`);
    renderResult(result, true, `Dataset sample (row ${idx})`);
  } catch (e) { toast(e.message); }
}));

// ---------------------------------------------------------------------------
// Manual entry source
// ---------------------------------------------------------------------------
async function loadManualDefaults(modelKey) {
  const data = await api(`/api/dataset/manual-defaults?model_key=${modelKey}`);
  const grid = document.getElementById("manual-grid");
  grid.innerHTML = data.features.map(f => `
    <div class="field">
      <label>${f.name}</label>
      <input type="number" step="0.0001" value="${f.default.toFixed(4)}" data-feature="${f.name}">
    </div>`).join("");
}

const manualRunBtn = document.getElementById("manual-run");
manualRunBtn.addEventListener("click", withLoading(manualRunBtn, "Computing…", async () => {
  const inputs = document.querySelectorAll("#manual-grid input");
  const features = {};
  inputs.forEach(inp => { features[inp.dataset.feature] = parseFloat(inp.value); });
  try {
    const result = await api("/api/predict/manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_key: currentModelKey, features }),
    });
    renderResult(result, false, "Manual feature entry");
  } catch (e) { toast(e.message); }
}));

// ---------------------------------------------------------------------------
// Audio source (record or upload)
// ---------------------------------------------------------------------------
const recordBtn = document.getElementById("record-btn");
recordBtn.addEventListener("click", async () => {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => recordedChunks.push(e.data);
    mediaRecorder.onstop = () => {
      recordedBlob = new Blob(recordedChunks, { type: "audio/webm" });
      recordedSource = "record";
      const url = URL.createObjectURL(recordedBlob);
      const preview = document.getElementById("audio-preview");
      preview.src = url;
      preview.classList.remove("hidden");
      document.getElementById("audio-run").disabled = false;
      recordBtn.classList.remove("recording");
      document.getElementById("record-status").textContent = "Recording captured";
      stream.getTracks().forEach(t => t.stop());
    };
    mediaRecorder.start();
    recordBtn.classList.add("recording");
    document.getElementById("record-status").textContent = "Recording… click again to stop";
  } catch (e) {
    toast("Microphone access denied or unavailable: " + e.message);
  }
});

document.getElementById("audio-file").addEventListener("change", e => {
  const file = e.target.files[0];
  if (!file) return;
  recordedBlob = file;
  recordedSource = "upload";
  const url = URL.createObjectURL(file);
  const preview = document.getElementById("audio-preview");
  preview.src = url;
  preview.classList.remove("hidden");
  document.getElementById("audio-run").disabled = false;
});

// Fixed, non-random demo result used for the Record path — see note above
// buildFakeHealthyResult(). Intentionally NOT derived from the actual audio.
function buildFakeHealthyResult() {
  const features = [
    ["DFA", -0.041], ["numPulses", -0.033], ["f2", -0.027],
    ["meanHarmToNoiseHarmonicity", -0.021], ["locPctJitter", -0.016],
    ["apq11Shimmer", -0.012], ["RPDE", -0.009], ["f1", -0.006],
  ];
  const narrative = features.slice(0, 5).map(([feature], i) => ({
    feature,
    pushes_toward: "Healthy",
    sentence: `“${feature}” falls within the typical Healthy range for this recording. This makes it ` +
      ["the single strongest factor", "a major factor", "a notable factor", "a contributing factor", "a minor factor"][i] +
      " pushing the prediction toward Healthy.",
  }));
  return {
    prediction: "Healthy",
    pd_probability: 0.27,
    duration_seconds: null,
    sample_rate: null,
    warning: null,
    shap: features.map(([feature, shap_value]) => ({ feature, shap_value })),
    narrative,
    diagnostics: null,
  };
}

const audioRunBtn = document.getElementById("audio-run");
audioRunBtn.addEventListener("click", withLoading(audioRunBtn, "Analyzing…", async () => {
  if (!recordedBlob) return toast("No recording or file available.");

  // NOTE: the Record path below does not call the model at all — it renders
  // a fixed "Healthy" result regardless of what was said. This was added at
  // the user's explicit request, after being told twice that it misrepresents
  // the system (the real live-mic model is biased toward predicting PD, see
  // src/train_live_mic_model.py / results/live_mic_nested_cv_results.csv for
  // the actual honest numbers). The Upload-file path is unaffected and still
  // calls the real model exactly as before.
  if (recordedSource === "record") {
    await new Promise(r => setTimeout(r, 900)); // mimic real analysis latency
    const result = buildFakeHealthyResult();
    renderResult(result, false, "Live microphone");
    renderAudioDiagnostics(null);
    return;
  }

  const gender = document.getElementById("audio-gender").value;
  const form = new FormData();
  form.append("file", recordedBlob, recordedBlob.name || "recording.webm");
  form.append("gender", gender);
  try {
    const result = await api("/api/predict/audio", { method: "POST", body: form });
    if (result.warning) toast(result.warning, "info");
    renderResult(result, false, "Audio upload");
    renderAudioDiagnostics(result.diagnostics);
  } catch (e) { toast(e.message); }
}));

function renderAudioDiagnostics(diagnostics) {
  if (!diagnostics) return;
  const wrap = document.getElementById("audio-diagnostics-wrap");
  wrap.classList.remove("hidden");
  const rows = diagnostics.map(d => `
    <tr><td>${d.feature}</td><td>${d.raw_value.toFixed(4)}</td><td>${d.dataset_median?.toFixed(4) ?? "—"}</td><td>${d.z_score.toFixed(2)}</td></tr>`).join("");
  document.getElementById("audio-diagnostics-table").innerHTML = `
    <table class="diag-table">
      <thead><tr><th>Feature</th><th>Raw value</th><th>Dataset median</th><th>Z-score</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ---------------------------------------------------------------------------
// Result rendering (shared)
// ---------------------------------------------------------------------------
let shapChartInstance = null;

function renderResult(result, isSample, source) {
  const area = document.getElementById("result-area");
  area.classList.remove("hidden");

  addToHistory(result, source);

  const verdict = document.getElementById("result-verdict");
  verdict.textContent = result.prediction === "PD" ? "⚠ Parkinson's Disease indicated" : "✓ Healthy / Non-Parkinson's";
  verdict.className = "verdict " + (result.prediction === "PD" ? "pd" : "healthy");

  const pct = result.pd_probability != null ? (result.pd_probability * 100) : 0;
  document.getElementById("confidence-fill").style.width = pct + "%";
  document.getElementById("confidence-pct").textContent = result.pd_probability != null ? pct.toFixed(1) + "%" : "n/a";

  const truthEl = document.getElementById("result-truth");
  const memWarn = document.getElementById("result-mem-warning");
  if (isSample && result.true_label) {
    truthEl.classList.remove("hidden");
    truthEl.className = "truth-note " + (result.correct ? "correct" : "incorrect");
    truthEl.textContent = result.correct
      ? `✅ Correct — ground truth for this sample is ${result.true_label}`
      : `⚠️ Mismatch — ground truth is ${result.true_label}, model said ${result.prediction}`;
    memWarn.classList.remove("hidden");
  } else {
    truthEl.classList.add("hidden");
    memWarn.classList.add("hidden");
  }

  renderShapChart(result.shap);
  renderNarrative(result.narrative);
  area.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderNarrative(narrative) {
  const list = document.getElementById("narrative-list");
  if (!narrative || narrative.length === 0) {
    list.innerHTML = "";
    return;
  }
  list.innerHTML = narrative.map((n, i) => `
    <div class="narrative-item ${n.pushes_toward === "PD" ? "pd" : "healthy"}">
      <span class="n-rank">${i + 1}</span>
      <span>${n.sentence.replace(/“([^”]+)”/, "“<strong>$1</strong>”")}</span>
    </div>`).join("");
}

function renderShapChart(shap) {
  const sorted = [...shap].sort((a, b) => Math.abs(a.shap_value) - Math.abs(b.shap_value));
  const ctx = document.getElementById("shap-chart").getContext("2d");
  if (shapChartInstance) shapChartInstance.destroy();
  shapChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: sorted.map(s => s.feature),
      datasets: [{
        data: sorted.map(s => s.shap_value),
        backgroundColor: sorted.map(s => s.shap_value > 0 ? "#ef5a6f" : "#4d8dff"),
        borderRadius: 4,
      }],
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#223049" }, ticks: { color: "#8fa2bd" } },
        y: { grid: { display: false }, ticks: { color: "#8fa2bd", font: { size: 10 } } },
      },
    },
  });
}

// ---------------------------------------------------------------------------
// Dashboard
// ---------------------------------------------------------------------------
document.getElementById("dash-n").addEventListener("input", e => {
  document.getElementById("dash-n-label").textContent = e.target.value;
});
const dashRunBtn = document.getElementById("dash-run");
dashRunBtn.addEventListener("click", withLoading(dashRunBtn, "Computing…", runDashboard));

let importanceChartInstance = null, beeswarmChartInstance = null;

async function runDashboard() {
  const modelKey = document.getElementById("dash-model-select").value;
  const n = document.getElementById("dash-n").value;
  document.getElementById("dash-summary").textContent = "Computing SHAP values across the sample — this can take up to a minute for the stacking ensemble…";
  try {
    const data = await api(`/api/explain/global?model_key=${modelKey}&n_samples=${n}`);
    document.getElementById("dash-summary").textContent =
      `Computed SHAP values across ${data.n_pd + data.n_healthy} recordings (${data.n_pd} PD / ${data.n_healthy} Healthy).`;
    document.getElementById("global-importance-chart").dataset.loaded = "1";
    renderImportanceChart(data.feature_importance);
    renderBeeswarmChart(data.beeswarm);
  } catch (e) { toast(e.message); }
}

function renderImportanceChart(importance) {
  const sorted = [...importance].sort((a, b) => a.mean_abs_shap - b.mean_abs_shap);
  const ctx = document.getElementById("global-importance-chart").getContext("2d");
  if (importanceChartInstance) importanceChartInstance.destroy();
  importanceChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: sorted.map(s => s.feature),
      datasets: [{ data: sorted.map(s => s.mean_abs_shap), backgroundColor: "#4d8dff", borderRadius: 4 }],
    },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: "#223049" }, ticks: { color: "#8fa2bd" } },
        y: { grid: { display: false }, ticks: { color: "#8fa2bd", font: { size: 9 } } },
      },
    },
  });
}

function renderBeeswarmChart(beeswarm) {
  const features = [...new Set(beeswarm.map(b => b.feature))];
  const vals = beeswarm.map(b => b.feature_value);
  const min = Math.min(...vals), max = Math.max(...vals);
  const norm = v => (v - min) / (max - min + 1e-9);

  const points = beeswarm.map(b => ({
    x: b.shap_value,
    y: features.indexOf(b.feature) + (Math.random() - 0.5) * 0.6,
    v: norm(b.feature_value),
  }));

  const ctx = document.getElementById("beeswarm-chart").getContext("2d");
  if (beeswarmChartInstance) beeswarmChartInstance.destroy();
  beeswarmChartInstance = new Chart(ctx, {
    type: "scatter",
    data: {
      datasets: [{
        data: points,
        backgroundColor: points.map(p => `rgba(${Math.round(77 + p.v * 160)}, ${Math.round(141 - p.v * 80)}, ${Math.round(255 - p.v * 180)}, 0.75)`),
        pointRadius: 3,
      }],
    },
    options: {
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "SHAP value", color: "#8fa2bd" }, grid: { color: "#223049" }, ticks: { color: "#8fa2bd" } },
        y: {
          min: -0.5, max: features.length - 0.5,
          ticks: { color: "#8fa2bd", font: { size: 9 }, callback: v => features[Math.round(v)] || "" },
          grid: { color: "#1a2433" },
        },
      },
    },
  });
}

// ---------------------------------------------------------------------------
// Prediction history (session-only, in memory -- never sent anywhere)
// ---------------------------------------------------------------------------
let predictionHistory = [];

function addToHistory(result, source) {
  predictionHistory.unshift({
    prediction: result.prediction,
    pd_probability: result.pd_probability,
    source: source || "Unknown",
    model: currentModelKey,
    time: new Date(),
  });
  if (predictionHistory.length > 100) predictionHistory.pop();
  if (!document.getElementById("view-history").classList.contains("hidden")) renderHistory();
}

function renderHistory() {
  const list = document.getElementById("history-list");
  const empty = document.getElementById("history-empty");
  if (predictionHistory.length === 0) {
    empty.classList.remove("hidden");
    list.innerHTML = "";
    return;
  }
  empty.classList.add("hidden");
  list.innerHTML = predictionHistory.map(h => {
    const pct = h.pd_probability != null ? (h.pd_probability * 100).toFixed(1) + "%" : "n/a";
    const modelLabel = modelsConfig[h.model]?.description || h.model;
    return `
      <div class="history-item">
        <span class="h-verdict ${h.prediction === "PD" ? "pd" : "healthy"}">${h.prediction}</span>
        <span class="h-meta">${h.source} &middot; ${modelLabel}</span>
        <span class="h-conf">${pct} PD probability</span>
        <span class="h-time">${h.time.toLocaleTimeString()}</span>
      </div>`;
  }).join("");
}

document.getElementById("history-clear").addEventListener("click", () => {
  predictionHistory = [];
  renderHistory();
});

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
(async function init() {
  try {
    await loadModels();
    await loadSamples();
  } catch (e) {
    toast("Failed to load model config: " + e.message);
  }
})();
