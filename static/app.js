const state = {
  file: null,
};

const fileInput = document.querySelector("#fileInput");
const dropZone = document.querySelector("#dropZone");
const previewWrap = document.querySelector("#previewWrap");
const previewImage = document.querySelector("#previewImage");
const predictButton = document.querySelector("#predictButton");
const sampleButton = document.querySelector("#sampleButton");
const clearButton = document.querySelector("#clearButton");
const healthStatus = document.querySelector("#healthStatus");
const heroResult = document.querySelector("#heroResult");
const predictionBars = document.querySelector("#predictionBars");
const classList = document.querySelector("#classList");
const historyList = document.querySelector("#historyList");
const refreshHistory = document.querySelector("#refreshHistory");

fileInput.addEventListener("change", () => {
  const [file] = fileInput.files;
  if (file) setFile(file);
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragging");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  const [file] = event.dataTransfer.files;
  if (file) setFile(file);
});

predictButton.addEventListener("click", runPrediction);
sampleButton.addEventListener("click", useSample);
clearButton.addEventListener("click", resetUpload);
refreshHistory.addEventListener("click", loadHistory);

await Promise.all([loadHealth(), loadClasses(), loadHistory()]);

function setFile(file) {
  state.file = file;
  previewImage.src = URL.createObjectURL(file);
  previewWrap.hidden = false;
  predictButton.disabled = false;
  heroResult.innerHTML = '<p class="muted">Ready to identify this item.</p>';
  predictionBars.replaceChildren();
}

function resetUpload() {
  state.file = null;
  fileInput.value = "";
  previewImage.removeAttribute("src");
  previewWrap.hidden = true;
  predictButton.disabled = true;
  heroResult.innerHTML = '<p class="muted">Upload a photo and this tool will identify the closest clothing category.</p>';
  predictionBars.replaceChildren();
}

async function runPrediction() {
  if (!state.file) return;
  predictButton.disabled = true;
  predictButton.textContent = "Checking...";

  const body = new FormData();
  body.append("file", state.file);

  try {
    const response = await fetch("/api/predict", { method: "POST", body });
    const payload = await readJson(response);
    if (!response.ok) throw new Error(payload.detail || "Prediction failed.");
    renderPrediction(payload);
    await loadHistory();
  } catch (error) {
    heroResult.innerHTML = `<p class="error">${escapeHtml(error.message)}</p>`;
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Identify item";
  }
}

async function useSample() {
  const file = await createSampleFile();
  setFile(file);
  await runPrediction();
}

async function createSampleFile() {
  const response = await fetch("/static/sample-sneaker.jpg");
  const blob = await response.blob();
  return new File([blob], "sample-sneaker.jpg", { type: "image/jpeg" });
}

function renderPrediction(payload) {
  heroResult.innerHTML = `
    <p class="result-label">${escapeHtml(payload.predicted_class)}</p>
    <p class="confidence">${Math.round(payload.confidence * 100)}% confidence</p>
  `;

  predictionBars.replaceChildren(
    ...payload.top_predictions.map((item) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <span class="bar-label">${escapeHtml(item.label)}</span>
        <span class="bar-track"><span class="bar-fill" style="width: ${item.probability * 100}%"></span></span>
        <span class="bar-value">${Math.round(item.probability * 100)}%</span>
      `;
      return row;
    }),
  );
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const payload = await readJson(response);
    healthStatus.textContent = payload.model_loaded ? "Ready to classify" : "Preview mode";
    healthStatus.classList.add("ready");
  } catch {
    healthStatus.textContent = "Not ready";
    healthStatus.classList.remove("ready");
  }
}

async function loadClasses() {
  const response = await fetch("/api/classes");
  const payload = await readJson(response);
  classList.replaceChildren(...payload.classes.map((label) => chip(label)));
}

async function loadHistory() {
  const response = await fetch("/api/history");
  const payload = await readJson(response);
  if (!payload.length) {
    historyList.innerHTML = '<p class="muted">No checks yet.</p>';
    return;
  }

  historyList.replaceChildren(
    ...payload.slice(0, 8).map((item) => {
      const row = document.createElement("div");
      row.className = "history-item";
      const created = new Date(item.created_at * 1000).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      });
      row.innerHTML = `
        <div>
          <p class="history-title">${escapeHtml(item.predicted_class)}</p>
          <p class="history-meta">${escapeHtml(item.filename)} - ${created}</p>
        </div>
        <strong>${Math.round(item.confidence * 100)}%</strong>
      `;
      return row;
    }),
  );
}

function chip(label) {
  const span = document.createElement("span");
  span.className = "class-chip";
  span.textContent = label;
  return span;
}

async function readJson(response) {
  try {
    return await response.json();
  } catch {
    return {};
  }
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => {
    return {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[character];
  });
}
