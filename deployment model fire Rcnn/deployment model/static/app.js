const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const previewWrap = document.getElementById("preview-wrap");
const previewImg = document.getElementById("preview-img");
const urlInput = document.getElementById("url-input");
const urlBtn = document.getElementById("url-btn");
const windowsCheck = document.getElementById("windows-check");
const predictBtn = document.getElementById("predict-btn");
const result = document.getElementById("result");
const predLabel = document.getElementById("pred-label");
const bars = document.getElementById("bars");
const lowConf = document.getElementById("low-conf");
const windowsOut = document.getElementById("windows-out");
const detList = document.getElementById("det-list");
const winStats = document.getElementById("win-stats");
const annotatedImg = document.getElementById("annotated-img");
const status = document.getElementById("status");

let selectedFile = null;
let selectedUrl = null;

dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  if (fileInput.files.length) pickFile(fileInput.files[0]);
});
["dragover", "dragenter"].forEach(ev =>
  dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.add("over"); }));
["dragleave", "drop"].forEach(ev =>
  dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.remove("over"); }));
dropzone.addEventListener("drop", e => {
  if (e.dataTransfer.files.length) pickFile(e.dataTransfer.files[0]);
});

function pickFile(f) {
  selectedFile = f;
  selectedUrl = null;
  urlInput.value = "";
  previewImg.src = URL.createObjectURL(f);
  previewWrap.hidden = false;
  predictBtn.disabled = false;
}

urlBtn.addEventListener("click", () => {
  const u = urlInput.value.trim();
  if (!u) return;
  selectedUrl = u;
  selectedFile = null;
  fileInput.value = "";
  previewWrap.hidden = true;
  previewImg.src = "";
  predictBtn.disabled = false;
});

predictBtn.addEventListener("click", async () => {
  if (!selectedFile && !selectedUrl) return;
  predictBtn.disabled = true;
  status.textContent = "predicting" + (windowsCheck.checked ? " (windows — may take a while)" : "") + "…";
  result.hidden = true;

  const fd = new FormData();
  if (selectedFile) fd.append("file", selectedFile);
  if (selectedUrl) fd.append("url", selectedUrl);
  if (windowsCheck.checked) fd.append("windows", "true");

  try {
    const r = await fetch("/predict", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    render(data);
    status.textContent = "";
  } catch (e) {
    status.textContent = "error: " + e.message;
  } finally {
    predictBtn.disabled = false;
  }
});

function render(d) {
  predLabel.textContent = `${d.predicted_class.toUpperCase()}  ${(d.confidence * 100).toFixed(1)}%`;
  bars.innerHTML = "";
  for (const [cls, p] of Object.entries(d.probabilities)) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML =
      `<span class="bar-label">${cls}</span>` +
      `<div class="bar-track"><div class="bar-fill" style="width:${(p * 100).toFixed(1)}%"></div></div>` +
      `<span class="bar-val">${(p * 100).toFixed(1)}%</span>`;
    bars.appendChild(row);
  }
  lowConf.hidden = !d.low_confidence;
  result.hidden = false;

  if (d.windows) {
    if (d.windows.error) {
      winStats.textContent = "windows error: " + d.windows.error;
      windowsOut.hidden = false;
      detList.innerHTML = "";
      annotatedImg.removeAttribute("src");
      return;
    }
    const dets = d.windows.detections || [];
    const s = d.windows.stats || {};
    detList.innerHTML = dets.map(det =>
      `<li>bbox x=${det.x} y=${det.y} w=${det.w} h=${det.h} — ${det.label || "fire"} ${(det.confidence * 100).toFixed(1)}%</li>`
    ).join("") || "<li>no fire regions detected</li>";
    winStats.textContent = JSON.stringify(s, null, 2);
    if (d.windows.annotated_image) {
      annotatedImg.src = d.windows.annotated_image;
      annotatedImg.hidden = false;
    } else {
      annotatedImg.hidden = true;
    }
    windowsOut.hidden = false;
  } else {
    windowsOut.hidden = true;
  }
}
