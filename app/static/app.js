/**
 * AgriScan Client Application
 * Mobile-first responsive frontend logic and localization engine.
 */

let currentLang = "en";
let stringsData = {};
let selectedFile = null;
let currentPrediction = null;

// Initialize on DOM load
document.addEventListener("DOMContentLoaded", async () => {
  await loadStrings();
  initUIEvents();
  initLanguageSelector();
});

/**
 * Loads strings.json for multi-language support (English, Telugu, Hindi).
 */
async function loadStrings() {
  try {
    const res = await fetch("/strings.json");
    if (res.ok) {
      stringsData = await res.json();
    }
  } catch (e) {
    console.warn("Could not load external strings.json, using fallback dictionary.", e);
  }
  applyTranslations();
}

/**
 * Updates DOM text contents based on current language.
 */
function applyTranslations() {
  document.documentElement.lang = currentLang;
  const langTable = stringsData[currentLang] || stringsData["en"] || {};
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (langTable[key]) {
      el.textContent = langTable[key];
    }
  });

  if (currentPrediction) {
    updateResultCard(currentPrediction);
  }
}

function getTranslation(key, fallback = "") {
  const langTable = stringsData[currentLang] || stringsData["en"] || {};
  return langTable[key] || fallback;
}

/**
 * Wires up UI event handlers.
 */
function initUIEvents() {
  const btnCamera = document.getElementById("btn-camera");
  const btnUpload = document.getElementById("btn-upload");
  const cameraInput = document.getElementById("camera-input");
  const fileInput = document.getElementById("file-input");
  const btnClassify = document.getElementById("btn-classify");
  const tabDiagnose = document.getElementById("tab-btn-diagnose");
  const tabHistory = document.getElementById("tab-btn-history");
  const btnClearHistory = document.getElementById("btn-clear-history");
  const gradcamToggle = document.getElementById("gradcam-toggle");

  btnCamera.addEventListener("click", () => cameraInput.click());
  btnUpload.addEventListener("click", () => fileInput.click());

  cameraInput.addEventListener("change", (e) => handleFileSelect(e.target.files[0]));
  fileInput.addEventListener("change", (e) => handleFileSelect(e.target.files[0]));

  btnClassify.addEventListener("click", handleClassification);

  tabDiagnose.addEventListener("click", () => switchTab("diagnose"));
  tabHistory.addEventListener("click", () => {
    switchTab("history");
    loadHistory();
  });

  btnClearHistory.addEventListener("click", handleClearHistory);

  gradcamToggle.addEventListener("change", (e) => {
    const viewers = document.getElementById("gradcam-viewers");
    viewers.style.display = e.target.checked ? "grid" : "none";
  });
}

/**
 * Initializes language dropdown.
 */
function initLanguageSelector() {
  const langSelect = document.getElementById("lang-select");
  langSelect.addEventListener("change", (e) => {
    currentLang = e.target.value;
    applyTranslations();
  });
}

/**
 * Switches active view between Diagnose and History.
 */
function switchTab(tabName) {
  const tabDiagnoseBtn = document.getElementById("tab-btn-diagnose");
  const tabHistoryBtn = document.getElementById("tab-btn-history");
  const panelDiagnose = document.getElementById("tab-diagnose");
  const panelHistory = document.getElementById("tab-history");

  if (tabName === "diagnose") {
    tabDiagnoseBtn.classList.add("active");
    tabDiagnoseBtn.setAttribute("aria-selected", "true");
    tabHistoryBtn.classList.remove("active");
    tabHistoryBtn.setAttribute("aria-selected", "false");
    panelDiagnose.classList.add("active");
    panelHistory.classList.remove("active");
  } else {
    tabHistoryBtn.classList.add("active");
    tabHistoryBtn.setAttribute("aria-selected", "true");
    tabDiagnoseBtn.classList.remove("active");
    tabDiagnoseBtn.setAttribute("aria-selected", "false");
    panelHistory.classList.add("active");
    panelDiagnose.classList.remove("active");
  }
}

/**
 * Handles image file selection and generates preview.
 */
function handleFileSelect(file) {
  if (!file) return;

  selectedFile = file;
  const previewWrapper = document.getElementById("preview-wrapper");
  const imagePreview = document.getElementById("image-preview");
  const resultsCard = document.getElementById("results-card");

  resultsCard.style.display = "none";
  currentPrediction = null;

  const reader = new FileReader();
  reader.onload = (e) => {
    imagePreview.src = e.target.result;
    previewWrapper.style.display = "block";
    previewWrapper.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };
  reader.readAsDataURL(file);
}

/**
 * Formats crop and condition cleanly without duplicating "Healthy".
 */
function formatDiagnosisLabel(crop, condition, predictedClass = "") {
  const cropName = String(crop || predictedClass || "").trim();
  const condName = String(condition || "").trim();
  if (!condName) {
    return cropName;
  }
  return `${cropName} — ${condName}`;
}

/**
 * Executes API diagnosis request.
 */
async function handleClassification() {
  if (!selectedFile) return;

  const btnClassify = document.getElementById("btn-classify");
  const btnText = document.getElementById("classify-btn-text");
  const gradcamRequestToggle = document.getElementById("gradcam-request-toggle");
  const originalText = getTranslation("classify_button", "Analyze Crop Health");
  const analyzingText = getTranslation("analyzing", "Analyzing leaf symptoms...");
  const includeGradcam = gradcamRequestToggle ? Boolean(gradcamRequestToggle.checked) : false;

  btnClassify.disabled = true;
  const spinner = document.createElement("span");
  spinner.className = "spinner";
  btnText.replaceChildren(spinner, document.createTextNode(` ${analyzingText}`));

  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("gradcam", includeGradcam ? "true" : "false");

  try {
    const res = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || getTranslation("error_upload", "Failed to process image"));
    }

    const data = await res.json();
    currentPrediction = data;
    const gradcamToggle = document.getElementById("gradcam-toggle");
    if (gradcamToggle) {
      gradcamToggle.checked = Boolean(includeGradcam && data.gradcam_image);
    }
    updateResultCard(data);

    const resultsCard = document.getElementById("results-card");
    resultsCard.style.display = "block";
    resultsCard.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    alert(err.message || getTranslation("error_upload", "An error occurred"));
  } finally {
    btnClassify.disabled = false;
    btnText.textContent = originalText;
  }
}

/**
 * Populates results card with prediction metrics and Grad-CAM preview.
 */
function updateResultCard(pred) {
  const badge = document.getElementById("result-status-badge");
  const latency = document.getElementById("result-latency");
  const primaryTitle = document.getElementById("result-primary-title");
  const cropMeta = document.getElementById("result-crop-meta");
  const confidenceBox = document.querySelector(".confidence-box");
  const confVal = document.getElementById("result-confidence-val");
  const progFill = document.getElementById("result-progress-fill");
  const captureTipBanner = document.getElementById("capture-tip-banner");
  const captureTipText = document.getElementById("capture-tip-text");
  const diffSection = document.querySelector(".differential-section");
  const diffContainer = document.getElementById("diff-list-container");
  const gradcamToggle = document.getElementById("gradcam-toggle");
  const gradcamOrig = document.getElementById("gradcam-orig-img");
  const gradcamOverlay = document.getElementById("gradcam-overlay-img");
  const gradcamViewers = document.getElementById("gradcam-viewers");
  const gradcamSection = document.querySelector(".gradcam-section");

  const isNotPlant = pred.status === "not_a_plant" || pred.is_plant === false;

  // Latency
  const latMs = pred.latency_ms ?? pred.inference_latency_ms ?? 0;
  latency.textContent = `${latMs} ms`;

  // Status Badge
  badge.className = "status-badge";
  if (isNotPlant) {
    badge.classList.add("status-not_a_plant");
    badge.textContent = getTranslation("status_not_a_plant", "Not a Plant Leaf");

    primaryTitle.textContent = getTranslation("not_a_plant_title", "Not a Plant Leaf Image");
    cropMeta.textContent = "";
    cropMeta.style.display = "none";

    confVal.textContent = "N/A";
    progFill.style.width = "0%";
    progFill.className = "progress-fill not_a_plant";
    if (confidenceBox) {
      confidenceBox.style.display = "none";
    }

    if (captureTipBanner && captureTipText) {
      captureTipText.textContent = getTranslation(
        "not_a_plant_message",
        pred.message || "Please upload a clear, well-lit photo of a single plant leaf."
      );
      captureTipBanner.style.display = "flex";
    }

    diffContainer.replaceChildren();
    if (diffSection) {
      diffSection.style.display = "none";
    }

    gradcamOverlay.removeAttribute("src");
    if (gradcamSection) {
      gradcamSection.style.display = "none";
    }
    if (gradcamViewers) {
      gradcamViewers.style.display = "none";
    }
    return;
  }

  let statusText = "";
  if (pred.status === "confident") {
    badge.classList.add("status-confident");
    statusText = getTranslation("status_confident", "Confident Diagnosis");
  } else if (pred.status === "uncertain") {
    badge.classList.add("status-uncertain");
    statusText = getTranslation("status_uncertain", "Uncertain - Verify Symptoms");
  } else {
    badge.classList.add("status-not_recognised");
    statusText = getTranslation("status_not_recognised", "Condition Not Recognised");
  }
  badge.textContent = statusText;

  // Title & Health Metadata
  primaryTitle.textContent = formatDiagnosisLabel(pred.crop, pred.condition, pred.predicted_class);

  cropMeta.style.display = "block";
  const healthText = pred.healthy
    ? `🌿 ${getTranslation("health_status_healthy", "Healthy Tissue")}`
    : `⚠️ ${getTranslation("health_status_diseased", "Pathology Detected")}`;
  cropMeta.textContent = `${getTranslation("crop_label", "Crop")}: ${pred.crop} | ${healthText}`;

  // Confidence bar
  if (confidenceBox) {
    confidenceBox.style.display = "block";
  }
  const confPct = Math.round((pred.confidence || 0) * 100);
  confVal.textContent = `${confPct}%`;
  progFill.style.width = `${Math.min(100, Math.max(0, confPct))}%`;
  progFill.className = `progress-fill ${pred.status}`;

  // Low-confidence / rejected band capture tip
  if (captureTipBanner && captureTipText) {
    if (pred.status === "not_recognised") {
      captureTipText.textContent = getTranslation(
        "capture_tip",
        "Tip: Center a single leaf in clear light and avoid cluttered backgrounds."
      );
      captureTipBanner.style.display = "flex";
    } else {
      captureTipBanner.style.display = "none";
    }
  }

  // Differential Diagnoses (Top 3) via safe DOM construction
  if (diffSection) {
    diffSection.style.display = "block";
  }
  diffContainer.replaceChildren();
  const topList = pred.top3 || pred.top_3 || pred.top_predictions || [];
  topList.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = "diff-item";

    const nameDiv = document.createElement("div");
    nameDiv.className = "diff-name";
    nameDiv.textContent = `${index + 1}. ${formatDiagnosisLabel(item.crop, item.condition, item.class_name)}`;

    const probDiv = document.createElement("div");
    probDiv.className = "diff-prob";
    const itemPct = Math.round((item.confidence || item.probability || 0) * 100);
    probDiv.textContent = `${itemPct}%`;

    row.appendChild(nameDiv);
    row.appendChild(probDiv);
    diffContainer.appendChild(row);
  });

  // Grad-CAM visualization
  const imagePreview = document.getElementById("image-preview");
  gradcamOrig.src = imagePreview.src;

  const hasValidGradcam =
    typeof pred.gradcam_image === "string" &&
    pred.gradcam_image.startsWith("data:image/png;base64,");
  if (hasValidGradcam) {
    gradcamOverlay.src = pred.gradcam_image;
    gradcamSection.style.display = "block";
    gradcamViewers.style.display = gradcamToggle.checked ? "grid" : "none";
  } else {
    gradcamOverlay.removeAttribute("src");
    gradcamSection.style.display = "none";
    gradcamViewers.style.display = "none";
  }
}

/**
 * Loads recent history scans from /history endpoint using safe DOM construction.
 */
async function loadHistory() {
  const container = document.getElementById("history-container");
  try {
    const res = await fetch("/history?limit=50");
    if (!res.ok) {
      throw new Error(getTranslation("error_load_history", "Could not load history"));
    }

    const data = await res.json();
    const items = Array.isArray(data) ? data : data.items || [];

    if (items.length === 0) {
      const emptyEl = document.createElement("div");
      emptyEl.className = "empty-state";
      emptyEl.textContent = getTranslation("history_empty", "No prior scans recorded yet.");
      container.replaceChildren(emptyEl);
      return;
    }

    const fragment = document.createDocumentFragment();
    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "history-item";

      let badgeClass = "status-confident";
      if (item.status === "uncertain") badgeClass = "status-uncertain";
      if (item.status === "not_recognised") badgeClass = "status-not_recognised";

      const confPct = Math.round(item.confidence * 100);
      const dt = item.timestamp ? new Date(item.timestamp).toLocaleString() : "";

      const topRow = document.createElement("div");
      topRow.className = "history-item-top";

      const titleStrong = document.createElement("strong");
      titleStrong.textContent = formatDiagnosisLabel(item.crop, item.condition, item.predicted_class);

      const badgeSpan = document.createElement("span");
      badgeSpan.className = `status-badge ${badgeClass}`;
      badgeSpan.style.fontSize = "0.7rem";
      badgeSpan.style.padding = "2px 6px";
      badgeSpan.textContent = `${item.status} (${confPct}%)`;

      topRow.appendChild(titleStrong);
      topRow.appendChild(badgeSpan);

      const dateDiv = document.createElement("div");
      dateDiv.className = "history-item-date";
      dateDiv.textContent = `${dt} • Model: ${item.model_name || "unknown"}`;

      card.appendChild(topRow);
      card.appendChild(dateDiv);
      fragment.appendChild(card);
    });
    container.replaceChildren(fragment);
  } catch (err) {
    const errEl = document.createElement("div");
    errEl.className = "empty-state text-danger";
    errEl.textContent = err.message || getTranslation("error_load_history", "Could not load history");
    container.replaceChildren(errEl);
  }
}

/**
 * Deletes all history from SQLite via DELETE /history.
 */
async function handleClearHistory() {
  const confirmMsg = getTranslation(
    "confirm_clear_history",
    "Are you sure you want to clear all diagnostic history?"
  );
  if (!confirm(confirmMsg)) return;

  try {
    const res = await fetch("/history", { method: "DELETE" });
    if (res.ok) {
      await loadHistory();
    }
  } catch (err) {
    const errPrefix = getTranslation("error_clear_history", "Failed to clear history");
    alert(`${errPrefix}: ${err.message}`);
  }
}
