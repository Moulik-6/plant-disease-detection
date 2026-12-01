/**
 * AgriScan Client Application
 * Mobile-first responsive frontend logic, decision-support views, and localization engine.
 */

let currentLang = "en";
let stringsData = {};
let selectedFile = null;
let currentPrediction = null;
let lastSubmittedPlotId = null;
let classesCache = null;
let feedbackSubmitted = false;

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
 * Updates DOM text contents and placeholders based on current language.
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

  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.getAttribute("data-i18n-placeholder");
    if (langTable[key]) {
      el.placeholder = langTable[key];
    }
  });

  if (classesCache) {
    populateCorrectedSelect(classesCache);
  }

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
  const btnFilterHistory = document.getElementById("btn-filter-history");
  const historyPlotInput = document.getElementById("history-plot-filter");
  const gradcamToggle = document.getElementById("gradcam-toggle");
  const btnFeedbackCorrect = document.getElementById("btn-feedback-correct");
  const btnFeedbackIncorrect = document.getElementById("btn-feedback-incorrect");
  const btnFeedbackSubmit = document.getElementById("btn-feedback-submit");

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
  if (btnFilterHistory) {
    btnFilterHistory.addEventListener("click", loadHistory);
  }
  if (historyPlotInput) {
    historyPlotInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        loadHistory();
      }
    });
  }

  gradcamToggle.addEventListener("change", (e) => {
    const viewers = document.getElementById("gradcam-viewers");
    viewers.style.display = e.target.checked ? "grid" : "none";
  });

  if (btnFeedbackCorrect) {
    btnFeedbackCorrect.addEventListener("click", () => submitFeedback(true));
  }
  if (btnFeedbackIncorrect) {
    btnFeedbackIncorrect.addEventListener("click", handleIncorrectFeedbackClick);
  }
  if (btnFeedbackSubmit) {
    btnFeedbackSubmit.addEventListener("click", () => submitFeedback(false));
  }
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
  feedbackSubmitted = false;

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
 * Requests browser geolocation only when opted in; resolves null if denied/unavailable.
 */
function getOptionalCoordinates() {
  if (!navigator.geolocation) {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        resolve({
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
        });
      },
      () => resolve(null),
      { enableHighAccuracy: false, timeout: 4000, maximumAge: 300000 }
    );
  });
}

/**
 * Executes API diagnosis request.
 */
async function handleClassification() {
  if (!selectedFile) return;

  const btnClassify = document.getElementById("btn-classify");
  const btnText = document.getElementById("classify-btn-text");
  const gradcamRequestToggle = document.getElementById("gradcam-request-toggle");
  const weatherRequestToggle = document.getElementById("weather-request-toggle");
  const plotIdInput = document.getElementById("plot-id-input");

  const originalText = getTranslation("classify_button", "Analyze Crop Health");
  const analyzingText = getTranslation("analyzing", "Analyzing leaf symptoms...");
  const includeGradcam = gradcamRequestToggle ? Boolean(gradcamRequestToggle.checked) : false;
  const includeWeather = weatherRequestToggle ? Boolean(weatherRequestToggle.checked) : false;
  const plotIdVal = plotIdInput ? plotIdInput.value.trim() : "";

  btnClassify.disabled = true;
  const spinner = document.createElement("span");
  spinner.className = "spinner";
  btnText.replaceChildren(spinner, document.createTextNode(` ${analyzingText}`));

  const formData = new FormData();
  formData.append("image", selectedFile);
  formData.append("gradcam", includeGradcam ? "true" : "false");
  if (plotIdVal) {
    formData.append("plot_id", plotIdVal);
  }

  try {
    if (includeWeather) {
      const coords = await getOptionalCoordinates();
      if (coords) {
        formData.append("lat", String(coords.lat));
        formData.append("lon", String(coords.lon));
      }
    }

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
    lastSubmittedPlotId = plotIdVal || null;
    resetFeedbackWidget();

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
 * Renders severity badge and proxy note.
 */
function renderSeverity(severity) {
  const box = document.getElementById("severity-box");
  const badge = document.getElementById("severity-badge");
  const noteEl = document.getElementById("severity-note");
  if (!box || !badge || !noteEl) return;

  if (!severity || !severity.tier || severity.tier === "unknown") {
    box.style.display = "none";
    return;
  }

  const tierKey = `severity_${severity.tier}`;
  const tierLabel = getTranslation(tierKey, severity.tier);
  const pctSuffix =
    typeof severity.affected_area_pct === "number"
      ? ` (${severity.affected_area_pct}%)`
      : "";

  badge.className = `severity-badge severity-${severity.tier}`;
  badge.textContent = `${tierLabel}${pctSuffix}`;
  noteEl.textContent = severity.note || "";
  box.style.display = "block";
}

/**
 * Renders Open-Meteo spray-window banner when weather.available === true.
 */
function renderWeather(weather) {
  const banner = document.getElementById("weather-banner");
  const badge = document.getElementById("weather-badge");
  const adviceEl = document.getElementById("weather-advice");
  const chipsEl = document.getElementById("weather-chips");
  if (!banner || !badge || !adviceEl || !chipsEl) return;

  if (!weather || weather.available !== true) {
    banner.style.display = "none";
    chipsEl.replaceChildren();
    return;
  }

  const isSafe = weather.spray_safe === true;
  badge.className = `weather-badge ${isSafe ? "weather-safe" : "weather-hold"}`;
  badge.textContent = isSafe
    ? getTranslation("weather_safe", "Spray Window Safe")
    : getTranslation("weather_hold", "Hold Spraying");

  adviceEl.textContent = weather.spray_advice || "";
  chipsEl.replaceChildren();

  if (typeof weather.max_precip_prob_24h === "number") {
    const rainChip = document.createElement("span");
    rainChip.className = "weather-chip";
    rainChip.textContent = `Rain 24h: ${weather.max_precip_prob_24h}%`;
    chipsEl.appendChild(rainChip);
  }
  if (typeof weather.max_wind_kmh_24h === "number") {
    const windChip = document.createElement("span");
    windChip.className = "weather-chip";
    windChip.textContent = `Wind 24h: ${weather.max_wind_kmh_24h} km/h`;
    chipsEl.appendChild(windChip);
  }
  if (typeof weather.max_humidity_48h === "number") {
    const humChip = document.createElement("span");
    humChip.className = "weather-chip";
    humChip.textContent = `Humidity 48h: ${weather.max_humidity_48h}%`;
    chipsEl.appendChild(humChip);
  }
  if (weather.fungal_risk_alert) {
    const alertChip = document.createElement("span");
    alertChip.className = "weather-chip weather-chip-alert";
    alertChip.textContent = `⚠️ ${getTranslation("weather_fungal_alert", "High Humidity Fungal Risk")}`;
    chipsEl.appendChild(alertChip);
  }

  banner.style.display = "block";
}

/**
 * Helper to create a titled advisory list block via safe DOM nodes.
 */
function createAdvisoryBlock(titleText, items) {
  if (!Array.isArray(items) || items.length === 0) return null;
  const block = document.createElement("div");
  block.className = "advisory-block";

  const title = document.createElement("div");
  title.className = "advisory-block-title";
  title.textContent = titleText;

  const ul = document.createElement("ul");
  ul.className = "advisory-list";
  items.forEach((entry) => {
    const li = document.createElement("li");
    li.textContent = entry;
    ul.appendChild(li);
  });

  block.appendChild(title);
  block.appendChild(ul);
  return block;
}

/**
 * Renders grounded IPM advisory sections or uncertain triage guidance.
 */
function renderAdvisory(advisory) {
  const section = document.getElementById("advisory-section");
  const summaryEl = document.getElementById("advisory-summary");
  const blocksEl = document.getElementById("advisory-blocks");
  const safetyEl = document.getElementById("advisory-safety-note");
  if (!section || !summaryEl || !blocksEl || !safetyEl) return;

  if (!advisory) {
    section.style.display = "none";
    blocksEl.replaceChildren();
    safetyEl.style.display = "none";
    return;
  }

  summaryEl.textContent = advisory.summary || "";
  blocksEl.replaceChildren();

  const sections = [
    [getTranslation("advisory_symptoms", "Field Symptoms to Verify"), advisory.symptoms_to_verify],
    [getTranslation("advisory_triage", "Safe Triage Steps"), advisory.triage_steps],
    [getTranslation("advisory_cultural", "Cultural Controls"), advisory.cultural_controls],
    [getTranslation("advisory_organic", "Organic & Biological Options"), advisory.organic_biological],
    [getTranslation("advisory_chemical", "Extension-Approved Active Ingredients"), advisory.chemical_active_ingredients],
    [getTranslation("advisory_prevention", "Prevention & Scouting"), advisory.prevention],
  ];

  sections.forEach(([title, items]) => {
    const node = createAdvisoryBlock(title, items);
    if (node) {
      blocksEl.appendChild(node);
    }
  });

  const hasChemical =
    Array.isArray(advisory.chemical_active_ingredients) &&
    advisory.chemical_active_ingredients.length > 0;
  if (hasChemical && advisory.safety_note) {
    safetyEl.textContent = advisory.safety_note;
    safetyEl.style.display = "block";
  } else {
    safetyEl.textContent = "";
    safetyEl.style.display = "none";
  }

  section.style.display = "block";
}

/**
 * Populates results card with prediction metrics, decision-support cards, and Grad-CAM preview.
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
  const retakeTipText = document.getElementById("retake-tip-text");
  const diffSection = document.querySelector(".differential-section");
  const diffContainer = document.getElementById("diff-list-container");
  const gradcamToggle = document.getElementById("gradcam-toggle");
  const gradcamOrig = document.getElementById("gradcam-orig-img");
  const gradcamOverlay = document.getElementById("gradcam-overlay-img");
  const gradcamViewers = document.getElementById("gradcam-viewers");
  const gradcamSection = document.querySelector(".gradcam-section");
  const feedbackSection = document.getElementById("feedback-section");

  const isPoorQuality = pred.status === "poor_quality";
  const isNotPlant = pred.status === "not_a_plant" || pred.is_plant === false;

  // Latency
  const latMs = pred.latency_ms ?? pred.inference_latency_ms ?? 0;
  latency.textContent = `${latMs} ms`;

  // Rejected pre-inference (poor_quality or not_a_plant)
  badge.className = "status-badge";
  if (isPoorQuality || isNotPlant) {
    if (isPoorQuality) {
      badge.classList.add("status-poor_quality");
      badge.textContent = getTranslation("status_poor_quality", "Photo Quality Too Low");
      primaryTitle.textContent = getTranslation(
        "poor_quality_title",
        "Retake Photo for Clearer Inspection"
      );
      if (captureTipBanner && captureTipText) {
        captureTipText.textContent =
          pred.message || "Uploaded photo quality is too low for reliable screening.";
        if (retakeTipText) {
          if (pred.retake_tip) {
            const label = getTranslation("retake_tip_label", "Retake Tip");
            retakeTipText.textContent = `${label}: ${pred.retake_tip}`;
            retakeTipText.style.display = "block";
          } else {
            retakeTipText.style.display = "none";
          }
        }
        captureTipBanner.style.display = "flex";
      }
    } else {
      badge.classList.add("status-not_a_plant");
      badge.textContent = getTranslation("status_not_a_plant", "Not a Plant Leaf");
      primaryTitle.textContent = getTranslation("not_a_plant_title", "Not a Plant Leaf Image");
      if (captureTipBanner && captureTipText) {
        captureTipText.textContent = getTranslation(
          "not_a_plant_message",
          pred.message || "Please upload a clear, well-lit photo of a single plant leaf."
        );
        if (retakeTipText) {
          retakeTipText.style.display = "none";
        }
        captureTipBanner.style.display = "flex";
      }
    }

    cropMeta.textContent = "";
    cropMeta.style.display = "none";
    confVal.textContent = "N/A";
    progFill.style.width = "0%";
    progFill.className = `progress-fill ${isPoorQuality ? "poor_quality" : "not_a_plant"}`;
    if (confidenceBox) {
      confidenceBox.style.display = "none";
    }

    renderSeverity(null);
    renderWeather(null);
    renderAdvisory(null);

    diffContainer.replaceChildren();
    if (diffSection) diffSection.style.display = "none";
    gradcamOverlay.removeAttribute("src");
    if (gradcamSection) gradcamSection.style.display = "none";
    if (gradcamViewers) gradcamViewers.style.display = "none";
    if (feedbackSection) feedbackSection.style.display = "none";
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

  // Low-confidence capture tip
  if (captureTipBanner && captureTipText) {
    if (retakeTipText) retakeTipText.style.display = "none";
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

  // Severity, Weather, Advisory
  renderSeverity(pred.severity);
  renderWeather(pred.weather);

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

  renderAdvisory(pred.advisory);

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

  // Feedback widget
  if (feedbackSection) {
    feedbackSection.style.display = "block";
  }
}

/**
 * Resets feedback UI controls before displaying a new prediction.
 */
function resetFeedbackWidget() {
  feedbackSubmitted = false;
  const corrBox = document.getElementById("feedback-correction-box");
  const statusMsg = document.getElementById("feedback-status-msg");
  const notesInput = document.getElementById("feedback-notes-input");
  const btnCorrect = document.getElementById("btn-feedback-correct");
  const btnIncorrect = document.getElementById("btn-feedback-incorrect");
  const btnSubmit = document.getElementById("btn-feedback-submit");

  if (corrBox) corrBox.style.display = "none";
  if (statusMsg) {
    statusMsg.style.display = "none";
    statusMsg.textContent = "";
  }
  if (notesInput) notesInput.value = "";
  if (btnCorrect) btnCorrect.disabled = false;
  if (btnIncorrect) btnIncorrect.disabled = false;
  if (btnSubmit) btnSubmit.disabled = false;
}

/**
 * Loads /classes once and populates the correction dropdown.
 */
async function handleIncorrectFeedbackClick() {
  if (feedbackSubmitted) return;
  const corrBox = document.getElementById("feedback-correction-box");
  if (corrBox) {
    corrBox.style.display = "flex";
  }
  if (!classesCache) {
    try {
      const res = await fetch("/classes");
      if (res.ok) {
        classesCache = await res.json();
      }
    } catch (e) {
      console.warn("Could not load /classes for feedback selector.", e);
    }
  }
  if (classesCache) {
    populateCorrectedSelect(classesCache);
  }
}

function populateCorrectedSelect(classesList) {
  const select = document.getElementById("feedback-corrected-select");
  if (!select || !Array.isArray(classesList)) return;

  const prevVal = select.value;
  select.replaceChildren();

  const defaultOpt = document.createElement("option");
  defaultOpt.value = "";
  defaultOpt.textContent = getTranslation(
    "feedback_select_label",
    "Select correct diagnosis (optional)"
  );
  select.appendChild(defaultOpt);

  classesList.forEach((cls) => {
    const opt = document.createElement("option");
    opt.value = cls.class_name;
    opt.textContent = formatDiagnosisLabel(cls.crop, cls.condition, cls.class_name);
    select.appendChild(opt);
  });

  if (prevVal) {
    select.value = prevVal;
  }
}

/**
 * Submits user verification or correction to POST /feedback.
 */
async function submitFeedback(isCorrect) {
  if (!currentPrediction || feedbackSubmitted) return;

  const btnCorrect = document.getElementById("btn-feedback-correct");
  const btnIncorrect = document.getElementById("btn-feedback-incorrect");
  const btnSubmit = document.getElementById("btn-feedback-submit");
  const selectEl = document.getElementById("feedback-corrected-select");
  const notesEl = document.getElementById("feedback-notes-input");
  const statusMsg = document.getElementById("feedback-status-msg");
  const corrBox = document.getElementById("feedback-correction-box");

  if (btnCorrect) btnCorrect.disabled = true;
  if (btnIncorrect) btnIncorrect.disabled = true;
  if (btnSubmit) btnSubmit.disabled = true;

  const body = {
    request_id: currentPrediction.request_id || null,
    predicted_class: currentPrediction.predicted_class,
    is_correct: Boolean(isCorrect),
    corrected_label: !isCorrect && selectEl && selectEl.value ? selectEl.value : null,
    notes: !isCorrect && notesEl && notesEl.value.trim() ? notesEl.value.trim() : null,
    plot_id: lastSubmittedPlotId,
  };

  try {
    const res = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      throw new Error(getTranslation("feedback_error", "Could not save feedback."));
    }
    feedbackSubmitted = true;
    if (corrBox) corrBox.style.display = "none";
    if (statusMsg) {
      statusMsg.textContent = getTranslation(
        "feedback_thanks",
        "Thank you! Your feedback has been queued for model improvement."
      );
      statusMsg.style.display = "block";
    }
  } catch (err) {
    if (btnCorrect) btnCorrect.disabled = false;
    if (btnIncorrect) btnIncorrect.disabled = false;
    if (btnSubmit) btnSubmit.disabled = false;
    if (statusMsg) {
      statusMsg.textContent = err.message || getTranslation("feedback_error", "Could not save feedback.");
      statusMsg.style.display = "block";
    }
  }
}

/**
 * Loads recent history scans from /history endpoint using safe DOM construction.
 */
async function loadHistory() {
  const container = document.getElementById("history-container");
  const plotInput = document.getElementById("history-plot-filter");
  const plotFilter = plotInput ? plotInput.value.trim() : "";

  const params = new URLSearchParams({ limit: "50" });
  if (plotFilter) {
    params.set("plot_id", plotFilter);
  }

  try {
    const res = await fetch(`/history?${params.toString()}`);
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
      const plotPart = item.plot_id ? ` • Plot: ${item.plot_id}` : "";
      dateDiv.textContent = `${dt} • Model: ${item.model_name || "unknown"}${plotPart}`;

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
