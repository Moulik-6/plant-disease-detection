export type Tier = "confident" | "uncertain" | "not_recognised";

export const CROPS = [
  "Apple",
  "Banana",
  "Bean",
  "Blueberry",
  "Cabbage",
  "Cauliflower",
  "Cherry (including sour)",
  "Corn (maize)",
  "Cotton",
  "Cucumber",
  "Garlic",
  "Ginger",
  "Grape",
  "Lettuce",
  "Mango",
  "Orange",
  "Peach",
  "Pepper, bell",
  "Potato",
  "Raspberry",
  "Rice",
  "Soybean",
  "Squash",
  "Strawberry",
  "Sugarcane",
  "Tomato",
  "Wheat",
] as const;

export interface CropCandidate {
  crop: string;
  probability: number; // 0..1
}

export interface Differential {
  label: string;
  confidence: number; // 0..1
  crop?: string;
  condition?: string;
  className?: string;
  healthy?: boolean;
}

export interface SeverityInfo {
  experimental?: {mask: string; area: number; baseline: number} | undefined;
  tier: string;
  affectedAreaPct: number | null;
  method: string;
  note: string;
}

export interface WeatherInfo {
  available: boolean;
  spraySafe: boolean | null;
  sprayAdvice: string;
  fungalRiskAlert: boolean;
  maxPrecipProb24h: number | null;
  maxWindKmh24h: number | null;
  maxHumidity48h: number | null;
  blightConducive48h: boolean;
  blightRiskHours48h: number;
  minTempC48h: number | null;
  maxTempC48h: number | null;
  source: string;
  note: string | null;
}

export interface Advisory {
  mode: string;
  summary: string;
  symptomsToVerify: string[];
  triageSteps: string[];
  culturalControls: string[];
  organicBiological: string[];
  chemicalActiveIngredients: string[];
  prevention: string[];
  safetyNote: string;
}

export interface Diagnosis {
  votes?: { model:string; crop:string; condition:string; agrees:boolean }[];
  requestId?: string | null;
  predictedClass?: string;
  crop: string;
  disease: string;
  confidence: number; // 0..1
  tier: Tier;
  status: string;
  rejectionReason?: string;
  message?: string | null;
  retakeTip?: string | null;
  cropFilter?: string | null;
  needsCropConfirmation?: boolean;
  candidateCrops?: CropCandidate[];
  energyScore?: number | null;
  oodScore?: number | null;
  oodMethod?: string | null;
  oodThreshold?: number | null;
  gradcamAvailable?: boolean | null;
  gradcamNote?: string | null;
  latencyMs: number;
  inferenceLatencyMs?: number | null;
  top3: Differential[];
  gradcam: string | null; // image src
  severity?: SeverityInfo | null;
  weather?: WeatherInfo | null;
  triage: string[];
  treatment: string[];
  advisory: Advisory;
  caution: string;
}

export interface HistoryItem {
  id: string;
  timestamp: string;
  crop: string;
  disease: string;
  confidence: number;
  tier: Tier;
  plotId?: string | null;
  modelName?: string | null;
  severityTier?: string | null;
  affectedAreaPct?: number | null;
}

export interface HealthCalibration {
  temperature: number;
  threshold: number;
  confidentThreshold: number;
  uncertainThreshold: number;
  energyThreshold: number | null;
  oodMethod?: string | null;
  oodThreshold?: number | null;
  oodNegEntropyThreshold?: number | null;
  source: string | null;
}

export interface LoadedModelInfo {
  architecture: string;
  path: string;
}

export interface HealthResponse {
  status: string;
  mode: string;
  backend: string;
  device: string;
  modelsLoaded: number;
  modelNames: string[];
  weights: number[];
  loadedModels?: LoadedModelInfo[];
  calibration: HealthCalibration | null;
}

export interface ClassItem {
  className: string;
  crop: string;
  condition: string;
  healthy: boolean;
}

export interface PredictOptions {
  crop?: string | null;
  plotId?: string | null;
  lat?: number | null;
  lon?: number | null;
  lang?: string | null;
  gradcam?: boolean;
  signal?: AbortSignal;
}

export interface FeedbackPayload {
  requestId?: string | null;
  predictedClass: string;
  isCorrect: boolean;
  correctedLabel?: string | null;
  notes?: string | null;
  plotId?: string | null;
}

export interface FeedbackResponse {
  id: number;
  status: string;
  requestId?: string | null;
  predictedClass: string;
  correctedLabel?: string | null;
  isCorrect: boolean;
  notes?: string | null;
  plotId?: string | null;
  createdAt: string;
  queuedJsonl: boolean;
}

const RAW_API_BASE = import.meta.env["VITE_API_BASE_URL"] as string | undefined;

export const API_BASE_URL: string = (
  RAW_API_BASE !== undefined ? RAW_API_BASE : "http://localhost:8000"
)
  .trim()
  .replace(/\/$/, "");

export class HttpStatusError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "HttpStatusError";
  }
}

export function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const name = (err as { name?: unknown }).name;
  return name === "AbortError" || name === "TimeoutError";
}

export function isOfflineOrNetworkError(err: unknown): boolean {
  if (typeof navigator !== "undefined" && navigator.onLine === false) return true;
  if (!err || err instanceof HttpStatusError || isAbortError(err)) return false;
  if (err instanceof TypeError) return true;
  if (err instanceof Error) {
    return /failed to fetch|networkerror|load failed|timed out|offline|network/i.test(err.message);
  }
  return false;
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
  externalSignal?: AbortSignal,
): Promise<Response> {
  const controller = new AbortController();
  let timedOut = false;
  const onExternalAbort = () => controller.abort(externalSignal?.reason);

  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort(externalSignal.reason);
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new DOMException(`Request timed out after ${timeoutMs}ms`, "TimeoutError"));
  }, timeoutMs);

  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (timedOut) {
      throw new Error("Request timed out — check that the AgriScan backend is responsive.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener("abort", onExternalAbort);
  }
}

type Raw = Record<string, unknown>;

const num = (v: unknown, d = 0): number => {
  const n = typeof v === "string" ? parseFloat(v) : typeof v === "number" ? v : NaN;
  return Number.isFinite(n) ? n : d;
};
const optNum = (v: unknown): number | null => {
  if (v === null || v === undefined || v === "") return null;
  const n = typeof v === "string" ? parseFloat(v) : typeof v === "number" ? v : NaN;
  return Number.isFinite(n) ? n : null;
};
const str = (v: unknown, d = ""): string => (typeof v === "string" ? v : v == null ? d : String(v));
const pct = (v: unknown): number => {
  const n = num(v);
  return n > 1 ? n / 100 : n;
};
const STRAY_STEP_RE = /^\s*(?:\d+[.):]?|[-*•]+)\s*$/;
const LEADING_STEP_MARKER_RE = /^\s*(?:\d+[.):]\s+|[-*•]\s+)/;
const OBJECT_TEXT_KEYS = [
  "text",
  "description",
  "message",
  "detail",
  "instruction",
  "advice",
  "action",
  "label",
  "title",
  "content",
  "step",
] as const;

function cleanStepText(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed || STRAY_STEP_RE.test(trimmed)) return "";
  const stripped = trimmed.replace(LEADING_STEP_MARKER_RE, "").trim();
  if (!stripped || STRAY_STEP_RE.test(stripped)) return "";
  return stripped;
}

function extractEntryText(entry: unknown): string {
  if (typeof entry === "string") return cleanStepText(entry);
  if (entry && typeof entry === "object" && !Array.isArray(entry)) {
    const obj = entry as Raw;
    for (const key of OBJECT_TEXT_KEYS) {
      if (typeof obj[key] === "string") {
        const cleaned = cleanStepText(obj[key]);
        if (cleaned) return cleaned;
      }
    }
  }
  return "";
}

export function sanitizeSteps(items: readonly string[]): string[] {
  return items.map(cleanStepText).filter(Boolean);
}

const strList = (v: unknown): string[] => {
  if (Array.isArray(v)) {
    return v.map(extractEntryText).filter(Boolean);
  }
  if (typeof v === "string") {
    return v.split(/\r?\n/).map(cleanStepText).filter(Boolean);
  }
  return [];
};

const firstNonEmptyList = (...candidates: unknown[]): string[] => {
  for (const candidate of candidates) {
    const items = strList(candidate);
    if (items.length > 0) return items;
  }
  return [];
};

export function normalizeTier(v: unknown, confidence: number): Tier {
  const s = str(v).toLowerCase();
  if (s.includes("not") || s.includes("poor") || s.includes("ood") || s.includes("unknown")) return "not_recognised";
  if (s.includes("uncertain") || s.includes("low")) return "uncertain";
  if (s.includes("confident") || s.includes("high")) return "confident";
  if (confidence >= 0.8) return "confident";
  if (confidence >= 0.5) return "uncertain";
  return "not_recognised";
}

function splitLabel(label: string): { crop: string; disease: string } {
  const parts = label.split(/___|__/);
  if (parts.length >= 2) return { crop: parts[0]!.replace(/_/g, " ").trim(), disease: parts.slice(1).join(" ").replace(/_/g, " ").trim() };
  return { crop: "", disease: label.replace(/_/g, " ").trim() };
}

function normalizeTop3Item(t: unknown): Differential {
  if (Array.isArray(t)) {
    const rawLabel = str(t[0]);
    const split = splitLabel(rawLabel);
    const label = split.crop ? `${split.crop} · ${split.disease}` : split.disease;
    return {
      label: label || "Unknown",
      confidence: pct(t[1]),
      ...(split.crop ? { crop: split.crop } : {}),
      ...(split.disease ? { condition: split.disease } : {}),
    };
  }

  const item = (t && typeof t === "object" ? t : {}) as Raw;
  const className = str(item["class_name"] ?? item["class"] ?? "").trim();
  const explicitCrop = str(item["crop"]).trim();
  const explicitCondition = str(item["condition"] ?? item["disease"]).trim();
  const rawLabel = str(item["label"]).trim();

  let crop = explicitCrop;
  let condition = explicitCondition;
  let label = "";

  if (crop && condition) {
    label = `${crop} · ${condition}`;
  } else if (condition) {
    label = condition;
  } else if (rawLabel) {
    const split = splitLabel(rawLabel);
    crop = crop || split.crop;
    condition = condition || split.disease;
    label = split.crop ? `${split.crop} · ${split.disease}` : rawLabel.replace(/_+/g, " ").trim();
  } else if (className) {
    const split = splitLabel(className);
    crop = crop || split.crop;
    condition = condition || split.disease;
    label = split.crop ? `${split.crop} · ${split.disease}` : split.disease;
  }

  const healthy = typeof item["healthy"] === "boolean" ? item["healthy"] : undefined;

  return {
    label: label || "Unknown",
    confidence: pct(item["confidence"] ?? item["probability"] ?? item["score"]),
    ...(crop ? { crop } : {}),
    ...(condition ? { condition } : {}),
    ...(className ? { className } : {}),
    ...(healthy !== undefined ? { healthy } : {}),
  };
}

function imgSrc(v: unknown): string | null {
  const s = str(v);
  if (!s) return null;
  if (s.startsWith("data:") || s.startsWith("http") || s.startsWith("blob:")) return s;
  if (s.startsWith("/")) return API_BASE_URL + s;
  return `data:image/png;base64,${s}`;
}

function normalizeSeverity(raw: unknown): SeverityInfo | null {
  if (!raw || typeof raw !== "object") return null;
  const s = raw as Raw;
  const exp = s["experimental"] as Raw | undefined;
  const tier = str(s["tier"]).trim();
  if (!tier) return null;
  return {
    tier,
    experimental: exp && typeof exp["mask"] === "string" && exp["mask"].startsWith("data:image/png;base64,")
      && typeof exp["area"] === "number" && typeof exp["baseline"] === "number"
      ? {mask:exp["mask"], area:exp["area"], baseline:exp["baseline"]} : undefined,
    affectedAreaPct: optNum(s["affected_area_pct"]),
    method: str(s["method"], "hsv_foliage_proxy"),
    note: str(s["note"]),
  };
}

function normalizeWeather(raw: unknown): WeatherInfo | null {
  if (!raw || typeof raw !== "object") return null;
  const w = raw as Raw;
  return {
    available: Boolean(w["available"]),
    spraySafe: typeof w["spray_safe"] === "boolean" ? w["spray_safe"] : null,
    sprayAdvice: str(w["spray_advice"]),
    fungalRiskAlert: Boolean(w["fungal_risk_alert"]),
    maxPrecipProb24h: optNum(w["max_precip_prob_24h"]),
    maxWindKmh24h: optNum(w["max_wind_kmh_24h"]),
    maxHumidity48h: optNum(w["max_humidity_48h"]),
    blightConducive48h: Boolean(w["blight_conducive_48h"]),
    blightRiskHours48h: Math.round(num(w["blight_risk_hours_48h"], 0)),
    minTempC48h: optNum(w["min_temp_c_48h"]),
    maxTempC48h: optNum(w["max_temp_c_48h"]),
    source: str(w["source"], "open-meteo"),
    note: typeof w["note"] === "string" && w["note"].trim() ? w["note"].trim() : null,
  };
}

export function getDisplayLatencyMs(d: Pick<Diagnosis, "inferenceLatencyMs" | "latencyMs">): number {
  const inf = d.inferenceLatencyMs;
  if (typeof inf === "number" && Number.isFinite(inf) && inf > 0) {
    return Math.round(inf);
  }
  return Math.max(0, Math.round(d.latencyMs));
}

export function normalizeDiagnosis(r: Raw): Diagnosis {
  const confidence = pct(r["confidence"] ?? r["score"] ?? r["probability"]);
  const label = str(r["predicted_class"] ?? r["prediction"] ?? r["disease"] ?? r["label"], "Unknown");
  const split = splitLabel(label);
  const rawTop = (r["top3"] ?? r["top_3"] ?? r["top_k"] ?? r["top_predictions"] ?? r["differentials"]) as unknown;
  const top3: Differential[] = Array.isArray(rawTop) ? rawTop.slice(0, 3).map(normalizeTop3Item) : [];

  const rawAdv = r["advisory"] ?? r["ipm"] ?? r["recommendation"];
  const adv = (rawAdv && typeof rawAdv === "object" ? rawAdv : {}) as Raw;

  const triageSteps = firstNonEmptyList(
    adv["triage_steps"],
    adv["triage"],
    adv["steps"],
    r["triage_steps"],
    r["triage"],
    r["retake_tip"] ? [r["retake_tip"]] : [],
  );
  const symptomsToVerify = strList(adv["symptoms_to_verify"]);
  const culturalControls = strList(adv["cultural_controls"]);
  const organicBiological = strList(adv["organic_biological"]);
  const chemicalActiveIngredients = strList(adv["chemical_active_ingredients"]);
  const prevention = strList(adv["prevention"]);
  const legacyTreatment = strList(adv["treatment"] ?? adv["treatments"] ?? r["treatment"]);
  const treatment =
    culturalControls.length || organicBiological.length || chemicalActiveIngredients.length
      ? [...culturalControls, ...organicBiological, ...chemicalActiveIngredients]
      : legacyTreatment;

  const status = str(r["status"] ?? r["tier"] ?? r["confidence_tier"]);
  const rejectionReason = str(r["rejection_reason"]).trim();
  const message = typeof r["message"] === "string" && r["message"].trim() ? r["message"].trim() : null;
  const retakeTip = typeof r["retake_tip"] === "string" && r["retake_tip"].trim() ? r["retake_tip"].trim() : null;
  const caution = str(r["caution"]).trim();
  const safetyNote = str(adv["safety_note"]).trim();
  const summary = str(adv["summary"] ?? r["message"]).trim();
  const mode = str(adv["advisory_mode"] ?? adv["mode"]).trim();

  const rawDisease = str(r["disease"] ?? r["condition"]).trim();
  const rawCrop = str(r["crop"]).trim();
  const rawCropFilter = typeof r["crop_filter"] === "string" && r["crop_filter"].trim() ? r["crop_filter"].trim() : null;
  const needsCropConfirmation = Boolean(r["needs_crop_confirmation"]);
  const rawCandidates = r["candidate_crops"];
  const candidateCrops: CropCandidate[] = Array.isArray(rawCandidates)
    ? rawCandidates
        .map((c) => {
          const obj = (c && typeof c === "object" ? c : {}) as Raw;
          const cName = str(obj["crop"]).trim();
          return cName ? { crop: cName, probability: pct(obj["probability"] ?? obj["confidence"]) } : null;
        })
        .filter((x): x is CropCandidate => x !== null)
    : [];

  const requestId = typeof r["request_id"] === "string" && r["request_id"].trim() ? r["request_id"].trim() : null;
  const predictedClass = typeof r["predicted_class"] === "string" && r["predicted_class"].trim() ? r["predicted_class"].trim() : undefined;
  const gradcamAvailable = typeof r["gradcam_available"] === "boolean" ? r["gradcam_available"] : null;
  const gradcamNote = typeof r["gradcam_note"] === "string" && r["gradcam_note"].trim() ? r["gradcam_note"].trim() : null;

  return {
    ...(requestId ? { requestId } : {}),
    ...(predictedClass ? { predictedClass } : {}),
    crop: rawCrop || split.crop || "Unknown crop",
    disease: rawDisease && rawCrop ? rawDisease : split.disease,
    confidence,
    tier: normalizeTier(r["tier"] ?? r["confidence_tier"] ?? r["status"], confidence),
    status,
    ...(rejectionReason ? { rejectionReason } : {}),
    ...(message !== null ? { message } : {}),
    ...(retakeTip !== null ? { retakeTip } : {}),
    cropFilter: rawCropFilter,
    needsCropConfirmation,
    candidateCrops,
    energyScore: optNum(r["energy_score"]),
    oodScore: optNum(r["ood_score"]),
    oodMethod: typeof r["ood_method"] === "string" && r["ood_method"].trim() ? r["ood_method"].trim() : null,
    oodThreshold: optNum(r["ood_threshold"]),
    gradcamAvailable,
    gradcamNote,
    latencyMs: Math.round(num(r["latency_ms"] ?? r["latency"] ?? r["inference_ms"] ?? r["inference_latency_ms"])),
    inferenceLatencyMs: optNum(r["inference_latency_ms"] ?? r["inference_ms"]),
    top3,
    gradcam: imgSrc(r["gradcam"] ?? r["gradcam_image"] ?? r["heatmap"] ?? r["gradcam_url"]),
    votes: Array.isArray(r["model_votes"]) ? r["model_votes"].filter(v => v && typeof v.model === "string" && typeof v.condition === "string" && typeof v.crop === "string" && typeof v.agrees === "boolean") : [],
    severity: normalizeSeverity(r["severity"]),
    weather: normalizeWeather(r["weather"]),
    triage: triageSteps,
    treatment,
    advisory: {
      mode,
      summary,
      symptomsToVerify,
      triageSteps,
      culturalControls,
      organicBiological,
      chemicalActiveIngredients,
      prevention,
      safetyNote,
    },
    caution,
  };
}

export async function checkHealth(signal?: AbortSignal): Promise<HealthResponse | null> {
  try {
    const res = await fetchWithTimeout(`${API_BASE_URL}/health`, {}, 4000, signal);
    if (!res.ok) return null;
    const raw = (await res.json()) as Raw;
    const rawCal = raw["calibration"] && typeof raw["calibration"] === "object" ? (raw["calibration"] as Raw) : null;
    const rawLoaded = Array.isArray(raw["loaded_models"]) ? (raw["loaded_models"] as Raw[]) : [];
    const loadedModels: LoadedModelInfo[] = rawLoaded
      .map((m) => ({
        architecture: str(m["architecture"]).trim(),
        path: str(m["path"]).trim(),
      }))
      .filter((m) => m.architecture.length > 0);
    return {
      status: str(raw["status"], "ok"),
      mode: str(raw["mode"], "ensemble"),
      backend: str(raw["backend"], "pytorch"),
      device: str(raw["device"], "cpu"),
      modelsLoaded: Math.round(num(raw["models_loaded"], 0)),
      modelNames: Array.isArray(raw["model_names"]) ? (raw["model_names"] as unknown[]).map((x) => str(x)).filter(Boolean) : [],
      weights: Array.isArray(raw["weights"]) ? (raw["weights"] as unknown[]).map((x) => num(x)) : [],
      ...(loadedModels.length > 0 ? { loadedModels } : {}),
      calibration: rawCal
        ? {
            temperature: num(rawCal["temperature"], 0.822),
            threshold: num(rawCal["threshold"], 0.7858),
            confidentThreshold: num(rawCal["confident_threshold"] ?? rawCal["threshold"], 0.7858),
            uncertainThreshold: num(rawCal["uncertain_threshold"], 0.4325),
            energyThreshold: optNum(rawCal["energy_threshold"]),
            oodMethod: typeof rawCal["ood_method"] === "string" ? rawCal["ood_method"] : null,
            oodThreshold: optNum(rawCal["ood_threshold"]),
            oodNegEntropyThreshold: optNum(rawCal["ood_neg_entropy_threshold"]),
            source: typeof rawCal["source"] === "string" ? rawCal["source"] : null,
          }
        : null,
    };
  } catch {
    return null;
  }
}

export async function predict(file: File, cropOrOpts?: string | null | PredictOptions): Promise<Diagnosis> {
  const opts: PredictOptions =
    typeof cropOrOpts === "string" || cropOrOpts == null ? { crop: cropOrOpts ?? null } : cropOrOpts;
  const fd = new FormData();
  fd.append("image", file);
  fd.append("gradcam", opts.gradcam === false ? "false" : "true");
  if (opts.crop && opts.crop.trim() && opts.crop.trim().toLowerCase() !== "auto") {
    fd.append("crop", opts.crop.trim());
  }
  if (opts.plotId && opts.plotId.trim()) {
    fd.append("plot_id", opts.plotId.trim());
  }
  if (opts.lat != null && Number.isFinite(opts.lat) && opts.lon != null && Number.isFinite(opts.lon)) {
    fd.append("lat", String(opts.lat));
    fd.append("lon", String(opts.lon));
  }
  if (opts.lang && opts.lang.trim()) {
    fd.append("lang", opts.lang.trim());
  }
  const res = await fetchWithTimeout(`${API_BASE_URL}/predict`, { method: "POST", body: fd }, 45000, opts.signal);
  if (!res.ok) throw new HttpStatusError(res.status, `Scan failed (${res.status})`);
  return normalizeDiagnosis((await res.json()) as Raw);
}

export async function getHistory(plotId?: string | null, signal?: AbortSignal): Promise<HistoryItem[]> {
  const qs = plotId && plotId.trim() ? `?plot_id=${encodeURIComponent(plotId.trim())}` : "";
  const res = await fetchWithTimeout(`${API_BASE_URL}/history${qs}`, {}, 10000, signal);
  if (!res.ok) throw new HttpStatusError(res.status, `History failed (${res.status})`);
  const data = (await res.json()) as unknown;
  const list = Array.isArray(data) ? data : ((data as Raw)["history"] ?? (data as Raw)["items"] ?? []) as unknown[];
  return (list as Raw[]).map((h, i) => {
    const d = normalizeDiagnosis(h);
    return {
      id: str(h["id"], String(i)),
      timestamp: str(h["timestamp"] ?? h["created_at"]),
      crop: d.crop,
      disease: d.disease,
      confidence: d.confidence,
      tier: d.tier,
      plotId: typeof h["plot_id"] === "string" && h["plot_id"].trim() ? h["plot_id"].trim() : null,
      modelName: typeof h["model_name"] === "string" && h["model_name"].trim() ? h["model_name"].trim() : null,
      severityTier: typeof h["severity_tier"] === "string" && h["severity_tier"].trim() ? h["severity_tier"].trim() : null,
      affectedAreaPct: optNum(h["affected_area_pct"]),
    };
  });
}

export async function clearHistory(signal?: AbortSignal): Promise<void> {
  const res = await fetchWithTimeout(`${API_BASE_URL}/history`, { method: "DELETE" }, 10000, signal);
  if (!res.ok) throw new Error(`Clear failed (${res.status})`);
}

export async function getClasses(signal?: AbortSignal): Promise<ClassItem[]> {
  const res = await fetchWithTimeout(`${API_BASE_URL}/classes`, {}, 10000, signal);
  if (!res.ok) throw new Error(`Classes failed (${res.status})`);
  const data = (await res.json()) as unknown;
  if (!Array.isArray(data)) return [];
  return (data as Raw[]).map((c) => ({
    className: str(c["class_name"]),
    crop: str(c["crop"]),
    condition: str(c["condition"]),
    healthy: Boolean(c["healthy"]),
  }));
}

export async function submitFeedback(payload: FeedbackPayload, signal?: AbortSignal): Promise<FeedbackResponse> {
  const res = await fetchWithTimeout(
    `${API_BASE_URL}/feedback`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        request_id: payload.requestId ?? null,
        predicted_class: payload.predictedClass,
        is_correct: payload.isCorrect,
        corrected_label: payload.correctedLabel ?? null,
        notes: payload.notes ?? null,
        plot_id: payload.plotId ?? null,
      }),
    },
    10000,
    signal,
  );
  if (!res.ok) throw new Error(`Feedback failed (${res.status})`);
  const r = (await res.json()) as Raw;
  return {
    id: Math.round(num(r["id"], 0)),
    status: str(r["status"], "recorded"),
    requestId: typeof r["request_id"] === "string" ? r["request_id"] : null,
    predictedClass: str(r["predicted_class"]),
    correctedLabel: typeof r["corrected_label"] === "string" ? r["corrected_label"] : null,
    isCorrect: Boolean(r["is_correct"]),
    notes: typeof r["notes"] === "string" ? r["notes"] : null,
    plotId: typeof r["plot_id"] === "string" ? r["plot_id"] : null,
    createdAt: str(r["created_at"]),
    queuedJsonl: Boolean(r["queued_jsonl"]),
  };
}
