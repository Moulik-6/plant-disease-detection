export type Tier = "confident" | "uncertain" | "not_recognised";

export const CROPS = [
  "Apple",
  "Blueberry",
  "Cherry (including sour)",
  "Corn (maize)",
  "Grape",
  "Orange",
  "Peach",
  "Pepper, bell",
  "Potato",
  "Raspberry",
  "Soybean",
  "Squash",
  "Strawberry",
  "Tomato",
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
  crop: string;
  disease: string;
  confidence: number; // 0..1
  tier: Tier;
  status: string;
  rejectionReason?: string;
  cropFilter?: string | null;
  needsCropConfirmation?: boolean;
  candidateCrops?: CropCandidate[];
  latencyMs: number;
  top3: Differential[];
  gradcam: string | null; // image src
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
}

export const API_BASE_URL: string = (
  (import.meta.env["VITE_API_BASE_URL"] as string | undefined) ?? "http://localhost:8000"
).replace(/\/$/, "");

type Raw = Record<string, unknown>;

const num = (v: unknown, d = 0): number => {
  const n = typeof v === "string" ? parseFloat(v) : typeof v === "number" ? v : NaN;
  return Number.isFinite(n) ? n : d;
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

  return {
    crop: rawCrop || split.crop || "Unknown crop",
    disease: rawDisease && rawCrop ? rawDisease : split.disease,
    confidence,
    tier: normalizeTier(r["tier"] ?? r["confidence_tier"] ?? r["status"], confidence),
    status,
    ...(rejectionReason ? { rejectionReason } : {}),
    cropFilter: rawCropFilter,
    needsCropConfirmation,
    candidateCrops,
    latencyMs: Math.round(num(r["latency_ms"] ?? r["latency"] ?? r["inference_ms"] ?? r["inference_latency_ms"])),
    top3,
    gradcam: imgSrc(r["gradcam"] ?? r["gradcam_image"] ?? r["heatmap"] ?? r["gradcam_url"]),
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

export async function checkHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_BASE_URL}/health`, { signal: AbortSignal.timeout(4000) });
    return res.ok;
  } catch {
    return false;
  }
}

export async function predict(file: File, crop?: string | null): Promise<Diagnosis> {
  const fd = new FormData();
  fd.append("image", file);
  fd.append("gradcam", "true");
  if (crop && crop.trim() && crop.trim().toLowerCase() !== "auto") {
    fd.append("crop", crop.trim());
  }
  const res = await fetch(`${API_BASE_URL}/predict`, { method: "POST", body: fd });
  if (!res.ok) throw new Error(`Scan failed (${res.status})`);
  return normalizeDiagnosis((await res.json()) as Raw);
}

export async function getHistory(): Promise<HistoryItem[]> {
  const res = await fetch(`${API_BASE_URL}/history`);
  if (!res.ok) throw new Error(`History failed (${res.status})`);
  const data = (await res.json()) as unknown;
  const list = Array.isArray(data) ? data : ((data as Raw)["history"] ?? (data as Raw)["items"] ?? []) as unknown[];
  return (list as Raw[]).map((h, i) => {
    const d = normalizeDiagnosis(h);
    return { id: str(h["id"], String(i)), timestamp: str(h["timestamp"] ?? h["created_at"]), crop: d.crop, disease: d.disease, confidence: d.confidence, tier: d.tier };
  });
}

export async function clearHistory(): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/history`, { method: "DELETE" });
  if (!res.ok) throw new Error(`Clear failed (${res.status})`);
}
