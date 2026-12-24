import type { Diagnosis, HistoryItem } from "./agriscan-api";

const leaf = (heat: boolean) => {
  const blobs = heat
    ? `<defs><radialGradient id="h"><stop offset="0" stop-color="#ff2a00" stop-opacity=".9"/><stop offset=".35" stop-color="#ffd000" stop-opacity=".7"/><stop offset=".7" stop-color="#00c8ff" stop-opacity=".35"/><stop offset="1" stop-color="#0030ff" stop-opacity="0"/></radialGradient></defs><rect width="400" height="400" fill="#001a66" opacity=".45"/><circle cx="235" cy="170" r="110" fill="url(#h)"/><circle cx="150" cy="260" r="70" fill="url(#h)"/>`
    : "";
  return `data:image/svg+xml;utf8,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400"><rect width="400" height="400" fill="#dfe8d8"/><path d="M200 30C90 90 60 230 120 330c40 40 120 40 160 0 60-100 30-240-80-300z" fill="#3f8a3a"/><path d="M200 40v320M200 120l-50 40M200 180l60-45M200 240l-60 40M200 290l55-35" stroke="#2a5f27" stroke-width="5" fill="none"/><g fill="#7a5a1e"><circle cx="240" cy="160" r="14"/><circle cx="215" cy="195" r="10"/><circle cx="260" cy="205" r="8"/><circle cx="150" cy="260" r="11"/></g><g fill="none" stroke="#c9b030" stroke-width="4"><circle cx="240" cy="160" r="20"/><circle cx="150" cy="260" r="16"/></g>${blobs}</svg>`)}`;
};

export const DEMO_ORIGINAL = leaf(false);

export const DEMO_RESULTS: Diagnosis[] = [
  {
    crop: "Tomato",
    disease: "Early Blight",
    confidence: 0.93,
    tier: "confident",
    status: "confident",
    oodScore: -0.34,
    oodMethod: "neg_entropy",
    oodThreshold: -2.179649,
    gradcamAvailable: true,
    latencyMs: 142,
    severity: {
      tier: "moderate",
      affectedAreaPct: 24.5,
      method: "hsv_gradcam_proxy",
      note: "Heuristic color/Grad-CAM lesion proxy — verify spread on site.",
    },
    weather: {
      available: true,
      spraySafe: true,
      sprayAdvice: "Next-24h forecast looks favorable for spraying (max rain prob 15%, max wind 9.2 km/h).",
      fungalRiskAlert: true,
      maxPrecipProb24h: 15,
      maxWindKmh24h: 9.2,
      maxHumidity48h: 84,
      blightConducive48h: true,
      blightRiskHours48h: 6,
      minTempC48h: 18,
      maxTempC48h: 27,
      source: "open-meteo",
      note: null,
    },
    top3: [
      { label: "Tomato · Early Blight", confidence: 0.93, crop: "Tomato", condition: "Early Blight" },
      { label: "Tomato · Septoria Leaf Spot", confidence: 0.05, crop: "Tomato", condition: "Septoria Leaf Spot" },
      { label: "Tomato · Target Spot", confidence: 0.02, crop: "Tomato", condition: "Target Spot" },
    ],
    gradcam: leaf(true),
    triage: [],
    treatment: [
      "Remove and bag infected lower leaves; do not compost them.",
      "Avoid overhead irrigation — water at the base in the morning.",
      "Mulch around plants to stop soil splash onto foliage.",
      "Copper hydroxide or Bacillus subtilis biofungicide protectant spray.",
      "chlorothalonil",
      "mancozeb",
    ],
    advisory: {
      mode: "ipm_full",
      summary:
        "Tomato Early Blight (moderate proxy severity): combine field sanitation, biologicals, and targeted extension-approved active ingredients if threshold is met.",
      symptomsToVerify: [
        "Dark brown lesions with concentric target-like rings on older lower leaves.",
        "Yellow chlorotic halo surrounding expanding leaf spots.",
      ],
      triageSteps: [],
      culturalControls: [
        "Remove and bag infected lower leaves; do not compost them.",
        "Avoid overhead irrigation — water at the base in the morning.",
        "Mulch around plants to stop soil splash onto foliage.",
        "Isolate tools: disinfect pruners between plants.",
      ],
      organicBiological: [
        "Copper hydroxide or Bacillus subtilis biofungicide protectant spray.",
      ],
      chemicalActiveIngredients: ["chlorothalonil", "mancozeb", "azoxystrobin"],
      prevention: [
        "Rotate crops away from Solanaceae for 2–3 seasons.",
        "Space plants to improve canopy airflow.",
      ],
      safetyNote:
        "Active ingredients are listed for preliminary IPM guidance only. Always verify the diagnosis in the field and follow local agricultural extension label rates and pre-harvest intervals (PHI).",
    },
    caution:
      "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist.",
  },
  {
    crop: "Potato",
    disease: "Late Blight",
    confidence: 0.61,
    tier: "uncertain",
    status: "uncertain",
    oodScore: -1.48,
    oodMethod: "neg_entropy",
    oodThreshold: -2.179649,
    gradcamAvailable: true,
    latencyMs: 168,
    top3: [
      { label: "Potato · Late Blight", confidence: 0.61, crop: "Potato", condition: "Late Blight" },
      { label: "Potato · Early Blight", confidence: 0.29, crop: "Potato", condition: "Early Blight" },
      { label: "Potato · Healthy", confidence: 0.1, crop: "Potato", condition: "Healthy" },
    ],
    gradcam: leaf(true),
    triage: [
      "Re-take the photo in daylight with a single leaf filling the frame.",
      "Check the leaf underside for white, fuzzy growth.",
      "Flag the plant and monitor neighbours for 48 hours.",
    ],
    treatment: [],
    advisory: {
      mode: "uncertain_triage",
      summary:
        "Uncertain match for Potato (Late Blight). Do not spray chemicals until symptoms are verified in person.",
      symptomsToVerify: [
        "Water-soaked dark green to brown blotches along leaf margins.",
        "White velvety sporulation on leaf undersides in humid weather.",
      ],
      triageSteps: [
        "Re-take the photo in daylight with a single leaf filling the frame.",
        "Check the leaf underside for white, fuzzy growth.",
        "Flag the plant and monitor neighbours for 48 hours.",
      ],
      culturalControls: [],
      organicBiological: [],
      chemicalActiveIngredients: [],
      prevention: [],
      safetyNote:
        "Active ingredients are listed for preliminary IPM guidance only. Always verify the diagnosis in the field and follow local agricultural extension label rates and pre-harvest intervals (PHI).",
    },
    caution:
      "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist.",
  },
  {
    crop: "Unknown",
    disease: "Not recognised",
    confidence: 0.22,
    tier: "not_recognised",
    status: "not_recognised",
    oodScore: -2.84,
    oodMethod: "neg_entropy",
    oodThreshold: -2.179649,
    gradcamAvailable: true,
    latencyMs: 131,
    top3: [
      { label: "Grape · Black Rot", confidence: 0.22, crop: "Grape", condition: "Black Rot" },
      { label: "Apple · Scab", confidence: 0.19, crop: "Apple", condition: "Scab" },
      { label: "Corn · Common Rust", confidence: 0.14, crop: "Corn", condition: "Common Rust" },
    ],
    gradcam: leaf(true),
    triage: [
      "This image is outside what the model was trained on.",
      "Make sure the photo shows a single crop leaf, in focus.",
      "Consult your local agricultural extension officer.",
    ],
    treatment: [],
    advisory: {
      mode: "uncertain_triage",
      summary:
        "Condition not recognised with sufficient confidence. Follow safe field triage before treating.",
      symptomsToVerify: [],
      triageSteps: [
        "This image is outside what the model was trained on.",
        "Make sure the photo shows a single crop leaf, in focus.",
        "Consult your local agricultural extension officer.",
      ],
      culturalControls: [],
      organicBiological: [],
      chemicalActiveIngredients: [],
      prevention: [],
      safetyNote:
        "Active ingredients are listed for preliminary IPM guidance only. Always verify the diagnosis in the field and follow local agricultural extension label rates and pre-harvest intervals (PHI).",
    },
    caution:
      "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist.",
  },
];

export const DEMO_HISTORY: HistoryItem[] = [
  { id: "d1", timestamp: "2026-12-04T09:12:00Z", crop: "Tomato", disease: "Early Blight", confidence: 0.93, tier: "confident", plotId: "north-plot-1", severityTier: "moderate", affectedAreaPct: 24.5 },
  { id: "d2", timestamp: "2026-12-03T16:40:00Z", crop: "Potato", disease: "Late Blight", confidence: 0.61, tier: "uncertain", plotId: "north-plot-1", severityTier: "mild", affectedAreaPct: 11.2 },
  { id: "d3", timestamp: "2026-12-02T11:05:00Z", crop: "Unknown", disease: "Not recognised", confidence: 0.22, tier: "not_recognised", plotId: "south-plot-2", severityTier: "unknown", affectedAreaPct: null },
];
