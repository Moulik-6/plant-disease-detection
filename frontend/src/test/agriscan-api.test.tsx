import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AdvisoryCard } from "@/components/agriscan/AdvisoryCard";
import { FeedbackCard } from "@/components/FeedbackCard";
import { GradCamViewer } from "@/components/agriscan/GradCamViewer";
import { Header } from "@/components/agriscan/Header";
import { FieldHistoryView } from "@/components/agriscan/FieldHistoryView";
import { HistoryDrawer } from "@/components/agriscan/HistoryDrawer";
import { DecisionTraceRail, PipelineExplorerCard } from "@/components/agriscan/PipelineTraceCard";
import { KvkEscalationCard } from "@/components/agriscan/KvkEscalationCard";
import { ResultCard } from "@/components/agriscan/ResultCard";
import { RetakeCoachingCard } from "@/components/agriscan/RetakeCoachingCard";
import { UploadZone } from "@/components/agriscan/UploadZone";
import { Index } from "@/routes/index";
import {
  CROPS,
  checkHealth,
  getClasses,
  getHistory,
  normalizeDiagnosis,
  predict,
  submitFeedback,
} from "@/lib/agriscan-api";
import { dictionaries } from "@/lib/i18n";

describe("FastAPI /predict normalization and rendering", () => {
  it("maps top3 crop/condition labels and full IPM advisory fields from /predict", () => {
    const rawResponse = {
      request_id: "req-123",
      is_plant: true,
      predicted_class: "Tomato___Late_blight",
      crop: "Tomato",
      condition: "Late blight",
      healthy: false,
      confidence: 0.968,
      status: "confident",
      top3: [
        {
          class_name: "Tomato___Late_blight",
          crop: "Tomato",
          condition: "Late blight",
          healthy: false,
          confidence: 0.968,
          probability: 0.968,
        },
        {
          class_name: "Tomato___Early_blight",
          crop: "Tomato",
          condition: "Early blight",
          healthy: false,
          confidence: 0.001,
          probability: 0.001,
        },
        {
          class_name: "Tomato___Septoria_leaf_spot",
          crop: "Tomato",
          condition: "Septoria leaf spot",
          healthy: false,
          confidence: 0.001,
          probability: 0.001,
        },
      ],
      latency_ms: 312.4,
      inference_latency_ms: 280.1,
      model_names: ["resnet50", "efficientnet_v2_s", "vit_b_16"],
      caution: "Preliminary screening aid only.",
      gradcam_image: null,
      advisory: {
        class_name: "Tomato___Late_blight",
        crop: "Tomato",
        condition: "Late blight",
        healthy: false,
        advisory_mode: "ipm_full",
        summary: "Tomato Late blight (moderate proxy severity): combine sanitation and targeted IPM.",
        symptoms_to_verify: ["Dark water-soaked lesions with pale halos."],
        cultural_controls: ["Remove and bag heavily blighted foliage immediately."],
        organic_biological: ["Copper oxychloride protectant spray prior to rain."],
        chemical_active_ingredients: ["mancozeb", "metalaxyl-m"],
        prevention: ["Avoid overhead watering late in the day."],
        triage_steps: [],
        safety_note: "Follow local agricultural extension label rates and PHI.",
      },
    };

    const diagnosis = normalizeDiagnosis(rawResponse);

    expect(diagnosis.crop).toBe("Tomato");
    expect(diagnosis.disease).toBe("Late blight");
    expect(diagnosis.tier).toBe("confident");
    expect(diagnosis.top3).toHaveLength(3);
    expect(diagnosis.top3[0]?.label).toBe("Tomato · Late blight");
    expect(diagnosis.top3[1]?.label).toBe("Tomato · Early blight");
    expect(diagnosis.top3[2]?.label).toBe("Tomato · Septoria leaf spot");

    const t = dictionaries.en;
    render(
      <>
        <ResultCard t={t} d={diagnosis} />
        <AdvisoryCard t={t} d={diagnosis} />
      </>,
    );

    expect(screen.getByText("Tomato · Late blight")).toBeInTheDocument();
    expect(screen.getByText("96.8%")).toBeInTheDocument();
    expect(screen.getByText("Tomato · Early blight")).toBeInTheDocument();
    expect(screen.getByText("Tomato · Septoria leaf spot")).toBeInTheDocument();
    expect(screen.getAllByText("0.1%")).toHaveLength(2);

    expect(
      screen.getByText("Tomato Late blight (moderate proxy severity): combine sanitation and targeted IPM."),
    ).toBeInTheDocument();
    expect(screen.getByText("Dark water-soaked lesions with pale halos.")).toBeInTheDocument();
    expect(screen.getByText("Remove and bag heavily blighted foliage immediately.")).toBeInTheDocument();
    expect(screen.getByText("Copper oxychloride protectant spray prior to rain.")).toBeInTheDocument();
    expect(screen.getByText("mancozeb")).toBeInTheDocument();
    expect(screen.getByText("metalaxyl-m")).toBeInTheDocument();
    expect(screen.getByText("Avoid overhead watering late in the day.")).toBeInTheDocument();
    expect(screen.getByText(/Follow local agricultural extension label rates and PHI\./)).toBeInTheDocument();
  });

  it("renders low-confidence warning, summary, and safe triage steps for uncertain scans", () => {
    const diagnosis = normalizeDiagnosis({
      predicted_class: "Potato___Late_blight",
      crop: "Potato",
      condition: "Late blight",
      healthy: false,
      confidence: 0.55,
      status: "uncertain",
      top3: [{ class_name: "Potato___Late_blight", crop: "Potato", condition: "Late blight", confidence: 0.55 }],
      latency_ms: 150,
      caution: "Consult an agronomist.",
      advisory: {
        class_name: "Potato___Late_blight",
        crop: "Potato",
        condition: "Late blight",
        healthy: false,
        advisory_mode: "uncertain_triage",
        summary: "Uncertain match for Potato (Late blight). Do not spray chemicals until verified.",
        symptoms_to_verify: ["Check leaf undersides for white sporulation."],
        cultural_controls: [],
        organic_biological: [],
        chemical_active_ingredients: [],
        prevention: [],
        triage_steps: ["Retake a close-up, sharp photo in indirect daylight."],
        safety_note: "Always verify diagnosis in the field.",
      },
    });

    const t = dictionaries.en;
    render(<AdvisoryCard t={t} d={diagnosis} />);

    expect(screen.getByRole("alert")).toHaveTextContent(t.lowWarning);
    expect(
      screen.getByText("Uncertain match for Potato (Late blight). Do not spray chemicals until verified."),
    ).toBeInTheDocument();
    expect(screen.getByText("Retake a close-up, sharp photo in indirect daylight.")).toBeInTheDocument();
    expect(screen.getByText("Check leaf undersides for white sporulation.")).toBeInTheDocument();
  });

  it("handles rejected poor_quality scans with null advisory by falling back to message and retake_tip", () => {
    const diagnosis = normalizeDiagnosis({
      predicted_class: "Poor_quality",
      crop: "Unknown",
      condition: "Poor image quality",
      healthy: false,
      confidence: 0.0,
      status: "poor_quality",
      top3: [],
      latency_ms: 12,
      message: "Image is too blurry or dark for reliable screening.",
      retake_tip: "Hold camera steady in bright indirect daylight.",
      advisory: null,
      caution: "Preliminary screening aid only.",
    });

    expect(diagnosis.tier).toBe("not_recognised");
    expect(diagnosis.advisory.summary).toBe("Image is too blurry or dark for reliable screening.");
    expect(diagnosis.advisory.triageSteps).toEqual(["Hold camera steady in bright indirect daylight."]);
  });

  it("filters out stray numeric tokens and object step numbers from triage steps", () => {
    const diagnosis = normalizeDiagnosis({
      predicted_class: "Unknown",
      crop: "Unknown",
      condition: "Not recognised",
      confidence: 0.25,
      status: "not_recognised",
      advisory: {
        advisory_mode: "uncertain_triage",
        summary: "Condition not recognised with sufficient confidence. Follow safe field triage before treating.",
        triage_steps: [
          "1",
          1,
          "1.",
          { step: 1 },
          { step: 1, description: "Retake a sharp photo of a single leaf." },
          "2. Inspect leaf undersides for pests.",
          "   ",
        ],
        safety_note: "Always verify diagnosis in the field.",
      },
    });

    expect(diagnosis.advisory.triageSteps).toEqual([
      "Retake a sharp photo of a single leaf.",
      "Inspect leaf undersides for pests.",
    ]);

    render(
      <AdvisoryCard
        t={dictionaries.en}
        d={{
          ...diagnosis,
          advisory: {
            ...diagnosis.advisory,
            triageSteps: ["1", ...diagnosis.advisory.triageSteps],
          },
        }}
      />,
    );

    const listItems = screen.getAllByRole("listitem");
    expect(listItems).toHaveLength(2);
    expect(listItems[0]).toHaveTextContent("1Retake a sharp photo of a single leaf.");
    expect(listItems[1]).toHaveTextContent("2Inspect leaf undersides for pests.");
  });

  it("localizes standard Quality Gate and Plant Gate messages in te and hi without untranslated note", () => {
    const poorQuality = normalizeDiagnosis({
      predicted_class: "Poor_quality",
      crop: "Unknown",
      condition: "Poor image quality",
      confidence: 0.0,
      status: "poor_quality",
      rejection_reason: "image_too_dark",
      message: "Uploaded photo is too dark to clearly inspect leaf symptoms.",
      retake_tip:
        "Move the leaf into brighter indirect daylight or shade-free outdoor light and retake the photo without casting a shadow over the leaf.",
      advisory: null,
      caution:
        "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist.",
    });

    const { rerender } = render(
      <>
        <ResultCard t={dictionaries.te} d={poorQuality} />
        <AdvisoryCard t={dictionaries.te} d={poorQuality} />
      </>,
    );

    expect(screen.getAllByText(dictionaries.te.poorQuality).length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByText("అప్‌లోడ్ చేసిన ఫోటో ఆకు లక్షణాలను స్పష్టంగా చూడటానికి చాలా చీకటిగా ఉంది."),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "ఆకును ప్రకాశవంతమైన పరోక్ష పగటి వెలుతురులో లేదా నీడ లేని బయటి వెలుతురులో ఉంచి, ఆకుపై నీడ పడకుండా మళ్లీ ఫోటో తీయండి.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("untranslated-note")).not.toBeInTheDocument();

    const notPlant = normalizeDiagnosis({
      predicted_class: "Not_a_plant",
      crop: "Unknown",
      condition: "Not a plant leaf",
      confidence: 0.0,
      status: "not_a_plant",
      rejection_reason: "insufficient_foliage",
      message:
        "Uploaded image does not appear to contain plant foliage. Please upload a clear, well-lit photo of a single plant leaf.",
      retake_tip: null,
      advisory: null,
      caution:
        "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist.",
    });

    rerender(
      <>
        <ResultCard t={dictionaries.hi} d={notPlant} />
        <AdvisoryCard t={dictionaries.hi} d={notPlant} />
      </>,
    );

    expect(screen.getAllByText(dictionaries.hi.notAPlant).length).toBeGreaterThanOrEqual(1);
    expect(
      screen.getByText(
        "अपलोड की गई छवि में पौधे की पत्तियाँ दिखाई नहीं दे रही हैं। कृपया अच्छी रोशनी में एक पौधे की पत्ती की स्पष्ट फ़ोटो अपलोड करें।",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("untranslated-note")).not.toBeInTheDocument();
  });

  it("shows a subtle note in te/hi when disease-specific advisory text remains in English", () => {
    const diagnosis = normalizeDiagnosis({
      predicted_class: "Tomato___Early_blight",
      crop: "Tomato",
      condition: "Early blight",
      confidence: 0.92,
      status: "confident",
      advisory: {
        advisory_mode: "cultural_first",
        summary: "Tomato Early blight (mild proxy severity): start with cultural controls.",
        cultural_controls: ["Remove infected lower leaves."],
        safety_note:
          "Active ingredients are listed for preliminary IPM guidance only. Always verify the diagnosis in the field and strictly follow local agricultural extension label rates, crop-stage restrictions, protective equipment rules, and pre-harvest intervals (PHI).",
      },
    });

    const { rerender } = render(<AdvisoryCard t={dictionaries.hi} d={diagnosis} />);
    expect(screen.getByTestId("untranslated-note")).toHaveTextContent(dictionaries.hi.untranslatedAdvisoryNote);
    expect(screen.getByText("Remove infected lower leaves.")).toBeInTheDocument();

    rerender(<AdvisoryCard t={dictionaries.en} d={diagnosis} />);
    expect(screen.queryByTestId("untranslated-note")).not.toBeInTheDocument();
  });

  it("renders optional 14-crop selector in UploadZone and crop confirmation buttons in ResultCard", () => {
    const onCropChange = vi.fn();
    const onConfirmCrop = vi.fn();

    render(
      <UploadZone
        t={dictionaries.en}
        preview={null}
        scanning={false}
        canScan={false}
        crop=""
        onCropChange={onCropChange}
        onFile={vi.fn()}
        onScan={vi.fn()}
      />,
    );

    const select = screen.getByTestId("crop-select") as HTMLSelectElement;
    expect(select.options).toHaveLength(CROPS.length + 1);
    fireEvent.change(select, { target: { value: "Corn (maize)" } });
    expect(onCropChange).toHaveBeenCalledWith("Corn (maize)");

    const ambiguous = normalizeDiagnosis({
      predicted_class: "Potato___Early_blight",
      crop: "Potato",
      condition: "Early blight",
      confidence: 0.51,
      status: "uncertain",
      crop_filter: null,
      needs_crop_confirmation: true,
      candidate_crops: [
        { crop: "Potato", probability: 0.51 },
        { crop: "Tomato", probability: 0.39 },
      ],
      top3: [],
      latency_ms: 110,
      caution: "Preliminary aid.",
    });

    expect(ambiguous.needsCropConfirmation).toBe(true);
    expect(ambiguous.candidateCrops).toHaveLength(2);

    render(<ResultCard t={dictionaries.en} d={ambiguous} onConfirmCrop={onConfirmCrop} />);
    const promptBox = screen.getByTestId("crop-confirmation");
    expect(promptBox).toHaveTextContent(dictionaries.en.confirmCropTitle);
    fireEvent.click(screen.getByRole("button", { name: /Tomato/i }));
    expect(onConfirmCrop).toHaveBeenCalledWith("Tomato");
  });
});

describe("API parity, gate rejection UX, bento cards, diagnostics, and plot timeline", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("wires checkHealth, predict options, getHistory(plotId), getClasses, and submitFeedback", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(
          JSON.stringify({
            status: "ok",
            mode: "ensemble",
            backend: "onnx",
            device: "cpu",
            models_loaded: 3,
            model_names: ["resnet50", "efficientnet_v2_s", "vit_b_16"],
            weights: [0.231, 0.304, 0.465],
            calibration: {
              temperature: 0.822,
              threshold: 0.7858,
              confident_threshold: 0.7858,
              uncertain_threshold: 0.4325,
              energy_threshold: 4.0256,
              source: "results/stage3/b_v2_ensemble.json",
            },
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/predict")) {
        const fd = init?.body as FormData;
        expect(fd.get("crop")).toBe("Tomato");
        expect(fd.get("plot_id")).toBe("plot-42");
        expect(fd.get("lat")).toBe("17.385");
        expect(fd.get("lon")).toBe("78.4867");
        expect(fd.get("lang")).toBe("te");
        expect(fd.get("gradcam")).toBe("false");
        return new Response(
          JSON.stringify({
            request_id: "req-99",
            predicted_class: "Tomato___Early_blight",
            crop: "Tomato",
            condition: "Early blight",
            healthy: false,
            confidence: 0.91,
            status: "confident",
            energy_score: 5.84,
            latency_ms: 112,
            severity: {
              tier: "moderate",
              affected_area_pct: 21.4,
              method: "hsv_foliage_proxy",
              note: "Heuristic screening proxy.",
            },
            weather: {
              available: true,
              spray_safe: false,
              spray_advice: "Hold foliar spraying for 24h due to strong wind.",
              fungal_risk_alert: true,
              max_precip_prob_24h: 35,
              max_wind_kmh_24h: 24.5,
              max_humidity_48h: 86,
              blight_conducive_48h: true,
              blight_risk_hours_48h: 5,
              min_temp_c_48h: 19,
              max_temp_c_48h: 26,
              source: "open-meteo",
            },
          }),
          { status: 200 },
        );
      }
      if (url.includes("/history")) {
        expect(url).toContain("plot_id=plot-42");
        return new Response(
          JSON.stringify([
            {
              id: 7,
              created_at: "2026-12-18T10:00:00Z",
              predicted_class: "Tomato___Early_blight",
              crop: "Tomato",
              condition: "Early blight",
              healthy: false,
              confidence: 0.91,
              status: "confident",
              model_name: "resnet50+efficientnet_v2_s+vit_b_16",
              plot_id: "plot-42",
              severity_tier: "moderate",
              affected_area_pct: 21.4,
            },
          ]),
          { status: 200 },
        );
      }
      if (url.endsWith("/classes")) {
        return new Response(
          JSON.stringify([
            { class_name: "Tomato___Early_blight", crop: "Tomato", condition: "Early blight", healthy: false },
          ]),
          { status: 200 },
        );
      }
      if (url.endsWith("/feedback")) {
        const body = JSON.parse(String(init?.body));
        expect(body.request_id).toBe("req-99");
        expect(body.is_correct).toBe(true);
        return new Response(
          JSON.stringify({
            id: 1,
            status: "recorded",
            request_id: "req-99",
            predicted_class: "Tomato___Early_blight",
            corrected_label: null,
            is_correct: true,
            notes: null,
            plot_id: "plot-42",
            created_at: "2026-12-18T10:01:00Z",
            queued_jsonl: true,
          }),
          { status: 200 },
        );
      }
      return new Response("Not found", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    const h = await checkHealth();
    expect(h?.backend).toBe("onnx");
    expect(h?.calibration?.energyThreshold).toBe(4.0256);

    const file = new File(["abc"], "leaf.jpg", { type: "image/jpeg" });
    const d = await predict(file, {
      crop: "Tomato",
      plotId: "plot-42",
      lat: 17.385,
      lon: 78.4867,
      lang: "te",
      gradcam: false,
    });
    expect(d.requestId).toBe("req-99");
    expect(d.energyScore).toBe(5.84);
    expect(d.severity?.tier).toBe("moderate");
    expect(d.weather?.blightConducive48h).toBe(true);

    const hist = await getHistory("plot-42");
    expect(hist[0]?.plotId).toBe("plot-42");
    expect(hist[0]?.severityTier).toBe("moderate");
    expect(hist[0]?.affectedAreaPct).toBe(21.4);

    const classes = await getClasses();
    expect(classes).toHaveLength(1);

    const fb = await submitFeedback({
      requestId: "req-99",
      predictedClass: "Tomato___Early_blight",
      isCorrect: true,
      plotId: "plot-42",
    });
    expect(fb.queuedJsonl).toBe(true);
  });

  it("hides GradCamViewer and AdvisoryCard on poor_quality rejection and shows RetakeCoachingCard", async () => {
    vi.stubGlobal("URL", {
      ...URL,
      createObjectURL: vi.fn(() => "blob:mock-leaf"),
      revokeObjectURL: vi.fn(),
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({ status: "ok", mode: "ensemble", backend: "onnx", device: "cpu", models_loaded: 3 }),
            { status: 200 },
          );
        }
        if (url.endsWith("/predict")) {
          return new Response(
            JSON.stringify({
              request_id: "req-blur",
              is_plant: null,
              predicted_class: "Poor_quality",
              crop: "Unknown",
              condition: "Poor image quality",
              healthy: false,
              confidence: 0.0,
              status: "poor_quality",
              rejection_reason: "image_too_blurry",
              message: "Uploaded photo appears out of focus or blurry, hiding fine disease spots.",
              retake_tip:
                "Hold the phone steady 15-30 cm from the leaf, tap the leaf on screen to focus, and wait until the veins and spots look sharp before capturing.",
              advisory: null,
              gradcam_image: null,
              latency_ms: 8.5,
              caution: "Preliminary aid.",
            }),
            { status: 200 },
          );
        }
        return new Response("[]", { status: 200 });
      }),
    );

    render(<Index />);
    const fileInput = screen.getByTestId("file-input") as HTMLInputElement;
    fireEvent.change(fileInput, {
      target: { files: [new File(["x"], "blur.jpg", { type: "image/jpeg" })] },
    });
    fireEvent.click(screen.getByRole("button", { name: dictionaries.en.scan }));

    await waitFor(() => {
      expect(screen.getByTestId("retake-coaching")).toBeInTheDocument();
    });
    expect(screen.getByText("image_too_blurry")).toBeInTheDocument();
    expect(screen.queryByTestId("gradcam-viewer")).not.toBeInTheDocument();
    expect(screen.queryByTestId("advisory")).not.toBeInTheDocument();
    expect(screen.queryByText(dictionaries.en.noHeatmap)).not.toBeInTheDocument();
  });

  it("renders severity gauge, weather pill, KVK card, opacity Grad-CAM, diagnostics, and plot sparkline", () => {
    const t = dictionaries.en;
    const d = normalizeDiagnosis({
      request_id: "req-unc",
      predicted_class: "Potato___Late_blight",
      crop: "Potato",
      condition: "Late blight",
      confidence: 0.61,
      status: "uncertain",
      energy_score: 4.5,
      latency_ms: 120,
      severity: { tier: "moderate", affected_area_pct: 28.0, method: "hsv_gradcam_proxy", note: "Color/Grad-CAM proxy." },
      weather: {
        available: true,
        spray_safe: true,
        spray_advice: "Favorable for spraying.",
        fungal_risk_alert: true,
        max_precip_prob_24h: 10,
        max_wind_kmh_24h: 8,
        max_humidity_48h: 85,
        blight_conducive_48h: true,
        blight_risk_hours_48h: 4,
      },
      top3: [{ class_name: "Potato___Late_blight", crop: "Potato", condition: "Late blight", confidence: 0.61 }],
      gradcam_image: "data:image/png;base64,AAAA",
      caution: "Consult KVK.",
    });

    const { rerender } = render(
      <>
        <Header
          t={t}
          lang="en"
          onLang={vi.fn()}
          status="online"
          health={{
            status: "ok",
            mode: "ensemble",
            backend: "onnx",
            device: "cpu",
            modelsLoaded: 3,
            modelNames: ["resnet50", "efficientnet_v2_s", "vit_b_16"],
            weights: [0.23, 0.3, 0.47],
            calibration: {
              temperature: 0.822,
              threshold: 0.7858,
              confidentThreshold: 0.7858,
              uncertainThreshold: 0.4325,
              energyThreshold: 4.0256,
              source: "b_v2_ensemble.json",
            },
          }}
          latestEnergyScore={4.5}
          demo={false}
          onDemo={vi.fn()}
          onHistory={vi.fn()}
        />
        <ResultCard t={t} d={d} />
        <KvkEscalationCard t={t} d={d} plotId="north-1" />
        <GradCamViewer t={t} original="data:image/png;base64,AAAA" heatmap={d.gradcam} />
        <RetakeCoachingCard
          t={t}
          d={normalizeDiagnosis({ status: "not_a_plant", rejection_reason: "insufficient_foliage", message: "Not a leaf." })}
        />
      </>,
    );

    expect(screen.getByTestId("severity-gauge")).toHaveTextContent("28.0%");
    expect(screen.getByTestId("weather-pill")).toHaveTextContent(t.spraySafeBadge);
    expect(screen.getByTestId("kvk-escalation")).toHaveTextContent("Plot ID: north-1");
    fireEvent.click(screen.getByRole("button", { name: t.opacityMode }));
    expect(screen.getByLabelText(t.overlayOpacity)).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("diagnostics-toggle"));
    expect(screen.getByTestId("diagnostics-panel")).toHaveTextContent("4.50");

    rerender(
      <HistoryDrawer
        t={t}
        open={true}
        onOpenChange={vi.fn()}
        items={[
          { id: "1", timestamp: "2026-12-18T10:00:00Z", crop: "Potato", disease: "Late blight", confidence: 0.61, tier: "uncertain", plotId: "north-1", severityTier: "moderate", affectedAreaPct: 28 },
          { id: "2", timestamp: "2026-12-17T10:00:00Z", crop: "Potato", disease: "Late blight", confidence: 0.72, tier: "uncertain", plotId: "north-1", severityTier: "mild", affectedAreaPct: 12 },
        ]}
        loading={false}
        error={null}
        onClear={vi.fn()}
        onFilterPlot={vi.fn()}
      />,
    );
    expect(screen.getByTestId("severity-sparkline")).toHaveTextContent("12% → 28%");
  });

  it("hides untranslated note for native te/hi cards, supports tabs + speechSynthesis, and submits FeedbackCard", async () => {
    const speakMock = vi.fn();
    const cancelMock = vi.fn();
    class FakeUtterance {
      text: string;
      lang = "";
      voice: SpeechSynthesisVoice | null = null;
      onend: (() => void) | null = null;
      onerror: (() => void) | null = null;
      constructor(text: string) {
        this.text = text;
      }
    }
    vi.stubGlobal("SpeechSynthesisUtterance", FakeUtterance);
    Object.defineProperty(window, "speechSynthesis", {
      configurable: true,
      value: {
        speak: speakMock,
        cancel: cancelMock,
        getVoices: () => [{ lang: "en-IN", name: "English India" } as SpeechSynthesisVoice],
        addEventListener: vi.fn(),
        removeEventListener: vi.fn(),
      },
    });

    const teDiagnosis = normalizeDiagnosis({
      request_id: "req-te-1",
      predicted_class: "Tomato___Early_blight",
      crop: "Tomato",
      condition: "Early blight",
      confidence: 0.94,
      status: "confident",
      advisory: {
        advisory_mode: "ipm_full",
        summary: "టమాటా ప్రారంభ ఆకు మాడు (మధ్యస్థ అంచనా తీవ్రత): పొలం పరిశుభ్రత పాటించండి.",
        symptoms_to_verify: ["పాత కింది ఆకులపై వలయపు గోధుమ మచ్చలు."],
        cultural_controls: ["కింది ఆకులను కత్తిరించి తొలగించండి."],
        organic_biological: ["Bacillus subtilis పిచికారీ చేయండి."],
        chemical_active_ingredients: ["mancozeb"],
        prevention: ["3 సంవత్సరాల పంట మార్పిడి పాటించండి."],
        safety_note: "క్రియాశీల రసాయన పదార్థాలు ప్రాథమిక IPM మార్గదర్శకత్వం కోసం మాత్రమే.",
      },
    });

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/classes")) {
        return new Response(
          JSON.stringify([
            { class_name: "Tomato___Early_blight", crop: "Tomato", condition: "Early blight", healthy: false },
            { class_name: "Tomato___Septoria_leaf_spot", crop: "Tomato", condition: "Septoria leaf spot", healthy: false },
          ]),
          { status: 200 },
        );
      }
      if (url.endsWith("/feedback")) {
        return new Response(
          JSON.stringify({
            id: 2,
            status: "recorded",
            request_id: "req-te-1",
            predicted_class: "Tomato___Early_blight",
            corrected_label: "Tomato___Septoria_leaf_spot",
            is_correct: false,
            notes: "Pycnidia dots visible",
            plot_id: "plot-te",
            created_at: "2026-12-18T12:00:00Z",
            queued_jsonl: true,
          }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <>
        <ResultCard t={dictionaries.te} d={teDiagnosis} />
        <AdvisoryCard t={dictionaries.te} d={teDiagnosis} />
        <FeedbackCard t={dictionaries.te} d={teDiagnosis} plotId="plot-te" />
      </>,
    );

    // Localized crop & disease name + zero English-fallback note + missing Telugu voice warning
    expect(screen.getByText("టమాటా")).toBeInTheDocument();
    expect(screen.getByText("ప్రారంభ ఆకు మాడు (ఎర్లీ బ్లైట్)")).toBeInTheDocument();
    expect(screen.queryByTestId("untranslated-note")).not.toBeInTheDocument();
    expect(screen.getByTestId("tts-no-voice")).toHaveTextContent(dictionaries.te.ttsNoVoiceNotice);

    // Tabs filter sections cleanly
    fireEvent.click(screen.getByRole("tab", { name: new RegExp(dictionaries.te.tabChemical) }));
    expect(screen.getByText("mancozeb")).toBeInTheDocument();
    expect(screen.queryByText("పాత కింది ఆకులపై వలయపు గోధుమ మచ్చలు.")).not.toBeInTheDocument();

    // Listen / Stop speechSynthesis toggle
    fireEvent.click(screen.getByTestId("tts-button"));
    expect(speakMock).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("tts-button")).toHaveTextContent(dictionaries.te.ttsStop);
    fireEvent.click(screen.getByTestId("tts-button"));
    expect(cancelMock).toHaveBeenCalled();

    // Feedback card: open correction form and submit
    fireEvent.click(screen.getByRole("button", { name: dictionaries.te.feedbackWrongBtn }));
    await waitFor(() => {
      expect(screen.getByLabelText(dictionaries.te.feedbackSelectLabel)).toBeInTheDocument();
    });
    fireEvent.change(screen.getByLabelText(dictionaries.te.feedbackSelectLabel), {
      target: { value: "Tomato___Septoria_leaf_spot" },
    });
    fireEvent.click(screen.getByRole("button", { name: dictionaries.te.feedbackSubmit }));
    await waitFor(() => {
      expect(screen.getByTestId("feedback-recorded")).toBeInTheDocument();
    });
  });

  it("supports Obsidian Trace / Botanical Paper theme toggle, v3 neg_entropy -2.1796 diagnostics, gradcam_available=false calm note, pipeline trace, and field history filters", () => {
    const t = dictionaries.en;
    const v3Diagnosis = normalizeDiagnosis({
      request_id: "req-v3-1",
      predicted_class: "Rice___Leaf_Blast",
      crop: "Rice",
      condition: "Leaf Blast",
      confidence: 0.91,
      status: "confident",
      ood_method: "neg_entropy",
      ood_score: -0.42,
      ood_threshold: -2.179649,
      gradcam_available: false,
      gradcam_note: null,
      gradcam_image: null,
      latency_ms: 194,
      top3: [{ class_name: "Rice___Leaf_Blast", crop: "Rice", condition: "Leaf Blast", confidence: 0.91 }],
      caution: "Preliminary aid.",
    });

    const { rerender } = render(
      <>
        <Header
          t={t}
          lang="en"
          onLang={vi.fn()}
          status="online"
          health={{
            status: "ok",
            mode: "ensemble",
            backend: "onnx",
            device: "cpu",
            modelsLoaded: 3,
            modelNames: ["effnetv2_s_fp32", "dinov2_vitb14_int8", "bioclip2_vitl14_int8"],
            weights: [0.333333, 0.333333, 0.333334],
            calibration: {
              temperature: 1.0,
              threshold: 0.7858,
              confidentThreshold: 0.7858,
              uncertainThreshold: 0.4325,
              energyThreshold: null,
              oodMethod: "neg_entropy",
              oodThreshold: -2.179649,
              oodNegEntropyThreshold: -2.179649,
              source: "results/v3_ensemble_eval.json",
            },
          }}
          latestOodScore={v3Diagnosis.oodScore}
          latestOodMethod={v3Diagnosis.oodMethod}
          demo={false}
          onDemo={vi.fn()}
          onHistory={vi.fn()}
        />
        <PipelineExplorerCard t={t} />
        <DecisionTraceRail t={t} d={v3Diagnosis} />
        <GradCamViewer
          t={t}
          original="data:image/png;base64,AAAA"
          heatmap={v3Diagnosis.gradcam}
          note={v3Diagnosis.gradcamNote}
          gradcamAvailable={v3Diagnosis.gradcamAvailable}
        />
      </>,
    );

    // Theme toggle flips .dark on documentElement
    const themeBtn = screen.getByTestId("theme-toggle");
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    fireEvent.click(themeBtn);
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    fireEvent.click(themeBtn);
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    // Diagnostics panel exposes real 3 ONNX families & neg_entropy -2.1796 threshold
    fireEvent.click(screen.getByTestId("diagnostics-toggle"));
    const panel = screen.getByTestId("diagnostics-panel");
    expect(panel).toHaveTextContent("effnetv2_s_fp32");
    expect(panel).toHaveTextContent("-2.1796");
    expect(panel).toHaveTextContent("-0.42");

    // gradcam_available === false renders calm informational note
    expect(screen.getByTestId("gradcam-unavailable-note")).toHaveTextContent(t.gradcamUnavailableCalm);

    // Pipeline trace rail expands real reasoning drawer
    fireEvent.click(screen.getByRole("button", { name: t.inspectReasoning }));
    expect(screen.getByTestId("decision-trace-rail")).toHaveTextContent("-0.4200 vs -2.1796");

    // FieldHistoryView filters by plot and crop cleanly
    rerender(
      <FieldHistoryView
        t={t}
        items={[
          { id: "a1", timestamp: "2026-12-20T09:00:00Z", crop: "Rice", disease: "Leaf Blast", confidence: 0.91, tier: "confident", plotId: "east-4", severityTier: "moderate", affectedAreaPct: 18 },
          { id: "a2", timestamp: "2026-12-19T09:00:00Z", crop: "Tomato", disease: "Early Blight", confidence: 0.62, tier: "uncertain", plotId: "west-1", severityTier: "mild", affectedAreaPct: 8 },
        ]}
        loading={false}
        error={null}
        onRefresh={vi.fn()}
        onClear={vi.fn()}
      />,
    );

    expect(screen.getByText(/Rice · Leaf Blast/)).toBeInTheDocument();
    expect(screen.getByText(/Tomato · Early Blight/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(t.plotIdLabel), { target: { value: "east-4" } });
    expect(screen.getByText(/Rice · Leaf Blast/)).toBeInTheDocument();
    expect(screen.queryByText(/Tomato · Early Blight/)).not.toBeInTheDocument();
  });
});
