import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AdvisoryCard } from "@/components/agriscan/AdvisoryCard";
import { ResultCard } from "@/components/agriscan/ResultCard";
import { normalizeDiagnosis } from "@/lib/agriscan-api";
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
});
