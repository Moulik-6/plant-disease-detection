import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AdvisoryCard } from "@/components/agriscan/AdvisoryCard";
import { ResultCard } from "@/components/agriscan/ResultCard";
import { UploadZone } from "@/components/agriscan/UploadZone";
import { CROPS, normalizeDiagnosis } from "@/lib/agriscan-api";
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
