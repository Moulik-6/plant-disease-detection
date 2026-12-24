import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { AdvisoryCard } from "@/components/agriscan/AdvisoryCard";
import { CropCombobox } from "@/components/agriscan/CropCombobox";
import { PanelErrorBoundary } from "@/components/agriscan/PanelErrorBoundary";
import { PipelineArchitectureCanvas } from "@/components/agriscan/PipelineArchitectureCanvas";
import { ResultCard } from "@/components/agriscan/ResultCard";
import { UploadZone } from "@/components/agriscan/UploadZone";
import { CROPS, isAbortError, normalizeDiagnosis } from "@/lib/agriscan-api";
import { compressLeafImage } from "@/lib/image-compress";
import { dictionaries } from "@/lib/i18n";
import { Index } from "@/routes/index";

class MockResizeObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

describe("Phase 2 & 3 redesign components, architecture DAG, and resilience", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("renders searchable grouped 27-crop combobox with all 5 groups and synced select", async () => {
    vi.stubGlobal("ResizeObserver", MockResizeObserver);
    Element.prototype.scrollIntoView = vi.fn();
    const onChange = vi.fn();
    const t = dictionaries.en;
    render(<CropCombobox value="" crops={CROPS} onChange={onChange} t={t} />);

    // Synced native select keeps 27 crops + auto-detect
    const nativeSelect = screen.getByTestId("crop-select") as HTMLSelectElement;
    expect(nativeSelect.options).toHaveLength(28);

    // Open popover combobox
    fireEvent.click(screen.getByTestId("crop-combobox-trigger"));
    expect(await screen.findByText(t.cropGroupCereals)).toBeInTheDocument();
    expect(screen.getByText(t.cropGroupFruits)).toBeInTheDocument();
    expect(screen.getByText(t.cropGroupVegetables)).toBeInTheDocument();
    expect(screen.getByText(t.cropGroupCash)).toBeInTheDocument();
    expect(screen.getByText(t.cropGroupSpices)).toBeInTheDocument();

    // Filter via search input and select Ginger
    fireEvent.change(screen.getByPlaceholderText(t.cropSearchPlaceholder), {
      target: { value: "Ginger" },
    });
    fireEvent.click(screen.getByRole("option", { name: "Ginger" }));
    expect(onChange).toHaveBeenCalledWith("Ginger");
  });

  it("renders branching PipelineArchitectureCanvas with 3 model families, simulation strip, and neg_entropy gauge", () => {
    vi.stubGlobal("ResizeObserver", MockResizeObserver);
    const t = dictionaries.en;
    const diagnosis = normalizeDiagnosis({
      request_id: "req-arch-1",
      predicted_class: "Tomato___Early_blight",
      crop: "Tomato",
      condition: "Early blight",
      confidence: 0.92,
      status: "confident",
      ood_method: "neg_entropy",
      ood_score: -0.45,
      ood_threshold: -2.179649,
      latency_ms: 210,
      inference_latency_ms: 195,
      caution: "Preliminary aid.",
    });

    render(
      <PipelineArchitectureCanvas
        t={t}
        diagnosis={diagnosis}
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
            threshold: 0.6,
            confidentThreshold: 0.6,
            uncertainThreshold: 0.3,
            energyThreshold: null,
            oodMethod: "neg_entropy",
            oodThreshold: -2.179649,
            oodNegEntropyThreshold: -2.179649,
            source: "results/v3_ensemble_eval.json",
          },
        }}
      />,
    );

    const canvas = screen.getByTestId("pipeline-architecture");
    expect(canvas).toHaveTextContent("EffNetV2-S");
    expect(canvas).toHaveTextContent("DINOv2 ViT-B/14");
    expect(canvas).toHaveTextContent("BioCLIP 2 ViT-L/14");
    expect(canvas).toHaveTextContent("-0.4500");
    expect(canvas).toHaveTextContent("-2.18");

    // Simulate Unknown Pest -> OOD Gate and inspect KVK branch
    fireEvent.click(screen.getByRole("button", { name: t.simOod }));
    expect(canvas).toHaveTextContent("-2.8400");
  });

  it("isolates client panel crashes via PanelErrorBoundary and recovers on retry", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    let shouldThrow = true;
    function FlakyPanel() {
      if (shouldThrow) throw new Error("Simulated WebGL crash");
      return <div data-testid="recovered-panel">Recovered</div>;
    }

    render(
      <PanelErrorBoundary title="Panel error" hint="Safe fallback" retryLabel="Reload panel">
        <FlakyPanel />
      </PanelErrorBoundary>,
    );

    expect(screen.getByRole("alert")).toHaveTextContent("Panel error");
    shouldThrow = false;
    fireEvent.click(screen.getByRole("button", { name: "Reload panel" }));
    expect(screen.getByTestId("recovered-panel")).toBeInTheDocument();
    spy.mockRestore();
  });

  it("surfaces reconnectable offline banner without crashing and detects AbortErrors", async () => {
    expect(isAbortError(new DOMException("Aborted", "AbortError"))).toBe(true);
    expect(isAbortError(new DOMException("Timed out", "TimeoutError"))).toBe(true);
    expect(isAbortError(new Error("Network error"))).toBe(false);

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("Connection refused");
      }),
    );

    render(<Index />);
    await waitFor(() => {
      expect(screen.getByTestId("offline-banner")).toBeInTheDocument();
    });
    expect(screen.getByTestId("offline-banner")).toHaveTextContent(dictionaries.en.offlineBannerTitle);
    expect(screen.getByRole("button", { name: dictionaries.en.enableDemo })).toBeInTheDocument();
  });

  it("Phase 5A: renders instant percentage + consistent latency, splits IPM Cultural vs Organic counts, safety note above chemicals, and honest ONNX Grad-CAM disablement", async () => {
    const t = dictionaries.en;
    const rawFile = new File(["tiny"], "leaf.jpg", { type: "image/jpeg" });
    expect(await compressLeafImage(rawFile)).toBe(rawFile);

    const sampleDiag = normalizeDiagnosis({
      request_id: "req-5a-1",
      predicted_class: "Tomato___Early_blight",
      crop: "Tomato",
      condition: "Early Blight",
      confidence: 0.93,
      status: "confident",
      latency_ms: 1127,
      inference_latency_ms: 942,
      gradcam_available: false,
      advisory: {
        advisory_mode: "ipm_full",
        summary: "Early Blight detected.",
        symptoms_to_verify: ["Dark concentric rings on older leaves."],
        cultural_controls: ["Remove infected leaves.", "Water at base.", "Mulch soil.", "Disinfect tools."],
        organic_biological: ["Bacillus subtilis biofungicide."],
        chemical_active_ingredients: ["chlorothalonil", "mancozeb"],
        prevention: ["Rotate crops 3 seasons."],
        safety_note: "Always verify label rates.",
      },
    });

    render(
      <>
        <UploadZone
          t={t}
          preview={null}
          scanning={false}
          canScan={false}
          crop=""
          onCropChange={vi.fn()}
          includeGradcam={true}
          onIncludeGradcamChange={vi.fn()}
          gradcamDisabled={true}
          onFile={vi.fn()}
          onScan={vi.fn()}
        />
        <ResultCard t={t} d={sampleDiag} />
        <AdvisoryCard t={t} d={sampleDiag} />
      </>,
    );

    // Real confidence % immediately (no 0% initial ticker) & consistent inference latency
    expect(screen.getByTestId("confidence-percent")).toHaveTextContent("93%");
    expect(screen.getByTestId("result")).toHaveTextContent("942");

    // Honest Grad-CAM disabled in ONNX-only mode inside More options
    fireEvent.click(screen.getByTestId("more-options-toggle"));
    const checkbox = screen.getByTestId("gradcam-checkbox") as HTMLInputElement;
    expect(checkbox).toBeDisabled();
    expect(checkbox.checked).toBe(false);
    expect(screen.getByTestId("gradcam-disabled-reason")).toHaveTextContent(t.gradcamOnnxDisabled);

    // Split Cultural (4) vs Organic / Bio (1) counts + safety note positioned above chemical pills
    expect(screen.getByRole("tab", { name: `${t.tabCultural} (4)` })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: `${t.tabOrganic} (1)` })).toBeInTheDocument();
    const safetyEl = screen.getByTestId("safety-first-warning");
    const chemPill = screen.getByText("chlorothalonil");
    expect(safetyEl.compareDocumentPosition(chemPill) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });
});
