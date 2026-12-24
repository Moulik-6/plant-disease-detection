import { CheckCircle2, ChevronDown, GitBranch } from "lucide-react";
import { Suspense, lazy, useEffect, useState } from "react";

import { getDisplayLatencyMs, type Diagnosis, type HealthResponse } from "@/lib/agriscan-api";
import type { T } from "@/lib/i18n";
import { PanelErrorBoundary } from "./PanelErrorBoundary";

const LazyPipelineArchitectureCanvas = lazy(() =>
  import("./PipelineArchitectureCanvas").then((mod) => ({
    default: mod.PipelineArchitectureCanvas,
  })),
);

function ArchitectureFallback({ t }: { t: T }) {
  return (
    <section className="rounded-xl border border-border bg-card p-5 shadow-card" data-testid="pipeline-fallback">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="font-display text-2xl tracking-tight text-foreground">{t.pipelineTitle}</h2>
          <p className="mt-0.5 text-xs text-muted-foreground">{t.pipelineSubtitle}</p>
        </div>
        <span className="rounded border border-border bg-surface-low px-2.5 py-1 font-mono text-[11px] font-semibold text-primary">
          {t.pipelineAvgBadge} · 102
        </span>
      </div>
      <div className="mt-4 grid gap-2 sm:grid-cols-3">
        <div className="rounded-lg border border-trace-effnet/40 bg-trace-effnet-surface p-3 font-mono text-xs text-trace-effnet-ink">
          CNN · EffNetV2-S (384px FP32)
        </div>
        <div className="rounded-lg border border-trace-dinov2/40 bg-trace-dinov2-surface p-3 font-mono text-xs text-trace-dinov2-ink">
          ViT · DINOv2 ViT-B/14 (392px INT8)
        </div>
        <div className="rounded-lg border border-trace-bioclip/40 bg-trace-bioclip-surface p-3 font-mono text-xs text-trace-bioclip-ink">
          VLM · BioCLIP 2 ViT-L/14 (224px INT8)
        </div>
      </div>
    </section>
  );
}

export function PipelineExplorerCard({
  t,
  diagnosis,
  health,
  scanning = false,
}: {
  t: T;
  diagnosis?: Diagnosis | null;
  health?: HealthResponse | null;
  scanning?: boolean;
}) {
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  if (!mounted || typeof ResizeObserver === "undefined") {
    return <ArchitectureFallback t={t} />;
  }

  return (
    <PanelErrorBoundary
      title={t.panelErrorTitle}
      hint={t.panelErrorHint}
      retryLabel={t.panelRetry}
      fallback={<ArchitectureFallback t={t} />}
    >
      <Suspense fallback={<ArchitectureFallback t={t} />}>
        <LazyPipelineArchitectureCanvas
          t={t}
          diagnosis={diagnosis ?? null}
          health={health ?? null}
          scanning={scanning}
        />
      </Suspense>
    </PanelErrorBoundary>
  );
}

const TRACE_STAGES = [
  { id: "quality", titleKey: "stageQuality" as const },
  { id: "plant", titleKey: "stagePlant" as const },
  { id: "ensemble", titleKey: "stageEnsemble" as const },
  { id: "ood", titleKey: "stageOod" as const },
  { id: "advisory", titleKey: "stageAdvisory" as const },
];

export function DecisionTraceRail({
  t,
  d,
  health,
}: {
  t: T;
  d: Diagnosis;
  health?: HealthResponse | null;
}) {
  const [open, setOpen] = useState(false);
  const models = health?.modelNames.length
    ? health.modelNames
    : ["effnetv2_s_fp32", "dinov2_vitb14_int8", "bioclip2_vitl14_int8"];
  const oodMethod = d.oodMethod ?? health?.calibration?.oodMethod ?? "neg_entropy";
  const oodThresh =
    d.oodThreshold ?? health?.calibration?.oodThreshold ?? health?.calibration?.oodNegEntropyThreshold ?? -2.179649;
  const oodVal = oodMethod === "neg_entropy" ? d.oodScore : (d.energyScore ?? d.oodScore);

  return (
    <section
      className="rounded-xl border border-border bg-card p-4 shadow-card"
      data-testid="decision-trace-rail"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="font-semibold text-foreground">{t.decisionTraceTitle}</span>
          <span className="font-mono text-[11px] text-muted-foreground tabular-readout">
            · {getDisplayLatencyMs(d).toLocaleString()} ms
          </span>
        </div>
        <button
          type="button"
          onClick={() => setOpen((o) => !o)}
          aria-expanded={open}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface-low px-3 py-1 text-xs font-semibold text-foreground hover:bg-accent"
        >
          <GitBranch className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
          {t.inspectReasoning}
          <ChevronDown className={`h-3.5 w-3.5 transition-transform ${open ? "rotate-180" : ""}`} strokeWidth={1.5} />
        </button>
      </div>

      <div className="mt-3 flex flex-wrap gap-2">
        {TRACE_STAGES.map((stage) => (
          <div
            key={stage.id}
            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface-low px-2.5 py-1.5 text-[11px] font-medium leading-normal text-foreground"
          >
            <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-status-confident-ink" strokeWidth={1.5} />
            <span className="whitespace-nowrap">{t[stage.titleKey]}</span>
          </div>
        ))}
      </div>

      {open && (
        <div className="mt-3 grid gap-2 border-t border-border pt-3 text-xs sm:grid-cols-3">
          <div className="rounded-md border border-border bg-surface-low p-2.5">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              {t.diagnosticsModels}
            </p>
            <div className="mt-1 flex flex-wrap gap-1 font-mono text-[10px]">
              <span className="rounded border border-trace-effnet/40 bg-trace-effnet-surface px-1.5 py-0.5 text-trace-effnet-ink">
                {models[0] ?? "effnetv2_s_fp32"}
              </span>
              <span className="rounded border border-trace-dinov2/40 bg-trace-dinov2-surface px-1.5 py-0.5 text-trace-dinov2-ink">
                {models[1] ?? "dinov2_vitb14_int8"}
              </span>
              <span className="rounded border border-trace-bioclip/40 bg-trace-bioclip-surface px-1.5 py-0.5 text-trace-bioclip-ink">
                {models[2] ?? "bioclip2_vitl14_int8"}
              </span>
            </div>
          </div>
          <div className="rounded-md border border-border bg-surface-low p-2.5">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              {oodMethod}
            </p>
            <p className="mt-1 font-mono text-[11px] tabular-readout text-foreground">
              {oodVal != null ? `${oodVal.toFixed(4)} vs ${oodThresh.toFixed(4)}` : `Threshold ${oodThresh.toFixed(4)}`}
            </p>
          </div>
          <div className="rounded-md border border-border bg-surface-low p-2.5">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              Grad-CAM / Filter
            </p>
            <p className="mt-1 font-mono text-[11px] text-foreground">
              {d.gradcamAvailable === false ? "ONNX-only (no Grad-CAM)" : d.gradcam ? "Overlay active" : "Skipped"}
              {d.cropFilter ? ` · ${d.cropFilter}` : ""}
            </p>
          </div>
        </div>
      )}
    </section>
  );
}
