import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Camera,
  ChevronDown,
  CloudSun,
  ImageUp,
  MapPin,
  RefreshCw,
  ScanLine,
  Sparkles,
  Sprout,
  X,
} from "lucide-react";

import { CROPS } from "@/lib/agriscan-api";
import { type T } from "@/lib/i18n";
import { CropCombobox } from "./CropCombobox";

export type PrecheckWarningKey = "precheckDark" | "precheckBright" | "precheckBlurry" | "precheckLowGreen";

export async function analyzeImagePrecheck(file: File): Promise<PrecheckWarningKey[]> {
  if (typeof document === "undefined" || typeof URL === "undefined") return [];
  const url = URL.createObjectURL(file);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("decode failed"));
      el.src = url;
    });
    const size = 96;
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext?.("2d");
    if (!ctx) return [];
    ctx.drawImage(img, 0, 0, size, size);
    const { data } = ctx.getImageData(0, 0, size, size);

    const gray = new Float32Array(size * size);
    let lumaSum = 0;
    let brightCount = 0;
    let greenCount = 0;
    const total = size * size;

    for (let i = 0; i < total; i++) {
      const r = data[i * 4]!;
      const g = data[i * 4 + 1]!;
      const b = data[i * 4 + 2]!;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[i] = luma;
      lumaSum += luma;
      if (luma >= 248) brightCount++;
      const exg = (2 * g - r - b) / 255;
      if (exg > 0.07 || (g > r + 10 && g > b + 10)) greenCount++;
    }

    let edgeSum = 0;
    let edgeCount = 0;
    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const idx = y * size + x;
        const lap = Math.abs(4 * gray[idx]! - gray[idx - 1]! - gray[idx + 1]! - gray[idx - size]! - gray[idx + size]!);
        edgeSum += lap;
        edgeCount++;
      }
    }

    const meanLuma = lumaSum / total;
    const meanLap = edgeCount > 0 ? edgeSum / edgeCount : 99;
    const warnings: PrecheckWarningKey[] = [];
    if (meanLuma < 40) warnings.push("precheckDark");
    else if (meanLuma > 238 || brightCount / total > 0.55) warnings.push("precheckBright");
    if (meanLap < 4.5) warnings.push("precheckBlurry");
    if (greenCount / total < 0.04) warnings.push("precheckLowGreen");
    return warnings;
  } catch {
    return [];
  } finally {
    URL.revokeObjectURL(url);
  }
}

interface Props {
  t: T;
  preview: string | null;
  scanning: boolean;
  canScan: boolean;
  crop: string;
  crops?: readonly string[];
  onCropChange: (crop: string) => void;
  plotId?: string;
  onPlotIdChange?: (plotId: string) => void;
  useWeather?: boolean;
  onUseWeatherChange?: (v: boolean) => void;
  includeGradcam?: boolean;
  onIncludeGradcamChange?: (v: boolean) => void;
  gradcamDisabled?: boolean;
  gradcamDisabledReason?: string;
  collapsed?: boolean;
  onExpandCapture?: () => void;
  onFile: (f: File) => void;
  onScan: () => void;
  onLoadSample?: () => void;
  onClear?: () => void;
  pickerTriggerRef?: React.MutableRefObject<(() => void) | null>;
}

export function UploadZone({
  t,
  preview,
  scanning,
  canScan,
  crop,
  crops = CROPS,
  onCropChange,
  plotId = "",
  onPlotIdChange,
  useWeather = false,
  onUseWeatherChange,
  includeGradcam = true,
  onIncludeGradcamChange,
  gradcamDisabled = false,
  gradcamDisabledReason,
  collapsed = false,
  onExpandCapture,
  onFile,
  onScan,
  onLoadSample,
  onClear,
  pickerTriggerRef,
}: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const camRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [precheckWarnings, setPrecheckWarnings] = useState<PrecheckWarningKey[]>([]);

  useEffect(() => {
    if (pickerTriggerRef) {
      pickerTriggerRef.current = () => fileRef.current?.click();
    }
  }, [pickerTriggerRef]);

  const pick = (files: FileList | null) => {
    const f = files?.[0];
    if (f && f.type.startsWith("image/")) {
      setPrecheckWarnings([]);
      onFile(f);
      void analyzeImagePrecheck(f).then((w) => setPrecheckWarnings(w));
    }
  };

  return (
    <section className="rounded-xl border border-border-hairline bg-card p-3.5 shadow-card sm:p-5">
      <input
        ref={fileRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => pick(e.target.files)}
        data-testid="file-input"
      />
      <input
        ref={camRef}
        type="file"
        accept="image/*"
        capture="environment"
        className="hidden"
        onChange={(e) => pick(e.target.files)}
      />

      {/* Mobile auto-collapsed bar after a scan so the diagnosis renders above the fold */}
      {collapsed && (
        <div
          className="flex items-center justify-between gap-3 lg:hidden"
          data-testid="collapsed-capture-bar"
        >
          <div className="flex min-w-0 items-center gap-3">
            {preview ? (
              <img
                src={preview}
                alt={t.specimenReady}
                className="h-12 w-12 shrink-0 rounded-lg border border-border-hairline object-cover"
              />
            ) : (
              <span className="grid h-12 w-12 shrink-0 place-items-center rounded-lg border border-border-hairline bg-surface-low text-primary">
                <Sprout className="h-5 w-5" strokeWidth={1.5} />
              </span>
            )}
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold text-foreground">{t.specimenReady}</p>
              <p className="truncate text-xs text-muted-foreground">{crop || t.cropAuto}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={onExpandCapture}
            data-testid="scan-another-btn"
            className="inline-flex min-h-[44px] shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border border-border bg-surface-low px-3.5 py-2 text-xs font-semibold text-foreground hover:bg-accent"
          >
            <RefreshCw className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
            {t.scanAnother}
          </button>
        </div>
      )}

      {/* Full capture panel (always shown on desktop lg+, or on mobile when not collapsed) */}
      <div className={collapsed ? "hidden lg:block" : "block"}>
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            pick(e.dataTransfer.files);
          }}
          onClick={() => !preview && fileRef.current?.click()}
          className={`relative grid aspect-[16/10] place-items-center overflow-hidden rounded-lg border border-dashed sm:aspect-[4/3] ${
            drag ? "border-primary bg-accent" : "border-input bg-surface-low"
          } ${preview ? "" : "cursor-pointer"}`}
        >
          {/* Subtle corner guides */}
          <span aria-hidden="true" className="pointer-events-none absolute top-2.5 left-2.5 z-10 h-3 w-3 border-t-2 border-l-2 border-primary/60" />
          <span aria-hidden="true" className="pointer-events-none absolute top-2.5 right-2.5 z-10 h-3 w-3 border-t-2 border-r-2 border-primary/60" />
          <span aria-hidden="true" className="pointer-events-none absolute bottom-2.5 left-2.5 z-10 h-3 w-3 border-b-2 border-l-2 border-primary/60" />
          <span aria-hidden="true" className="pointer-events-none absolute bottom-2.5 right-2.5 z-10 h-3 w-3 border-b-2 border-r-2 border-primary/60" />

          {preview ? (
            <>
              <img src={preview} alt="Leaf preview" className="h-full w-full object-cover" />
              <span className="absolute top-3 left-3 z-20 inline-flex items-center gap-1.5 rounded border border-status-confident/40 bg-status-confident-surface px-2 py-0.5 text-xs font-semibold text-status-confident-ink">
                <span className="h-1.5 w-1.5 rounded-full bg-status-confident" />
                {t.specimenReady}
              </span>
              {onClear && !scanning && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setPrecheckWarnings([]);
                    onClear();
                  }}
                  aria-label={t.clearSampleBtn}
                  className="absolute top-3 right-3 z-20 grid h-8 w-8 cursor-pointer place-items-center rounded-md border border-border bg-card text-foreground hover:bg-surface-high"
                >
                  <X className="h-4 w-4" strokeWidth={1.5} />
                </button>
              )}
              {scanning && (
                <div className="pointer-events-none absolute inset-0 z-10 bg-primary/15">
                  <div className="scan-line absolute inset-0">
                    <div className="h-1 w-full bg-primary shadow-glow" />
                  </div>
                  <div className="scan-grid absolute inset-0" />
                </div>
              )}
            </>
          ) : (
            <div className="relative z-10 px-4 py-4 text-center">
              <span className="mx-auto grid h-11 w-11 place-items-center rounded-lg border border-border-hairline bg-card text-primary shadow-card">
                <ImageUp className="h-5 w-5" strokeWidth={1.5} />
              </span>
              <p className="mt-2.5 text-base font-semibold text-foreground sm:text-lg">{t.uploadTitle}</p>
              <p className="mt-0.5 text-xs text-muted-foreground">{t.uploadHint}</p>
              {onLoadSample && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onLoadSample();
                  }}
                  className="mt-3 inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-lg border border-border bg-card px-3.5 py-1.5 text-xs font-semibold text-foreground hover:bg-accent"
                >
                  <Sprout className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                  {t.loadSampleBtn}
                </button>
              )}
            </div>
          )}
        </div>

        {precheckWarnings.length > 0 && (
          <div
            className="mt-3 rounded-lg border border-status-uncertain/45 bg-status-uncertain-surface p-3 text-xs text-status-uncertain-ink"
            data-testid="precheck-warnings"
          >
            <p className="flex items-center gap-1.5 font-semibold leading-normal">
              <AlertCircle className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
              {t.precheckWarningTitle}
            </p>
            <ul className="mt-1 list-disc space-y-0.5 pl-4 leading-relaxed">
              {precheckWarnings.map((k) => (
                <li key={k}>{t[k]}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Camera-first primary button on mobile (< 640px), paired actions on desktop */}
        <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
          <button
            type="button"
            onClick={() => camRef.current?.click()}
            className="order-1 inline-flex min-h-[46px] cursor-pointer items-center justify-center gap-2 rounded-lg border border-primary bg-primary px-3 py-2 text-sm font-semibold text-primary-foreground hover:opacity-95 sm:order-2 sm:min-h-[40px] sm:border-border sm:bg-surface-low sm:font-medium sm:text-foreground sm:hover:bg-accent"
          >
            <Camera className="h-4 w-4 sm:text-primary" strokeWidth={1.5} />
            {t.camera}
          </button>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="order-2 inline-flex min-h-[44px] cursor-pointer items-center justify-center gap-2 rounded-lg border border-border bg-surface-low px-3 py-2 text-sm font-medium text-foreground hover:bg-accent sm:order-1 sm:min-h-[40px]"
          >
            <ImageUp className="h-4 w-4 text-primary" strokeWidth={1.5} />
            {preview ? t.replace : t.browse}
          </button>
        </div>

        <div className="mt-3">
          <label htmlFor="crop-select" className="mb-1 block text-xs font-medium text-muted-foreground">
            {t.cropLabel}
          </label>
          <CropCombobox
            id="crop-select"
            value={crop}
            crops={crops}
            onChange={onCropChange}
            disabled={scanning}
            t={t}
          />
        </div>

        {/* Secondary capture options tucked behind More options */}
        <div className="mt-3 border-t border-border-hairline pt-2.5">
          <button
            type="button"
            onClick={() => setOptionsOpen((o) => !o)}
            aria-expanded={optionsOpen}
            data-testid="more-options-toggle"
            className="flex w-full cursor-pointer items-center justify-between py-1 text-xs font-semibold text-muted-foreground hover:text-foreground"
          >
            <span>{t.moreOptions}</span>
            <ChevronDown
              className={`h-4 w-4 transition-transform ${optionsOpen ? "rotate-180" : ""}`}
              strokeWidth={1.5}
            />
          </button>

          {optionsOpen && (
            <div className="mt-2.5 space-y-3" data-testid="more-options-panel">
              <div>
                <label
                  htmlFor="plot-id-input"
                  className="mb-1 flex items-center gap-1 text-xs font-medium text-muted-foreground"
                >
                  <MapPin className="h-3 w-3" strokeWidth={1.5} /> {t.plotIdLabel}
                </label>
                <input
                  id="plot-id-input"
                  data-testid="plot-id-input"
                  type="text"
                  value={plotId}
                  onChange={(e) => onPlotIdChange?.(e.target.value)}
                  disabled={scanning}
                  placeholder={t.plotIdPlaceholder}
                  className="min-h-[38px] w-full rounded-lg border border-input bg-surface-low px-3 py-1.5 font-mono text-xs text-foreground placeholder:text-muted-foreground focus-visible:outline-2 focus-visible:outline-ring disabled:opacity-50"
                />
              </div>

              <div className="space-y-2 text-xs text-muted-foreground">
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={useWeather}
                    onChange={(e) => onUseWeatherChange?.(e.target.checked)}
                    disabled={scanning}
                    className="h-4 w-4 accent-primary"
                  />
                  <CloudSun className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                  <span className="text-foreground">{t.weatherToggleLabel}</span>
                </label>

                <div>
                  <label
                    className={`flex items-center gap-2 ${
                      gradcamDisabled ? "cursor-not-allowed opacity-70" : "cursor-pointer"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={gradcamDisabled ? false : includeGradcam}
                      onChange={(e) => onIncludeGradcamChange?.(e.target.checked)}
                      disabled={scanning || gradcamDisabled}
                      data-testid="gradcam-checkbox"
                      className="h-4 w-4 accent-primary"
                    />
                    <Sparkles className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                    <span className="text-foreground">{t.gradcamToggleLabel}</span>
                  </label>
                  {gradcamDisabled && (
                    <p
                      className="mt-0.5 pl-6 text-[11px] text-muted-foreground"
                      data-testid="gradcam-disabled-reason"
                    >
                      {gradcamDisabledReason || t.gradcamOnnxDisabled}
                    </p>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onScan}
          disabled={!canScan || scanning}
          className="mt-4 inline-flex min-h-[48px] w-full cursor-pointer items-center justify-center gap-2 rounded-lg bg-primary px-4 py-3 text-sm font-semibold text-primary-foreground shadow-elegant hover:opacity-95 disabled:border disabled:border-border disabled:bg-surface-high disabled:text-muted-foreground disabled:shadow-none"
        >
          <ScanLine className={`h-4 w-4 ${scanning ? "animate-pulse" : ""}`} strokeWidth={1.5} />
          {scanning ? t.scanning : t.scan}
        </button>
      </div>
    </section>
  );
}
