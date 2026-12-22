import { useEffect, useRef, useState } from "react";
import { AlertCircle, Camera, CloudSun, ImageUp, MapPin, ScanLine, Sparkles } from "lucide-react";
import { CROPS } from "@/lib/agriscan-api";
import { localizeCropName, type T } from "@/lib/i18n";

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
  onFile: (f: File) => void;
  onScan: () => void;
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
  onFile,
  onScan,
  pickerTriggerRef,
}: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const camRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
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
    <section className="rounded-2xl border border-border bg-card p-4 shadow-card sm:p-5">
      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files); }}
        onClick={() => !preview && fileRef.current?.click()}
        className={`relative grid aspect-[4/3] place-items-center overflow-hidden rounded-xl border-2 border-dashed transition-colors ${drag ? "border-primary bg-primary/5" : "border-border bg-muted/50"} ${preview ? "" : "cursor-pointer"}`}
      >
        {preview ? (
          <>
            <img src={preview} alt="Leaf preview" className="h-full w-full object-cover" />
            {scanning && (
              <div className="absolute inset-0 bg-primary/20">
                <div className="scan-line absolute inset-x-0 h-1 bg-primary-glow shadow-glow" />
                <div className="absolute inset-0 scan-grid" />
              </div>
            )}
          </>
        ) : (
          <div className="px-6 text-center">
            <ImageUp className="mx-auto h-10 w-10 text-primary" />
            <p className="mt-3 font-display font-semibold">{t.uploadTitle}</p>
            <p className="text-sm text-muted-foreground">{t.uploadHint}</p>
          </div>
        )}
      </div>

      {precheckWarnings.length > 0 && (
        <div
          className="mt-3 rounded-xl border border-warning/40 bg-warning/10 p-3 text-xs text-foreground"
          data-testid="precheck-warnings"
        >
          <p className="flex items-center gap-1.5 font-semibold">
            <AlertCircle className="h-3.5 w-3.5 text-warning" />
            {t.precheckWarningTitle}
          </p>
          <ul className="mt-1 list-disc space-y-0.5 pl-4 text-muted-foreground">
            {precheckWarnings.map((k) => (
              <li key={k}>{t[k]}</li>
            ))}
          </ul>
        </div>
      )}

      <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => pick(e.target.files)} data-testid="file-input" />
      <input ref={camRef} type="file" accept="image/*" capture="environment" className="hidden" onChange={(e) => pick(e.target.files)} />
      <div className="mt-4 grid grid-cols-2 gap-2">
        <button type="button" onClick={() => fileRef.current?.click()} className="inline-flex items-center justify-center gap-2 rounded-lg border border-border bg-background px-3 py-2.5 text-sm font-medium hover:bg-accent">
          <ImageUp className="h-4 w-4" /> {preview ? t.replace : t.browse}
        </button>
        <button type="button" onClick={() => camRef.current?.click()} className="inline-flex items-center justify-center gap-2 rounded-lg border border-border bg-background px-3 py-2.5 text-sm font-medium hover:bg-accent">
          <Camera className="h-4 w-4" /> {t.camera}
        </button>
      </div>

      <div className="mt-3 grid gap-2.5 sm:grid-cols-2">
        <div>
          <label htmlFor="crop-select" className="mb-1 block text-xs font-medium text-muted-foreground">
            {t.cropLabel}
          </label>
          <select
            id="crop-select"
            data-testid="crop-select"
            value={crop}
            onChange={(e) => onCropChange(e.target.value)}
            disabled={scanning}
            className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm font-medium text-foreground focus:outline-none focus:ring-2 focus:ring-primary/40 disabled:opacity-50"
          >
            <option value="">{t.cropAuto}</option>
            {crops.map((c) => (
              <option key={c} value={c}>
                {localizeCropName(c, t.lang)}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="plot-id-input" className="mb-1 flex items-center gap-1 text-xs font-medium text-muted-foreground">
            <MapPin className="h-3 w-3" /> {t.plotIdLabel}
          </label>
          <input
            id="plot-id-input"
            data-testid="plot-id-input"
            type="text"
            value={plotId}
            onChange={(e) => onPlotIdChange?.(e.target.value)}
            disabled={scanning}
            placeholder={t.plotIdPlaceholder}
            className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-primary/40 disabled:opacity-50"
          />
        </div>
      </div>

      <div className="mt-3 flex flex-wrap gap-3 text-xs text-muted-foreground">
        <label className="inline-flex cursor-pointer items-center gap-1.5">
          <input
            type="checkbox"
            checked={useWeather}
            onChange={(e) => onUseWeatherChange?.(e.target.checked)}
            disabled={scanning}
            className="h-3.5 w-3.5 accent-primary"
          />
          <CloudSun className="h-3.5 w-3.5 text-primary" />
          <span>{t.weatherToggleLabel}</span>
        </label>
        <label className="inline-flex cursor-pointer items-center gap-1.5">
          <input
            type="checkbox"
            checked={includeGradcam}
            onChange={(e) => onIncludeGradcamChange?.(e.target.checked)}
            disabled={scanning}
            className="h-3.5 w-3.5 accent-primary"
          />
          <Sparkles className="h-3.5 w-3.5 text-primary" />
          <span>{t.gradcamToggleLabel}</span>
        </label>
      </div>

      <button
        type="button"
        onClick={onScan}
        disabled={!canScan || scanning}
        className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-primary px-4 py-3.5 font-display text-base font-semibold text-primary-foreground shadow-elegant transition-opacity disabled:opacity-50"
      >
        <ScanLine className={`h-5 w-5 ${scanning ? "animate-pulse" : ""}`} />
        {scanning ? t.scanning : t.scan}
      </button>
    </section>
  );
}
