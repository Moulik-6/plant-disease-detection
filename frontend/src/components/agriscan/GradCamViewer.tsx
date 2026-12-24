import { useState } from "react";
import { Info } from "lucide-react";

import type { T } from "@/lib/i18n";

export function GradCamViewer({
  t,
  original,
  heatmap,
  note,
  gradcamAvailable,
}: {
  t: T;
  original: string;
  heatmap: string | null;
  note?: string | null | undefined;
  gradcamAvailable?: boolean | null | undefined;
}) {
  const [mode, setMode] = useState<"slider" | "opacity" | "side">("slider");
  const [pos, setPos] = useState(50);
  const [opacity, setOpacity] = useState(65);

  const canDisplayHeatmap = Boolean(heatmap) && gradcamAvailable !== false;
  const fallbackText =
    note || (gradcamAvailable === false ? t.gradcamUnavailableCalm : t.noHeatmap);

  return (
    <section
      className="rounded-xl border border-border bg-card p-5 shadow-card"
      data-testid="gradcam-viewer"
    >
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <p className="font-display text-2xl tracking-tight text-foreground">{t.gradcam}</p>
        {canDisplayHeatmap && (
          <div className="flex rounded-lg border border-border bg-surface-low p-0.5 text-xs font-medium">
            {(["slider", "opacity", "side"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                aria-pressed={mode === m}
                className={`rounded-md px-3 py-1 leading-normal ${
                  mode === m ? "bg-card text-foreground shadow-card" : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {m === "slider" ? t.slider : m === "opacity" ? t.opacityMode : t.sideBySide}
              </button>
            ))}
          </div>
        )}
      </div>
      {!canDisplayHeatmap || !heatmap ? (
        <div
          className="flex items-start gap-2.5 rounded-lg border border-border bg-surface-low p-3.5 text-xs leading-relaxed text-muted-foreground"
          data-testid={gradcamAvailable === false ? "gradcam-unavailable-note" : undefined}
        >
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-primary" strokeWidth={1.5} />
          <p>{fallbackText}</p>
        </div>
      ) : mode === "side" ? (
        <div className="grid grid-cols-2 gap-3">
          {[
            [original, t.original],
            [heatmap, t.heatmap],
          ].map(([src, label]) => (
            <figure key={label}>
              <img
                src={src}
                alt={label}
                className="aspect-square w-full rounded-lg border border-border object-cover"
              />
              <figcaption className="mt-1.5 text-center font-mono text-[11px] text-muted-foreground">
                {label}
              </figcaption>
            </figure>
          ))}
        </div>
      ) : mode === "opacity" ? (
        <div className="space-y-3">
          <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-border">
            <img src={original} alt={t.original} className="absolute inset-0 h-full w-full object-cover" />
            <img
              src={heatmap}
              alt={t.heatmap}
              className="absolute inset-0 h-full w-full object-cover transition-opacity"
              style={{ opacity: opacity / 100 }}
            />
          </div>
          <label className="flex items-center gap-3 text-xs text-muted-foreground">
            <span className="shrink-0 font-medium">{t.overlayOpacity}</span>
            <input
              type="range"
              min={0}
              max={100}
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
              aria-label={t.overlayOpacity}
              className="h-1.5 w-full cursor-pointer accent-primary"
            />
            <span className="tabular-readout w-9 text-right font-mono font-semibold text-foreground">
              {opacity}%
            </span>
          </label>
        </div>
      ) : (
        <div className="relative aspect-square w-full select-none overflow-hidden rounded-lg border border-border">
          <img src={heatmap} alt={t.heatmap} className="absolute inset-0 h-full w-full object-cover" />
          <img
            src={original}
            alt={t.original}
            className="absolute inset-0 h-full w-full object-cover"
            style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
          />
          <div
            className="pointer-events-none absolute inset-y-0 w-0.5 bg-primary-glow shadow-glow"
            style={{ left: `${pos}%` }}
          >
            <span className="absolute top-1/2 left-1/2 grid h-8 w-8 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full border border-border bg-card text-xs font-bold text-foreground shadow-elegant">
              ↔
            </span>
          </div>
          <span className="absolute top-2 left-2 rounded border border-white/20 bg-black/75 px-2 py-0.5 font-mono text-[10px] text-white">
            {t.original}
          </span>
          <span className="absolute top-2 right-2 rounded border border-white/20 bg-black/75 px-2 py-0.5 font-mono text-[10px] text-white">
            {t.heatmap}
          </span>
          <input
            type="range"
            min={0}
            max={100}
            value={pos}
            onChange={(e) => setPos(Number(e.target.value))}
            aria-label="Compare slider"
            className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
          />
        </div>
      )}
    </section>
  );
}
