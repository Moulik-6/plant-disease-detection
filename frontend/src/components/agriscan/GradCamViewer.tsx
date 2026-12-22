import { useState } from "react";
import type { T } from "@/lib/i18n";

export function GradCamViewer({
  t,
  original,
  heatmap,
  note,
}: {
  t: T;
  original: string;
  heatmap: string | null;
  note?: string | null | undefined;
}) {
  const [mode, setMode] = useState<"slider" | "opacity" | "side">("slider");
  const [pos, setPos] = useState(50);
  const [opacity, setOpacity] = useState(65);

  return (
    <section className="rounded-2xl border border-border bg-card p-5 shadow-card" data-testid="gradcam-viewer">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <p className="font-display text-sm font-semibold">{t.gradcam}</p>
        <div className="flex rounded-lg bg-muted p-0.5 text-xs font-medium">
          {(["slider", "opacity", "side"] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setMode(m)}
              aria-pressed={mode === m}
              className={`rounded-md px-2.5 py-1 ${mode === m ? "bg-card shadow-sm" : "text-muted-foreground"}`}
            >
              {m === "slider" ? t.slider : m === "opacity" ? t.opacityMode : t.sideBySide}
            </button>
          ))}
        </div>
      </div>
      {!heatmap ? (
        <p className="text-sm text-muted-foreground">{note || t.noHeatmap}</p>
      ) : mode === "side" ? (
        <div className="grid grid-cols-2 gap-3">
          {[[original, t.original], [heatmap, t.heatmap]].map(([src, label]) => (
            <figure key={label}>
              <img src={src} alt={label} className="aspect-square w-full rounded-xl object-cover" />
              <figcaption className="mt-1.5 text-center text-xs text-muted-foreground">{label}</figcaption>
            </figure>
          ))}
        </div>
      ) : mode === "opacity" ? (
        <div className="space-y-3">
          <div className="relative aspect-square w-full overflow-hidden rounded-xl">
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
            <span className="w-9 text-right font-semibold tabular-nums text-foreground">{opacity}%</span>
          </label>
        </div>
      ) : (
        <div className="relative aspect-square w-full select-none overflow-hidden rounded-xl">
          <img src={heatmap} alt={t.heatmap} className="absolute inset-0 h-full w-full object-cover" />
          <img
            src={original}
            alt={t.original}
            className="absolute inset-0 h-full w-full object-cover"
            style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
          />
          <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-card shadow-glow" style={{ left: `${pos}%` }}>
            <span className="absolute top-1/2 left-1/2 grid h-8 w-8 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-card text-xs font-bold text-foreground shadow-elegant">↔</span>
          </div>
          <span className="absolute top-2 left-2 rounded bg-foreground/70 px-2 py-0.5 text-xs text-background">{t.original}</span>
          <span className="absolute top-2 right-2 rounded bg-foreground/70 px-2 py-0.5 text-xs text-background">{t.heatmap}</span>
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
