import { AlertTriangle, CheckCircle2, Timer, XCircle } from "lucide-react";
import type { Diagnosis, Tier } from "@/lib/agriscan-api";
import { localizeResultText, type T } from "@/lib/i18n";

export const tierStyles: Record<Tier, { banner: string; bar: string; text: string; stroke: string }> = {
  confident: { banner: "bg-success text-success-foreground", bar: "bg-success", text: "text-success", stroke: "stroke-success" },
  uncertain: { banner: "bg-warning text-warning-foreground", bar: "bg-warning", text: "text-warning", stroke: "stroke-warning" },
  not_recognised: { banner: "bg-destructive text-destructive-foreground", bar: "bg-destructive", text: "text-destructive", stroke: "stroke-destructive" },
};

const icons = { confident: CheckCircle2, uncertain: AlertTriangle, not_recognised: XCircle };

function Gauge({ value, tier }: { value: number; tier: Tier }) {
  const r = 52, c = Math.PI * r;
  const p = Math.max(0, Math.min(1, value));
  return (
    <div className="relative w-40">
      <svg viewBox="0 0 120 68" className="w-full">
        <path d="M8 60a52 52 0 0 1 104 0" className="stroke-muted" strokeWidth="10" fill="none" strokeLinecap="round" />
        <path d="M8 60a52 52 0 0 1 104 0" className={`${tierStyles[tier].stroke} transition-all duration-700`} strokeWidth="10" fill="none" strokeLinecap="round" strokeDasharray={`${c * p} ${c}`} />
      </svg>
      <p className="absolute inset-x-0 bottom-0 text-center font-display text-3xl font-bold tabular-nums">{Math.round(p * 100)}%</p>
    </div>
  );
}

export function ResultCard({
  t,
  d,
  onConfirmCrop,
  scanning,
}: {
  t: T;
  d: Diagnosis;
  onConfirmCrop?: (crop: string) => void;
  scanning?: boolean;
}) {
  const s = tierStyles[d.tier];
  const Icon = icons[d.tier];
  const localized = localizeResultText(d, t);
  const showCropPrompt = Boolean(d.needsCropConfirmation && d.candidateCrops && d.candidateCrops.length > 0);
  return (
    <section className="overflow-hidden rounded-2xl border border-border bg-card shadow-card" data-testid="result">
      <div className={`flex items-center gap-2 px-5 py-3 font-display text-sm font-semibold ${s.banner}`}>
        <Icon className="h-5 w-5 shrink-0" /> {localized.banner}
      </div>
      <div className="grid gap-5 p-5 sm:grid-cols-[1fr_auto] sm:items-center">
        <div className="min-w-0 space-y-3">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">{t.crop}</p>
            <div className="flex flex-wrap items-center gap-2">
              <p className="font-display text-xl font-semibold">{localized.crop}</p>
              {d.cropFilter && (
                <span className="rounded-full bg-primary/10 px-2 py-0.5 text-xs font-medium text-primary">
                  {t.cropFilteredBadge}
                </span>
              )}
            </div>
          </div>
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">{t.disease}</p>
            <p className={`font-display text-2xl font-bold ${s.text}`}>{localized.disease}</p>
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-muted px-2.5 py-1 text-xs font-medium tabular-nums">
            <Timer className="h-3.5 w-3.5" /> {t.latency}: {d.latencyMs} ms
          </span>
        </div>
        <div className="flex flex-col items-center">
          <Gauge value={d.confidence} tier={d.tier} />
          <p className="mt-1 text-xs text-muted-foreground">{t.confidence}</p>
        </div>
      </div>
      {showCropPrompt && (
        <div className="border-t border-border bg-warning/10 px-5 py-4" data-testid="crop-confirmation">
          <p className="font-display text-sm font-semibold text-foreground">{t.confirmCropTitle}</p>
          <p className="mt-1 text-xs text-muted-foreground">{t.confirmCropHint}</p>
          <div className="mt-2.5 flex flex-wrap gap-2">
            {d.candidateCrops!.map((cand) => (
              <button
                key={cand.crop}
                type="button"
                disabled={scanning || !onConfirmCrop}
                onClick={() => onConfirmCrop?.(cand.crop)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-background px-3 py-1.5 text-xs font-semibold hover:bg-accent disabled:opacity-50"
              >
                <span>{cand.crop}</span>
                <span className="text-muted-foreground tabular-nums">({Math.round(cand.probability * 100)}%)</span>
              </button>
            ))}
          </div>
        </div>
      )}
      {d.top3.length > 0 && (
        <div className="border-t border-border p-5">
          <p className="mb-3 font-display text-sm font-semibold">{t.differentials}</p>
          <ul className="space-y-3">
            {d.top3.map((x, i) => (
              <li key={`${x.className ?? x.label}-${i}`}>
                <div className="mb-1 flex justify-between gap-2 text-sm">
                  <span className="min-w-0 truncate font-medium" title={x.label}>
                    {x.label}
                  </span>
                  <span className="shrink-0 font-semibold tabular-nums">{(x.confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="h-2.5 overflow-hidden rounded-full bg-muted">
                  <div className={`h-full rounded-full transition-all duration-700 ${i === 0 ? s.bar : "bg-slate"}`} style={{ width: `${Math.max(2, x.confidence * 100)}%` }} />
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}
