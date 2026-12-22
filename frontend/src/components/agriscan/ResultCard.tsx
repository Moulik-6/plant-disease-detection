import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  CloudRain,
  CloudSun,
  Droplets,
  Timer,
  Wind,
  XCircle,
} from "lucide-react";
import type { Diagnosis, Tier } from "@/lib/agriscan-api";
import { localizeConditionName, localizeCropName, localizeResultText, type T } from "@/lib/i18n";

export const tierStyles: Record<Tier, { banner: string; bar: string; text: string; stroke: string }> = {
  confident: { banner: "bg-success text-success-foreground", bar: "bg-success", text: "text-success", stroke: "stroke-success" },
  uncertain: { banner: "bg-warning text-warning-foreground", bar: "bg-warning", text: "text-warning", stroke: "stroke-warning" },
  not_recognised: { banner: "bg-destructive text-destructive-foreground", bar: "bg-destructive", text: "text-destructive", stroke: "stroke-destructive" },
};

const icons = { confident: CheckCircle2, uncertain: AlertTriangle, not_recognised: XCircle };

function ConfidenceRing({ value, tier }: { value: number; tier: Tier }) {
  const r = 44;
  const circ = 2 * Math.PI * r;
  const p = Math.max(0, Math.min(1, value));
  return (
    <div className="relative grid h-28 w-28 place-items-center">
      <svg viewBox="0 0 108 108" className="h-full w-full -rotate-90">
        <circle cx="54" cy="54" r={r} className="stroke-muted" strokeWidth="9" fill="none" />
        <circle
          cx="54"
          cy="54"
          r={r}
          className={`${tierStyles[tier].stroke} transition-all duration-700`}
          strokeWidth="9"
          fill="none"
          strokeLinecap="round"
          strokeDasharray={`${circ * p} ${circ}`}
        />
      </svg>
      <p className="absolute font-display text-2xl font-bold tabular-nums">{Math.round(p * 100)}%</p>
    </div>
  );
}

function severityBarClass(tier: string): string {
  switch (tier.toLowerCase()) {
    case "healthy":
      return "bg-success";
    case "mild":
      return "bg-warning";
    case "moderate":
    case "severe":
      return "bg-destructive";
    default:
      return "bg-slate";
  }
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
  const sev = d.severity;
  const wx = d.weather;

  return (
    <section className="overflow-hidden rounded-2xl border border-border bg-card shadow-card" data-testid="result">
      <div className={`flex items-center justify-between gap-2 px-5 py-3 font-display text-sm font-semibold ${s.banner}`}>
        <span className="flex items-center gap-2">
          <Icon className="h-5 w-5 shrink-0" /> {localized.banner}
        </span>
        {(d.oodScore != null || d.energyScore != null) && (
          <span className="rounded-full bg-black/15 px-2.5 py-0.5 text-xs font-medium tabular-nums">
            {d.oodMethod === "neg_entropy" && d.oodScore != null
              ? `H = ${d.oodScore.toFixed(2)}`
              : `E = ${(d.energyScore ?? d.oodScore ?? 0).toFixed(2)}`}
          </span>
        )}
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
          <ConfidenceRing value={d.confidence} tier={d.tier} />
          <p className="mt-1 text-xs text-muted-foreground">{t.confidence}</p>
        </div>
      </div>

      {(sev || wx) && (
        <div className="grid gap-3 border-t border-border bg-muted/30 p-4 sm:grid-cols-2">
          {sev && (
            <div className="rounded-xl border border-border bg-card p-3.5" data-testid="severity-gauge">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  <Activity className="h-3.5 w-3.5 text-primary" />
                  {t.severityLabel}
                </span>
                <span className="rounded-full bg-muted px-2 py-0.5 text-xs font-bold uppercase text-foreground">
                  {sev.tier}
                </span>
              </div>
              {sev.affectedAreaPct != null && (
                <div className="mt-2.5">
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="text-muted-foreground">{t.affectedArea}</span>
                    <span className="font-semibold tabular-nums">{sev.affectedAreaPct.toFixed(1)}%</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-muted">
                    <div
                      className={`h-full rounded-full ${severityBarClass(sev.tier)}`}
                      style={{ width: `${Math.min(100, Math.max(4, sev.affectedAreaPct))}%` }}
                    />
                  </div>
                </div>
              )}
              <p className="mt-2 text-[11px] leading-snug text-muted-foreground">
                {sev.note || t.severityProxyNote}
              </p>
            </div>
          )}

          {wx && (
            <div className="rounded-xl border border-border bg-card p-3.5" data-testid="weather-pill">
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  <CloudSun className="h-3.5 w-3.5 text-primary" />
                  {t.weatherTitle}
                </span>
                {wx.available && wx.spraySafe !== null && (
                  <span
                    className={`rounded-full px-2 py-0.5 text-xs font-semibold ${
                      wx.spraySafe
                        ? "bg-success/15 text-success"
                        : "bg-warning/20 text-warning-foreground"
                    }`}
                  >
                    {wx.spraySafe ? t.spraySafeBadge : t.sprayHoldBadge}
                  </span>
                )}
              </div>
              {wx.available && (
                <div className="mt-2 flex flex-wrap gap-2 text-xs text-muted-foreground">
                  {wx.maxPrecipProb24h != null && (
                    <span className="inline-flex items-center gap-1 rounded-md bg-muted px-2 py-0.5 tabular-nums">
                      <CloudRain className="h-3 w-3" /> {t.rainLabel}: {wx.maxPrecipProb24h}%
                    </span>
                  )}
                  {wx.maxWindKmh24h != null && (
                    <span className="inline-flex items-center gap-1 rounded-md bg-muted px-2 py-0.5 tabular-nums">
                      <Wind className="h-3 w-3" /> {t.windLabel}: {wx.maxWindKmh24h} km/h
                    </span>
                  )}
                  {wx.maxHumidity48h != null && (
                    <span className="inline-flex items-center gap-1 rounded-md bg-muted px-2 py-0.5 tabular-nums">
                      <Droplets className="h-3 w-3" /> {t.humidityLabel}: {wx.maxHumidity48h}%
                    </span>
                  )}
                  {(wx.fungalRiskAlert || wx.blightConducive48h) && (
                    <span className="inline-flex items-center gap-1 rounded-md bg-warning/20 px-2 py-0.5 font-semibold text-warning-foreground">
                      {t.blightRiskBadge}
                    </span>
                  )}
                </div>
              )}
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{wx.sprayAdvice}</p>
            </div>
          )}
        </div>
      )}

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
                <span>{localizeCropName(cand.crop, t.lang)}</span>
                <span className="tabular-nums text-muted-foreground">({Math.round(cand.probability * 100)}%)</span>
              </button>
            ))}
            {onConfirmCrop && (
              <button
                type="button"
                disabled={scanning}
                onClick={() => onConfirmCrop("")}
                className="inline-flex items-center rounded-lg border border-transparent px-2.5 py-1.5 text-xs font-medium text-muted-foreground hover:text-foreground disabled:opacity-50"
              >
                {t.confirmCropKeepAuto}
              </button>
            )}
          </div>
        </div>
      )}

      {d.top3.length > 0 && (
        <div className="border-t border-border p-5">
          <p className="mb-3 font-display text-sm font-semibold">{t.differentials}</p>
          <ul className="space-y-3">
            {d.top3.map((x, i) => {
              const displayLabel =
                t.lang !== "en" && x.crop && x.condition
                  ? `${localizeCropName(x.crop, t.lang)} · ${localizeConditionName(x.condition, t.lang)}`
                  : x.label;
              return (
                <li key={`${x.className ?? x.label}-${i}`}>
                  <div className="mb-1 flex justify-between gap-2 text-sm">
                    <span className="min-w-0 truncate font-medium" title={displayLabel}>
                      {displayLabel}
                    </span>
                    <span className="shrink-0 font-semibold tabular-nums">{(x.confidence * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-2.5 overflow-hidden rounded-full bg-muted">
                    <div
                      className={`h-full rounded-full transition-all duration-700 ${i === 0 ? s.bar : "bg-slate"}`}
                      style={{ width: `${Math.max(2, x.confidence * 100)}%` }}
                    />
                  </div>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </section>
  );
}
