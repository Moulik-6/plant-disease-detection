import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  CloudRain,
  CloudSun,
  Droplets,
  Square,
  Timer,
  Volume2,
  Wind,
  XCircle,
} from "lucide-react";
import { useEffect, useState } from "react";

import { getDisplayLatencyMs, type Diagnosis, type Tier } from "@/lib/agriscan-api";
import {
  localizeConditionName,
  localizeCropName,
  localizeResultText,
  translateStandardText,
  type Lang,
  type T,
} from "@/lib/i18n";

export const tierStyles: Record<
  Tier,
  { banner: string; bar: string; text: string; stroke: string }
> = {
  confident: {
    banner: "bg-status-confident-surface text-status-confident-ink border-b border-status-confident/35",
    bar: "bg-status-confident",
    text: "text-status-confident-ink",
    stroke: "stroke-status-confident",
  },
  uncertain: {
    banner: "bg-status-uncertain-surface text-status-uncertain-ink border-b border-status-uncertain/35",
    bar: "bg-status-uncertain",
    text: "text-status-uncertain-ink",
    stroke: "stroke-status-uncertain",
  },
  not_recognised: {
    banner: "bg-status-ood-surface text-status-ood-ink border-b border-status-ood/35",
    bar: "bg-status-ood",
    text: "text-status-ood-ink",
    stroke: "stroke-status-ood",
  },
};

const icons = { confident: CheckCircle2, uncertain: AlertTriangle, not_recognised: XCircle };

const SPEECH_LOCALE: Record<Lang, string> = {
  en: "en-IN",
  te: "te-IN",
  hi: "hi-IN",
};

function ConfidenceRing({ value, tier }: { value: number; tier: Tier }) {
  const r = 42;
  const circ = 2 * Math.PI * r;
  const p = Math.max(0, Math.min(1, value));
  const pctInt = Math.round(p * 100);

  return (
    <div className="relative grid h-20 w-20 shrink-0 place-items-center sm:h-24 sm:w-24">
      <svg viewBox="0 0 104 104" className="h-full w-full -rotate-90" aria-hidden="true">
        <circle cx="52" cy="52" r={r} className="stroke-surface-high" strokeWidth="7" fill="none" />
        <circle
          cx="52"
          cy="52"
          r={r}
          className={tierStyles[tier].stroke}
          strokeWidth="7"
          fill="none"
          strokeLinecap="butt"
          strokeDasharray={`${circ * p} ${circ}`}
        />
      </svg>
      <p
        className="tabular-readout absolute font-mono text-lg font-bold text-foreground sm:text-xl"
        data-testid="confidence-percent"
      >
        {pctInt}%
      </p>
    </div>
  );
}

function severityBarClass(tier: string): string {
  switch (tier.toLowerCase()) {
    case "healthy":
      return "bg-status-confident";
    case "mild":
      return "bg-status-uncertain";
    case "moderate":
    case "severe":
      return "bg-status-ood";
    default:
      return "bg-slate";
  }
}

export function ResultCard({
  t,
  d,
  specimenPreview,
  onConfirmCrop,
  scanning,
}: {
  t: T;
  d: Diagnosis;
  specimenPreview?: string | null;
  onConfirmCrop?: (crop: string) => void;
  scanning?: boolean;
}) {
  const [speaking, setSpeaking] = useState(false);
  const [top3MobileOpen, setTop3MobileOpen] = useState(false);
  const [isMobile, setIsMobile] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(max-width: 639px)");
    const update = () => setIsMobile(mq.matches);
    update();
    mq.addEventListener?.("change", update);
    return () => mq.removeEventListener?.("change", update);
  }, []);

  useEffect(() => {
    setSpeaking(false);
    setTop3MobileOpen(false);
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel?.();
    }
  }, [d]);

  const s = tierStyles[d.tier];
  const Icon = icons[d.tier];
  const localized = localizeResultText(d, t);
  const showCropPrompt = Boolean(d.needsCropConfirmation && d.candidateCrops && d.candidateCrops.length > 0);
  const sev = d.severity;
  const wx = d.weather;
  const displayLatency = getDisplayLatencyMs(d);

  const hasSpeechApi =
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof window.SpeechSynthesisUtterance !== "undefined";

  const toggleVerdictSpeech = () => {
    if (!hasSpeechApi) return;
    const synth = window.speechSynthesis;
    if (speaking) {
      synth.cancel();
      setSpeaking(false);
      return;
    }
    const symptomLines = d.advisory.symptomsToVerify.slice(0, 2);
    const spoken = [
      `${localized.crop}. ${localized.disease}. ${Math.round(d.confidence * 100)}%.`,
      d.advisory.summary,
      ...symptomLines,
    ]
      .filter(Boolean)
      .join(" ");

    synth.cancel();
    const utterance = new window.SpeechSynthesisUtterance(spoken);
    utterance.lang = SPEECH_LOCALE[t.lang];
    const voices = synth.getVoices?.() ?? [];
    const matched = voices.find((v) => v.lang.toLowerCase().startsWith(t.lang));
    if (matched) utterance.voice = matched;
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = () => setSpeaking(false);
    setSpeaking(true);
    synth.speak(utterance);
  };

  const showTop3Body = !isMobile || top3MobileOpen;

  return (
    <section
      className="overflow-hidden rounded-xl border border-border-hairline bg-card shadow-card"
      data-testid="result"
    >
      <div className={`flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-sm font-semibold sm:px-5 ${s.banner}`}>
        <span className="flex min-w-0 items-center gap-2 leading-normal">
          <Icon className="h-4 w-4 shrink-0" strokeWidth={1.5} />
          <span className="min-w-0">{localized.banner}</span>
        </span>
        {hasSpeechApi && (
          <button
            type="button"
            onClick={toggleVerdictSpeech}
            data-testid="result-tts-button"
            className={`inline-flex min-h-[34px] shrink-0 cursor-pointer items-center gap-1.5 rounded-lg border px-3 py-1 text-xs font-semibold ${
              speaking
                ? "border-primary bg-primary text-primary-foreground"
                : "border-border bg-card text-foreground hover:bg-surface-high"
            }`}
          >
            {speaking ? <Square className="h-3 w-3" strokeWidth={1.5} /> : <Volume2 className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />}
            {speaking ? t.ttsStop : t.ttsListen}
          </button>
        )}
      </div>

      <div className="grid gap-4 p-4 sm:grid-cols-[1fr_auto] sm:items-center sm:gap-5 sm:p-5">
        <div className="flex min-w-0 items-start gap-4">
          {specimenPreview && (
            <div className="hidden h-20 w-20 shrink-0 overflow-hidden rounded-lg border border-border-hairline bg-surface-low sm:block">
              <img src={specimenPreview} alt={localized.crop} className="h-full w-full object-cover" />
            </div>
          )}

          <div className="min-w-0 space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-sm font-semibold text-muted-foreground">{localized.crop}</p>
              {d.cropFilter && (
                <span className="rounded border border-primary/35 bg-accent px-2 py-0.5 text-[11px] font-semibold text-accent-foreground">
                  {t.cropFilteredBadge}
                </span>
              )}
            </div>

            <h2 className={`text-2xl font-bold leading-snug tracking-tight sm:text-3xl ${s.text}`}>
              {localized.disease}
            </h2>

            <div className="flex flex-wrap items-center gap-2 pt-1">
              <span className="tabular-readout inline-flex items-center gap-1.5 rounded-md border border-border-hairline bg-surface-low px-2.5 py-1 font-mono text-xs font-medium text-muted-foreground">
                <Timer className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                <span>{t.latency}:</span>
                <span className="font-semibold text-foreground">{displayLatency.toLocaleString()}</span>
                <span>ms</span>
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-3 sm:flex-col sm:gap-1">
          <ConfidenceRing value={d.confidence} tier={d.tier} />
          <p className="text-xs font-medium text-muted-foreground">{t.confidence}</p>
        </div>
      </div>

      {!!d.votes?.length && (
        <details className="border-t border-border p-4 text-sm">
          <summary className="cursor-pointer font-semibold">{t.matching} · {d.votes.filter(v => v.agrees).length}/{d.votes.length}</summary>
          {d.votes.map((v,i) => <div className="mt-2 flex flex-wrap justify-between gap-2" key={i}>
            <span className="break-all">{v.model}</span>
            <strong>{localizeCropName(v.crop,t.lang)} · {localizeConditionName(v.condition,t.lang)}</strong>
          </div>)}
        </details>
      )}
      {(sev || wx) && (
        <div
          className={`grid gap-3 border-t border-border-hairline bg-surface-low p-4 ${
            sev && wx ? "sm:grid-cols-2" : "grid-cols-1"
          }`}
        >
          {sev && (
            <div className="rounded-lg border border-border-hairline bg-card p-3.5" data-testid="severity-gauge">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-1.5 text-xs font-semibold text-muted-foreground">
                  <Activity className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                  {t.severityLabel}
                </span>
                <span className="rounded border border-border-hairline bg-surface-low px-2 py-0.5 text-xs font-semibold capitalize text-foreground">
                  {sev.tier}
                </span>
              </div>
              {sev.affectedAreaPct != null && (
                <div className="mt-2.5">
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="text-muted-foreground">{t.affectedArea}</span>
                    <span className="tabular-readout font-mono font-semibold text-foreground">
                      {sev.affectedAreaPct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-surface-high">
                    <div
                      className={`h-full rounded-full ${severityBarClass(sev.tier)}`}
                      style={{ width: `${Math.min(100, Math.max(4, sev.affectedAreaPct))}%` }}
                    />
                  </div>
                </div>
              )}
              <p className="mt-2 text-xs leading-snug text-muted-foreground">
                {sev.note ? translateStandardText(sev.note, t.lang).text : t.severityHintPlain}
              </p>
              {sev.experimental && <details className="mt-3 border-t border-border pt-3 text-sm">
                <summary className="cursor-pointer font-semibold">{t.spotMap}</summary>
                <figure className="mt-3 flex flex-wrap items-center gap-4">
                  <img src={sev.experimental.mask} width="160" height="160" alt={t.spotMap} className="max-w-full rounded-lg"/>
                  <figcaption className="min-w-36 flex-1">
                    <p>{t.spotMap} · {sev.experimental.area}%</p>
                    <p>{t.colorEstimate} · {sev.experimental.baseline}%</p>
                    <p className="mt-2 text-xs text-muted-foreground">{t.spotHint}</p>
                  </figcaption>
                </figure>
              </details>}
            </div>
          )}

          {wx && (
            <div className="rounded-lg border border-border-hairline bg-card p-3.5" data-testid="weather-pill">
              <div className="flex flex-wrap items-center justify-between gap-1.5">
                <span className="flex items-center gap-1.5 text-xs font-semibold text-muted-foreground">
                  <CloudSun className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                  {t.weatherTitle}
                </span>
                {wx.available && wx.spraySafe !== null && (
                  <span
                    className={`rounded border px-2 py-0.5 text-xs font-semibold ${
                      wx.spraySafe
                        ? "border-status-confident/35 bg-status-confident-surface text-status-confident-ink"
                        : "border-status-uncertain/35 bg-status-uncertain-surface text-status-uncertain-ink"
                    }`}
                  >
                    {wx.spraySafe ? t.spraySafeBadge : t.sprayHoldBadge}
                  </span>
                )}
              </div>
              {wx.available && (
                <div className="tabular-readout mt-2 flex flex-wrap gap-1.5 font-mono text-[11px] text-muted-foreground">
                  {wx.maxPrecipProb24h != null && (
                    <span className="inline-flex items-center gap-1 rounded border border-border-hairline bg-surface-low px-2 py-0.5">
                      <CloudRain className="h-3 w-3 text-primary" strokeWidth={1.5} /> {t.rainLabel}: {wx.maxPrecipProb24h}%
                    </span>
                  )}
                  {wx.maxWindKmh24h != null && (
                    <span className="inline-flex items-center gap-1 rounded border border-border-hairline bg-surface-low px-2 py-0.5">
                      <Wind className="h-3 w-3 text-primary" strokeWidth={1.5} /> {t.windLabel}: {wx.maxWindKmh24h} km/h
                    </span>
                  )}
                  {wx.maxHumidity48h != null && (
                    <span className="inline-flex items-center gap-1 rounded border border-border-hairline bg-surface-low px-2 py-0.5">
                      <Droplets className="h-3 w-3 text-primary" strokeWidth={1.5} /> {t.humidityLabel}: {wx.maxHumidity48h}%
                    </span>
                  )}
                  {(wx.fungalRiskAlert || wx.blightConducive48h) && (
                    <span className="inline-flex items-center gap-1 rounded border border-status-uncertain/35 bg-status-uncertain-surface px-2 py-0.5 font-sans font-semibold text-status-uncertain-ink">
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
        <div className="border-t border-border-hairline bg-status-uncertain-surface px-5 py-4" data-testid="crop-confirmation">
          <p className="text-sm font-semibold text-status-uncertain-ink">{t.confirmCropTitle}</p>
          <p className="mt-1 text-xs leading-normal text-foreground">{t.confirmCropHint}</p>
          <div className="mt-2.5 flex flex-wrap gap-2">
            {d.candidateCrops!.map((cand) => (
              <button
                key={cand.crop}
                type="button"
                disabled={scanning || !onConfirmCrop}
                onClick={() => onConfirmCrop?.(cand.crop)}
                className="inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-md border border-border bg-card px-3 py-1.5 text-xs font-semibold leading-normal text-foreground hover:bg-accent disabled:opacity-50"
              >
                <span>{localizeCropName(cand.crop, t.lang)}</span>
                <span className="tabular-readout font-mono text-muted-foreground">
                  ({Math.round(cand.probability * 100)}%)
                </span>
              </button>
            ))}
            {onConfirmCrop && (
              <button
                type="button"
                disabled={scanning}
                onClick={() => onConfirmCrop("")}
                className="inline-flex cursor-pointer items-center rounded-md border border-transparent px-2.5 py-1.5 text-xs font-medium text-muted-foreground hover:text-foreground disabled:opacity-50"
              >
                {t.confirmCropKeepAuto}
              </button>
            )}
          </div>
        </div>
      )}

      {d.top3.length > 0 && (
        <div className="border-t border-border-hairline p-4 sm:p-5">
          {isMobile ? (
            <button
              type="button"
              onClick={() => setTop3MobileOpen((o) => !o)}
              aria-expanded={top3MobileOpen}
              className="flex min-h-[40px] w-full cursor-pointer items-center justify-between text-left text-sm font-semibold text-foreground"
            >
              <span>{t.differentials} ({d.top3.length})</span>
              <ChevronDown
                className={`h-4 w-4 text-muted-foreground transition-transform ${top3MobileOpen ? "rotate-180" : ""}`}
                strokeWidth={1.5}
              />
            </button>
          ) : (
            <p className="mb-3 text-xs font-semibold text-muted-foreground">{t.differentials}</p>
          )}

          {showTop3Body && (
            <ul className={`space-y-3 ${isMobile ? "mt-3" : ""}`}>
              {d.top3.map((x, i) => {
                const displayLabel =
                  t.lang !== "en" && x.crop && x.condition
                    ? `${localizeCropName(x.crop, t.lang)} · ${localizeConditionName(x.condition, t.lang)}`
                    : x.label;
                return (
                  <li key={`${x.className ?? x.label}-${i}`}>
                    <div className="mb-1 flex justify-between gap-2 text-sm leading-normal">
                      <span className="min-w-0 truncate font-medium text-foreground" title={displayLabel}>
                        {displayLabel}
                      </span>
                      <span className="tabular-readout shrink-0 font-mono text-xs font-semibold text-foreground">
                        {(x.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-surface-high">
                      <div
                        className={`h-full rounded-full ${i === 0 ? s.bar : "bg-slate"}`}
                        style={{ width: `${Math.max(2, x.confidence * 100)}%` }}
                      />
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
