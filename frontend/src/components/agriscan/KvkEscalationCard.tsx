import { Check, Copy, Printer, Share2, UserCheck } from "lucide-react";
import { useState } from "react";

import type { Diagnosis } from "@/lib/agriscan-api";
import type { T } from "@/lib/i18n";

interface Props {
  t: T;
  d: Diagnosis;
  plotId?: string;
}

export function buildKvkSummaryText(d: Diagnosis, plotId?: string): string {
  const lines = [
    "AgriScan KVK / Agronomist Scouting Packet",
    `Status: ${d.status || d.tier} (${Math.round(d.confidence * 100)}%)`,
    `Top Match: ${d.crop} — ${d.disease}`,
  ];
  if (plotId?.trim()) lines.push(`Plot ID: ${plotId.trim()}`);
  if (d.oodMethod === "neg_entropy" && d.oodScore != null) {
    lines.push(`Neg-Entropy OOD Score: ${d.oodScore.toFixed(4)} (threshold -2.1796)`);
  } else if (d.energyScore != null) {
    lines.push(`Energy OOD Score: ${d.energyScore.toFixed(2)}`);
  }
  if (d.top3.length > 0) {
    lines.push(
      `Top-3 Differentials: ${d.top3.map((x) => `${x.label} (${(x.confidence * 100).toFixed(1)}%)`).join("; ")}`,
    );
  }
  if (d.weather?.available) {
    lines.push(`Weather: ${d.weather.sprayAdvice}`);
  }
  if (d.advisory.summary) {
    lines.push(`Summary: ${d.advisory.summary}`);
  }
  lines.push(`Note: ${d.caution}`);
  return lines.join("\n");
}

export function KvkEscalationCard({ t, d, plotId }: Props) {
  const [copied, setCopied] = useState(false);
  const summaryText = buildKvkSummaryText(d, plotId);
  const canShare = typeof navigator !== "undefined" && typeof navigator.share === "function";

  const onCopy = async () => {
    try {
      await navigator.clipboard?.writeText(summaryText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  const onShare = async () => {
    if (!canShare) return;
    try {
      await navigator.share({
        title: `AgriScan KVK Escalation — ${d.crop}`,
        text: summaryText,
      });
    } catch {
      // User dismissed native share sheet
    }
  };

  return (
    <section
      className="rounded-xl border border-status-uncertain/45 bg-status-uncertain-surface p-5 shadow-card"
      data-testid="kvk-escalation"
    >
      <div className="flex items-start gap-3">
        <span className="grid h-9 w-9 shrink-0 place-items-center rounded-lg border border-status-uncertain/40 bg-card text-status-uncertain-ink">
          <UserCheck className="h-5 w-5" strokeWidth={1.5} />
        </span>
        <div className="min-w-0 flex-1">
          <h3 className="font-display text-2xl tracking-tight text-status-uncertain-ink">{t.kvkTitle}</h3>
          <p className="mt-0.5 text-xs leading-relaxed text-foreground">{t.kvkSubtitle}</p>
        </div>
      </div>

      <pre className="mt-3 max-h-36 overflow-auto whitespace-pre-wrap rounded-lg border border-border bg-card p-3 font-mono text-[11px] leading-relaxed text-foreground">
        {summaryText}
      </pre>

      <div className="mt-3 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => void onCopy()}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-card px-3 py-1.5 text-xs font-semibold leading-normal text-foreground hover:bg-accent"
        >
          {copied ? (
            <Check className="h-3.5 w-3.5 text-status-confident-ink" strokeWidth={1.5} />
          ) : (
            <Copy className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
          )}
          {copied ? t.kvkCopied : t.kvkCopy}
        </button>
        {canShare && (
          <button
            type="button"
            onClick={() => void onShare()}
            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-card px-3 py-1.5 text-xs font-semibold leading-normal text-foreground hover:bg-accent"
          >
            <Share2 className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
            {t.kvkShare}
          </button>
        )}
        <button
          type="button"
          onClick={() => window.print()}
          className="inline-flex items-center gap-1.5 rounded-md border border-border bg-card px-3 py-1.5 text-xs font-semibold leading-normal text-foreground hover:bg-accent"
        >
          <Printer className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
          {t.kvkPrint}
        </button>
      </div>
    </section>
  );
}
