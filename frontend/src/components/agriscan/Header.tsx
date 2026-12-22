import { useState } from "react";
import { Cpu, History, Leaf } from "lucide-react";
import { Switch } from "@/components/ui/switch";
import type { HealthResponse } from "@/lib/agriscan-api";
import type { Lang, T } from "@/lib/i18n";

interface Props {
  t: T;
  lang: Lang;
  onLang: (l: Lang) => void;
  status: "checking" | "online" | "offline";
  health?: HealthResponse | null;
  latestEnergyScore?: number | null;
  latestOodScore?: number | null;
  latestOodMethod?: string | null;
  demo: boolean;
  onDemo: (v: boolean) => void;
  onHistory: () => void;
}

export function Header({
  t,
  lang,
  onLang,
  status,
  health,
  latestEnergyScore,
  latestOodScore,
  latestOodMethod,
  demo,
  onDemo,
  onHistory,
}: Props) {
  const [diagOpen, setDiagOpen] = useState(false);
  const dot = status === "online" ? "bg-success" : status === "offline" ? "bg-destructive" : "bg-warning";
  const activeOodMethod = latestOodMethod ?? health?.calibration?.oodMethod ?? "energy";
  const isNegEntropy = activeOodMethod === "neg_entropy";
  const oodThreshold = isNegEntropy
    ? (health?.calibration?.oodThreshold ?? health?.calibration?.oodNegEntropyThreshold ?? -2.179649)
    : (health?.calibration?.energyThreshold ?? 4.0256);
  const activeScore = isNegEntropy ? (latestOodScore ?? null) : (latestEnergyScore ?? latestOodScore ?? null);

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-background/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-3 px-4 py-3">
        <div className="flex min-w-0 items-center gap-2">
          <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-primary text-primary-foreground shadow-elegant">
            <Leaf className="h-5 w-5" />
          </span>
          <div className="min-w-0 leading-tight">
            <p className="font-display text-lg font-bold tracking-tight">AgriScan</p>
            <p className="truncate text-xs text-muted-foreground">{t.tagline}</p>
          </div>
        </div>
        <div className="ml-auto flex items-center gap-2">
          <span
            className="hidden items-center gap-1.5 rounded-full border border-border bg-card px-2.5 py-1 text-xs font-medium sm:inline-flex"
            data-testid="status"
          >
            <span className={`h-2 w-2 rounded-full ${dot} ${status === "online" ? "animate-pulse" : ""}`} />
            {t[status]}
          </span>
          <div className="flex rounded-lg border border-border bg-card p-0.5 text-xs font-semibold" role="group" aria-label="Language">
            {(["en", "te", "hi"] as const).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => onLang(l)}
                aria-pressed={lang === l}
                className={`rounded-md px-2 py-1 uppercase transition-colors ${lang === l ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`}
              >
                {l}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => setDiagOpen((o) => !o)}
            aria-expanded={diagOpen}
            aria-label={t.diagnosticsTitle}
            data-testid="diagnostics-toggle"
            className={`grid h-9 w-9 place-items-center rounded-lg border border-border transition-colors ${diagOpen ? "bg-accent text-accent-foreground" : "bg-card text-foreground hover:bg-accent"}`}
          >
            <Cpu className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onHistory}
            aria-label={t.history}
            className="grid h-9 w-9 place-items-center rounded-lg border border-border bg-card text-foreground hover:bg-accent"
          >
            <History className="h-4 w-4" />
          </button>
        </div>
        <div className="flex w-full items-center justify-between gap-2 sm:hidden">
          <span className="inline-flex items-center gap-1.5 text-xs font-medium">
            <span className={`h-2 w-2 rounded-full ${dot}`} />
            {t[status]}
          </span>
          <label className="flex items-center gap-2 text-xs font-medium">
            {t.demo}
            <Switch checked={demo} onCheckedChange={onDemo} aria-label={t.demo} />
          </label>
        </div>
        <label className="hidden items-center gap-2 text-xs font-medium sm:flex">
          {t.demo}
          <Switch checked={demo} onCheckedChange={onDemo} aria-label={`${t.demo} toggle`} />
        </label>
      </div>

      {diagOpen && (
        <div className="border-t border-border bg-card/95 px-4 py-3" data-testid="diagnostics-panel">
          <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-display font-bold text-foreground">{t.diagnosticsTitle}</span>
              <span className="rounded-md bg-muted px-2 py-0.5 font-medium">
                {t.diagnosticsMode}: <strong className="text-foreground">{health?.mode ?? (demo ? "demo" : "—")}</strong>
              </span>
              <span className="rounded-md bg-muted px-2 py-0.5 font-medium">
                {t.diagnosticsBackend}: <strong className="text-foreground">{health?.backend ?? "—"}</strong>
              </span>
              {health && health.modelNames.length > 0 && (
                <span className="rounded-md bg-muted px-2 py-0.5 font-medium">
                  {t.diagnosticsModels}: <strong className="text-foreground">{health.modelNames.join(" + ")}</strong>
                </span>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2 tabular-nums">
              {activeScore != null ? (
                <span
                  className={`rounded-md px-2 py-0.5 font-semibold ${
                    activeScore >= oodThreshold
                      ? "bg-success/15 text-success"
                      : "bg-destructive/15 text-destructive"
                  }`}
                >
                  {isNegEntropy ? t.diagnosticsOodNegEnt : t.diagnosticsEnergy}: {activeScore.toFixed(2)} (
                  {isNegEntropy ? t.diagnosticsOodThreshold : t.diagnosticsThreshold}: {oodThreshold.toFixed(4)})
                </span>
              ) : (
                <span className="text-muted-foreground">{t.diagnosticsNoScan}</span>
              )}
            </div>
          </div>
        </div>
      )}
    </header>
  );
}
