import { useEffect, useRef, useState } from "react";
import { Cpu, History, Leaf, Menu, Moon, Sun, X } from "lucide-react";

import { Switch } from "@/components/ui/switch";
import { useTheme } from "@/hooks/use-theme";
import type { HealthResponse } from "@/lib/agriscan-api";
import type { Lang, T } from "@/lib/i18n";

export type WorkbenchView = "workbench" | "history";

interface Props {
  t: T;
  lang: Lang;
  onLang: (l: Lang) => void;
  status: "checking" | "online" | "offline";
  health?: HealthResponse | null | undefined;
  latestEnergyScore?: number | null | undefined;
  latestOodScore?: number | null | undefined;
  latestOodMethod?: string | null | undefined;
  demo: boolean;
  onDemo: (v: boolean) => void;
  onHistory: () => void;
  activeView?: WorkbenchView;
  onViewChange?: (view: WorkbenchView) => void;
}

const DEFAULT_V3_MODELS = ["effnetv2_s_fp32", "dinov2_vitb14_int8", "bioclip2_vitl14_int8"];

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
  activeView = "workbench",
  onViewChange,
}: Props) {
  const [diagOpen, setDiagOpen] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const diagContainerRef = useRef<HTMLDivElement>(null);
  const mobileMenuRef = useRef<HTMLDivElement>(null);
  const { theme, toggleTheme } = useTheme();
  const dot =
    status === "online"
      ? "bg-status-confident"
      : status === "offline"
        ? "bg-status-ood"
        : "bg-status-uncertain";

  const inferredOodMethod =
    latestOodMethod ??
    health?.calibration?.oodMethod ??
    (latestEnergyScore != null && latestOodScore == null ? "energy" : "neg_entropy");
  const isNegEntropy = inferredOodMethod === "neg_entropy";
  const oodThreshold = isNegEntropy
    ? (health?.calibration?.oodThreshold ?? health?.calibration?.oodNegEntropyThreshold ?? -2.179649)
    : (health?.calibration?.energyThreshold ?? 4.0256);
  const activeScore = isNegEntropy ? (latestOodScore ?? null) : (latestEnergyScore ?? latestOodScore ?? null);
  const modelNames = health?.modelNames.length ? health.modelNames : DEFAULT_V3_MODELS;

  useEffect(() => {
    if (!diagOpen && !mobileMenuOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setDiagOpen(false);
        setMobileMenuOpen(false);
      }
    };
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (diagOpen && diagContainerRef.current && !diagContainerRef.current.contains(target)) {
        setDiagOpen(false);
      }
      if (mobileMenuOpen && mobileMenuRef.current && !mobileMenuRef.current.contains(target)) {
        setMobileMenuOpen(false);
      }
    };
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("mousedown", onPointerDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("mousedown", onPointerDown);
    };
  }, [diagOpen, mobileMenuOpen]);

  return (
    <header className="sticky top-0 z-40 border-b border-border-hairline bg-background">
      <div className="mx-auto flex max-w-[1320px] items-center justify-between gap-2 px-3 py-2.5 sm:gap-3 sm:px-6">
        <div className="flex min-w-0 shrink-0 items-center gap-2">
          <span className="grid h-8 w-8 shrink-0 place-items-center rounded-lg bg-primary text-primary-foreground sm:h-9 sm:w-9">
            <Leaf className="h-4 w-4 sm:h-4.5 sm:w-4.5" strokeWidth={1.5} />
          </span>
          <div className="min-w-0 leading-tight">
            <div className="flex items-center gap-1.5">
              <p className="text-base font-bold tracking-tight text-foreground sm:text-lg">AgriScan</p>
              <span className="hidden rounded border border-border-hairline bg-surface-low px-1.5 py-0.5 font-mono text-[10px] font-semibold text-primary sm:inline-block">
                v3
              </span>
            </div>
            <p className="hidden truncate text-xs leading-normal text-muted-foreground sm:block">{t.tagline}</p>
          </div>
        </div>

        {onViewChange && (
          <nav
            aria-label="Primary views"
            className="hidden items-center gap-1 rounded-lg border border-border bg-surface-low p-0.5 md:flex"
          >
            {(
              [
                { id: "workbench", label: t.navWorkbench },
                { id: "history", label: t.navHistory },
              ] as const
            ).map((item) => {
              const active = activeView === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onViewChange(item.id)}
                  aria-current={active ? "page" : undefined}
                  className={`cursor-pointer rounded-md px-3 py-1 text-xs font-semibold leading-normal ${
                    active
                      ? "bg-card text-foreground shadow-card"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>
        )}

        <div className="flex items-center gap-1.5 sm:gap-2">
          <span
            className="hidden items-center gap-1.5 rounded-md border border-border-hairline bg-surface-low px-2.5 py-1 text-xs font-medium text-foreground sm:inline-flex"
            data-testid="status"
          >
            <span className={`h-2 w-2 rounded-full ${dot}`} />
            <span>{t[status]}</span>
          </span>

          <div
            className="flex shrink-0 rounded-lg border border-border bg-surface-low p-0.5 text-xs font-semibold"
            role="group"
            aria-label="Language"
          >
            {(["en", "te", "hi"] as const).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => onLang(l)}
                aria-pressed={lang === l}
                className={`cursor-pointer rounded-md px-2 py-1 text-[11px] leading-normal sm:px-2.5 sm:text-xs ${
                  lang === l
                    ? "bg-primary text-primary-foreground"
                    : "text-foreground hover:bg-surface-high"
                }`}
              >
                {l === "en" ? "EN" : l === "te" ? "తెలుగు" : "हिन्दी"}
              </button>
            ))}
          </div>

          {/* Desktop controls (single DOM occurrence for test-id compatibility; hidden < 640px) */}
          <div className="hidden items-center gap-2 sm:flex">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={t.themeToggleLabel}
              title={theme === "dark" ? t.themeLightLabel : t.themeDarkLabel}
              data-testid="theme-toggle"
              className="grid h-9 w-9 cursor-pointer place-items-center rounded-lg border border-border bg-surface-low text-foreground hover:bg-accent"
            >
              {theme === "dark" ? (
                <Sun className="h-4 w-4 text-primary" strokeWidth={1.5} />
              ) : (
                <Moon className="h-4 w-4 text-primary" strokeWidth={1.5} />
              )}
            </button>

            <div className="relative" ref={diagContainerRef}>
              <button
                type="button"
                onClick={() => setDiagOpen((o) => !o)}
                aria-expanded={diagOpen}
                aria-label={t.diagnosticsTitle}
                data-testid="diagnostics-toggle"
                className={`grid h-9 w-9 cursor-pointer place-items-center rounded-lg border border-border ${
                  diagOpen ? "bg-accent text-accent-foreground" : "bg-surface-low text-foreground hover:bg-accent"
                }`}
              >
                <Cpu className="h-4 w-4" strokeWidth={1.5} />
              </button>

              {diagOpen && (
                <div
                  role="dialog"
                  aria-label={t.diagnosticsTitle}
                  data-testid="diagnostics-panel"
                  className="absolute top-[calc(100%+8px)] right-0 z-50 w-80 rounded-xl border border-border bg-popover p-4 text-xs text-popover-foreground shadow-elegant sm:w-96"
                >
                  <div className="flex items-center justify-between gap-2 border-b border-border-hairline pb-2.5">
                    <span className="text-xs font-semibold text-foreground">{t.diagnosticsTitle}</span>
                    <div className="flex items-center gap-2">
                      <span className="rounded border border-border-hairline bg-surface-low px-2 py-0.5 font-mono text-[10px] font-semibold text-primary">
                        {t.diagnosticsClassesCount}
                      </span>
                      <button
                        type="button"
                        onClick={() => setDiagOpen(false)}
                        aria-label="Close diagnostics"
                        className="grid h-6 w-6 cursor-pointer place-items-center rounded border border-border bg-surface-low text-muted-foreground hover:text-foreground"
                      >
                        <X className="h-3.5 w-3.5" strokeWidth={1.5} />
                      </button>
                    </div>
                  </div>

                  <div className="mt-3 grid grid-cols-2 gap-2">
                    <div className="rounded-md border border-border-hairline bg-surface-low px-2.5 py-2">
                      <p className="text-[11px] text-muted-foreground">{t.diagnosticsMode}</p>
                      <p className="mt-0.5 font-mono text-xs font-semibold text-foreground">
                        {health?.mode ?? (demo ? "demo" : "ensemble")}
                      </p>
                    </div>
                    <div className="rounded-md border border-border-hairline bg-surface-low px-2.5 py-2">
                      <p className="text-[11px] text-muted-foreground">{t.diagnosticsBackend}</p>
                      <p className="mt-0.5 font-mono text-xs font-semibold text-foreground">
                        {health ? `${health.backend}/${health.device}` : "onnx/cpu"}
                      </p>
                    </div>
                  </div>

                  <div className="mt-2.5 rounded-md border border-border-hairline bg-surface-low px-2.5 py-2">
                    <p className="text-[11px] text-muted-foreground">{t.diagnosticsModels}</p>
                    <div className="mt-1.5 flex flex-wrap gap-1.5 font-mono text-[10px]">
                      <span className="inline-flex items-center gap-1 rounded border border-border-hairline bg-card px-1.5 py-0.5 text-foreground">
                        <span className="h-1.5 w-1.5 rounded-full bg-trace-effnet" aria-hidden="true" />
                        {modelNames[0] ?? "effnetv2_s_fp32"}
                      </span>
                      <span className="inline-flex items-center gap-1 rounded border border-border-hairline bg-card px-1.5 py-0.5 text-foreground">
                        <span className="h-1.5 w-1.5 rounded-full bg-trace-dinov2" aria-hidden="true" />
                        {modelNames[1] ?? "dinov2_vitb14_int8"}
                      </span>
                      <span className="inline-flex items-center gap-1 rounded border border-border-hairline bg-card px-1.5 py-0.5 text-foreground">
                        <span className="h-1.5 w-1.5 rounded-full bg-trace-bioclip" aria-hidden="true" />
                        {modelNames[2] ?? "bioclip2_vitl14_int8"}
                      </span>
                    </div>
                  </div>

                  <div className="tabular-readout mt-2.5 rounded-md border border-border-hairline bg-surface-low px-2.5 py-2 font-mono text-[11px]">
                    {activeScore != null ? (
                      <span
                        className={`font-semibold ${
                          activeScore >= oodThreshold ? "text-status-confident-ink" : "text-status-ood-ink"
                        }`}
                      >
                        {isNegEntropy ? t.diagnosticsOodNegEnt : t.diagnosticsEnergy}: {activeScore.toFixed(2)} (
                        {isNegEntropy ? t.diagnosticsOodThreshold : t.diagnosticsThreshold}: {oodThreshold.toFixed(4)})
                      </span>
                    ) : (
                      <span className="text-muted-foreground">
                        {t.diagnosticsOodThreshold}: {oodThreshold.toFixed(4)} · {t.diagnosticsNoScan}
                      </span>
                    )}
                  </div>
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={onHistory}
              aria-label={t.history}
              className="grid h-9 w-9 cursor-pointer place-items-center rounded-lg border border-border bg-surface-low text-foreground hover:bg-accent"
            >
              <History className="h-4 w-4" strokeWidth={1.5} />
            </button>

            <label className="flex cursor-pointer items-center gap-2 border-l border-border-hairline pl-2.5 text-xs font-medium text-foreground">
              {t.demo}
              <Switch checked={demo} onCheckedChange={onDemo} aria-label={`${t.demo} toggle`} />
            </label>
          </div>

          {/* Mobile compact overflow menu (< 640px) keeps single-row header clean */}
          <div className="relative sm:hidden" ref={mobileMenuRef}>
            <button
              type="button"
              onClick={() => setMobileMenuOpen((o) => !o)}
              aria-expanded={mobileMenuOpen}
              aria-label={t.menuLabel}
              data-testid="mobile-menu-toggle"
              className="grid h-9 w-9 cursor-pointer place-items-center rounded-lg border border-border bg-surface-low text-foreground hover:bg-accent"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" strokeWidth={1.5} /> : <Menu className="h-4 w-4" strokeWidth={1.5} />}
            </button>

            {mobileMenuOpen && (
              <div
                role="dialog"
                aria-label={t.menuLabel}
                data-testid="mobile-menu-panel"
                className="absolute top-[calc(100%+8px)] right-0 z-50 w-72 space-y-3 rounded-xl border border-border bg-popover p-4 text-sm text-popover-foreground shadow-elegant"
              >
                <div className="flex items-center justify-between border-b border-border-hairline pb-2.5">
                  <span className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground">
                    <span className={`h-2 w-2 rounded-full ${dot}`} />
                    {t[status]}
                  </span>
                  <span className="font-mono text-[11px] font-semibold text-primary">
                    {health ? `${health.backend}/${health.device}` : "onnx/cpu"}
                  </span>
                </div>

                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-foreground">
                    {theme === "dark" ? t.themeDarkLabel : t.themeLightLabel}
                  </span>
                  <button
                    type="button"
                    onClick={toggleTheme}
                    className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-border bg-surface-low px-3 text-xs font-semibold text-foreground hover:bg-accent"
                  >
                    {theme === "dark" ? (
                      <Sun className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                    ) : (
                      <Moon className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                    )}
                    {theme === "dark" ? t.themeLightLabel : t.themeDarkLabel}
                  </button>
                </div>

                <label className="flex items-center justify-between border-t border-border-hairline pt-2.5 text-xs font-medium text-foreground">
                  <span>{t.demo}</span>
                  <Switch checked={demo} onCheckedChange={onDemo} aria-label={t.demo} />
                </label>

                <div className="rounded-md border border-border-hairline bg-surface-low p-2.5 font-mono text-[11px] text-muted-foreground">
                  <p className="font-sans text-[11px] font-semibold text-foreground">{t.diagnosticsTitle}</p>
                  <p className="mt-1">{modelNames.join(" · ")}</p>
                  <p className="tabular-readout mt-1">
                    {t.diagnosticsOodThreshold}: {oodThreshold.toFixed(4)}
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
