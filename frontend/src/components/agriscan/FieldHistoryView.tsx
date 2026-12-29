import { ChevronDown, CloudOff, MapPin, RefreshCw, Sprout, Trash2 } from "lucide-react";
import { useMemo, useState } from "react";

import { CROPS, type HistoryItem, type Tier } from "@/lib/agriscan-api";
import { localizeAdvisoryText, localizeConditionName, localizeCropName, type T } from "@/lib/i18n";
import { makeAdvisoryKey, type CachedAdvisoryEntry } from "@/lib/offline-store";
import { PlotTrends } from "./HistoryDrawer";
import { tierStyles } from "./ResultCard";

interface Props {
  t: T;
  items: HistoryItem[];
  loading: boolean;
  error: string | null;
  demo?: boolean;
  offlineCached?: boolean;
  advisories?: Record<string, CachedAdvisoryEntry>;
  onRefresh: () => void;
  onClear: () => void;
}

export function FieldHistoryView({
  t,
  items,
  loading,
  error,
  demo = false,
  offlineCached = false,
  advisories = {},
  onRefresh,
  onClear,
}: Props) {
  const [plotFilter, setPlotFilter] = useState("");
  const [cropFilter, setCropFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState<"" | Tier>("");
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});

  const plotOptions = useMemo(
    () =>
      Array.from(new Set(items.map((x) => x.plotId).filter((v): v is string => Boolean(v)))).sort((a, b) =>
        a.localeCompare(b),
      ),
    [items],
  );

  const cropOptions = useMemo(() => {
    const fromHistory = items.map((x) => x.crop).filter((v) => v && v !== "Unknown");
    return Array.from(new Set([...fromHistory, ...CROPS])).sort((a, b) => a.localeCompare(b));
  }, [items]);

  const filtered = useMemo(
    () =>
      items.filter((item) => {
        if (plotFilter && item.plotId !== plotFilter) return false;
        if (cropFilter && item.crop !== cropFilter) return false;
        if (statusFilter && item.tier !== statusFilter) return false;
        return true;
      }),
    [items, plotFilter, cropFilter, statusFilter],
  );

  const toggleExpand = (id: string) => {
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <div className="space-y-6" data-testid="field-history-view">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
              {t.historyTitle}
            </h1>
            {offlineCached && (
              <span
                data-testid="offline-history-chip"
                className="inline-flex items-center gap-1.5 rounded-md border border-status-uncertain/45 bg-status-uncertain-surface px-2.5 py-1 text-xs font-semibold text-status-uncertain-ink"
              >
                <CloudOff className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
                {t.offlineHistoryChip}
              </span>
            )}
          </div>
          <p className="mt-1 text-sm leading-normal text-muted-foreground">{t.historySubtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="rounded-lg border border-border bg-card px-3.5 py-2 shadow-card">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              {t.activePlotsLabel}
            </p>
            <p className="tabular-readout font-mono text-lg font-semibold text-primary">
              {plotOptions.length}
            </p>
          </div>
          <div className="rounded-lg border border-border bg-card px-3.5 py-2 shadow-card">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              {t.totalScansLabel}
            </p>
            <p className="tabular-readout font-mono text-lg font-semibold text-foreground">
              {items.length}
            </p>
          </div>
          <button
            type="button"
            onClick={onRefresh}
            aria-label="Refresh history"
            className="inline-flex h-11 cursor-pointer items-center gap-1.5 rounded-lg border border-border bg-card px-3.5 text-xs font-semibold text-foreground shadow-card hover:bg-accent"
          >
            <RefreshCw className={`h-3.5 w-3.5 text-primary ${loading ? "animate-spin" : ""}`} strokeWidth={1.5} />
          </button>
        </div>
      </div>

      <section className="grid gap-3 rounded-xl border border-border bg-card p-4 shadow-card sm:grid-cols-3">
        <div>
          <label htmlFor="history-plot-filter" className="mb-1 block text-xs font-medium text-muted-foreground">
            {t.plotIdLabel}
          </label>
          <select
            id="history-plot-filter"
            value={plotFilter}
            onChange={(e) => setPlotFilter(e.target.value)}
            className="w-full rounded-lg border border-input bg-surface-low px-3 py-2 text-xs font-medium text-foreground focus-visible:outline-2 focus-visible:outline-ring"
          >
            <option value="">{t.filterAllPlots}</option>
            {plotOptions.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="history-crop-filter" className="mb-1 block text-xs font-medium text-muted-foreground">
            {t.crop}
          </label>
          <select
            id="history-crop-filter"
            value={cropFilter}
            onChange={(e) => setCropFilter(e.target.value)}
            className="w-full rounded-lg border border-input bg-surface-low px-3 py-2 text-xs font-medium text-foreground focus-visible:outline-2 focus-visible:outline-ring"
          >
            <option value="">{t.filterAllCrops}</option>
            {cropOptions.map((c) => (
              <option key={c} value={c}>
                {localizeCropName(c, t.lang)}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="history-status-filter" className="mb-1 block text-xs font-medium text-muted-foreground">
            Gate
          </label>
          <select
            id="history-status-filter"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as "" | Tier)}
            className="w-full rounded-lg border border-input bg-surface-low px-3 py-2 text-xs font-medium text-foreground focus-visible:outline-2 focus-visible:outline-ring"
          >
            <option value="">{t.filterAllStatuses}</option>
            <option value="confident">{t.confident}</option>
            <option value="uncertain">{t.uncertain}</option>
            <option value="not_recognised">{t.not_recognised}</option>
          </select>
        </div>
      </section>

      {!loading && !error && filtered.length > 0 && (
        <>
          <PlotTrends items={filtered} t={t} />
          <button className="rounded-lg border border-border px-4 py-2 text-sm font-semibold" onClick={() => window.print()}>{t.report}</button>
          <section className="scan-print">
            <h1>AgriScan · {t.latestScans}</h1>
            <p>{t.estimateNote}</p>
            {demo && <p>{t.demoHint}</p>}
            {offlineCached && <p>{t.offlineHistoryChip}</p>}
            {filtered.map(row => <article key={row.id}>
              <strong>{row.plotId || "—"} · <span>{localizeCropName(row.crop,t.lang)}</span> · <span>{localizeConditionName(row.disease,t.lang)}</span></strong>
              <p>{t.scanDate} · {new Date(row.timestamp).toLocaleString(t.lang)}</p>
              <p>{t[row.tier]} · {t.confidenceScore} {Math.round(row.confidence*100)}% · {t.areaEstimate} {row.affectedAreaPct == null ? "—" : row.affectedAreaPct.toFixed(1)+"%"}</p>
            </article>)}
          </section>
        </>
      )}

      {loading ? (
        <div className="space-y-2.5" data-testid="history-loading">
          <div className="skeleton-shimmer h-16 rounded-xl border border-border" />
          <div className="skeleton-shimmer h-16 rounded-xl border border-border" />
        </div>
      ) : error ? (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-status-ood/40 bg-status-ood-surface p-4 text-sm text-status-ood-ink">
          <span>{error}</span>
          <button
            type="button"
            onClick={onRefresh}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-border bg-card px-3 py-1.5 text-xs font-semibold text-foreground hover:bg-accent"
          >
            <RefreshCw className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
            {t.retryConnection}
          </button>
        </div>
      ) : items.length === 0 ? (
        <div className="rounded-xl border border-dashed border-border bg-card p-8 text-center text-sm text-muted-foreground">
          {t.historyEmpty}
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded-xl border border-dashed border-border bg-card p-8 text-center text-sm text-muted-foreground">
          {t.historyNoMatches}
        </div>
      ) : (
        <div className="space-y-2">
          {filtered.map((h) => {
            const cachedAdv = advisories[makeAdvisoryKey(h.crop, h.disease)]?.diagnosis;
            const isExpanded = Boolean(expandedIds[h.id]);
            const locAdv = cachedAdv
              ? localizeAdvisoryText(cachedAdv, t.lang, cachedAdv.advisory.triageSteps, cachedAdv.treatment)
              : null;

            return (
              <article
                key={h.id}
                className="rounded-xl border border-border-hairline bg-card p-4 shadow-card"
              >
                <div className="grid items-center gap-3 sm:grid-cols-[minmax(0,5fr)_minmax(0,3fr)_minmax(0,2fr)_auto]">
                  <div className="flex min-w-0 items-center gap-3">
                    <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${tierStyles[h.tier].bar}`} />
                    <div className="min-w-0">
                      <h2 className="truncate text-base font-bold tracking-tight text-foreground sm:text-lg">
                        {localizeCropName(h.crop, t.lang)} · {localizeConditionName(h.disease, t.lang)}
                      </h2>
                      {h.timestamp && (
                        <p className="font-mono text-[11px] text-muted-foreground">
                          {new Date(h.timestamp).toLocaleString()}
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {h.plotId && (
                      <span className="inline-flex items-center gap-1 rounded border border-border bg-surface-low px-2 py-0.5 font-mono text-[11px] text-foreground">
                        <MapPin className="h-3 w-3 text-primary" strokeWidth={1.5} /> {h.plotId}
                      </span>
                    )}
                  </div>

                  <div>
                    {h.severityTier && (
                      <span className="rounded border border-primary/25 bg-accent px-2 py-0.5 font-mono text-[11px] font-medium text-accent-foreground">
                        {h.severityTier}
                        {h.affectedAreaPct != null ? ` · ${h.affectedAreaPct.toFixed(0)}%` : ""}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center justify-end gap-2">
                    <span className="tabular-readout font-mono text-base font-semibold text-foreground">
                      {Math.round(h.confidence * 100)}%
                    </span>
                    {cachedAdv && (
                      <button
                        type="button"
                        onClick={() => toggleExpand(h.id)}
                        aria-expanded={isExpanded}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-border bg-surface-low px-2.5 py-1 text-xs font-semibold text-foreground hover:bg-accent"
                      >
                        <Sprout className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                        <span>{t.cachedAdvisoryBtn}</span>
                        <ChevronDown
                          className={`h-3.5 w-3.5 transition-transform ${isExpanded ? "rotate-180" : ""}`}
                          strokeWidth={1.5}
                        />
                      </button>
                    )}
                  </div>
                </div>

                {isExpanded && cachedAdv && locAdv && (
                  <div
                    className="mt-3 space-y-2 border-t border-border-hairline pt-3 text-xs text-foreground"
                    data-testid={`cached-advisory-${h.id}`}
                  >
                    {locAdv.summary && (
                      <p className="rounded-lg bg-surface-low p-2.5 leading-relaxed">{locAdv.summary}</p>
                    )}
                    {cachedAdv.advisory.culturalControls.length > 0 && (
                      <div>
                        <p className="font-semibold text-muted-foreground">{t.culturalControls}</p>
                        <ul className="mt-1 list-disc space-y-1 pl-4">
                          {cachedAdv.advisory.culturalControls.map((step, idx) => (
                            <li key={idx}>{step}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {cachedAdv.advisory.organicBiological.length > 0 && (
                      <div>
                        <p className="font-semibold text-muted-foreground">{t.organicBiological}</p>
                        <ul className="mt-1 list-disc space-y-1 pl-4">
                          {cachedAdv.advisory.organicBiological.map((step, idx) => (
                            <li key={idx}>{step}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {cachedAdv.advisory.chemicalActiveIngredients.length > 0 && (
                      <div>
                        <p className="mb-1 font-semibold text-status-uncertain-ink">{t.safetyFirstLine}</p>
                        <div className="flex flex-wrap gap-1.5">
                          {cachedAdv.advisory.chemicalActiveIngredients.map((ing, idx) => (
                            <span
                              key={idx}
                              className="rounded border border-border bg-surface-low px-2 py-0.5 font-mono text-[11px] font-semibold"
                            >
                              {ing}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}

      {items.length > 0 && (
        <div className="flex justify-end">
          <button
            type="button"
            onClick={onClear}
            className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-status-ood/45 bg-status-ood-surface px-4 py-2 text-xs font-semibold text-status-ood-ink hover:opacity-90"
          >
            <Trash2 className="h-4 w-4" strokeWidth={1.5} /> {t.clear}
          </button>
        </div>
      )}
    </div>
  );
}
