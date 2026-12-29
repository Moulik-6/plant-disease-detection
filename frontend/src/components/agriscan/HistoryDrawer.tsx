import { CloudOff, MapPin, Search, Trash2, TrendingUp } from "lucide-react";
import { useState } from "react";

import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import type { HistoryItem } from "@/lib/agriscan-api";
import { localizeConditionName, localizeCropName, type T } from "@/lib/i18n";
import { tierStyles } from "./ResultCard";

interface Props {
  t: T;
  open: boolean;
  onOpenChange: (v: boolean) => void;
  items: HistoryItem[];
  loading: boolean;
  error: string | null;
  offlineCached?: boolean;
  onClear: () => void;
  onFilterPlot?: (plotId: string) => void;
}

export function groupTrends(items: HistoryItem[]) {
  const groups = new Map<string, HistoryItem[]>();
  for (const item of items) {
    if (!item.plotId || !item.crop || !item.disease || item.tier === "not_recognised" ||
        item.affectedAreaPct == null || !Number.isFinite(item.affectedAreaPct)) continue;
    const key = JSON.stringify([item.plotId, item.crop, item.disease]);
    const group = groups.get(key) ?? [];
    group.push(item);
    groups.set(key, group);
  }
  return [...groups.entries()].filter(([, rows]) => rows.length >= 2);
}

export function PlotTrends({items,t}:{items: HistoryItem[];t:T}) {
  return <div className="space-y-2">
    <p className="text-xs text-muted-foreground">{t.estimateNote}</p>
    {groupTrends(items).map(([key,rows]) => {
      const first = rows[0]!;
      return <SeveritySparkline key={key} items={rows} title={[first.plotId,localizeCropName(first.crop,t.lang),localizeConditionName(first.disease,t.lang)].join(" · ")} />;
    })}
  </div>;
}

export function SeveritySparkline({ items, title }: { items: HistoryItem[]; title: string }) {
  const pts = [...items]
    .sort((a,b) => Date.parse(a.timestamp) - Date.parse(b.timestamp))
    .map((x) => x.affectedAreaPct)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));

  if (pts.length < 2) return null;

  const width = 280;
  const height = 54;
  const pad = 6;
  const maxVal = Math.max(100, ...pts);
  const coords = pts.map((val, idx) => {
    const x = pad + (idx / (pts.length - 1)) * (width - 2 * pad);
    const y = height - pad - (Math.max(0, val) / maxVal) * (height - 2 * pad);
    return { x, y, val };
  });
  const polyline = coords.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

  return (
    <div
      className="mb-3 rounded-xl border border-border bg-surface-low p-3"
      data-testid="severity-sparkline"
    >
      <div className="mb-1.5 flex items-center justify-between text-xs font-medium text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <TrendingUp className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
          {title}
        </span>
        <span className="tabular-readout font-mono font-semibold text-foreground">
          {pts[0]!.toFixed(0)}% → {pts[pts.length - 1]!.toFixed(0)}%
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-12 w-full overflow-visible">
        <polyline fill="none" stroke="currentColor" strokeWidth="2.2" className="text-primary" points={polyline} />
        {coords.map((p, idx) => (
          <circle key={idx} cx={p.x} cy={p.y} r="3" className="fill-primary" />
        ))}
      </svg>
    </div>
  );
}

export function HistoryDrawer({
  t,
  open,
  onOpenChange,
  items,
  loading,
  error,
  offlineCached = false,
  onClear,
  onFilterPlot,
}: Props) {
  const [plotFilter, setPlotFilter] = useState("");

  const applyFilter = (e: React.FormEvent) => {
    e.preventDefault();
    onFilterPlot?.(plotFilter.trim());
  };

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="flex w-full flex-col sm:max-w-md">
        <SheetHeader>
          <SheetTitle className="font-display text-2xl">{t.history}</SheetTitle>
          {offlineCached && (
            <span
              data-testid="offline-history-chip"
              className="mt-1 inline-flex w-fit items-center gap-1.5 rounded-md border border-status-uncertain/45 bg-status-uncertain-surface px-2.5 py-1 text-xs font-semibold text-status-uncertain-ink"
            >
              <CloudOff className="h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
              {t.offlineHistoryChip}
            </span>
          )}
        </SheetHeader>

        {onFilterPlot && (
          <form onSubmit={applyFilter} className="mt-2 flex gap-2">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" strokeWidth={1.5} />
              <input
                type="text"
                value={plotFilter}
                onChange={(e) => setPlotFilter(e.target.value)}
                placeholder={t.plotFilterPlaceholder}
                className="w-full rounded-lg border border-input bg-surface-low py-1.5 pr-3 pl-8 text-xs text-foreground placeholder:text-muted-foreground focus-visible:outline-2 focus-visible:outline-ring"
              />
            </div>
            <button
              type="submit"
              className="rounded-lg border border-border bg-card px-3 py-1.5 text-xs font-semibold hover:bg-accent"
            >
              {t.filterBtn}
            </button>
          </form>
        )}

        <div className="-mx-2 mt-2 flex-1 overflow-y-auto px-2">
          {!loading && !error && items.length > 0 && (
            <PlotTrends items={items} t={t} />
          )}

          {loading ? (
            <p className="text-sm text-muted-foreground">…</p>
          ) : error ? (
            <p className="text-sm text-status-ood-ink">{error}</p>
          ) : items.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t.historyEmpty}</p>
          ) : (
            <ul className="space-y-2">
              {items.map((h) => (
                <li
                  key={h.id}
                  className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-3 rounded-lg border border-border bg-surface-low p-3"
                >
                  <span className={`h-2.5 w-2.5 rounded-full ${tierStyles[h.tier].bar}`} />
                  <div className="min-w-0">
                    <p className="truncate text-sm font-semibold text-foreground">
                      {localizeCropName(h.crop, t.lang)} · {localizeConditionName(h.disease, t.lang)}
                    </p>
                    <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      {h.timestamp && <span className="font-mono text-[11px]">{new Date(h.timestamp).toLocaleString()}</span>}
                      {h.plotId && (
                        <span className="inline-flex items-center gap-0.5 rounded border border-border bg-card px-1.5 py-0.5 font-mono text-[11px] font-medium text-foreground">
                          <MapPin className="h-2.5 w-2.5 text-primary" strokeWidth={1.5} /> {h.plotId}
                        </span>
                      )}
                      {h.severityTier && (
                        <span className="rounded border border-primary/25 bg-accent px-1.5 py-0.5 font-mono text-[11px] font-medium text-accent-foreground">
                          {h.severityTier}
                          {h.affectedAreaPct != null ? ` (${h.affectedAreaPct.toFixed(0)}%)` : ""}
                        </span>
                      )}
                    </div>
                  </div>
                  <span className="tabular-readout font-mono text-sm font-semibold text-foreground">
                    {Math.round(h.confidence * 100)}%
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>

        {items.length > 0 && (
          <button
            type="button"
            onClick={onClear}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-status-ood/45 bg-status-ood-surface px-3 py-2.5 text-sm font-medium text-status-ood-ink transition-opacity hover:opacity-90"
          >
            <Trash2 className="h-4 w-4" strokeWidth={1.5} /> {t.clear}
          </button>
        )}
      </SheetContent>
    </Sheet>
  );
}
