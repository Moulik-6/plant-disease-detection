import { useState } from "react";
import { MapPin, Search, Trash2, TrendingUp } from "lucide-react";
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
  onClear: () => void;
  onFilterPlot?: (plotId: string) => void;
}

function SeveritySparkline({ items, title }: { items: HistoryItem[]; title: string }) {
  const pts = [...items]
    .reverse()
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
    <div className="mb-3 rounded-xl border border-border bg-muted/40 p-3" data-testid="severity-sparkline">
      <div className="mb-1.5 flex items-center justify-between text-xs font-medium text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <TrendingUp className="h-3.5 w-3.5 text-primary" />
          {title}
        </span>
        <span className="tabular-nums font-semibold text-foreground">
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
          <SheetTitle className="font-display">{t.history}</SheetTitle>
        </SheetHeader>

        {onFilterPlot && (
          <form onSubmit={applyFilter} className="mt-2 flex gap-2">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
              <input
                type="text"
                value={plotFilter}
                onChange={(e) => setPlotFilter(e.target.value)}
                placeholder={t.plotFilterPlaceholder}
                className="w-full rounded-lg border border-border bg-background py-1.5 pr-3 pl-8 text-xs text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-primary/40"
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
            <SeveritySparkline items={items} title={t.plotTimelineTitle} />
          )}

          {loading ? (
            <p className="text-sm text-muted-foreground">…</p>
          ) : error ? (
            <p className="text-sm text-destructive">{error}</p>
          ) : items.length === 0 ? (
            <p className="text-sm text-muted-foreground">{t.historyEmpty}</p>
          ) : (
            <ul className="space-y-2">
              {items.map((h) => (
                <li
                  key={h.id}
                  className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-3 rounded-xl border border-border p-3"
                >
                  <span className={`h-2.5 w-2.5 rounded-full ${tierStyles[h.tier].bar}`} />
                  <div className="min-w-0">
                    <p className="truncate text-sm font-semibold">
                      {localizeCropName(h.crop, t.lang)} · {localizeConditionName(h.disease, t.lang)}
                    </p>
                    <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      {h.timestamp && <span>{new Date(h.timestamp).toLocaleString()}</span>}
                      {h.plotId && (
                        <span className="inline-flex items-center gap-0.5 rounded bg-muted px-1.5 py-0.5 font-medium text-foreground">
                          <MapPin className="h-2.5 w-2.5" /> {h.plotId}
                        </span>
                      )}
                      {h.severityTier && (
                        <span className="rounded bg-accent px-1.5 py-0.5 font-medium text-accent-foreground">
                          {h.severityTier}
                          {h.affectedAreaPct != null ? ` (${h.affectedAreaPct.toFixed(0)}%)` : ""}
                        </span>
                      )}
                    </div>
                  </div>
                  <span className="text-sm font-semibold tabular-nums">{Math.round(h.confidence * 100)}%</span>
                </li>
              ))}
            </ul>
          )}
        </div>

        {items.length > 0 && (
          <button
            type="button"
            onClick={onClear}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-destructive/40 px-3 py-2.5 text-sm font-medium text-destructive hover:bg-destructive/10"
          >
            <Trash2 className="h-4 w-4" /> {t.clear}
          </button>
        )}
      </SheetContent>
    </Sheet>
  );
}
