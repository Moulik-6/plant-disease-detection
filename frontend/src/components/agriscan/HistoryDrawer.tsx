import { Trash2 } from "lucide-react";
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import type { HistoryItem } from "@/lib/agriscan-api";
import type { T } from "@/lib/i18n";
import { tierStyles } from "./ResultCard";

interface Props { t: T; open: boolean; onOpenChange: (v: boolean) => void; items: HistoryItem[]; loading: boolean; error: string | null; onClear: () => void }

export function HistoryDrawer({ t, open, onOpenChange, items, loading, error, onClear }: Props) {
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent className="flex w-full flex-col sm:max-w-md">
        <SheetHeader><SheetTitle className="font-display">{t.history}</SheetTitle></SheetHeader>
        <div className="-mx-2 flex-1 overflow-y-auto px-2">
          {loading ? <p className="text-sm text-muted-foreground">…</p>
            : error ? <p className="text-sm text-destructive">{error}</p>
            : items.length === 0 ? <p className="text-sm text-muted-foreground">{t.historyEmpty}</p>
            : (
              <ul className="space-y-2">
                {items.map((h) => (
                  <li key={h.id} className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-center gap-3 rounded-xl border border-border p-3">
                    <span className={`h-2.5 w-2.5 rounded-full ${tierStyles[h.tier].bar}`} />
                    <div className="min-w-0">
                      <p className="truncate text-sm font-semibold">{h.crop} · {h.disease}</p>
                      {h.timestamp && <p className="text-xs text-muted-foreground">{new Date(h.timestamp).toLocaleString()}</p>}
                    </div>
                    <span className="text-sm font-semibold tabular-nums">{Math.round(h.confidence * 100)}%</span>
                  </li>
                ))}
              </ul>
            )}
        </div>
        {items.length > 0 && (
          <button onClick={onClear} className="inline-flex items-center justify-center gap-2 rounded-lg border border-destructive/40 px-3 py-2.5 text-sm font-medium text-destructive hover:bg-destructive/10">
            <Trash2 className="h-4 w-4" /> {t.clear}
          </button>
        )}
      </SheetContent>
    </Sheet>
  );
}
