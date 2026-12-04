import { History, Leaf } from "lucide-react";
import { Switch } from "@/components/ui/switch";
import type { Lang, T } from "@/lib/i18n";

interface Props {
  t: T;
  lang: Lang;
  onLang: (l: Lang) => void;
  status: "checking" | "online" | "offline";
  demo: boolean;
  onDemo: (v: boolean) => void;
  onHistory: () => void;
}

export function Header({ t, lang, onLang, status, demo, onDemo, onHistory }: Props) {
  const dot = status === "online" ? "bg-success" : status === "offline" ? "bg-destructive" : "bg-warning";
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
          <span className="hidden items-center gap-1.5 rounded-full border border-border bg-card px-2.5 py-1 text-xs font-medium sm:inline-flex" data-testid="status">
            <span className={`h-2 w-2 rounded-full ${dot} ${status === "online" ? "animate-pulse" : ""}`} />
            {t[status]}
          </span>
          <div className="flex rounded-lg border border-border bg-card p-0.5 text-xs font-semibold" role="group" aria-label="Language">
            {(["en", "te", "hi"] as const).map((l) => (
              <button key={l} onClick={() => onLang(l)} aria-pressed={lang === l}
                className={`rounded-md px-2 py-1 uppercase transition-colors ${lang === l ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground"}`}>
                {l}
              </button>
            ))}
          </div>
          <button onClick={onHistory} aria-label={t.history}
            className="grid h-9 w-9 place-items-center rounded-lg border border-border bg-card text-foreground hover:bg-accent">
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
    </header>
  );
}
