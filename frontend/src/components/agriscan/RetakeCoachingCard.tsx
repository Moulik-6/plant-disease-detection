import { Camera, RefreshCw, ShieldAlert } from "lucide-react";
import type { Diagnosis } from "@/lib/agriscan-api";
import { localizeResultText, translateStandardText, type T } from "@/lib/i18n";

interface Props {
  t: T;
  d: Diagnosis;
  onRetake?: () => void;
}

export function RetakeCoachingCard({ t, d, onRetake }: Props) {
  const localized = localizeResultText(d, t);
  const rawMessage = d.message ?? d.advisory.summary;
  const rawTip = d.retakeTip ?? d.advisory.triageSteps[0] ?? "";
  const localizedMessage = translateStandardText(rawMessage, t.lang, undefined, d.rejectionReason).text;
  const localizedTip = translateStandardText(rawTip, t.lang, undefined, d.rejectionReason).text;

  return (
    <section
      className="overflow-hidden rounded-2xl border border-warning/40 bg-card shadow-card"
      data-testid="retake-coaching"
    >
      <div className="flex items-center gap-2 bg-warning/15 px-5 py-3.5 text-warning-foreground">
        <ShieldAlert className="h-5 w-5 shrink-0 text-warning" />
        <div className="min-w-0">
          <p className="font-display text-sm font-bold">{localized.banner}</p>
          <p className="text-xs opacity-85">{t.retakeTitle}</p>
        </div>
      </div>
      <div className="space-y-4 p-5">
        {d.rejectionReason && (
          <div className="inline-flex items-center gap-1.5 rounded-full border border-border bg-muted px-3 py-1 text-xs font-medium text-muted-foreground">
            <span>{t.retakeReasonLabel}:</span>
            <span className="font-mono text-foreground">{d.rejectionReason}</span>
          </div>
        )}
        {localizedMessage && (
          <p className="text-sm font-medium leading-relaxed text-foreground">{localizedMessage}</p>
        )}
        <div className="rounded-xl border border-primary/20 bg-primary/5 p-3.5 text-sm leading-relaxed text-foreground">
          <p className="flex items-start gap-2">
            <Camera className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
            <span>{localizedTip || t.retakeChecklist}</span>
          </p>
        </div>
        {onRetake && (
          <button
            type="button"
            onClick={onRetake}
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-primary px-4 py-2.5 font-display text-sm font-semibold text-primary-foreground shadow-elegant transition-opacity hover:opacity-95"
          >
            <RefreshCw className="h-4 w-4" />
            {t.retakeAction}
          </button>
        )}
      </div>
    </section>
  );
}
