import { Camera, RefreshCw, ShieldAlert } from "lucide-react";

import { SpotlightBorderCard } from "@/components/ui/spotlight-border-card";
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
    <SpotlightBorderCard tone="uncertain" data-testid="retake-coaching">
      <div className="flex items-center gap-2.5 border-b border-status-uncertain/35 bg-status-uncertain-surface px-5 py-3.5 text-status-uncertain-ink">
        <ShieldAlert className="h-5 w-5 shrink-0" strokeWidth={1.5} />
        <div className="min-w-0">
          <p className="font-display text-2xl tracking-tight">{localized.banner}</p>
          <p className="text-xs leading-normal opacity-90">{t.retakeTitle}</p>
        </div>
      </div>
      <div className="space-y-4 p-5">
        {d.rejectionReason && (
          <div className="inline-flex items-center gap-1.5 rounded border border-border bg-surface-low px-2.5 py-1 text-xs font-medium text-muted-foreground">
            <span>{t.retakeReasonLabel}:</span>
            <span className="font-mono font-semibold text-foreground">{d.rejectionReason}</span>
          </div>
        )}
        {localizedMessage && (
          <p className="text-sm font-medium leading-relaxed text-foreground">{localizedMessage}</p>
        )}
        <div className="rounded-lg border border-primary/25 bg-accent/60 p-3.5 text-sm leading-relaxed text-foreground">
          <p className="flex items-start gap-2">
            <Camera className="mt-0.5 h-4 w-4 shrink-0 text-primary" strokeWidth={1.5} />
            <span>{localizedTip || t.retakeChecklist}</span>
          </p>
        </div>
        {onRetake && (
          <button
            type="button"
            onClick={onRetake}
            className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-lg bg-primary px-4 py-2.5 text-sm font-semibold leading-normal text-primary-foreground shadow-elegant hover:opacity-95"
          >
            <RefreshCw className="h-4 w-4" strokeWidth={1.5} />
            {t.retakeAction}
          </button>
        )}
      </div>
    </SpotlightBorderCard>
  );
}
