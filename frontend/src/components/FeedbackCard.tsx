import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Edit3, MessageSquarePlus, Send } from "lucide-react";

import {
  getClasses,
  submitFeedback,
  type ClassItem,
  type Diagnosis,
} from "@/lib/agriscan-api";
import { localizeConditionName, localizeCropName, type T } from "@/lib/i18n";

interface Props {
  t: T;
  d: Diagnosis;
  plotId?: string;
  demo?: boolean;
}

export function FeedbackCard({ t, d, plotId, demo = false }: Props) {
  const [openCorrect, setOpenCorrect] = useState(false);
  const [classes, setClasses] = useState<ClassItem[]>([]);
  const [correctedLabel, setCorrectedLabel] = useState("");
  const [notes, setNotes] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState<boolean | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const predictedClass =
    d.predictedClass ||
    d.top3[0]?.className ||
    `${d.crop.replace(/\s+/g, "_")}___${d.disease.replace(/\s+/g, "_")}`;

  useEffect(() => {
    setOpenCorrect(false);
    setCorrectedLabel("");
    setNotes("");
    setSubmitted(null);
    setErr(null);
    return () => {
      abortRef.current?.abort();
    };
  }, [d.requestId, predictedClass]);

  const ensureClasses = async () => {
    if (classes.length > 0 || demo) return;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    try {
      const list = await getClasses(ctrl.signal);
      setClasses(list);
      if (!correctedLabel && list.length > 0) {
        setCorrectedLabel(list[0]!.className);
      }
    } catch {
      // Fallback gracefully to top3 class options if /classes is unreachable
    }
  };

  const fallbackOptions: ClassItem[] = d.top3
    .filter((item) => item.className)
    .map((item) => ({
      className: item.className!,
      crop: item.crop ?? d.crop,
      condition: item.condition ?? d.disease,
      healthy: Boolean(item.healthy),
    }));
  const classOptions = classes.length > 0 ? classes : fallbackOptions;

  const send = async (isCorrect: boolean) => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setSubmitting(true);
    setErr(null);
    try {
      if (!demo) {
        await submitFeedback(
          {
            requestId: d.requestId ?? null,
            predictedClass,
            isCorrect,
            correctedLabel: isCorrect ? null : correctedLabel || null,
            notes: notes.trim() || null,
            plotId: plotId?.trim() || null,
          },
          ctrl.signal,
        );
      }
      setSubmitted(isCorrect);
      setOpenCorrect(false);
    } catch {
      setErr(t.feedbackError);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <section
      className="rounded-xl border border-border-hairline bg-card p-4 shadow-card sm:p-5"
      data-testid="feedback-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <p className="flex items-center gap-2 text-lg font-bold tracking-tight text-foreground sm:text-xl">
            <MessageSquarePlus className="h-4 w-4 text-primary" strokeWidth={1.5} />
            {t.feedbackTitle}
          </p>
          <p className="mt-0.5 text-xs leading-normal text-muted-foreground">{t.feedbackSubtitle}</p>
        </div>

        {submitted !== null ? (
          <span
            className="inline-flex items-center gap-1.5 rounded border border-status-confident/35 bg-status-confident-surface px-3 py-1.5 text-xs font-semibold text-status-confident-ink"
            data-testid="feedback-recorded"
          >
            <CheckCircle2 className="h-3.5 w-3.5" strokeWidth={1.5} />
            {t.feedbackSubmitted}
          </span>
        ) : (
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={submitting}
              onClick={() => void send(true)}
              className="inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-md border border-status-confident/45 bg-status-confident-surface px-3 py-1.5 text-xs font-semibold leading-normal text-status-confident-ink hover:opacity-90 disabled:opacity-50"
            >
              <CheckCircle2 className="h-3.5 w-3.5" strokeWidth={1.5} />
              {t.feedbackCorrectBtn}
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => {
                setOpenCorrect((o) => !o);
                void ensureClasses();
              }}
              className="inline-flex min-h-[38px] cursor-pointer items-center gap-1.5 rounded-md border border-border bg-surface-low px-3 py-1.5 text-xs font-semibold leading-normal text-foreground hover:bg-accent disabled:opacity-50"
            >
              <Edit3 className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
              {t.feedbackWrongBtn}
            </button>
          </div>
        )}
      </div>

      {openCorrect && submitted === null && (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void send(false);
          }}
          className="mt-4 space-y-3 border-t border-border-hairline pt-4"
        >
          {classOptions.length > 0 && (
            <div>
              <label
                htmlFor="feedback-class-select"
                className="mb-1 block text-xs font-medium text-muted-foreground"
              >
                {t.feedbackSelectLabel}
              </label>
              <select
                id="feedback-class-select"
                value={correctedLabel}
                onChange={(e) => setCorrectedLabel(e.target.value)}
                className="w-full rounded-lg border border-input bg-surface-low px-3 py-2 text-sm text-foreground focus-visible:outline-2 focus-visible:outline-ring"
              >
                <option value="">—</option>
                {classOptions.map((item) => (
                  <option key={item.className} value={item.className}>
                    {localizeCropName(item.crop, t.lang)} · {localizeConditionName(item.condition, t.lang)}
                  </option>
                ))}
              </select>
            </div>
          )}
          <input
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder={t.feedbackNotesPlaceholder}
            className="w-full rounded-lg border border-input bg-surface-low px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus-visible:outline-2 focus-visible:outline-ring"
          />
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-lg bg-primary px-4 py-2 text-xs font-semibold text-primary-foreground shadow-elegant hover:opacity-95 disabled:opacity-50"
          >
            <Send className="h-3.5 w-3.5" strokeWidth={1.5} />
            {t.feedbackSubmit}
          </button>
        </form>
      )}

      {err && <p className="mt-2 text-xs text-status-ood-ink">{err}</p>}
    </section>
  );
}
