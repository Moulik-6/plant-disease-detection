import { useEffect, useState } from "react";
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
  }, [d.requestId, predictedClass]);

  const ensureClasses = async () => {
    if (classes.length > 0 || demo) return;
    try {
      const list = await getClasses();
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
    setSubmitting(true);
    setErr(null);
    try {
      if (!demo) {
        await submitFeedback({
          requestId: d.requestId ?? null,
          predictedClass,
          isCorrect,
          correctedLabel: isCorrect ? null : correctedLabel || null,
          notes: notes.trim() || null,
          plotId: plotId?.trim() || null,
        });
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
      className="rounded-2xl border border-border bg-card p-5 shadow-card"
      data-testid="feedback-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <p className="flex items-center gap-2 font-display text-sm font-semibold">
            <MessageSquarePlus className="h-4 w-4 text-primary" />
            {t.feedbackTitle}
          </p>
          <p className="mt-0.5 text-xs text-muted-foreground">{t.feedbackSubtitle}</p>
        </div>

        {submitted !== null ? (
          <span
            className="inline-flex items-center gap-1.5 rounded-full bg-success/15 px-3 py-1 text-xs font-semibold text-success"
            data-testid="feedback-recorded"
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            {t.feedbackSubmitted}
          </span>
        ) : (
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              disabled={submitting}
              onClick={() => void send(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-success/40 bg-success/10 px-3 py-1.5 text-xs font-semibold text-success hover:bg-success/20 disabled:opacity-50"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              {t.feedbackCorrectBtn}
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => {
                setOpenCorrect((o) => !o);
                void ensureClasses();
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-border bg-background px-3 py-1.5 text-xs font-semibold text-foreground hover:bg-accent disabled:opacity-50"
            >
              <Edit3 className="h-3.5 w-3.5" />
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
          className="mt-4 space-y-3 border-t border-border pt-4"
        >
          {classOptions.length > 0 && (
            <div>
              <label htmlFor="feedback-class-select" className="mb-1 block text-xs font-medium text-muted-foreground">
                {t.feedbackSelectLabel}
              </label>
              <select
                id="feedback-class-select"
                value={correctedLabel}
                onChange={(e) => setCorrectedLabel(e.target.value)}
                className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm text-foreground focus:outline-none focus:ring-2 focus:ring-primary/40"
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
            className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-primary/40"
          />
          <button
            type="submit"
            disabled={submitting}
            className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-primary px-4 py-2 text-xs font-semibold text-primary-foreground shadow-elegant disabled:opacity-50"
          >
            <Send className="h-3.5 w-3.5" />
            {t.feedbackSubmit}
          </button>
        </form>
      )}

      {err && <p className="mt-2 text-xs text-destructive">{err}</p>}
    </section>
  );
}
