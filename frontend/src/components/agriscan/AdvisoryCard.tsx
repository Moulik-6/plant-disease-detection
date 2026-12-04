import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  FlaskConical,
  Info,
  Leaf,
  ShieldCheck,
  Sprout,
  type LucideIcon,
} from "lucide-react";
import { sanitizeSteps, type Diagnosis } from "@/lib/agriscan-api";
import { localizeAdvisoryText, type T } from "@/lib/i18n";

interface AdvisorySection {
  title: string;
  items: string[];
  Icon: LucideIcon;
  variant?: "default" | "chemical";
}

export function AdvisoryCard({ t, d }: { t: T; d: Diagnosis }) {
  const adv = d.advisory;
  const low = d.tier !== "confident" || adv.mode === "uncertain_triage";
  const advTriage = sanitizeSteps(adv.triageSteps);
  const rawTriageItems = advTriage.length > 0 ? advTriage : sanitizeSteps(d.triage);
  const symptomsToVerify = sanitizeSteps(adv.symptomsToVerify);
  const culturalControls = sanitizeSteps(adv.culturalControls);
  const organicBiological = sanitizeSteps(adv.organicBiological);
  const chemicalActiveIngredients = sanitizeSteps(adv.chemicalActiveIngredients);
  const prevention = sanitizeSteps(adv.prevention);
  const treatment = sanitizeSteps(d.treatment);

  const hasStructuredSections =
    rawTriageItems.length > 0 ||
    symptomsToVerify.length > 0 ||
    culturalControls.length > 0 ||
    organicBiological.length > 0 ||
    chemicalActiveIngredients.length > 0 ||
    prevention.length > 0;

  const fallbackTreatment = !hasStructuredSections ? treatment : [];
  const { summary, triageItems, safetyText, hasUntranslatedText } = localizeAdvisoryText(
    d,
    t.lang,
    rawTriageItems,
    fallbackTreatment,
  );

  const sections: AdvisorySection[] = [
    { title: t.triage, items: triageItems, Icon: ShieldCheck },
    { title: t.symptomsToVerify, items: symptomsToVerify, Icon: Eye },
    { title: t.culturalControls, items: culturalControls, Icon: Sprout },
    { title: t.organicBiological, items: organicBiological, Icon: Leaf },
    {
      title: t.chemicalActiveIngredients,
      items: chemicalActiveIngredients,
      Icon: FlaskConical,
      variant: "chemical",
    },
    { title: t.prevention, items: prevention, Icon: CheckCircle2 },
  ];

  if (fallbackTreatment.length > 0) {
    sections.push({ title: t.treatment, items: fallbackTreatment, Icon: Sprout });
  }

  const hasAnyContent =
    low || Boolean(summary) || hasStructuredSections || fallbackTreatment.length > 0 || Boolean(safetyText);

  return (
    <section className="rounded-2xl border border-border bg-card p-5 shadow-card" data-testid="advisory">
      <p className="mb-4 flex items-center gap-2 font-display text-sm font-semibold">
        <Sprout className="h-4 w-4 text-primary" /> {t.advisory}
      </p>

      {hasUntranslatedText && t.untranslatedAdvisoryNote && (
        <p
          className="mb-4 flex items-center gap-1.5 rounded-lg border border-border/70 bg-muted/40 px-3 py-2 text-xs text-muted-foreground"
          data-testid="untranslated-note"
        >
          <Info className="h-3.5 w-3.5 shrink-0" />
          <span>{t.untranslatedAdvisoryNote}</span>
        </p>
      )}

      {low && (
        <div
          role="alert"
          className={`mb-4 flex gap-2 rounded-xl border p-3 text-sm font-medium ${
            d.tier === "uncertain" ? "border-warning/40 bg-warning/10" : "border-destructive/40 bg-destructive/10"
          }`}
        >
          <AlertTriangle
            className={`mt-0.5 h-4 w-4 shrink-0 ${d.tier === "uncertain" ? "text-warning" : "text-destructive"}`}
          />
          <span>{t.lowWarning}</span>
        </div>
      )}

      {summary && (
        <p className="mb-4 rounded-xl border border-primary/20 bg-primary/5 p-3.5 text-sm leading-relaxed text-foreground">
          {summary}
        </p>
      )}

      {sections.map(({ title, items, Icon, variant }) =>
        items.length > 0 ? (
          <div key={title} className="mb-4 last:mb-0">
            <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              <Icon className="h-3.5 w-3.5" />
              {title}
            </p>
            {variant === "chemical" ? (
              <div className="flex flex-wrap gap-2">
                {items.map((ingredient, i) => (
                  <span
                    key={`${ingredient}-${i}`}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-warning/40 bg-warning/10 px-3 py-1.5 text-sm font-medium text-foreground"
                  >
                    {ingredient}
                  </span>
                ))}
              </div>
            ) : (
              <ol className="space-y-2">
                {items.map((step, i) => (
                  <li key={i} className="flex gap-3 rounded-lg bg-muted/60 p-3 text-sm">
                    <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-primary text-xs font-bold text-primary-foreground">
                      {i + 1}
                    </span>
                    <span className="min-w-0 leading-relaxed">{step}</span>
                  </li>
                ))}
              </ol>
            )}
          </div>
        ) : null,
      )}

      {safetyText && (
        <div className="mt-4 flex gap-2 rounded-xl border border-border bg-muted/40 p-3 text-xs leading-relaxed text-muted-foreground">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-muted-foreground" />
          <div>
            <span className="font-semibold text-foreground">{t.safetyNote}: </span>
            {safetyText}
          </div>
        </div>
      )}

      {!hasAnyContent && <p className="text-sm text-muted-foreground">{t.noAdvisory}</p>}
    </section>
  );
}
