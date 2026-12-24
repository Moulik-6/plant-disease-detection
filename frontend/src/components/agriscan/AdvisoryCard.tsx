import { useEffect, useId, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Eye,
  FlaskConical,
  Info,
  Leaf,
  ShieldCheck,
  Sprout,
  Square,
  Volume2,
  type LucideIcon,
} from "lucide-react";
import { motion, useReducedMotion } from "motion/react";

import { sanitizeSteps, type Diagnosis } from "@/lib/agriscan-api";
import { localizeAdvisoryText, type Lang, type T } from "@/lib/i18n";

type TabId = "all" | "verify" | "cultural" | "organic" | "chemical" | "prevention";

interface AdvisorySection {
  id: Exclude<TabId, "all">;
  title: string;
  items: string[];
  Icon: LucideIcon;
  variant?: "default" | "chemical";
}

const SPEECH_LOCALE: Record<Lang, string> = {
  en: "en-IN",
  te: "te-IN",
  hi: "hi-IN",
};

function SectionList({
  title,
  items,
  Icon,
  variant,
  safetyFirstText,
  hideHeading = false,
}: {
  title: string;
  items: string[];
  Icon: LucideIcon;
  variant?: "default" | "chemical" | undefined;
  safetyFirstText?: string | undefined;
  hideHeading?: boolean;
}) {
  if (items.length === 0) return null;

  return (
    <div className="mb-4 last:mb-0">
      {!hideHeading && (
        <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-muted-foreground">
          <Icon className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
          {title}
        </p>
      )}
      {variant === "chemical" && safetyFirstText && (
        <p
          className="mb-2.5 flex items-start gap-2 rounded-lg border border-status-uncertain/45 bg-status-uncertain-surface px-3 py-2 text-xs font-medium leading-relaxed text-status-uncertain-ink"
          data-testid="safety-first-warning"
        >
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" strokeWidth={1.5} />
          <span>{safetyFirstText}</span>
        </p>
      )}
      {variant === "chemical" ? (
        <div className="flex flex-wrap gap-2">
          {items.map((ingredient, i) => (
            <span
              key={`${ingredient}-${i}`}
              className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface-low px-3 py-1.5 font-mono text-xs font-semibold text-foreground"
            >
              {ingredient}
            </span>
          ))}
        </div>
      ) : (
        <ol className="divide-y divide-border-hairline text-sm leading-relaxed text-foreground sm:text-base">
          {items.map((step, i) => (
            <li key={i} className="flex gap-2.5 py-2 first:pt-0 last:pb-0">
              <span className="tabular-readout mt-0.5 w-5 shrink-0 font-mono text-xs font-semibold text-muted-foreground">
                {i + 1}
              </span>
              <span className="min-w-0 leading-relaxed text-foreground">{step}</span>
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}

export function AdvisoryCard({ t, d }: { t: T; d: Diagnosis }) {
  const [activeTab, setActiveTab] = useState<TabId>("all");
  const [speaking, setSpeaking] = useState(false);
  const [voiceMissing, setVoiceMissing] = useState(false);
  const [isMobile, setIsMobile] = useState(false);
  const [verifyOpenMobile, setVerifyOpenMobile] = useState(true);
  const [whatToDoOpenMobile, setWhatToDoOpenMobile] = useState(false);
  const [preventionOpenMobile, setPreventionOpenMobile] = useState(false);
  const prefersReducedMotion = useReducedMotion() ?? false;
  const tabLayoutId = useId();

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(max-width: 639px)");
    const update = () => setIsMobile(mq.matches);
    update();
    mq.addEventListener?.("change", update);
    return () => mq.removeEventListener?.("change", update);
  }, []);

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

  const allSections: AdvisorySection[] = [
    { id: "verify", title: t.triage, items: triageItems, Icon: ShieldCheck },
    { id: "verify", title: t.symptomsToVerify, items: symptomsToVerify, Icon: Eye },
    { id: "cultural", title: t.culturalControls, items: culturalControls, Icon: Sprout },
    { id: "organic", title: t.organicBiological, items: organicBiological, Icon: Leaf },
    {
      id: "chemical",
      title: t.chemicalActiveIngredients,
      items: chemicalActiveIngredients,
      Icon: FlaskConical,
      variant: "chemical",
    },
    { id: "prevention", title: t.prevention, items: prevention, Icon: CheckCircle2 },
  ];

  if (fallbackTreatment.length > 0) {
    allSections.push({ id: "organic", title: t.treatment, items: fallbackTreatment, Icon: Sprout });
  }

  const visibleSections =
    activeTab === "all" ? allSections : allSections.filter((sec) => sec.id === activeTab);

  const hasAnyContent =
    low || Boolean(summary) || hasStructuredSections || fallbackTreatment.length > 0 || Boolean(safetyText);

  const hasSpeechApi =
    typeof window !== "undefined" &&
    "speechSynthesis" in window &&
    typeof window.SpeechSynthesisUtterance !== "undefined";

  useEffect(() => {
    if (!hasSpeechApi) {
      setVoiceMissing(false);
      return;
    }
    const synth = window.speechSynthesis;
    const checkVoices = () => {
      const voices = synth.getVoices?.() ?? [];
      if (voices.length === 0) {
        setVoiceMissing(false);
        return;
      }
      const prefix = t.lang.toLowerCase();
      setVoiceMissing(!voices.some((v) => v.lang.toLowerCase().startsWith(prefix)));
    };
    checkVoices();
    if (typeof synth.addEventListener === "function") {
      synth.addEventListener("voiceschanged", checkVoices);
      return () => {
        synth.removeEventListener("voiceschanged", checkVoices);
        synth.cancel?.();
      };
    }
    synth.onvoiceschanged = checkVoices;
    return () => {
      synth.onvoiceschanged = null;
      synth.cancel?.();
    };
  }, [hasSpeechApi, t.lang]);

  useEffect(() => {
    setActiveTab("all");
    setSpeaking(false);
    setVerifyOpenMobile(true);
    setWhatToDoOpenMobile(false);
    setPreventionOpenMobile(false);
    if (hasSpeechApi) {
      window.speechSynthesis.cancel?.();
    }
  }, [d, hasSpeechApi]);

  const toggleSpeech = () => {
    if (!hasSpeechApi) return;
    const synth = window.speechSynthesis;
    if (speaking) {
      synth.cancel();
      setSpeaking(false);
      return;
    }
    const chunks = [
      summary,
      ...triageItems,
      ...symptomsToVerify,
      ...culturalControls,
      ...organicBiological,
      ...prevention,
    ].filter(Boolean);
    if (chunks.length === 0) return;

    synth.cancel();
    const utterance = new window.SpeechSynthesisUtterance(chunks.join(". "));
    utterance.lang = SPEECH_LOCALE[t.lang];
    const voices = synth.getVoices?.() ?? [];
    const matchedVoice = voices.find((v) => v.lang.toLowerCase().startsWith(t.lang));
    if (matchedVoice) utterance.voice = matchedVoice;
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = () => setSpeaking(false);
    setSpeaking(true);
    synth.speak(utterance);
  };

  const tabOptions: { id: TabId; label: string; count: number }[] = [
    {
      id: "all",
      label: t.tabAll,
      count: allSections.reduce((acc, s) => acc + s.items.length, 0),
    },
    {
      id: "verify",
      label: t.tabVerify,
      count: triageItems.length + symptomsToVerify.length,
    },
    {
      id: "cultural",
      label: t.tabCultural,
      count: culturalControls.length,
    },
    {
      id: "organic",
      label: t.tabOrganic,
      count: organicBiological.length + fallbackTreatment.length,
    },
    {
      id: "chemical",
      label: t.tabChemical,
      count: chemicalActiveIngredients.length,
    },
    {
      id: "prevention",
      label: t.tabPrevention,
      count: prevention.length,
    },
  ];

  const safetyFirstLine = safetyText || t.safetyFirstLine;
  const verifySections = allSections.filter((s) => s.id === "verify" && s.items.length > 0);
  const actionSections = allSections.filter(
    (s) => (s.id === "cultural" || s.id === "organic" || s.id === "chemical") && s.items.length > 0,
  );
  const preventionSections = allSections.filter((s) => s.id === "prevention" && s.items.length > 0);

  return (
    <section
      className="rounded-xl border border-border-hairline bg-card p-4 shadow-card sm:p-5"
      data-testid="advisory"
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <p className="flex items-center gap-2 text-lg font-bold tracking-tight text-foreground sm:text-xl">
          <Sprout className="h-4 w-4 text-primary" strokeWidth={1.5} /> {t.advisory}
        </p>
        {hasSpeechApi && (summary || hasStructuredSections) && (
          <button
            type="button"
            onClick={toggleSpeech}
            data-testid="tts-button"
            className={`inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-lg border border-border px-3 py-1.5 text-xs font-semibold leading-normal ${
              speaking
                ? "bg-primary text-primary-foreground"
                : "bg-surface-low text-foreground hover:bg-accent"
            }`}
          >
            {speaking ? (
              <Square className="h-3 w-3" strokeWidth={1.5} />
            ) : (
              <Volume2 className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
            )}
            {speaking ? t.ttsStop : t.ttsListen}
          </button>
        )}
      </div>

      {voiceMissing && t.lang !== "en" && (
        <p
          className="mb-3 rounded-lg border border-border-hairline bg-surface-low px-3 py-2 text-xs leading-relaxed text-muted-foreground"
          data-testid="tts-no-voice"
        >
          {t.ttsNoVoiceNotice}
        </p>
      )}

      {hasUntranslatedText && t.untranslatedAdvisoryNote && (
        <p
          className="mb-3 flex items-center gap-1.5 rounded-lg border border-border-hairline bg-surface-low px-3 py-2 text-xs leading-relaxed text-muted-foreground"
          data-testid="untranslated-note"
        >
          <Info className="h-3.5 w-3.5 shrink-0 text-primary" strokeWidth={1.5} />
          <span>{t.untranslatedAdvisoryNote}</span>
        </p>
      )}

      {low && (
        <div
          role="alert"
          className={`mb-4 flex gap-2 rounded-lg border p-3.5 text-sm font-medium leading-relaxed ${
            d.tier === "uncertain"
              ? "border-status-uncertain/40 bg-status-uncertain-surface text-status-uncertain-ink"
              : "border-status-ood/40 bg-status-ood-surface text-status-ood-ink"
          }`}
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" strokeWidth={1.5} />
          <span>{t.lowWarning}</span>
        </div>
      )}

      {summary && (
        <p className="mb-4 rounded-lg bg-surface-low p-3.5 text-sm leading-relaxed text-foreground sm:text-base">
          {summary}
        </p>
      )}

      {isMobile ? (
        <div className="divide-y divide-border-hairline" data-testid="advisory-mobile-accordions">
          {verifySections.length > 0 && (
            <div className="py-2">
              <button
                type="button"
                onClick={() => setVerifyOpenMobile((o) => !o)}
                aria-expanded={verifyOpenMobile}
                className="flex min-h-[44px] w-full cursor-pointer items-center justify-between text-left text-sm font-bold text-foreground"
              >
                <span>{t.symptomsToVerify}</span>
                <ChevronDown
                  className={`h-4 w-4 text-muted-foreground transition-transform ${verifyOpenMobile ? "rotate-180" : ""}`}
                  strokeWidth={1.5}
                />
              </button>
              {verifyOpenMobile && (
                <div className="pt-2 pb-1">
                  {verifySections.map((sec) => (
                    <SectionList
                      key={sec.title}
                      title={sec.title}
                      items={sec.items}
                      Icon={sec.Icon}
                      hideHeading={verifySections.length === 1 && sec.title === t.symptomsToVerify}
                    />
                  ))}
                </div>
              )}
            </div>
          )}

          {actionSections.length > 0 && (
            <div className="py-2">
              <button
                type="button"
                onClick={() => setWhatToDoOpenMobile((o) => !o)}
                aria-expanded={whatToDoOpenMobile}
                className="flex min-h-[44px] w-full cursor-pointer items-center justify-between text-left text-sm font-bold text-foreground"
              >
                <span>{t.whatToDoTitle}</span>
                <ChevronDown
                  className={`h-4 w-4 text-muted-foreground transition-transform ${whatToDoOpenMobile ? "rotate-180" : ""}`}
                  strokeWidth={1.5}
                />
              </button>
              {whatToDoOpenMobile && (
                <div className="pt-2 pb-1">
                  {actionSections.map((sec) => (
                    <SectionList
                      key={sec.title}
                      title={sec.title}
                      items={sec.items}
                      Icon={sec.Icon}
                      variant={sec.variant}
                      safetyFirstText={sec.variant === "chemical" ? safetyFirstLine : undefined}
                    />
                  ))}
                </div>
              )}
            </div>
          )}

          {preventionSections.length > 0 && (
            <div className="py-2">
              <button
                type="button"
                onClick={() => setPreventionOpenMobile((o) => !o)}
                aria-expanded={preventionOpenMobile}
                className="flex min-h-[44px] w-full cursor-pointer items-center justify-between text-left text-sm font-bold text-foreground"
              >
                <span>{t.prevention}</span>
                <ChevronDown
                  className={`h-4 w-4 text-muted-foreground transition-transform ${preventionOpenMobile ? "rotate-180" : ""}`}
                  strokeWidth={1.5}
                />
              </button>
              {preventionOpenMobile && (
                <div className="pt-2 pb-1">
                  {preventionSections.map((sec) => (
                    <SectionList
                      key={sec.title}
                      title={sec.title}
                      items={sec.items}
                      Icon={sec.Icon}
                      hideHeading
                    />
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        <>
          {hasStructuredSections && (
            <div
              className="mb-4 flex flex-wrap gap-1 rounded-lg border border-border-hairline bg-surface-low p-1"
              role="tablist"
              aria-label={t.advisory}
            >
              {tabOptions
                .filter((tab) => tab.id === "all" || tab.count > 0)
                .map((tab) => {
                  const selected = activeTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      role="tab"
                      aria-selected={selected}
                      onClick={() => setActiveTab(tab.id)}
                      className={`relative cursor-pointer rounded-md px-2.5 py-1.5 text-xs font-semibold leading-normal ${
                        selected ? "text-foreground" : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      {selected && (
                        <motion.span
                          layoutId={`ipm-tab-${tabLayoutId}`}
                          transition={
                            prefersReducedMotion
                              ? { duration: 0 }
                              : { type: "spring", stiffness: 380, damping: 30 }
                          }
                          className="absolute inset-0 rounded-md border border-border bg-card shadow-card"
                        />
                      )}
                      <span className="relative z-10">
                        {tab.label} ({tab.count})
                      </span>
                    </button>
                  );
                })}
            </div>
          )}

          {visibleSections.map(({ title, items, Icon, variant }) => (
            <SectionList
              key={title}
              title={title}
              items={items}
              Icon={Icon}
              variant={variant}
              safetyFirstText={variant === "chemical" ? safetyFirstLine : undefined}
            />
          ))}
        </>
      )}

      {safetyText && chemicalActiveIngredients.length === 0 && (
        <p className="mt-4 flex items-start gap-2 rounded-lg border border-border-hairline bg-surface-low px-3 py-2 text-xs leading-relaxed text-muted-foreground">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" strokeWidth={1.5} />
          <span>{safetyText}</span>
        </p>
      )}

      {!hasAnyContent && <p className="text-sm text-muted-foreground">{t.noAdvisory}</p>}
    </section>
  );
}
