import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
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
import { sanitizeSteps, type Diagnosis } from "@/lib/agriscan-api";
import { localizeAdvisoryText, type Lang, type T } from "@/lib/i18n";

type TabId = "all" | "verify" | "organic" | "chemical" | "prevention";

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

export function AdvisoryCard({ t, d }: { t: T; d: Diagnosis }) {
  const [activeTab, setActiveTab] = useState<TabId>("all");
  const [speaking, setSpeaking] = useState(false);
  const [voiceMissing, setVoiceMissing] = useState(false);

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
    { id: "organic", title: t.culturalControls, items: culturalControls, Icon: Sprout },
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
      id: "organic",
      label: t.tabOrganic,
      count: culturalControls.length + organicBiological.length + fallbackTreatment.length,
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

  return (
    <section className="rounded-2xl border border-border bg-card p-5 shadow-card" data-testid="advisory">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <p className="flex items-center gap-2 font-display text-sm font-semibold">
          <Sprout className="h-4 w-4 text-primary" /> {t.advisory}
        </p>
        {hasSpeechApi && (summary || hasStructuredSections) && (
          <button
            type="button"
            onClick={toggleSpeech}
            data-testid="tts-button"
            className={`inline-flex items-center gap-1.5 rounded-lg border border-border px-2.5 py-1 text-xs font-semibold transition-colors ${
              speaking ? "bg-primary text-primary-foreground" : "bg-background text-foreground hover:bg-accent"
            }`}
          >
            {speaking ? <Square className="h-3 w-3" /> : <Volume2 className="h-3.5 w-3.5" />}
            {speaking ? t.ttsStop : t.ttsListen}
          </button>
        )}
      </div>

      {voiceMissing && t.lang !== "en" && (
        <p className="mb-3 rounded-lg border border-border/70 bg-muted/40 px-3 py-1.5 text-xs text-muted-foreground" data-testid="tts-no-voice">
          {t.ttsNoVoiceNotice}
        </p>
      )}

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

      {hasStructuredSections && (
        <div className="mb-4 flex flex-wrap gap-1.5 rounded-xl bg-muted/60 p-1" role="tablist" aria-label={t.advisory}>
          {tabOptions
            .filter((tab) => tab.id === "all" || tab.count > 0)
            .map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={activeTab === tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition-colors ${
                  activeTab === tab.id
                    ? "bg-card text-foreground shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {tab.label} ({tab.count})
              </button>
            ))}
        </div>
      )}

      {visibleSections.map(({ title, items, Icon, variant }) =>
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
