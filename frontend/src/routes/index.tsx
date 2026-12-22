import { createFileRoute } from "@tanstack/react-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { FlaskConical, Leaf } from "lucide-react";
import { toast } from "sonner";
import { Header } from "@/components/agriscan/Header";
import { UploadZone } from "@/components/agriscan/UploadZone";
import { ResultCard } from "@/components/agriscan/ResultCard";
import { GradCamViewer } from "@/components/agriscan/GradCamViewer";
import { AdvisoryCard } from "@/components/agriscan/AdvisoryCard";
import { HistoryDrawer } from "@/components/agriscan/HistoryDrawer";
import { RetakeCoachingCard } from "@/components/agriscan/RetakeCoachingCard";
import { KvkEscalationCard } from "@/components/agriscan/KvkEscalationCard";
import { FeedbackCard } from "@/components/FeedbackCard";
import {
  CROPS,
  checkHealth,
  clearHistory,
  getClasses,
  getHistory,
  predict,
  type Diagnosis,
  type HealthResponse,
  type HistoryItem,
} from "@/lib/agriscan-api";
import { DEMO_HISTORY, DEMO_ORIGINAL, DEMO_RESULTS } from "@/lib/demo-data";
import { dictionaries, type Lang } from "@/lib/i18n";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "AgriScan — Plant Disease Diagnosis" },
      { name: "description", content: "Scan a leaf photo to diagnose crop disease, see a Grad-CAM heatmap and get IPM field advice." },
      { property: "og:title", content: "AgriScan — Plant Disease Diagnosis" },
      { property: "og:description", content: "Scan a leaf photo to diagnose crop disease with Grad-CAM insight and IPM advice." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

function getOptionalCoordinates(): Promise<{ lat: number; lon: number } | null> {
  if (typeof navigator === "undefined" || !navigator.geolocation) return Promise.resolve(null);
  return new Promise((resolve) => {
    navigator.geolocation.getCurrentPosition(
      (pos) => resolve({ lat: pos.coords.latitude, lon: pos.coords.longitude }),
      () => resolve(null),
      { timeout: 3500, maximumAge: 300000 },
    );
  });
}

function ScanningSkeleton() {
  return (
    <div className="space-y-4" data-testid="scanning-skeleton">
      <div className="rounded-2xl border border-border bg-card p-5 shadow-card">
        <div className="skeleton-shimmer h-6 w-44 rounded-lg" />
        <div className="mt-4 grid gap-4 sm:grid-cols-[1fr_auto]">
          <div className="space-y-3">
            <div className="skeleton-shimmer h-4 w-24 rounded" />
            <div className="skeleton-shimmer h-7 w-52 rounded-lg" />
            <div className="skeleton-shimmer h-5 w-32 rounded-full" />
          </div>
          <div className="skeleton-shimmer h-28 w-28 rounded-full" />
        </div>
      </div>
      <div className="rounded-2xl border border-border bg-card p-5 shadow-card">
        <div className="skeleton-shimmer h-5 w-36 rounded" />
        <div className="skeleton-shimmer mt-3 h-48 w-full rounded-xl" />
      </div>
    </div>
  );
}

export function Index() {
  const [lang, setLang] = useState<Lang>("en");
  const t = dictionaries[lang];
  const [demo, setDemo] = useState(false);
  const [status, setStatus] = useState<"checking" | "online" | "offline">("checking");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [crop, setCrop] = useState<string>("");
  const [availableCrops, setAvailableCrops] = useState<string[]>([...CROPS]);
  const [plotId, setPlotId] = useState<string>("");
  const [useWeather, setUseWeather] = useState(false);
  const [includeGradcam, setIncludeGradcam] = useState(true);
  const [scanning, setScanning] = useState(false);
  const [result, setResult] = useState<Diagnosis | null>(null);
  const [demoIdx, setDemoIdx] = useState(0);
  const [histOpen, setHistOpen] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [histLoading, setHistLoading] = useState(false);
  const [histError, setHistError] = useState<string | null>(null);
  const pickerTriggerRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    let alive = true;
    const run = () =>
      checkHealth().then((h) => {
        if (!alive) return;
        setHealth(h);
        setStatus(h ? "online" : "offline");
      });
    void run();
    void getClasses()
      .then((list) => {
        if (!alive || !list.length) return;
        const uniq = Array.from(new Set(list.map((item) => item.crop).filter(Boolean))).sort((a, b) =>
          a.localeCompare(b),
        );
        if (uniq.length > 0) setAvailableCrops(uniq);
      })
      .catch(() => {
        // Keep static 27-crop fallback when offline
      });
    const id = setInterval(run, 15000);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  useEffect(() => () => { if (preview?.startsWith("blob:")) URL.revokeObjectURL(preview); }, [preview]);

  const onFile = (f: File) => {
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
  };

  const toggleDemo = (v: boolean) => {
    setDemo(v);
    setResult(null);
    if (v && !file) setPreview(DEMO_ORIGINAL);
    if (!v && !file) setPreview(null);
  };

  const runScan = async (overrideCrop?: string) => {
    const activeCrop = overrideCrop !== undefined ? overrideCrop : crop;
    setScanning(true);
    setResult(null);
    try {
      if (demo) {
        await new Promise((r) => setTimeout(r, 900));
        const d = DEMO_RESULTS[demoIdx % DEMO_RESULTS.length]!;
        setDemoIdx((i) => i + 1);
        setResult(file ? d : { ...d });
      } else if (file) {
        const coords = useWeather ? await getOptionalCoordinates() : null;
        setResult(
          await predict(file, {
            crop: activeCrop,
            plotId,
            lat: coords?.lat ?? null,
            lon: coords?.lon ?? null,
            lang,
            gradcam: includeGradcam,
          }),
        );
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Scan failed", {
        description: "Check that the backend is running, or turn on Demo mode.",
      });
    } finally {
      setScanning(false);
    }
  };

  const onConfirmCrop = (chosenCrop: string) => {
    setCrop(chosenCrop);
    void runScan(chosenCrop);
  };

  const loadHistory = useCallback(
    async (filterPlot?: string) => {
      setHistError(null);
      if (demo) {
        const norm = filterPlot?.trim().toLowerCase();
        setHistory(
          norm ? DEMO_HISTORY.filter((item) => item.plotId?.toLowerCase().includes(norm)) : DEMO_HISTORY,
        );
        return;
      }
      setHistLoading(true);
      try {
        setHistory(await getHistory(filterPlot));
      } catch (e) {
        setHistError(e instanceof Error ? e.message : "Could not load history");
      } finally {
        setHistLoading(false);
      }
    },
    [demo],
  );

  const openHistory = () => {
    setHistOpen(true);
    void loadHistory(plotId);
  };

  const onClear = async () => {
    if (demo) {
      setHistory([]);
      return;
    }
    try {
      await clearHistory();
      setHistory([]);
      toast.success(t.clear);
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Clear failed");
    }
  };

  const isGateRejected = result?.status === "poor_quality" || result?.status === "not_a_plant";
  const showKvkEscalation =
    Boolean(result) && !isGateRejected && (result?.tier === "uncertain" || result?.tier === "not_recognised");

  return (
    <div className="min-h-screen">
      <Header
        t={t}
        lang={lang}
        onLang={setLang}
        status={status}
        health={health}
        latestEnergyScore={result?.energyScore ?? null}
        latestOodScore={result?.oodScore ?? null}
        latestOodMethod={result?.oodMethod ?? null}
        demo={demo}
        onDemo={toggleDemo}
        onHistory={openHistory}
      />
      <main className="mx-auto grid max-w-5xl gap-5 px-4 py-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:items-start">
        <div className="space-y-3 lg:sticky lg:top-24">
          {demo && (
            <p className="flex items-center gap-2 rounded-xl bg-accent px-3 py-2 text-sm font-medium text-accent-foreground">
              <FlaskConical className="h-4 w-4 shrink-0" /> {t.demoHint}
            </p>
          )}
          <UploadZone
            t={t}
            preview={preview}
            scanning={scanning}
            canScan={demo || !!file}
            crop={crop}
            crops={availableCrops}
            onCropChange={setCrop}
            plotId={plotId}
            onPlotIdChange={setPlotId}
            useWeather={useWeather}
            onUseWeatherChange={setUseWeather}
            includeGradcam={includeGradcam}
            onIncludeGradcamChange={setIncludeGradcam}
            onFile={onFile}
            onScan={() => void runScan()}
            pickerTriggerRef={pickerTriggerRef}
          />
        </div>
        <div className="space-y-5">
          {scanning ? (
            <ScanningSkeleton />
          ) : result ? (
            isGateRejected ? (
              <RetakeCoachingCard t={t} d={result} onRetake={() => pickerTriggerRef.current?.()} />
            ) : (
              <>
                <ResultCard t={t} d={result} onConfirmCrop={onConfirmCrop} scanning={scanning} />
                {showKvkEscalation && <KvkEscalationCard t={t} d={result} plotId={plotId} />}
                <GradCamViewer
                  t={t}
                  original={preview ?? DEMO_ORIGINAL}
                  heatmap={result.gradcam}
                  note={result.gradcamNote ?? null}
                />
                <AdvisoryCard t={t} d={result} />
                <FeedbackCard t={t} d={result} plotId={plotId} demo={demo} />
              </>
            )
          ) : (
            <div className="grid min-h-64 place-items-center rounded-2xl border border-dashed border-border bg-card/60 p-8 text-center">
              <div>
                <Leaf className="mx-auto h-10 w-10 text-primary" />
                <p className="mt-3 max-w-xs text-sm text-muted-foreground">{t.emptyResult}</p>
              </div>
            </div>
          )}
        </div>
      </main>
      <HistoryDrawer
        t={t}
        open={histOpen}
        onOpenChange={setHistOpen}
        items={history}
        loading={histLoading}
        error={histError}
        onClear={onClear}
        onFilterPlot={(p) => void loadHistory(p)}
      />
    </div>
  );
}
