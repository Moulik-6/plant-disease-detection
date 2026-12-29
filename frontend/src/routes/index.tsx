import { PlotBook, Research } from "@/components/agriscan/PlotBook";
import { createFileRoute } from "@tanstack/react-router";
import {
  Camera,
  ChevronDown,
  CloudUpload,
  Cpu,
  FlaskConical,
  History,
  RefreshCw,
  ScanLine,
  Sun,
  WifiOff,
} from "lucide-react";
import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";

import { FeedbackCard } from "@/components/FeedbackCard";
import { AdvisoryCard } from "@/components/agriscan/AdvisoryCard";
import { GradCamViewer } from "@/components/agriscan/GradCamViewer";
import { Header, type WorkbenchView } from "@/components/agriscan/Header";
import { KvkEscalationCard } from "@/components/agriscan/KvkEscalationCard";
import { PanelErrorBoundary } from "@/components/agriscan/PanelErrorBoundary";
import { PipelineExplorerCard } from "@/components/agriscan/PipelineTraceCard";
import { ResultCard } from "@/components/agriscan/ResultCard";
import { RetakeCoachingCard } from "@/components/agriscan/RetakeCoachingCard";
import { UploadZone } from "@/components/agriscan/UploadZone";
import { compressLeafImage } from "@/lib/image-compress";
import {
  clearCachedHistory,
  enqueueCapture,
  getCachedHistory,
  listCachedAdvisories,
  listQueuedCaptures,
  saveDiagnosisAdvisory,
  saveHistorySnapshot,
  syncQueuedCaptures,
  type CachedAdvisoryEntry,
  type QueuedCapture,
} from "@/lib/offline-store";

const LazyFieldHistoryView = lazy(() =>
  import("@/components/agriscan/FieldHistoryView").then((m) => ({ default: m.FieldHistoryView })),
);
const LazyHistoryDrawer = lazy(() =>
  import("@/components/agriscan/HistoryDrawer").then((m) => ({ default: m.HistoryDrawer })),
);
import {
  CROPS,
  checkHealth,
  clearHistory,
  getClasses,
  getHistory,
  isAbortError,
  isOfflineOrNetworkError,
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
      { title: "AgriScan v3 — Plant Disease Screening & IPM Workbench" },
      {
        name: "description",
        content:
          "Scan a leaf photo to diagnose crop disease across 102 classes and 27 crops with Neg-Entropy OOD verification and IPM field advice.",
      },
      { property: "og:title", content: "AgriScan v3 — Plant Disease Screening & IPM Workbench" },
      {
        property: "og:description",
        content: "102-class, 27-crop leaf disease diagnosis with 3-family ONNX ensemble and IPM advice.",
      },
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
      <div className="rounded-xl border border-border-hairline bg-card p-5 shadow-card">
        <div className="skeleton-shimmer h-6 w-44 rounded" />
        <div className="mt-4 grid gap-4 sm:grid-cols-[1fr_auto]">
          <div className="space-y-3">
            <div className="skeleton-shimmer h-4 w-24 rounded" />
            <div className="skeleton-shimmer h-8 w-56 rounded" />
            <div className="skeleton-shimmer h-5 w-32 rounded" />
          </div>
          <div className="skeleton-shimmer h-24 w-24 rounded-full" />
        </div>
      </div>
      <div className="rounded-xl border border-border-hairline bg-card p-5 shadow-card">
        <div className="skeleton-shimmer h-5 w-36 rounded" />
        <div className="skeleton-shimmer mt-3 h-40 w-full rounded-lg" />
      </div>
    </div>
  );
}

export function Index() {
  const [lang, setLang] = useState<Lang>("en");
  const t = dictionaries[lang];
  const [activeView, setActiveView] = useState<WorkbenchView>("workbench");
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
  const [captureExpanded, setCaptureExpanded] = useState(true);
  const [howAiOpen, setHowAiOpen] = useState(false);
  const [demoIdx, setDemoIdx] = useState(0);
  const [histOpen, setHistOpen] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [histLoading, setHistLoading] = useState(false);
  const [histError, setHistError] = useState<string | null>(null);
  const [historyOfflineCached, setHistoryOfflineCached] = useState(false);
  const [cachedAdvisories, setCachedAdvisories] = useState<Record<string, CachedAdvisoryEntry>>({});
  const [queuedCaptures, setQueuedCaptures] = useState<QueuedCapture[]>([]);
  const [syncingQueue, setSyncingQueue] = useState(false);

  const pickerTriggerRef = useRef<(() => void) | null>(null);
  const predictAbortRef = useRef<AbortController | null>(null);
  const historyAbortRef = useRef<AbortController | null>(null);
  const healthAbortRef = useRef<AbortController | null>(null);
  const syncingQueueRef = useRef(false);

  const isOnnxOnlyBackend = !demo && health?.backend === "onnx";

  const refreshHealth = useCallback(async () => {
    healthAbortRef.current?.abort();
    const ctrl = new AbortController();
    healthAbortRef.current = ctrl;
    const h = await checkHealth(ctrl.signal);
    if (ctrl.signal.aborted) return;
    setHealth(h);
    setStatus(h ? "online" : "offline");
  }, []);

  useEffect(() => {
    if (health?.backend === "onnx" && !demo) {
      setIncludeGradcam(false);
    }
  }, [health?.backend, demo]);

  const syncQueue = useCallback(async () => {
    if (syncingQueueRef.current) return;
    if (typeof navigator !== "undefined" && navigator.onLine === false) return;
    const pending = await listQueuedCaptures();
    if (pending.length === 0) {
      setQueuedCaptures([]);
      return;
    }
    syncingQueueRef.current = true;
    setSyncingQueue(true);
    try {
      const outcome = await syncQueuedCaptures(async (entry, queuedFile) => {
        const coords = entry.useWeather ? await getOptionalCoordinates() : null;
        return predict(queuedFile, {
          crop: entry.crop,
          plotId: entry.plotId,
          lat: coords?.lat ?? null,
          lon: coords?.lon ?? null,
          lang: entry.lang,
          gradcam: entry.gradcam,
        });
      });
      setQueuedCaptures(outcome.remaining);
      if (outcome.synced.length > 0) {
        const latest = outcome.synced[outcome.synced.length - 1]!;
        setResult(latest.diagnosis);
        setPreview(URL.createObjectURL(latest.entry.blob));
        setCaptureExpanded(false);
        setStatus("online");
        const advMap = await listCachedAdvisories();
        setCachedAdvisories(advMap);
        toast.success(
          `${t.syncSuccessToast}: ${latest.diagnosis.crop} — ${latest.diagnosis.disease}`,
        );
      } else if (outcome.lastError) {
        toast.error(t.syncError);
      }
    } finally {
      syncingQueueRef.current = false;
      setSyncingQueue(false);
    }
  }, [t.syncSuccessToast, t.syncError]);

  useEffect(() => {
    let alive = true;
    const classesCtrl = new AbortController();

    void refreshHealth();
    void listQueuedCaptures().then((q) => {
      if (alive) setQueuedCaptures(q);
    });
    void listCachedAdvisories().then((advMap) => {
      if (alive) setCachedAdvisories(advMap);
    });
    void getClasses(classesCtrl.signal)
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

    const intervalId = setInterval(() => {
      if (typeof document === "undefined" || document.visibilityState === "visible") {
        void refreshHealth();
      }
    }, 30000);

    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void refreshHealth();
      }
    };
    const onOnline = () => {
      void refreshHealth();
      void syncQueue();
    };
    const onOffline = () => {
      setStatus("offline");
    };
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibility);
    }
    if (typeof window !== "undefined") {
      window.addEventListener("online", onOnline);
      window.addEventListener("offline", onOffline);
    }

    return () => {
      alive = false;
      clearInterval(intervalId);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibility);
      }
      if (typeof window !== "undefined") {
        window.removeEventListener("online", onOnline);
        window.removeEventListener("offline", onOffline);
      }
      classesCtrl.abort();
      healthAbortRef.current?.abort();
      predictAbortRef.current?.abort();
      historyAbortRef.current?.abort();
    };
  }, [refreshHealth, syncQueue]);

  useEffect(
    () => () => {
      if (preview?.startsWith("blob:")) URL.revokeObjectURL(preview);
    },
    [preview],
  );

  const onFile = (f: File) => {
    predictAbortRef.current?.abort();
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setCaptureExpanded(true);
  };

  const clearSpecimen = () => {
    predictAbortRef.current?.abort();
    setFile(null);
    setPreview(null);
    setResult(null);
    setCaptureExpanded(true);
  };

  const loadSample = () => {
    predictAbortRef.current?.abort();
    setDemo(true);
    setFile(null);
    setPreview(DEMO_ORIGINAL);
    setResult(null);
    setCaptureExpanded(true);
  };

  const toggleDemo = (v: boolean) => {
    predictAbortRef.current?.abort();
    setDemo(v);
    setResult(null);
    setCaptureExpanded(true);
    if (v && !file) setPreview(DEMO_ORIGINAL);
    if (!v && !file) setPreview(null);
    if (!v && health?.backend === "onnx") setIncludeGradcam(false);
    if (v) setIncludeGradcam(true);
  };

  const runScan = async (overrideCrop?: string) => {
    const activeCrop = overrideCrop !== undefined ? overrideCrop : crop;
    predictAbortRef.current?.abort();
    const ctrl = new AbortController();
    predictAbortRef.current = ctrl;

    setScanning(true);
    setResult(null);
    let preparedFile: File | null = file;
    const gradcamFlag = isOnnxOnlyBackend ? false : includeGradcam;
    try {
      if (demo) {
        await new Promise((resolve, reject) => {
          const timer = setTimeout(resolve, 550);
          ctrl.signal.addEventListener(
            "abort",
            () => {
              clearTimeout(timer);
              reject(new DOMException("Aborted", "AbortError"));
            },
            { once: true },
          );
        });
        if (ctrl.signal.aborted) return;
        const d = DEMO_RESULTS[demoIdx % DEMO_RESULTS.length]!;
        setDemoIdx((i) => i + 1);
        setResult(file ? d : { ...d });
        setCaptureExpanded(false);
      } else if (file) {
        const uploadFile = await compressLeafImage(file);
        preparedFile = uploadFile;
        if (ctrl.signal.aborted) return;

        if (typeof navigator !== "undefined" && navigator.onLine === false) {
          await enqueueCapture({
            file: uploadFile,
            crop: activeCrop,
            plotId,
            lang,
            useWeather,
            gradcam: gradcamFlag,
          });
          setQueuedCaptures(await listQueuedCaptures());
          setStatus("offline");
          return;
        }

        const coords = useWeather ? await getOptionalCoordinates() : null;
        if (ctrl.signal.aborted) return;
        const diagnosis = await predict(uploadFile, {
          crop: activeCrop,
          plotId,
          lat: coords?.lat ?? null,
          lon: coords?.lon ?? null,
          lang,
          gradcam: gradcamFlag,
          signal: ctrl.signal,
        });
        if (ctrl.signal.aborted) return;
        setResult(diagnosis);
        setCaptureExpanded(false);
        void saveDiagnosisAdvisory(diagnosis).then(() =>
          listCachedAdvisories().then(setCachedAdvisories),
        );
      }
    } catch (e) {
      if (isAbortError(e)) return;
      if (!demo && preparedFile && isOfflineOrNetworkError(e)) {
        await enqueueCapture({
          file: preparedFile,
          crop: activeCrop,
          plotId,
          lang,
          useWeather,
          gradcam: gradcamFlag,
        });
        setQueuedCaptures(await listQueuedCaptures());
        setStatus("offline");
        return;
      }
      toast.error(t.scanError, {
        description: t.scanHint,
      });
    } finally {
      if (predictAbortRef.current === ctrl) {
        setScanning(false);
      }
    }
  };

  const onConfirmCrop = (chosenCrop: string) => {
    setCrop(chosenCrop);
    void runScan(chosenCrop);
  };

  const loadHistory = useCallback(
    async (filterPlot?: string) => {
      historyAbortRef.current?.abort();
      setHistError(null);
      if (demo) {
        const norm = filterPlot?.trim().toLowerCase();
        setHistoryOfflineCached(false);
        setHistory(
          norm ? DEMO_HISTORY.filter((item) => item.plotId?.toLowerCase().includes(norm)) : DEMO_HISTORY,
        );
        return;
      }
      const ctrl = new AbortController();
      historyAbortRef.current = ctrl;
      setHistLoading(true);
      try {
        if (typeof navigator !== "undefined" && navigator.onLine === false) {
          throw new TypeError("Offline");
        }
        const data = await getHistory(filterPlot, ctrl.signal);
        if (!ctrl.signal.aborted) {
          setHistory(data);
          setHistoryOfflineCached(false);
          void saveHistorySnapshot(data, filterPlot);
          void listCachedAdvisories().then(setCachedAdvisories);
        }
      } catch (e) {
        if (isAbortError(e)) return;
        const [cached, advMap] = await Promise.all([
          getCachedHistory(filterPlot),
          listCachedAdvisories(),
        ]);
        if (ctrl.signal.aborted) return;
        setCachedAdvisories(advMap);
        if (cached.length > 0 || isOfflineOrNetworkError(e)) {
          setHistory(cached);
          setHistoryOfflineCached(true);
          setHistError(null);
        } else {
          setHistError(t.historyError);
        }
      } finally {
        if (historyAbortRef.current === ctrl) {
          setHistLoading(false);
        }
      }
    },
    [demo, t.historyError],
  );

  const openHistory = () => {
    setHistOpen(true);
    void loadHistory(plotId);
  };

  const handleViewChange = (nextView: WorkbenchView) => {
    setActiveView(nextView);
    if (nextView === "history") {
      void loadHistory(plotId);
    }
    if (typeof window !== "undefined") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  };

  const onClear = async () => {
    if (demo) {
      setHistory([]);
      return;
    }
    try {
      await clearHistory();
      await clearCachedHistory();
      setHistory([]);
      setHistoryOfflineCached(false);
      toast.success(t.clear);
    } catch {
      toast.error(t.clearError);
    }
  };

  const isGateRejected = result?.status === "poor_quality" || result?.status === "not_a_plant";
  const showKvkEscalation =
    Boolean(result) && !isGateRejected && (result?.tier === "uncertain" || result?.tier === "not_recognised");
  const showGradcamCard =
    Boolean(result?.gradcam) && result?.gradcamAvailable !== false && !isOnnxOnlyBackend;
  const mobileCollapsedCapture = Boolean(result) && !scanning && !captureExpanded;

  return (
    <div className="min-h-screen bg-background text-foreground">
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
        activeView={activeView}
        onViewChange={handleViewChange}
      />

      <main className="mx-auto max-w-[1320px] px-3 pt-4 pb-24 sm:px-6 sm:py-7">
        {status === "offline" && !demo && (
          <div
            role="status"
            data-testid="offline-banner"
            className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-status-uncertain/45 bg-status-uncertain-surface px-4 py-3 text-xs text-status-uncertain-ink"
          >
            <div className="flex items-center gap-2 font-medium leading-normal">
              <WifiOff className="h-4 w-4 shrink-0" strokeWidth={1.5} />
              <span>{t.offlineBannerTitle}</span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void refreshHealth()}
                className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-md border border-border bg-card px-3 py-1 font-semibold text-foreground hover:bg-accent"
              >
                <RefreshCw className="h-3.5 w-3.5 text-primary" strokeWidth={1.5} />
                {t.retryConnection}
              </button>
              <button
                type="button"
                onClick={() => toggleDemo(true)}
                className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-md border border-primary bg-primary px-3 py-1 font-semibold text-primary-foreground hover:opacity-95"
              >
                <FlaskConical className="h-3.5 w-3.5" strokeWidth={1.5} />
                {t.enableDemo}
              </button>
            </div>
          </div>
        )}

        {queuedCaptures.length > 0 && (
          <div
            role="status"
            data-testid="offline-queue-banner"
            className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-primary/35 bg-accent px-4 py-3 text-xs text-foreground"
          >
            <div className="flex items-center gap-2 font-medium leading-normal">
              <CloudUpload className="h-4 w-4 shrink-0 text-primary" strokeWidth={1.5} />
              <span>
                {queuedCaptures.length === 1
                  ? t.offlineQueueSingle
                  : t.offlineQueuePlural.replace("{count}", String(queuedCaptures.length))}
              </span>
            </div>
            <button
              type="button"
              disabled={syncingQueue}
              onClick={() => void syncQueue()}
              data-testid="sync-queue-button"
              className="inline-flex min-h-[36px] cursor-pointer items-center gap-1.5 rounded-md border border-primary bg-primary px-3 py-1 font-semibold text-primary-foreground hover:opacity-95 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${syncingQueue ? "animate-spin" : ""}`}
                strokeWidth={1.5}
              />
              {syncingQueue ? t.syncingNow : t.syncNowBtn}
            </button>
          </div>
        )}

        <Research t={t} />
        {activeView === "history" ? (
          <Suspense fallback={<div className="skeleton-shimmer h-64 rounded-xl border border-border-hairline" />}>
            <LazyFieldHistoryView
              demo={demo}
              t={t}
              items={history}
              loading={histLoading}
              error={histError}
              offlineCached={historyOfflineCached}
              advisories={cachedAdvisories}
              onRefresh={() => void loadHistory(plotId)}
              onClear={onClear}
            />
          </Suspense>
        ) : (
          <div className="space-y-5">
            {!demo && !scanning && <PlotBook t={t} current={plotId} crops={availableCrops} select={(id, selectedCrop) => {
              setPlotId(id);
              setCrop(selectedCrop);
              setResult(null);
              setCaptureExpanded(true);
            }} />}
            {!mobileCollapsedCapture && (
              <div className="border-b border-border-hairline pb-3">
                <h1 className="text-2xl font-bold tracking-tight text-foreground sm:text-3xl">
                  {t.workbenchTitle}
                </h1>
                <p className="mt-0.5 text-sm text-muted-foreground">{t.workbenchSubtitle}</p>
              </div>
            )}

            <div className="grid gap-5 lg:grid-cols-12 lg:items-start">
              <div className="space-y-3 lg:sticky lg:top-20 lg:col-span-5">
                {demo && (
                  <p className="flex items-center gap-2 rounded-lg border border-primary/30 bg-accent px-3.5 py-2 text-xs font-medium leading-normal text-accent-foreground">
                    <FlaskConical className="h-4 w-4 shrink-0 text-primary" strokeWidth={1.5} /> {t.demoHint}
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
                  gradcamDisabled={isOnnxOnlyBackend}
                  gradcamDisabledReason={t.gradcamOnnxDisabled}
                  collapsed={mobileCollapsedCapture}
                  onExpandCapture={() => setCaptureExpanded(true)}
                  onFile={onFile}
                  onScan={() => void runScan()}
                  onLoadSample={loadSample}
                  onClear={clearSpecimen}
                  pickerTriggerRef={pickerTriggerRef}
                />
              </div>

              <div className="space-y-4 lg:col-span-7">
                {scanning ? (
                  <ScanningSkeleton />
                ) : result ? (
                  <PanelErrorBoundary
                    title={t.panelErrorTitle}
                    hint={t.panelErrorHint}
                    retryLabel={t.panelRetry}
                  >
                    {isGateRejected ? (
                      <RetakeCoachingCard
                        t={t}
                        d={result}
                        onRetake={() => {
                          setCaptureExpanded(true);
                          pickerTriggerRef.current?.();
                        }}
                      />
                    ) : (
                      <div className="space-y-4">
                        <ResultCard
                          t={t}
                          d={result}
                          specimenPreview={preview}
                          onConfirmCrop={onConfirmCrop}
                          scanning={scanning}
                        />
                        {showKvkEscalation && <KvkEscalationCard t={t} d={result} plotId={plotId} />}
                        {showGradcamCard && (
                          <GradCamViewer
                            t={t}
                            original={preview ?? DEMO_ORIGINAL}
                            heatmap={result.gradcam}
                            note={result.gradcamNote ?? null}
                            gradcamAvailable={result.gradcamAvailable ?? null}
                          />
                        )}
                        <AdvisoryCard t={t} d={result} />
                        <FeedbackCard t={t} d={result} plotId={plotId} demo={demo} />
                      </div>
                    )}
                  </PanelErrorBoundary>
                ) : (
                  <section
                    className="rounded-xl border border-border-hairline bg-card p-5 shadow-card"
                    data-testid="empty-field-guide"
                  >
                    <p className="text-base font-bold text-foreground">{t.emptyResult}</p>
                    <ul className="mt-3 space-y-2.5 text-sm text-muted-foreground">
                      <li className="flex items-start gap-2.5">
                        <Sun className="mt-0.5 h-4 w-4 shrink-0 text-primary" strokeWidth={1.5} />
                        <span>{t.retakeChecklist}</span>
                      </li>
                      <li className="flex items-start gap-2.5">
                        <Camera className="mt-0.5 h-4 w-4 shrink-0 text-primary" strokeWidth={1.5} />
                        <span>{t.precheckLowGreen}</span>
                      </li>
                    </ul>
                  </section>
                )}
              </div>
            </div>

            {/* Unified expandable Technical Trace & Architecture Drawer (zero duplicate pipeline widgets) */}
            <section className="rounded-xl border border-border-hairline bg-card shadow-card">
              <button
                type="button"
                onClick={() => setHowAiOpen((o) => !o)}
                aria-expanded={howAiOpen}
                data-testid="how-ai-works-toggle"
                className="flex min-h-[52px] w-full cursor-pointer items-center justify-between gap-3 px-4 py-3 text-left sm:px-5"
              >
                <div className="flex min-w-0 items-center gap-2.5">
                  <Cpu className="h-4 w-4 shrink-0 text-primary" strokeWidth={1.5} />
                  <div className="min-w-0">
                    <p className="text-sm font-bold text-foreground">{t.howAiWorks}</p>
                    <p className="truncate text-xs text-muted-foreground">{t.pipelineSubtitle}</p>
                  </div>
                </div>
                <ChevronDown
                  className={`h-4 w-4 shrink-0 text-muted-foreground transition-transform ${
                    howAiOpen ? "rotate-180" : ""
                  }`}
                  strokeWidth={1.5}
                />
              </button>

              {howAiOpen && (
                <div className="border-t border-border-hairline p-3 sm:p-4" data-testid="how-ai-works-drawer">
                  <PipelineExplorerCard
                    t={t}
                    diagnosis={result}
                    health={health}
                    scanning={scanning}
                  />
                </div>
              )}
            </section>
          </div>
        )}
      </main>

      {/* Sticky mobile bottom navigation (>= 48px touch targets) */}
      <nav
        aria-label={t.mobileViews}
        data-testid="mobile-bottom-nav"
        className="fixed inset-x-0 bottom-0 z-40 pb-[env(safe-area-inset-bottom)] grid grid-cols-2 border-t border-border-hairline bg-background sm:hidden"
      >
        <button
          type="button"
          onClick={() => {
            handleViewChange("workbench");
            if (result && !captureExpanded) setCaptureExpanded(true);
          }}
          aria-current={activeView === "workbench" ? "page" : undefined}
          className={`flex min-h-[52px] cursor-pointer items-center justify-center gap-2 text-sm font-semibold ${
            activeView === "workbench"
              ? "bg-accent text-accent-foreground"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <ScanLine className="h-4 w-4" strokeWidth={1.5} />
          <span>{t.navScan}</span>
        </button>
        <button
          type="button"
          onClick={() => handleViewChange("history")}
          aria-current={activeView === "history" ? "page" : undefined}
          className={`flex min-h-[52px] cursor-pointer items-center justify-center gap-2 border-l border-border-hairline text-sm font-semibold ${
            activeView === "history"
              ? "bg-accent text-accent-foreground"
              : "text-muted-foreground hover:text-foreground"
          }`}
        >
          <History className="h-4 w-4" strokeWidth={1.5} />
          <span>{t.history}</span>
        </button>
      </nav>

      {histOpen && (
        <Suspense fallback={null}>
          <LazyHistoryDrawer
            t={t}
            open={histOpen}
            onOpenChange={setHistOpen}
            items={history}
            loading={histLoading}
            error={histError}
            offlineCached={historyOfflineCached}
            onClear={onClear}
            onFilterPlot={(p) => void loadHistory(p)}
          />
        </Suspense>
      )}
    </div>
  );
}
