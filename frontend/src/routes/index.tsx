import { createFileRoute } from "@tanstack/react-router";
import { useCallback, useEffect, useState } from "react";
import { FlaskConical, Leaf } from "lucide-react";
import { toast } from "sonner";
import { Header } from "@/components/agriscan/Header";
import { UploadZone } from "@/components/agriscan/UploadZone";
import { ResultCard } from "@/components/agriscan/ResultCard";
import { GradCamViewer } from "@/components/agriscan/GradCamViewer";
import { AdvisoryCard } from "@/components/agriscan/AdvisoryCard";
import { HistoryDrawer } from "@/components/agriscan/HistoryDrawer";
import { checkHealth, clearHistory, getHistory, predict, type Diagnosis, type HistoryItem } from "@/lib/agriscan-api";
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

function Index() {
  const [lang, setLang] = useState<Lang>("en");
  const t = dictionaries[lang];
  const [demo, setDemo] = useState(false);
  const [status, setStatus] = useState<"checking" | "online" | "offline">("checking");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [crop, setCrop] = useState<string>("");
  const [scanning, setScanning] = useState(false);
  const [result, setResult] = useState<Diagnosis | null>(null);
  const [demoIdx, setDemoIdx] = useState(0);
  const [histOpen, setHistOpen] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [histLoading, setHistLoading] = useState(false);
  const [histError, setHistError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const run = () => checkHealth().then((ok) => alive && setStatus(ok ? "online" : "offline"));
    void run();
    const id = setInterval(run, 15000);
    return () => { alive = false; clearInterval(id); };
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
        await new Promise((r) => setTimeout(r, 1400));
        const d = DEMO_RESULTS[demoIdx % DEMO_RESULTS.length]!;
        setDemoIdx((i) => i + 1);
        setResult(file ? d : { ...d });
      } else if (file) {
        setResult(await predict(file, activeCrop));
      }
    } catch (e) {
      toast.error(e instanceof Error ? e.message : "Scan failed", { description: "Check that the backend is running, or turn on Demo mode." });
    } finally {
      setScanning(false);
    }
  };

  const onConfirmCrop = (chosenCrop: string) => {
    setCrop(chosenCrop);
    void runScan(chosenCrop);
  };

  const loadHistory = useCallback(async () => {
    setHistError(null);
    if (demo) { setHistory(DEMO_HISTORY); return; }
    setHistLoading(true);
    try { setHistory(await getHistory()); }
    catch (e) { setHistError(e instanceof Error ? e.message : "Could not load history"); }
    finally { setHistLoading(false); }
  }, [demo]);

  const openHistory = () => { setHistOpen(true); void loadHistory(); };

  const onClear = async () => {
    if (demo) { setHistory([]); return; }
    try { await clearHistory(); setHistory([]); toast.success(t.clear); }
    catch (e) { toast.error(e instanceof Error ? e.message : "Clear failed"); }
  };

  return (
    <div className="min-h-screen">
      <Header t={t} lang={lang} onLang={setLang} status={status} demo={demo} onDemo={toggleDemo} onHistory={openHistory} />
      <main className="mx-auto grid max-w-5xl gap-5 px-4 py-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:items-start">
        <div className="space-y-3 lg:sticky lg:top-24">
          {demo && (
            <p className="flex items-center gap-2 rounded-xl bg-accent px-3 py-2 text-sm font-medium text-accent-foreground">
              <FlaskConical className="h-4 w-4 shrink-0" /> {t.demoHint}
            </p>
          )}
          <UploadZone t={t} preview={preview} scanning={scanning} canScan={demo || !!file} crop={crop} onCropChange={setCrop} onFile={onFile} onScan={() => void runScan()} />
        </div>
        <div className="space-y-5">
          {result ? (
            <>
              <ResultCard t={t} d={result} onConfirmCrop={onConfirmCrop} scanning={scanning} />
              <GradCamViewer t={t} original={preview ?? DEMO_ORIGINAL} heatmap={result.gradcam} />
              <AdvisoryCard t={t} d={result} />
            </>
          ) : (
            <div className="grid min-h-64 place-items-center rounded-2xl border border-dashed border-border bg-card/60 p-8 text-center">
              <div>
                <Leaf className={`mx-auto h-10 w-10 text-primary ${scanning ? "animate-bounce" : ""}`} />
                <p className="mt-3 max-w-xs text-sm text-muted-foreground">{scanning ? t.scanning : t.emptyResult}</p>
              </div>
            </div>
          )}
        </div>
      </main>
      <HistoryDrawer t={t} open={histOpen} onOpenChange={setHistOpen} items={history} loading={histLoading} error={histError} onClear={onClear} />
    </div>
  );
}
