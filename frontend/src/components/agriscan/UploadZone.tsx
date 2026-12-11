import { useRef, useState } from "react";
import { Camera, ImageUp, ScanLine } from "lucide-react";
import { CROPS } from "@/lib/agriscan-api";
import type { T } from "@/lib/i18n";

interface Props {
  t: T;
  preview: string | null;
  scanning: boolean;
  canScan: boolean;
  crop: string;
  onCropChange: (crop: string) => void;
  onFile: (f: File) => void;
  onScan: () => void;
}

export function UploadZone({ t, preview, scanning, canScan, crop, onCropChange, onFile, onScan }: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const camRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);

  const pick = (files: FileList | null) => {
    const f = files?.[0];
    if (f && f.type.startsWith("image/")) onFile(f);
  };

  return (
    <section className="rounded-2xl border border-border bg-card p-4 shadow-card sm:p-5">
      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files); }}
        onClick={() => !preview && fileRef.current?.click()}
        className={`relative grid aspect-[4/3] place-items-center overflow-hidden rounded-xl border-2 border-dashed transition-colors ${drag ? "border-primary bg-primary/5" : "border-border bg-muted/50"} ${preview ? "" : "cursor-pointer"}`}
      >
        {preview ? (
          <>
            <img src={preview} alt="Leaf preview" className="h-full w-full object-cover" />
            {scanning && (
              <div className="absolute inset-0 bg-primary/20">
                <div className="scan-line absolute inset-x-0 h-1 bg-primary-glow shadow-glow" />
                <div className="absolute inset-0 scan-grid" />
              </div>
            )}
          </>
        ) : (
          <div className="px-6 text-center">
            <ImageUp className="mx-auto h-10 w-10 text-primary" />
            <p className="mt-3 font-display font-semibold">{t.uploadTitle}</p>
            <p className="text-sm text-muted-foreground">{t.uploadHint}</p>
          </div>
        )}
      </div>
      <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => pick(e.target.files)} data-testid="file-input" />
      <input ref={camRef} type="file" accept="image/*" capture="environment" className="hidden" onChange={(e) => pick(e.target.files)} />
      <div className="mt-4 grid grid-cols-2 gap-2">
        <button onClick={() => fileRef.current?.click()} className="inline-flex items-center justify-center gap-2 rounded-lg border border-border bg-background px-3 py-2.5 text-sm font-medium hover:bg-accent">
          <ImageUp className="h-4 w-4" /> {preview ? t.replace : t.browse}
        </button>
        <button onClick={() => camRef.current?.click()} className="inline-flex items-center justify-center gap-2 rounded-lg border border-border bg-background px-3 py-2.5 text-sm font-medium hover:bg-accent">
          <Camera className="h-4 w-4" /> {t.camera}
        </button>
      </div>
      <div className="mt-3">
        <label htmlFor="crop-select" className="mb-1 block text-xs font-medium text-muted-foreground">
          {t.cropLabel}
        </label>
        <select
          id="crop-select"
          data-testid="crop-select"
          value={crop}
          onChange={(e) => onCropChange(e.target.value)}
          disabled={scanning}
          className="w-full rounded-lg border border-border bg-background px-3 py-2 text-sm font-medium text-foreground focus:outline-none focus:ring-2 focus:ring-primary/40 disabled:opacity-50"
        >
          <option value="">{t.cropAuto}</option>
          {CROPS.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </div>
      <button onClick={onScan} disabled={!canScan || scanning}
        className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-primary px-4 py-3.5 font-display text-base font-semibold text-primary-foreground shadow-elegant transition-opacity disabled:opacity-50">
        <ScanLine className={`h-5 w-5 ${scanning ? "animate-pulse" : ""}`} />
        {scanning ? t.scanning : t.scan}
      </button>
    </section>
  );
}
