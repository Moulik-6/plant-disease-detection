import type { Diagnosis, HistoryItem } from "./agriscan-api";
import type { Lang } from "./i18n";

export const OFFLINE_DB_NAME = "agriscan_offline_v1";
export const OFFLINE_DB_VERSION = 1;

const STORE_HISTORY = "history_mirror";
const STORE_ADVISORIES = "diagnosis_advisories";
const STORE_QUEUE = "capture_queue";
const HISTORY_SNAPSHOT_KEY = "latest";

export interface QueuedCapture {
  id: string;
  blob: Blob;
  fileName: string;
  mimeType: string;
  crop: string;
  plotId: string;
  lang: Lang;
  useWeather: boolean;
  gradcam: boolean;
  createdAt: string;
}

export interface CachedAdvisoryEntry {
  key: string;
  crop: string;
  disease: string;
  diagnosis: Diagnosis;
  updatedAt: string;
}

export interface SyncQueueOutcome {
  synced: { entry: QueuedCapture; diagnosis: Diagnosis }[];
  remaining: QueuedCapture[];
  lastError: string | null;
}

interface HistorySnapshotRecord {
  key: string;
  updatedAt: string;
  items: HistoryItem[];
}

export function makeAdvisoryKey(crop: string, disease: string): string {
  return `${crop.trim().toLowerCase()}::${disease.trim().toLowerCase()}`;
}

function getIdbFactory(): IDBFactory | null {
  if (typeof globalThis === "undefined") return null;
  const factory = (globalThis as { indexedDB?: IDBFactory }).indexedDB;
  return factory ?? null;
}

function requestToPromise<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB request failed"));
  });
}

function txDone(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction failed"));
    tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction aborted"));
  });
}

async function openOfflineDb(): Promise<IDBDatabase | null> {
  const idb = getIdbFactory();
  if (!idb) return null;

  return new Promise((resolve) => {
    try {
      const req = idb.open(OFFLINE_DB_NAME, OFFLINE_DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_HISTORY)) {
          db.createObjectStore(STORE_HISTORY, { keyPath: "key" });
        }
        if (!db.objectStoreNames.contains(STORE_ADVISORIES)) {
          db.createObjectStore(STORE_ADVISORIES, { keyPath: "key" });
        }
        if (!db.objectStoreNames.contains(STORE_QUEUE)) {
          db.createObjectStore(STORE_QUEUE, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

export async function saveHistorySnapshot(
  items: HistoryItem[],
  plotFilter?: string | null,
): Promise<void> {
  const db = await openOfflineDb();
  if (!db) return;
  try {
    const tx = db.transaction(STORE_HISTORY, "readwrite");
    const store = tx.objectStore(STORE_HISTORY);
    const normFilter = plotFilter?.trim().toLowerCase() ?? "";

    let merged = items;
    if (normFilter) {
      const existing = (await requestToPromise(store.get(HISTORY_SNAPSHOT_KEY))) as
        | HistorySnapshotRecord
        | undefined;
      if (existing?.items?.length) {
        const otherPlots = existing.items.filter(
          (item) => !(item.plotId?.trim().toLowerCase() === normFilter),
        );
        const byId = new Map<string, HistoryItem>();
        for (const item of [...items, ...otherPlots]) {
          byId.set(item.id, item);
        }
        merged = Array.from(byId.values()).sort((a, b) =>
          (b.timestamp || "").localeCompare(a.timestamp || ""),
        );
      }
    }

    const record: HistorySnapshotRecord = {
      key: HISTORY_SNAPSHOT_KEY,
      updatedAt: new Date().toISOString(),
      items: merged,
    };
    store.put(record);
    await txDone(tx);
  } catch {
    // Non-blocking storage fallback
  } finally {
    db.close();
  }
}

export async function getCachedHistory(plotFilter?: string | null): Promise<HistoryItem[]> {
  const db = await openOfflineDb();
  if (!db) return [];
  try {
    const tx = db.transaction(STORE_HISTORY, "readonly");
    const store = tx.objectStore(STORE_HISTORY);
    const rec = (await requestToPromise(store.get(HISTORY_SNAPSHOT_KEY))) as
      | HistorySnapshotRecord
      | undefined;
    const all = rec?.items ?? [];
    const norm = plotFilter?.trim().toLowerCase();
    if (!norm) return all;
    return all.filter((item) => item.plotId?.toLowerCase().includes(norm));
  } catch {
    return [];
  } finally {
    db.close();
  }
}

export async function clearCachedHistory(): Promise<void> {
  const db = await openOfflineDb();
  if (!db) return;
  try {
    const tx = db.transaction(STORE_HISTORY, "readwrite");
    tx.objectStore(STORE_HISTORY).delete(HISTORY_SNAPSHOT_KEY);
    await txDone(tx);
  } catch {
    // Non-blocking
  } finally {
    db.close();
  }
}

export async function saveDiagnosisAdvisory(diagnosis: Diagnosis): Promise<void> {
  const db = await openOfflineDb();
  if (!db) return;
  if (diagnosis.status === "poor_quality" || diagnosis.status === "not_a_plant") {
    db.close();
    return;
  }
  try {
    const key = makeAdvisoryKey(diagnosis.crop, diagnosis.disease);
    const entry: CachedAdvisoryEntry = {
      key,
      crop: diagnosis.crop,
      disease: diagnosis.disease,
      diagnosis,
      updatedAt: new Date().toISOString(),
    };
    const tx = db.transaction(STORE_ADVISORIES, "readwrite");
    tx.objectStore(STORE_ADVISORIES).put(entry);
    await txDone(tx);
  } catch {
    // Non-blocking
  } finally {
    db.close();
  }
}

export async function listCachedAdvisories(): Promise<Record<string, CachedAdvisoryEntry>> {
  const db = await openOfflineDb();
  if (!db) return {};
  try {
    const tx = db.transaction(STORE_ADVISORIES, "readonly");
    const rows = (await requestToPromise(tx.objectStore(STORE_ADVISORIES).getAll())) as
      | CachedAdvisoryEntry[]
      | undefined;
    const map: Record<string, CachedAdvisoryEntry> = {};
    for (const row of rows ?? []) {
      map[row.key] = row;
    }
    return map;
  } catch {
    return {};
  } finally {
    db.close();
  }
}

export async function enqueueCapture(input: {
  file: File | Blob;
  fileName?: string;
  mimeType?: string;
  crop?: string;
  plotId?: string;
  lang?: Lang;
  useWeather?: boolean;
  gradcam?: boolean;
}): Promise<QueuedCapture> {
  const fileName =
    input.fileName ?? (input.file instanceof File ? input.file.name : "leaf-capture.jpg");
  const mimeType = input.mimeType || input.file.type || "image/jpeg";
  const id =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `cap-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

  const entry: QueuedCapture = {
    id,
    blob: input.file,
    fileName,
    mimeType,
    crop: input.crop ?? "",
    plotId: input.plotId ?? "",
    lang: input.lang ?? "en",
    useWeather: Boolean(input.useWeather),
    gradcam: Boolean(input.gradcam),
    createdAt: new Date().toISOString(),
  };

  const db = await openOfflineDb();
  if (!db) return entry;
  try {
    const tx = db.transaction(STORE_QUEUE, "readwrite");
    tx.objectStore(STORE_QUEUE).put(entry);
    await txDone(tx);
  } finally {
    db.close();
  }
  return entry;
}

export async function listQueuedCaptures(): Promise<QueuedCapture[]> {
  const db = await openOfflineDb();
  if (!db) return [];
  try {
    const tx = db.transaction(STORE_QUEUE, "readonly");
    const items = (await requestToPromise(tx.objectStore(STORE_QUEUE).getAll())) as
      | QueuedCapture[]
      | undefined;
    return [...(items ?? [])].sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  } catch {
    return [];
  } finally {
    db.close();
  }
}

export async function removeQueuedCapture(id: string): Promise<void> {
  const db = await openOfflineDb();
  if (!db) return;
  try {
    const tx = db.transaction(STORE_QUEUE, "readwrite");
    tx.objectStore(STORE_QUEUE).delete(id);
    await txDone(tx);
  } finally {
    db.close();
  }
}

export async function clearCaptureQueue(): Promise<void> {
  const db = await openOfflineDb();
  if (!db) return;
  try {
    const tx = db.transaction(STORE_QUEUE, "readwrite");
    tx.objectStore(STORE_QUEUE).clear();
    await txDone(tx);
  } finally {
    db.close();
  }
}

export async function syncQueuedCaptures(
  runPredict: (entry: QueuedCapture, file: File) => Promise<Diagnosis>,
): Promise<SyncQueueOutcome> {
  const items = await listQueuedCaptures();
  const synced: { entry: QueuedCapture; diagnosis: Diagnosis }[] = [];
  let lastError: string | null = null;

  for (const entry of items) {
    try {
      const file = new File([entry.blob], entry.fileName || "leaf-capture.jpg", {
        type: entry.mimeType || entry.blob.type || "image/jpeg",
      });
      const diagnosis = await runPredict(entry, file);
      await saveDiagnosisAdvisory(diagnosis);
      await removeQueuedCapture(entry.id);
      synced.push({ entry, diagnosis });
    } catch (err) {
      lastError = err instanceof Error ? err.message : "Sync interrupted";
      break;
    }
  }

  const remaining = await listQueuedCaptures();
  return { synced, remaining, lastError };
}
