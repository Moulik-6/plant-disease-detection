import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { normalizeDiagnosis, type HistoryItem } from "@/lib/agriscan-api";
import { dictionaries } from "@/lib/i18n";
import {
  clearCaptureQueue,
  clearCachedHistory,
  enqueueCapture,
  getCachedHistory,
  listCachedAdvisories,
  listQueuedCaptures,
  makeAdvisoryKey,
  removeQueuedCapture,
  saveDiagnosisAdvisory,
  saveHistorySnapshot,
  syncQueuedCaptures,
} from "@/lib/offline-store";
import { Index } from "@/routes/index";

/**
 * Lightweight in-memory IDBFactory shim so offline-store IndexedDB code paths
 * execute authentically under Vitest/jsdom without external packages.
 */
function createInMemoryIdbFactory(): IDBFactory {
  const databases = new Map<string, { stores: Map<string, Map<string, unknown>> }>();

  const makeReq = <T,>() => {
    const req: Partial<IDBRequest<T>> & {
      _succeed: (v: T) => void;
      _fail: (err: Error) => void;
    } = {
      onsuccess: null,
      onerror: null,
      _succeed(value: T) {
        (req as { result: T }).result = value;
        req.onsuccess?.call(req as unknown as IDBRequest<T>, new Event("success"));
      },
      _fail(err: Error) {
        (req as { error: DOMException }).error = err as unknown as DOMException;
        req.onerror?.call(req as unknown as IDBRequest<T>, new Event("error"));
      },
    };
    return req as IDBRequest<T> & { _succeed: (v: T) => void; _fail: (e: Error) => void };
  };

  return {
    open(name: string) {
      let dbEntry = databases.get(name);
      const isNew = !dbEntry;
      if (!dbEntry) {
        dbEntry = { stores: new Map() };
        databases.set(name, dbEntry);
      }

      const openReq = makeReq<IDBDatabase>() as unknown as IDBOpenDBRequest & {
        _succeed: (v: IDBDatabase) => void;
      };

      const dbObj = {
        get objectStoreNames() {
          return {
            contains: (storeName: string) => dbEntry!.stores.has(storeName),
          } as unknown as DOMStringList;
        },
        createObjectStore(storeName: string) {
          if (!dbEntry!.stores.has(storeName)) {
            dbEntry!.stores.set(storeName, new Map());
          }
          return {} as IDBObjectStore;
        },
        transaction(storeName: string) {
          const storeMap = dbEntry!.stores.get(storeName) ?? new Map<string, unknown>();
          const tx = {
            oncomplete: null as ((ev: Event) => void) | null,
            onerror: null as ((ev: Event) => void) | null,
            onabort: null as ((ev: Event) => void) | null,
            objectStore() {
              return {
                put(val: Record<string, unknown>) {
                  const key = String(val["id"] ?? val["key"] ?? "");
                  storeMap.set(key, val);
                  const r = makeReq<IDBValidKey>();
                  queueMicrotask(() => {
                    r._succeed(key);
                    tx.oncomplete?.(new Event("complete"));
                  });
                  return r;
                },
                get(key: string) {
                  const r = makeReq<unknown>();
                  queueMicrotask(() => r._succeed(storeMap.get(String(key))));
                  return r;
                },
                getAll() {
                  const r = makeReq<unknown[]>();
                  queueMicrotask(() => r._succeed(Array.from(storeMap.values())));
                  return r;
                },
                delete(key: string) {
                  storeMap.delete(String(key));
                  const r = makeReq<undefined>();
                  queueMicrotask(() => {
                    r._succeed(undefined);
                    tx.oncomplete?.(new Event("complete"));
                  });
                  return r;
                },
                clear() {
                  storeMap.clear();
                  const r = makeReq<undefined>();
                  queueMicrotask(() => {
                    r._succeed(undefined);
                    tx.oncomplete?.(new Event("complete"));
                  });
                  return r;
                },
              } as unknown as IDBObjectStore;
            },
          } as unknown as IDBTransaction;
          return tx;
        },
        close() {},
      } as unknown as IDBDatabase;

      queueMicrotask(() => {
        if (isNew && openReq.onupgradeneeded) {
          (openReq as { result: IDBDatabase }).result = dbObj;
          openReq.onupgradeneeded(new Event("upgradeneeded") as unknown as IDBVersionChangeEvent);
        }
        openReq._succeed(dbObj);
      });

      return openReq;
    },
  } as unknown as IDBFactory;
}

describe("Phase 5B: offline-store, history mirror, and offline capture queue", () => {
  beforeEach(() => {
    vi.stubGlobal("indexedDB", createInMemoryIdbFactory());
    if (!URL.createObjectURL) {
      vi.stubGlobal("URL", { ...URL, createObjectURL: () => "blob:mock-leaf", revokeObjectURL: vi.fn() });
    } else {
      vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock-leaf");
      vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    }
    vi.spyOn(window, "scrollTo").mockImplementation(() => {});
    Object.defineProperty(navigator, "onLine", { configurable: true, value: true });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("supports queue add, FIFO list, sync, partial failure retention, remove, and clear", async () => {
    const f1 = new File(["img-1"], "leaf1.jpg", { type: "image/jpeg" });
    const f2 = new File(["img-2"], "leaf2.jpg", { type: "image/jpeg" });

    const q1 = await enqueueCapture({ file: f1, crop: "Tomato", plotId: "north-1", lang: "en" });
    await new Promise((r) => setTimeout(r, 4));
    const q2 = await enqueueCapture({ file: f2, crop: "Cotton", plotId: "south-2", lang: "te" });

    const list = await listQueuedCaptures();
    expect(list.map((i) => i.id)).toEqual([q1.id, q2.id]);
    expect(list[0]?.crop).toBe("Tomato");
    expect(list[1]?.plotId).toBe("south-2");

    // Partial sync: first succeeds, second drops connection -> q2 remains intact cleanly
    const d1 = normalizeDiagnosis({
      request_id: "sync-1",
      crop: "Tomato",
      condition: "Early blight",
      confidence: 0.91,
      status: "confident",
      advisory: { summary: "Remove infected leaves.", cultural_controls: ["Mulch soil."] },
    });

    const partial = await syncQueuedCaptures(async (entry) => {
      if (entry.id === q1.id) return d1;
      throw new TypeError("Failed to fetch");
    });

    expect(partial.synced).toHaveLength(1);
    expect(partial.synced[0]?.diagnosis.disease).toBe("Early blight");
    expect(partial.remaining).toHaveLength(1);
    expect(partial.remaining[0]?.id).toBe(q2.id);

    // Advisory saved from synced diagnosis
    const advMap = await listCachedAdvisories();
    expect(advMap[makeAdvisoryKey("Tomato", "Early blight")]?.diagnosis.advisory.summary).toBe(
      "Remove infected leaves.",
    );

    // Complete second item manually or clear
    await removeQueuedCapture(q2.id);
    expect(await listQueuedCaptures()).toHaveLength(0);

    await enqueueCapture({ file: f1 });
    await clearCaptureQueue();
    expect(await listQueuedCaptures()).toHaveLength(0);
  });

  it("mirrors Field History and cached advisories to IndexedDB for offline reading", async () => {
    const items: HistoryItem[] = [
      { id: "h1", timestamp: "2026-12-24T10:00:00Z", crop: "Rice", disease: "Leaf Blast", confidence: 0.9, tier: "confident", plotId: "east-2", severityTier: "mild", affectedAreaPct: 9 },
      { id: "h2", timestamp: "2026-12-23T09:00:00Z", crop: "Tomato", disease: "Early Blight", confidence: 0.85, tier: "confident", plotId: "west-5", severityTier: "moderate", affectedAreaPct: 22 },
    ];
    await saveHistorySnapshot(items);
    expect(await getCachedHistory()).toHaveLength(2);
    expect(await getCachedHistory("east-2")).toHaveLength(1);

    await clearCachedHistory();
    expect(await getCachedHistory()).toHaveLength(0);
  });

  it("queues leaf capture when navigator.onLine is false and syncs automatically when connection returns", async () => {
    Object.defineProperty(navigator, "onLine", { configurable: true, value: false });

    const predictResponsePayload = {
      request_id: "synced-req-1",
      predicted_class: "Cotton___Bacterial_blight",
      crop: "Cotton",
      condition: "Bacterial blight",
      confidence: 0.89,
      status: "confident",
      latency_ms: 410,
      inference_latency_ms: 390,
      gradcam_available: false,
      top3: [{ class_name: "Cotton___Bacterial_blight", crop: "Cotton", condition: "Bacterial blight", confidence: 0.89 }],
      advisory: {
        advisory_mode: "ipm_full",
        summary: "Inspect leaves for water-soaked angular spots.",
        cultural_controls: ["Remove badly damaged leaves."],
      },
      caution: "Preliminary screening aid.",
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/classes")) {
        return new Response("[]", { status: 200 });
      }
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify({ status: "ok", mode: "ensemble", backend: "onnx", device: "cpu", models_loaded: 3, model_names: [], weights: [] }), { status: 200 });
      }
      if (url.endsWith("/predict") && init?.method === "POST") {
        return new Response(JSON.stringify(predictResponsePayload), { status: 200 });
      }
      return new Response("{}", { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<Index />);

    const fileInput = screen.getByTestId("file-input") as HTMLInputElement;
    const leafFile = new File(["mock-leaf"], "cotton.jpg", { type: "image/jpeg" });
    fireEvent.change(fileInput, { target: { files: [leafFile] } });

    fireEvent.click(screen.getByRole("button", { name: dictionaries.en.scan }));

    // Saved cleanly to IndexedDB without failing or losing image
    await waitFor(() => {
      expect(screen.getByTestId("offline-queue-banner")).toHaveTextContent(dictionaries.en.offlineQueueSingle);
    });
    expect(await listQueuedCaptures()).toHaveLength(1);

    // Regain connection and fire online event -> automatic sync runs /predict & updates verdict
    Object.defineProperty(navigator, "onLine", { configurable: true, value: true });
    window.dispatchEvent(new Event("online"));

    await waitFor(() => {
      expect(screen.getByTestId("result")).toHaveTextContent("Bacterial blight");
    });
    expect(screen.queryByTestId("offline-queue-banner")).not.toBeInTheDocument();
    expect(await listQueuedCaptures()).toHaveLength(0);
  });

  it("shows saved offline history chip and cached IPM advice when backend is unreachable", async () => {
    const cachedDiagnosis = normalizeDiagnosis({
      request_id: "cached-1",
      crop: "Rice",
      condition: "Leaf Blast",
      confidence: 0.92,
      status: "confident",
      advisory: {
        summary: "Maintain flooded field levels and avoid excess nitrogen.",
        cultural_controls: ["Drain field periodically if sheath blight co-occurs."],
      },
    });
    await saveDiagnosisAdvisory(cachedDiagnosis);
    await saveHistorySnapshot([
      {
        id: "hist-off-1",
        timestamp: "2026-12-24T09:00:00Z",
        crop: "Rice",
        disease: "Leaf Blast",
        confidence: 0.92,
        tier: "confident",
        plotId: "delta-1",
        severityTier: "mild",
        affectedAreaPct: 12,
      },
    ]);

    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("Failed to fetch");
      }),
    );

    render(<Index />);

    fireEvent.click(screen.getByRole("button", { name: dictionaries.en.navHistory }));

    await waitFor(() => {
      expect(screen.getByTestId("offline-history-chip")).toHaveTextContent(dictionaries.en.offlineHistoryChip);
    });
    expect(screen.getByText(/Rice · Leaf Blast/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: dictionaries.en.cachedAdvisoryBtn }));
    expect(screen.getByText(/Maintain flooded field levels/)).toBeInTheDocument();
  });
});
