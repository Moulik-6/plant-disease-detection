import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { expect, it, vi } from "vitest";

function worker() {
  const handlers: Record<string, (event: unknown) => void> = {};
  const cache = { addAll: vi.fn().mockResolvedValue(undefined) };
  const caches = {
    open: async () => cache,
    keys: async () => ["agriscan-shell-v1", "agriscan-shell-v2", "another-app"],
    delete: vi.fn(),
  };
  const self = {
    location: { origin: "https://example.org" },
    addEventListener: (name: string, fn: (event: unknown) => void) => (handlers[name] = fn),
    skipWaiting: vi.fn(),
    clients: { claim: vi.fn() },
  };
  runInNewContext(readFileSync("public/sw.js", "utf8"), { self, caches, URL });
  return { handlers, cache, caches, self };
}

it("removes only outdated AgriScan shell caches", async () => {
  const { handlers, caches } = worker();
  await new Promise(resolve => handlers["activate"]!({ waitUntil: resolve }));
  expect(caches.delete.mock.calls).toEqual([["agriscan-shell-v1"]]);
});

it("rejects incomplete shell installations", async () => {
  const { handlers, cache, self } = worker();
  cache.addAll.mockRejectedValue(new Error("missing asset"));
  await expect(new Promise(resolve => handlers["install"]!({ waitUntil: resolve }))).rejects.toThrow("missing asset");
  expect(self.skipWaiting).not.toHaveBeenCalled();
});

it.each(["/history?limit=10", "/api/history", "/health", "/classes"])("bypasses %s", path => {
  const { handlers } = worker();
  const respondWith = vi.fn();
  handlers["fetch"]!({ request: { method: "GET", url: "https://example.org" + path }, respondWith });
  expect(respondWith).not.toHaveBeenCalled();
});
