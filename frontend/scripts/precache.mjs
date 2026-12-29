import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";

// Include lazy chunks so the first offline reload can render the scan screen.
const root = new URL("../dist/client/", import.meta.url);
const assets = readdirSync(new URL("assets/", root))
  .filter(name => /\.(js|css)$/.test(name))
  .sort()
  .map(name => "/assets/" + name);
if (!assets.some(path => path.endsWith(".js"))) throw new Error("Missing client scripts");
const worker = readFileSync(new URL("../public/sw.js", import.meta.url), "utf8");
const version = createHash("sha256")
  .update(worker)
  .update(readFileSync(new URL("index.html", root)))
  .update(JSON.stringify(assets))
  .digest("hex").slice(0, 16);
writeFileSync(new URL("sw.js", root), worker
  .replace("agriscan-shell-v2", "agriscan-shell-" + version)
  .replace("const SHELL_PRECACHE = [", "const SHELL_PRECACHE = [" + JSON.stringify(assets).slice(1, -1) + ","));
