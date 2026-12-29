import { useEffect, useState } from "react";
import { localizeCropName, type T } from "@/lib/i18n";
import benchmark from "../../../../results/v3_onnx_parity.json";

type Plot = { farm: string; id: string; crop: string; planted: string };
const key = "agriscan.plots.v1";
const control = "rounded-lg border border-border bg-card px-3 py-2 text-sm min-w-0 w-full";

export function PlotBook({
  t,
  crops,
  select,
  current,
}: {
  t: T;
  crops: string[];
  select: (id: string, crop: string) => void;
  current: string;
}) {
  const [plots, setPlots] = useState<Plot[]>([]);
  const [error, setError] = useState(false);
  useEffect(() => {
    try {
      const rows = JSON.parse(localStorage.getItem(key) ?? "[]");
      if (
        !Array.isArray(rows) ||
        !rows.every(
          (row) =>
            row && ["farm", "id", "crop", "planted"].every((k) => typeof row[k] === "string"),
        )
      )
        throw Error();
      setPlots(rows);
    } catch {
      setError(true);
    }
  }, []);
  function save(rows: Plot[]) {
    try {
      localStorage.setItem(key, JSON.stringify(rows));
      setPlots(rows);
      setError(false);
      return true;
    } catch {
      setError(true);
      return false;
    }
  }
  return (
    <details className="rounded-xl border border-border bg-card p-4 text-sm">
      <summary className="cursor-pointer font-semibold">
        {t.farms} · {plots.length}
      </summary>
      <p className="my-3 text-muted-foreground">{t.localPlots}</p>
      {plots.map((p) => (
        <div key={p.id} className="flex items-center gap-3 border-t border-border py-2">
          <button
            type="button"
            aria-pressed={current === p.id}
            className="min-w-0 flex-1 text-left break-words aria-pressed:text-primary"
            onClick={() => select(p.id, p.crop)}
          >
            <strong>
              {p.farm} / {p.id}
            </strong>{" "}
            · {localizeCropName(p.crop, t.lang)} · {p.planted}
          </button>
          <button
            type="button"
            className="text-xs underline"
            onClick={() => {
              if (save(plots.filter((x) => x.id !== p.id)) && current === p.id) select("", "");
            }}
          >
            {t.removePlot}
          </button>
        </div>
      ))}
      <form
        className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-5 lg:items-end"
        onSubmit={(e) => {
          e.preventDefault();
          const form = e.currentTarget;
          const data = new FormData(form);
          const field = (name: string) => String(data.get(name) ?? "").trim();
          const p = {
            farm: field("farm"),
            id: field("id"),
            crop: field("crop"),
            planted: field("planted"),
          };
          if (!p.farm || !p.id || plots.some((x) => x.id.toLowerCase() === p.id.toLowerCase()))
            return setError(true);
          if (save([...plots, p])) {
            select(p.id, p.crop);
            form.reset();
          }
        }}
      >
        <label>
          {t.farmName}
          <input className={control} required name="farm" maxLength={60} />
        </label>
        <label>
          {t.plotRequired}
          <input className={control} required name="id" maxLength={40} />
        </label>
        <label>
          {t.crop}
          <select className={control} required name="crop">
            {crops.map((c) => (
              <option key={c} value={c}>
                {localizeCropName(c, t.lang)}
              </option>
            ))}
          </select>
        </label>
        <label>
          {t.planted}
          <input className={control} type="date" name="planted" required />
        </label>
        <button className="rounded-lg bg-primary p-2 font-semibold text-primary-foreground">
          {t.savePlot}
        </button>
      </form>
      {error && <p role="alert">{t.plotError}</p>}
    </details>
  );
}

export function Research({ t }: { t: T }) {
  const ensemble = benchmark.ensemble_parity;
  return (
    <details className="my-4 rounded-xl border border-border bg-card p-4 text-sm">
      <summary className="cursor-pointer font-semibold">{t.research} · ONNX / PyTorch</summary>
      <p className="my-3 text-muted-foreground">
        {ensemble.n_samples} {t.sample} · {t.accuracy} · v3_onnx_parity.json
      </p>
      {[...Object.entries(benchmark.models), ["Ensemble", ensemble] as const].map(([name, row]) => (
        <div key={name} className="mb-3 border-t border-border pt-2">
          <strong>{name}</strong>
          {(
            [
              ["ONNX", row.ort_top1],
              ["PyTorch", row.pt_top1],
            ] as const
          ).map(([label, value]) => (
            <div className="flex items-center gap-3" key={label}>
              <span className="w-16">{label}</span>
              <div className="h-2 flex-1 rounded bg-muted">
                <div
                  className={
                    label === "ONNX" ? "h-full rounded bg-primary" : "h-full rounded bg-sky-500"
                  }
                  style={{ width: value * 100 + "%" }}
                />
              </div>
              <span className="tabular-nums">{(value * 100).toFixed(2)}%</span>
            </div>
          ))}
        </div>
      ))}
    </details>
  );
}
