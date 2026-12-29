import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { ResultCard } from "@/components/agriscan/ResultCard";
import { normalizeDiagnosis } from "@/lib/agriscan-api";
import { dictionaries } from "@/lib/i18n";

it("separates experimental area and individual votes from diagnosis confidence", () => {
  const t = dictionaries.en;
  const d = normalizeDiagnosis({
    predicted_class: "Cotton___Bacterial_blight",
    confidence: 0.91,
    status: "confident",
    model_votes: ["CNN", "Transformer"].map((model, i) => ({
      model, crop: "Cotton", condition: i ? "Healthy" : "Bacterial blight", agrees: !i,
    })),
    severity: { tier: "mild", affected_area_pct: 8, experimental: {
      mask: "data:image/png;base64,AAAA", area: 14, baseline: 8,
    } },
  });
  render(<ResultCard t={t} d={d}/>);
  expect(screen.getByText(/1\/2/)).toBeInTheDocument();
  expect(screen.getByAltText(t.spotMap)).toBeInTheDocument();
  expect(screen.getByText(t.spotHint)).toBeInTheDocument();
  expect(d.confidence).toBe(0.91);
  expect(d.severity?.affectedAreaPct).toBe(8);
});
