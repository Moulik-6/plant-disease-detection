import { render, screen, fireEvent, cleanup } from "@testing-library/react";
import { afterEach, it, vi, expect } from "vitest";
import { groupTrends } from "@/components/agriscan/HistoryDrawer";
import { PlotBook, Research } from "@/components/agriscan/PlotBook";
import { dictionaries } from "@/lib/i18n";
import type { HistoryItem } from "@/lib/agriscan-api";

afterEach(() => {
  cleanup();
  localStorage.clear();
});

it("saves a plot, restores it and rejects duplicate IDs", () => {
  const select = vi.fn();
  const view = <PlotBook t={dictionaries.en} crops={["Rice"]} current="" select={select} />;
  const first = render(view);
  function save() {
    fireEvent.change(screen.getByLabelText("Farm"), { target: { value: "South" } });
    fireEvent.change(screen.getByLabelText(/Plot ID/), { target: { value: "A1" } });
    fireEvent.change(screen.getByLabelText("Planting date"), { target: { value: "2026-01-01" } });
    fireEvent.submit(document.querySelector("form")!);
  }
  save();
  expect(select).toHaveBeenCalledWith("A1", "Rice");
  first.unmount();
  render(view);
  expect(screen.getByText("South / A1")).toBeInTheDocument();
  save();
  expect(screen.getByRole("alert")).toBeInTheDocument();
  fireEvent.click(screen.getByText("Forget plot"));
  expect(screen.queryByText("South / A1")).toBeNull();
});

it("keeps plot, crop and disease series separate", () => {
  const row: HistoryItem = {
    id: "1",
    timestamp: "2026-12-01",
    plotId: "A",
    crop: "Rice",
    disease: "Blast",
    tier: "confident",
    confidence: 0.8,
    affectedAreaPct: 0,
  };
  const groups = groupTrends([
    row,
    { ...row, id: "2", affectedAreaPct: 5 },
    { ...row, plotId: "B" },
    { ...row, crop: "Wheat" },
    { ...row, disease: "Other" },
    { ...row, affectedAreaPct: null },
    { ...row, tier: "not_recognised" },
  ]);
  expect(groups).toHaveLength(1);
  expect(groups[0]?.[1]).toHaveLength(2);
});

it("shows the deployment and reference scores from the parity benchmark", () => {
  render(<Research t={dictionaries.en} />);
  expect(screen.getByText("86.46%")).toBeInTheDocument();
  expect(screen.getByText("87.06%")).toBeInTheDocument();
});
