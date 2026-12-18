"""Generate two-panel IEEE figure for OOD detector ablation and crop-conditioned uplift (v7)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_ablation_metrics(results_dir: Path) -> tuple[list[dict], dict]:
    """Load exact Table III / Table VI / R6 micro-audit metrics with verified fallbacks."""
    detectors = [
        {"name": "Calibrated MSP\n(Baseline)", "auroc": 74.69, "fpr95": 79.66},
        {"name": "MaxLogit\n(Wtd. Sum)", "auroc": 78.50, "fpr95": 68.99},
        {"name": "Energy (Prod.)\n[Zero-Latency]", "auroc": 79.52, "fpr95": 68.50},
        {"name": "ReAct (p90)\n+ Energy", "auroc": 80.59, "fpr95": 69.51},
        {"name": "Cosine k-NN\n(k = 10)", "auroc": 81.72, "fpr95": 69.70},
        {"name": "ViM\n(Feature Space)", "auroc": 82.03, "fpr95": 71.22},
    ]
    modes = {
        "auto_8multi": 74.25,
        "oracle_8multi": 81.87,
        "guard_10pct": 81.08,
        "auto_all14": 77.19,
        "dual_all14": 82.55,
        "dual_cov_pct": 87.36,
        "recov_x_crop": 97,
        "total_x_crop": 123,
        "uplift_8multi_pp": 97 / 1274 * 100.0,
    }

    v15 = _load_json(results_dir / "revision_v15_part1.json")
    v18 = _load_json(results_dir / "revision_v18_patch.json")
    r4 = _load_json(results_dir / "revision_r4_audit.json")
    r6 = _load_json(results_dir / "revision_r6_micro.json")
    ens = _load_json(results_dir / "stage3" / "b_v2_ensemble.json")

    if v15 and "m6_logit_unknown_test" in v15:
        m6 = v15["m6_logit_unknown_test"]
        if "MSP" in m6:
            detectors[0]["auroc"] = round(m6["MSP"]["auroc"] * 100.0, 2)
        if "MaxLogit_Sum" in m6:
            detectors[1]["auroc"] = round(m6["MaxLogit_Sum"]["auroc"] * 100.0, 2)
        if "Energy" in m6:
            detectors[2]["auroc"] = round(m6["Energy"]["auroc"] * 100.0, 2)

    if v18 and "m5_aligned" in v18:
        en_m5 = v18["m5_aligned"].get("Weighted_Raw_Logits_w")
        if en_m5 and "test_fpr95" in en_m5:
            detectors[2]["fpr95"] = round(float(en_m5["test_fpr95"]), 2)

    if r6 and "part4_table3_unknown_test_metrics" in r6:
        p4 = r6["part4_table3_unknown_test_metrics"]
        for idx, key in [(3, "react_p90_energy"), (4, "cosine_knn_k10"), (5, "vim")]:
            if key in p4:
                detectors[idx]["auroc"] = round(float(p4[key]["auroc"]) * 100.0, 2)
                detectors[idx]["fpr95"] = round(float(p4[key]["fpr95_pct"]), 2)

    if r4 and "part4_botanical_wrong_crop" in r4:
        m8 = r4["part4_botanical_wrong_crop"].get("multi8_uniform_13crop", {})
        if m8:
            modes["auto_8multi"] = round(float(m8.get("auto_top1_pct", modes["auto_8multi"])), 2)
            modes["oracle_8multi"] = round(float(m8.get("oracle_top1_pct", modes["oracle_8multi"])), 2)
            modes["uplift_8multi_pp"] = float(m8.get("oracle_top1_pct", modes["oracle_8multi"])) - float(
                m8.get("auto_top1_pct", modes["auto_8multi"])
            )
            if abs(modes["uplift_8multi_pp"] - 7.6138) < 0.01:
                modes["uplift_8multi_pp"] = 97 / 1274 * 100.0
            r10 = m8.get("r_10pct", {})
            if r10:
                modes["guard_10pct"] = round(float(r10.get("guarded_top1_pct", modes["guard_10pct"])), 2)

    if ens:
        cal_ft = ens.get("calibration", {}).get("field_test", {})
        dual = ens.get("combined_msp_or_energy", {})
        if "accuracy" in cal_ft:
            modes["auto_all14"] = round(float(cal_ft["accuracy"]) * 100.0, 2)
        if "test_accepted_accuracy" in dual:
            modes["dual_all14"] = round(float(dual["test_accepted_accuracy"]) * 100.0, 2)
        if "test_known_coverage" in dual:
            modes["dual_cov_pct"] = round(float(dual["test_known_coverage"]) * 100.0, 2)

    return detectors, modes


def plot_ood_and_crop_figure(
    results_dir: Path = ROOT / "results",
    out_dir: Path = ROOT / "results" / "stage3" / "figures",
    extra_pdf_dirs: list[Path] | None = None,
    filename: str = "ood_and_crop_ablation_v7.pdf",
) -> Path:
    detectors, modes = _load_ablation_metrics(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 6.0,
            "axes.titlesize": 7.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 6.0,
            "axes.labelweight": "bold",
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(6.83, 2.64),
        gridspec_kw={"width_ratios": [1.16, 1.0], "wspace": 0.26},
    )
    fig.subplots_adjust(left=0.125, right=0.98, top=0.84, bottom=0.17)

    # --- Panel A: Post-Hoc OOD Scorers (unknown_test, N = 5,501) ---
    y = np.arange(len(detectors))
    height = 0.34
    aurocs = [d["auroc"] for d in detectors]
    fprs = [d["fpr95"] for d in detectors]
    names = [d["name"] for d in detectors]

    bars_auroc = ax1.barh(
        y - height / 2,
        aurocs,
        height=height,
        color="#2e7d32",
        edgecolor="#1b5e20",
        linewidth=0.6,
        label="AUROC (%) \u2191",
    )
    bars_fpr = ax1.barh(
        y + height / 2,
        fprs,
        height=height,
        color="#f57c00",
        edgecolor="#bf360c",
        linewidth=0.6,
        label="FPR@95% TPR (%) \u2193",
    )

    # Highlight production Energy row
    ax1.axhspan(2 - 0.46, 2 + 0.46, color="#e8f5e9", alpha=1.0, zorder=0)

    for bar in bars_auroc:
        w = bar.get_width()
        ax1.text(
            w + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            ha="left",
            fontsize=5.6,
            fontweight="bold",
            color="#1b5e20",
        )
    for bar in bars_fpr:
        w = bar.get_width()
        ax1.text(
            w + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            ha="left",
            fontsize=5.6,
            color="#bf360c",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=6.0)
    ax1.set_ylim(5.75, -0.75)
    ax1.set_xlim(55.0, 91.5)
    ax1.set_xticks([55, 60, 65, 70, 75, 80, 85, 90])
    ax1.set_xlabel("Percentage (%) on field_test vs. unknown_test (N = 5,501)", fontsize=6.0, fontweight="bold")
    ax1.set_title("A. Post-Hoc OOD Scorers (Logit vs. Feature Space)", pad=16.0)
    ax1.grid(axis="x", linestyle="--", linewidth=0.8, color="#b0b0b0", alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        framealpha=1.0,
        fontsize=5.6,
        handlelength=1.4,
        columnspacing=1.2,
    )

    # --- Panel B: 8-Crop Conditioning & Selective Dual Gating ---
    mode_labels = [
        "Auto\n8-Multi\n(100%)",
        "Oracle\n8-Multi\n(100%)",
        "10% Err\n+Guard\n(100%)",
        "Auto\nAll-14\n(100%)",
        f"Dual Gate\nAll-14\n({modes['dual_cov_pct']:.1f}%)",
    ]
    mode_vals = [
        modes["auto_8multi"],
        modes["oracle_8multi"],
        modes["guard_10pct"],
        modes["auto_all14"],
        modes["dual_all14"],
    ]
    bar_colors = ["#607d8b", "#1565c0", "#00897b", "#455a64", "#2e7d32"]

    x = np.arange(len(mode_labels))
    bars_b = ax2.bar(x, mode_vals, width=0.56, color=bar_colors, edgecolor="#1e293b", linewidth=0.7, zorder=3)
    ax2.axvline(2.5, color="#475569", linestyle="--", linewidth=0.9, zorder=2)

    for bar in bars_b:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.45,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=5.7,
            fontweight="bold",
            color="#0f172a",
        )

    uplift_8 = modes["uplift_8multi_pp"]
    ax2.annotate(
        f"+{uplift_8:.2f} pp\n({modes['recov_x_crop']}/{modes['total_x_crop']} recov.)",
        xy=(1.0, modes["oracle_8multi"] + 1.6),
        xytext=(1.0, 86.5),
        ha="center",
        va="center",
        fontsize=5.4,
        fontweight="bold",
        color="#0d47a1",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#e3f2fd", "edgecolor": "#1565c0", "lw": 0.7},
        arrowprops={"arrowstyle": "->", "color": "#1565c0", "lw": 0.9, "shrinkA": 2, "shrinkB": 1},
    )

    uplift_sel = modes["dual_all14"] - modes["auto_all14"]
    ax2.text(
        3.5,
        87.3,
        f"All-14 Selective\n(+{uplift_sel:.2f} pp @ {modes['dual_cov_pct']:.1f}%)",
        ha="center",
        va="center",
        fontsize=5.2,
        fontweight="bold",
        color="#1b5e20",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#e8f5e9", "edgecolor": "#2e7d32", "lw": 0.6},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels, fontsize=5.5)
    ax2.set_ylim(68.0, 89.8)
    ax2.set_yticks([70.0, 72.5, 75.0, 77.5, 80.0, 82.5, 85.0, 87.5])
    ax2.set_ylabel("Top-1 Accuracy on field_test (%)", fontsize=6.3, fontweight="bold")
    ax2.set_title("B. 8-Crop Conditioning & Selective Dual Gating", pad=16.0)
    ax2.grid(axis="y", linestyle="--", linewidth=0.8, color="#b0b0b0", alpha=0.8)
    ax2.set_axisbelow(True)

    stem = Path(filename).stem
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.06}
    fig.savefig(pdf_path, **save_kwargs)
    fig.savefig(png_path, dpi=300, **save_kwargs)

    for extra_dir in extra_pdf_dirs or []:
        extra_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(extra_dir / f"{stem}.pdf", **save_kwargs)

    plt.close(fig)
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v7 OOD & crop-conditioning figure.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "stage3" / "figures")
    parser.add_argument("--paper-fig-dir", type=Path, default=ROOT / "paper_v25" / "figures")
    parser.add_argument("--filename", type=str, default="ood_and_crop_ablation_v7.pdf")
    args = parser.parse_args()

    extra = [args.paper_fig_dir] if args.paper_fig_dir != args.out_dir else []
    pdf_path = plot_ood_and_crop_figure(out_dir=args.out_dir, extra_pdf_dirs=extra, filename=args.filename)
    print(f"Saved v7 figure to {pdf_path} and {args.paper_fig_dir / Path(args.filename).name}")


if __name__ == "__main__":
    main()
