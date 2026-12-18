"""Generate crisp single-column Fig. 2 and Fig. 3 for paper_v27 from canonical JSONs/arrays."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
V26_FIGS = ROOT / "paper_v26" / "figures"
V27_FIGS = ROOT / "paper_v27" / "figures"

W3 = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204], dtype=np.float64)
W3 /= W3.sum()
T3 = 0.8220114681818518


def _cluster_ci_top1(ok: np.ndarray, groups: np.ndarray, seed: int = 42, n_boot: int = 1000) -> tuple[float, float]:
    uq = np.unique(groups)
    g2i = {g: np.where(groups == g)[0] for g in uq}
    rng = np.random.default_rng(seed)
    draws = [
        ok[np.concatenate([g2i[g] for g in rng.choice(uq, len(uq), replace=True)])].mean() * 100.0
        for _ in range(n_boot)
    ]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def build_fig2(out_path: Path) -> None:
    """Build single-column-ready Fig. 2 (~4.8x2.0 in -> ~0.73x at 3.49 in) with large legible fonts."""
    s1_files = [
        "runs/baseline_resnet50/eval/metrics.json",
        "runs/baseline_efficientnet_v2/eval/metrics.json",
        "runs/baseline_vit/eval/metrics.json",
        "runs/summary_original/eval/metrics.json",
    ]
    s1_lab, s1_field = [], []
    for rel in s1_files:
        m = _load_json(rel)
        s1_lab.append(m["sets"]["pv_clean_test"]["top1_all"] * 100.0)
        s1_field.append(m["sets"]["field_test"]["top1_all"] * 100.0)

    pps = _load_json("results/paper_pack/paper_pack_summary.json")
    arch_keys = ["resnet50", "efficientnet_v2_s", "vit_b_16", "ensemble"]

    v1_lab, v1_field, v1_f_lo, v1_f_hi = [], [], [], []
    for k in arch_keys:
        rec = pps["v1"][k]["sets"]
        v1_lab.append(rec["pv_clean_test"]["top1_all"] * 100.0)
        ft = rec["field_test"]
        val = ft["top1_all"] * 100.0
        v1_field.append(val)
        v1_f_lo.append(max(0.0, val - ft["ci95_low"] * 100.0))
        v1_f_hi.append(max(0.0, ft["ci95_high"] * 100.0 - val))

    r4 = _load_json("results/revision_r4_audit.json")
    v2_lab, v2_l_lo, v2_l_hi = [], [], []
    v2_field, v2_f_lo, v2_f_hi = [], [], []
    for k in ["resnet50", "efficientnet_v2_s", "vit_b_16"]:
        rec = pps["v2"][k]["sets"]
        pv = rec["pv_clean_test"]
        pv_val = pv["top1_all"] * 100.0
        v2_lab.append(pv_val)
        v2_l_lo.append(max(0.0, pv_val - pv["ci95_low"] * 100.0))
        v2_l_hi.append(max(0.0, pv["ci95_high"] * 100.0 - pv_val))

        ft = rec["field_test"]
        ft_val = ft["top1_all"] * 100.0
        v2_field.append(ft_val)
        v2_f_lo.append(max(0.0, ft_val - ft["ci95_low"] * 100.0))
        v2_f_hi.append(max(0.0, ft["ci95_high"] * 100.0 - ft_val))

    runs = {
        "res": ROOT / "runs/b_v2_resnet50/20261201_135846/eval",
        "eff": ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/eval",
        "vit": ROOT / "runs/b_v2_vit_b_16/20261201_142739/eval",
    }
    p_pv = {k: np.load(v / "probs_pv_clean_test.npy") for k, v in runs.items()}
    df_pv = pd.read_csv(runs["eff"] / "predictions_pv_clean_test.csv")
    ok_pv = ((W3[0] * p_pv["res"] + W3[1] * p_pv["eff"] + W3[2] * p_pv["vit"]).argmax(1) == df_pv["true_idx"].to_numpy()).astype(float)
    pv_ens = float(ok_pv.mean() * 100.0)
    pv_lo, pv_hi = _cluster_ci_top1(ok_pv, df_pv["group_id"].astype(str).to_numpy())
    v2_lab.append(pv_ens)
    v2_l_lo.append(max(0.0, pv_ens - pv_lo))
    v2_l_hi.append(max(0.0, pv_hi - pv_ens))

    ft_ens_rec = pps["v2"]["ensemble"]["sets"]["field_test"]
    ft_ens = float(r4["part2_paired_tier_comparisons"]["tier_summary"]["3model"]["top1_pct"])
    v2_field.append(ft_ens)
    v2_f_lo.append(max(0.0, ft_ens - ft_ens_rec["ci95_low"] * 100.0))
    v2_f_hi.append(max(0.0, ft_ens_rec["ci95_high"] * 100.0 - ft_ens))

    # Sized for \columnwidth (3.49 in): 4.9 x 2.05 in -> 0.71x print scale (fonts 8.5-10.5pt -> ~6.1-7.5pt in print)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 9.6,
        "axes.labelsize": 9.4,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "hatch.linewidth": 0.75,
    })

    fig, (ax_lab, ax_field) = plt.subplots(1, 2, figsize=(5.1, 2.15), sharey=True)
    x = np.arange(4) * 1.12
    w = 0.29
    labels_arch = ["Res50", "EffV2-S", "ViT-B", "3-Mod"]

    specs = [
        ("Stage-I (PV)", -w, "#D9D2E9", "///", "#3C2A57", s1_lab, [0]*4, [0]*4, s1_field, [0]*4, [0]*4),
        ("Regime B v1", 0.0, "#5B9BD5", "...", "#163E64", v1_lab, [0]*4, [0]*4, v1_field, v1_f_lo, v1_f_hi),
        ("Regime B v2 (Simp.)", w, "#1B7837", "", "#0D3D1C", v2_lab, v2_l_lo, v2_l_hi, v2_field, v2_f_lo, v2_f_hi),
    ]

    for idx_reg, (lbl, off, col, hatch, ecol, l_v, l_lo, l_hi, f_v, f_lo, f_hi) in enumerate(specs):
        for ax, vals, lo, hi in ((ax_lab, l_v, l_lo, l_hi), (ax_field, f_v, f_lo, f_hi)):
            has_err = any(e > 0 for e in lo) or any(e > 0 for e in hi)
            yerr = [lo, hi] if has_err else None
            bars = ax.bar(
                x + off,
                vals,
                width=w,
                color=col,
                edgecolor=ecol,
                linewidth=0.7,
                hatch=hatch,
                label=lbl if ax is ax_field else None,
                yerr=yerr,
                capsize=2.0 if has_err else 0,
                error_kw={"elinewidth": 0.9, "capthick": 0.9, "ecolor": "#111111"} if has_err else None,
                zorder=3,
            )
            for j, (bar, v, eh) in enumerate(zip(bars, vals, hi)):
                top = v + (eh if has_err else 0.0)
                if ax is ax_lab:
                    extra_y = 1.5 + (idx_reg % 2) * 7.2
                else:
                    # Stagger B v1 vs B v2 labels vertically so 71.9/73.6 etc. never touch at 1-col scale
                    extra_y = 1.5 if idx_reg == 0 else (1.5 if idx_reg == 1 else 6.8)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    top + extra_y,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold" if idx_reg == 2 and j == 3 else "normal",
                    zorder=4,
                )

    ax_lab.set_title("A. Lab (pv_clean_test)", fontweight="bold", pad=4)
    ax_field.set_title("B. Field (field_test, N=1,574)", fontweight="bold", pad=4)
    for ax in (ax_lab, ax_field):
        ax.set_xticks(x)
        ax.set_xticklabels(labels_arch)
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(True, axis="y", linestyle=":", alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_lab.set_ylabel("Top-1 Acc. (%)", fontweight="bold")
    handles, leg_labels = ax_field.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.03),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#CCCCCC",
        columnspacing=0.9,
        handlelength=1.4,
        borderpad=0.28,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87), pad=0.25, w_pad=0.7)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Fig. 2 -> {out_path} ({out_path.stat().st_size} B)")


def build_fig3(out_path: Path) -> None:
    """Build single-column-ready Fig. 3 (~5.1x1.95 in -> ~0.68x at 3.49 in) with clean callouts."""
    runs = {
        "res": ROOT / "runs/b_v2_resnet50/20261201_135846/eval",
        "eff": ROOT / "runs/b_v2_efficientnet_v2_s/20261201_131239/eval",
        "vit": ROOT / "runs/b_v2_vit_b_16/20261201_142739/eval",
    }
    p_ft = {k: np.load(v / "probs_field_test.npy") for k, v in runs.items()}
    df_ft = pd.read_csv(runs["eff"] / "predictions_field_test.csv")
    y_ft = df_ft["true_idx"].to_numpy()
    p_uncal = W3[0] * p_ft["res"] + W3[1] * p_ft["eff"] + W3[2] * p_ft["vit"]
    p_cal = softmax(np.log(np.clip(p_uncal, 1e-12, 1.0)) / T3, axis=1)

    def _bins(probs: np.ndarray, n_bins: int = 15) -> tuple[list[float], list[float], float]:
        confs = probs.max(1)
        accs = (probs.argmax(1) == y_ft).astype(float)
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        xs, ys, ece = [], [], 0.0
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            m = (confs >= lo) & (confs <= hi) if i == 0 else (confs > lo) & (confs <= hi)
            if m.any():
                mc, ma = float(confs[m].mean()), float(accs[m].mean())
                xs.append(mc)
                ys.append(ma)
                ece += float(m.sum()) / len(y_ft) * abs(ma - mc)
        return xs, ys, ece

    xs_u, ys_u, ece_u = _bins(p_uncal)
    xs_c, ys_c, ece_c = _bins(p_cal)

    pps = _load_json("results/paper_pack/paper_pack_summary.json")
    b2 = _load_json("results/stage3/b_v2_ensemble.json")
    v1_rc = sorted(pps["v1"]["ensemble"]["calibration"]["risk_coverage_curve"], key=lambda r: r["actual_coverage"])
    v2_rc = sorted(b2["risk_coverage_curve"], key=lambda r: r["actual_coverage"])

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.0,
        "axes.titlesize": 9.4,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.5,
    })

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(5.1, 1.92))

    ax_a.plot([0.1, 1.0], [0.1, 1.0], "--", color="#555555", lw=1.1, label="Perfect")
    ax_a.plot(xs_u, ys_u, "-s", color="#E66101", lw=1.4, ms=3.5, label=f"Uncal. (ECE {ece_u:.4f})")
    ax_a.plot(xs_c, ys_c, "-o", color="#1B7837", lw=1.5, ms=3.5, label=f"Cal. T=.822 ({ece_c:.4f})")
    ax_a.set_xlim(0.10, 1.03)
    ax_a.set_ylim(0.10, 1.06)
    ax_a.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel("Mean Confidence", fontweight="bold")
    ax_a.set_ylabel("Empirical Acc.", fontweight="bold")
    ax_a.set_title("A. Reliability (field_test)", fontweight="bold", pad=4)
    ax_a.grid(True, linestyle=":", alpha=0.55)
    ax_a.legend(
        loc="upper left",
        handlelength=1.4,
        borderpad=0.25,
        labelspacing=0.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#CCCCCC",
    )

    v1_x = [r["actual_coverage"] * 100.0 for r in v1_rc]
    v1_y = [r["accuracy"] * 100.0 for r in v1_rc]
    v2_x = [r["actual_coverage"] * 100.0 for r in v2_rc]
    v2_y = [r["accuracy"] * 100.0 for r in v2_rc]

    ax_b.plot(v1_x, v1_y, "--", color="#2166AC", lw=1.4, label="B v1 (75.60% @100%)")
    ax_b.plot(v2_x, v2_y, "-", color="#1B7837", lw=1.8, label="B v2 (77.19% @100%)")

    pt60 = next(r for r in v2_rc if abs(r["target_coverage"] - 0.6) < 1e-6)
    pt90 = next(r for r in v2_rc if abs(r["target_coverage"] - 0.9) < 1e-6)
    for pt, text_pos, ha in [
        (pt60, (100.5, 95.0), "right"),
        (pt90, (100.5, 89.5), "right"),
    ]:
        px, py = pt["actual_coverage"] * 100.0, pt["accuracy"] * 100.0
        ax_b.scatter([px], [py], color="#1B7837", s=24, zorder=5)
        ax_b.annotate(
            f"{py:.2f}% @ {round(pt['target_coverage']*100)}%",
            xy=(px, py),
            xytext=text_pos,
            ha=ha,
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#0D3D1C",
            arrowprops={"arrowstyle": "->", "color": "#0D3D1C", "lw": 0.9, "shrinkA": 1, "shrinkB": 3},
            zorder=6,
        )

    ax_b.set_xlim(18, 102)
    ax_b.set_ylim(74.5, 100.5)
    ax_b.set_xticks([20, 40, 60, 80, 100])
    ax_b.set_xlabel("Coverage (%)", fontweight="bold")
    ax_b.set_ylabel("Accepted Top-1 (%)", fontweight="bold")
    ax_b.set_title("B. Risk-Coverage Curve", fontweight="bold", pad=4)
    ax_b.grid(True, linestyle=":", alpha=0.55)
    ax_b.legend(
        loc="lower left",
        handlelength=1.4,
        borderpad=0.25,
        labelspacing=0.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#CCCCCC",
    )

    fig.tight_layout(pad=0.25, w_pad=0.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Fig. 3 -> {out_path} ({out_path.stat().st_size} B)")


def main() -> None:
    V27_FIGS.mkdir(parents=True, exist_ok=True)
    for fn in [
        "agriscan_v2_architecture_v7.drawio",
        "agriscan_v2_architecture_v7.pdf",
        "gradcam_qualitative_grid.pdf",
        "ood_and_crop_ablation_v7.pdf",
    ]:
        shutil.copy2(V26_FIGS / fn, V27_FIGS / fn)

    build_fig2(V27_FIGS / "lab_vs_field_generalization.png")
    build_fig3(V27_FIGS / "reliability_v1_vs_v2.pdf")


if __name__ == "__main__":
    main()
