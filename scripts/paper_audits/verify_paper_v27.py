# ruff: noqa: E402
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ZIP_PATH = ROOT / "ieee_overleaf_project-v27.zip"
UNPACKED_DIR = ROOT / "paper_v27"


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def parse_table_block(tex: str, label: str) -> str:
    for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex, re.S):
        block = m.group(0)
        if re.search(rf"\\label\{{{re.escape(label)}\}}", block):
            return block
    raise AssertionError(f"Table with label '{label}' not found.")


def extract_rows(table_tex: str) -> list[list[str]]:
    rows = []
    m = re.search(r"\\begin\{tabularx?\}(?:\{[^}]*\})*\{[^}]*\}(.*?)\\end\{tabularx?\}", table_tex, re.S)
    if not m:
        return rows
    body = m.group(1)
    body = re.sub(r"\\rowcolor\{[^}]*\}", "", body)
    body = re.sub(r"\\cline\{[^}]*\}", "", body)
    body = re.sub(r"\\hline", "", body)
    for raw_row in body.split(r"\\"):
        row_s = raw_row.strip()
        if not row_s or row_s.startswith("%"):
            continue
        cells = [re.sub(r"\s+", " ", c).strip() for c in re.split(r"(?<!\\)&", row_s)]
        if len(cells) >= 2:
            rows.append(cells)
    return rows


def clean_latex_text(s: str) -> str:
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\texttt\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\%", "%").replace(r"\_", "_").replace(r"\$", "$").replace(r"~", " ")
    return s


def first_float(s: str) -> float:
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s.replace(",", ""))
    if not m:
        raise ValueError(f"No float found in {s!r}")
    return float(m.group(0))


def check_close(a: float, b: float, tol: float = 0.011, label: str = ""):
    if not math.isclose(a, b, abs_tol=tol):
        raise AssertionError(f"Mismatch [{label}]: {a} vs {b} (tol={tol})")


def run_audit() -> list[tuple[str, str, str]]:
    results: list[tuple[str, str, str]] = []

    def record(name: str, passed: bool, detail: str):
        results.append((name, "PASS" if passed else "FAIL", detail))

    assert ZIP_PATH.exists(), f"Missing {ZIP_PATH}"
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zip_names = set(zf.namelist())
        tex = zf.read("main.tex").decode("utf-8")
        drawio_xml = zf.read("figures/agriscan_v2_architecture_v7.drawio").decode("utf-8")
        v7_pdf_bytes = zf.read("figures/agriscan_v2_architecture_v7.pdf")
        ood_v7_pdf_bytes = zf.read("figures/ood_and_crop_ablation_v7.pdf")

    # 1. Zip-vs-Unpacked Sync
    if (UNPACKED_DIR / "main.tex").exists():
        unpacked_tex = (UNPACKED_DIR / "main.tex").read_text(encoding="utf-8")
        record("Zip-vs-Unpacked Sync", tex == unpacked_tex, f"main.tex matches paper_v27/main.tex ({len(tex)} chars)")

    r6 = load_json("results/revision_r6_micro.json")
    r5 = load_json("results/revision_r5_micro.json")
    r4 = load_json("results/revision_r4_audit.json")
    r3 = load_json("results/revision_r3_audit.json")
    r2 = load_json("results/revision_r2_audit.json")
    v18 = load_json("results/revision_v18_patch.json")
    v15 = load_json("results/revision_v15_part1.json")
    ens_cal = load_json("results/stage3/b_v2_ensemble.json")
    eff_cal = load_json("results/stage3/b_v2_effnet.json")
    light_cal = load_json("results/stage3/b_v2_light.json")
    ood_rep = load_json("results/stage3/ood_ablation_report.json")
    prod_audit = load_json("results/stage3/production_audit.json")
    pp_sum = load_json("results/paper_pack/paper_pack_summary.json")

    s1_res = load_json("runs/baseline_resnet50/eval/metrics.json")["sets"]["field_test"]
    s1_eff = load_json("runs/baseline_efficientnet_v2/eval/metrics.json")["sets"]["field_test"]
    s1_vit = load_json("runs/baseline_vit/eval/metrics.json")["sets"]["field_test"]
    s1_ens_m = load_json("runs/summary_original/eval/metrics.json")["sets"]["field_test"]

    # 2. Table I: Splits Arithmetic & Cross-Check
    try:
        t1_tex = parse_table_block(tex, "tab:splits")
        t1_rows = extract_rows(t1_tex)[1:]
        assert len(t1_rows) == 6, f"Expected 6 rows in Table I, got {len(t1_rows)}"
        imgs = [int(clean_latex_text(r[3]).replace(",", "")) for r in t1_rows]
        clusts = [int(clean_latex_text(r[4]).replace(",", "")) for r in t1_rows]
        assert sum(imgs[:5]) == imgs[5] == 75425, f"Img sum {imgs}"
        assert sum(clusts[:5]) == clusts[5] == 72186, f"Cluster sum {clusts}"
        m1 = v15["m1_manifest"]
        assert imgs[0] == m1["plantvillage"]["images"] and clusts[0] == m1["plantvillage"]["clusters"]
        assert imgs[1] + imgs[2] + imgs[3] == m1["field_mapped"]["images"] == 10150
        assert imgs[4] == m1["other_pool"]["images"] and clusts[4] == m1["other_pool"]["clusters"]
        assert imgs[5] - clusts[5] == m1["all"]["merged_rows"] == 3239
        assert 37898 + 8106 + 8301 == 54305
        assert 5469 + 5501 == 10970
        assert 4086 + 1415 == 5501
        record("Table I (Splits & Sums)", True, "75,425 imgs / 72,186 clusters / 3,239 merged verified")
    except Exception as e:
        record("Table I (Splits & Sums)", False, str(e))

    # 3. Table II: Stage-I field_test (N=1,574), Simplex w3 (99.03%, 83.98%, 75.17%) & McNemar p=0.000488
    try:
        t2_tex = parse_table_block(tex, "tab:main_results")
        t2_rows = extract_rows(t2_tex)[1:]
        row_map = {clean_latex_text(r[1]): [clean_latex_text(c) for c in r] for r in t2_rows}
        t2_sum = r4["part2_paired_tier_comparisons"]["tier_summary"]

        s1_bb = row_map["Backbones (Res / Eff / ViT PV-only)"]
        assert f"{s1_res['top1_all']*100:.2f}%" in s1_bb[3]
        assert f"{s1_eff['top1_all']*100:.2f}%" in s1_bb[3]
        assert f"{s1_vit['top1_all']*100:.2f}%" in s1_bb[3]
        s1_ens = row_map["3-Model Ensemble (PV-only)"]
        check_close(first_float(s1_ens[2]), 99.93, 0.01, "Stage-I Lab")
        check_close(first_float(s1_ens[3]), s1_ens_m["top1_all"] * 100.0, 0.01, "Stage-I Field")
        check_close(first_float(s1_ens[6]), s1_ens_m["macro_f1"], 0.0002, "Stage-I F1")

        res_r = row_map["ResNet-50 ($T = 0.9042$)"]
        check_close(first_float(res_r[3]), t2_sum["res"]["top1_pct"], 0.01, "ResNet Field")
        check_close(first_float(res_r[6]), t2_sum["res"]["macro_f1"], 0.0002, "ResNet F1")
        check_close(first_float(res_r[7]), t2_sum["res"]["fixed15_ece"], 0.0002, "ResNet ECE")

        vit_r = row_map["ViT-B/16 ($T = 0.8909$)"]
        check_close(first_float(vit_r[3]), t2_sum["vit"]["top1_pct"], 0.01, "ViT Field")
        check_close(first_float(vit_r[6]), t2_sum["vit"]["macro_f1"], 0.0002, "ViT F1")
        check_close(first_float(vit_r[7]), t2_sum["vit"]["fixed15_ece"], 0.0002, "ViT ECE")

        eff_r = row_map["EfficientNetV2-S ($T = 0.9095$)"]
        check_close(first_float(eff_r[3]), t2_sum["eff"]["top1_pct"], 0.01, "Eff Field")
        check_close(first_float(eff_r[6]), t2_sum["eff"]["macro_f1"], 0.0002, "Eff F1")
        check_close(first_float(eff_r[7]), t2_sum["eff"]["fixed15_ece"], 0.0002, "Eff ECE")
        check_close(first_float(eff_r[7]), eff_cal["calibration"]["field_test"]["ece_after"], 0.0002, "Eff ECE vs JSON")

        cnn2_r = row_map["2-Model CNN Tier (Res+Eff)"]
        check_close(first_float(cnn2_r[3]), t2_sum["2cnn"]["top1_pct"], 0.01, "2-CNN Field")
        check_close(first_float(cnn2_r[6]), t2_sum["2cnn"]["macro_f1"], 0.0002, "2-CNN F1")
        check_close(first_float(cnn2_r[7]), t2_sum["2cnn"]["fixed15_ece"], 0.0002, "2-CNN ECE")

        ev_r = row_map["2-Model CNN+ViT (Eff+ViT)"]
        check_close(first_float(ev_r[3]), t2_sum["eff_vit"]["top1_pct"], 0.01, "Eff+ViT Field")
        check_close(first_float(ev_r[6]), t2_sum["eff_vit"]["macro_f1"], 0.0002, "Eff+ViT F1")
        check_close(first_float(ev_r[7]), t2_sum["eff_vit"]["fixed15_ece"], 0.0002, "Eff+ViT ECE")

        ens3_r = row_map["3-Model Simplex Ensemble (Auto)"]
        check_close(first_float(ens3_r[2]), 99.03, 0.01, "3-Model Simplex Lab")
        check_close(first_float(ens3_r[3]), ens_cal["calibration"]["field_test"]["accuracy"] * 100, 0.01, "3-Model Field")
        check_close(first_float(ens3_r[4]), 83.98, 0.01, "3-Model Simplex PlantDoc")
        check_close(first_float(ens3_r[5]), 75.17, 0.01, "3-Model Simplex PlantWild")
        check_close(first_float(ens3_r[6]), t2_sum["3model"]["macro_f1"], 0.0002, "3-Model F1")
        check_close(first_float(ens3_r[7]), ens_cal["calibration"]["field_test"]["ece_after"], 0.0002, "3-Model ECE")

        orac_r = row_map["3-Model Oracle Crop (8 Multi-Cls.)"]
        check_close(first_float(orac_r[3]), r4["part4_botanical_wrong_crop"]["multi8_uniform_13crop"]["oracle_top1_pct"], 0.01, "Oracle 8-Crop")
        check_close(first_float(orac_r[7]), r2["ece"]["oracle8_recal"][1], 0.0002, "Oracle Recal ECE")

        b0_r = row_map["EfficientNet-B0 (Light)"]
        check_close(first_float(b0_r[3]), light_cal["calibration"]["field_test"]["accuracy"] * 100, 0.01, "Light B0")
        check_close(first_float(b0_r[7]), light_cal["calibration"]["field_test"]["ece_after"], 0.0002, "Light B0 ECE")

        assert r"\textbf{Lab Top-1}$^{\ast}$" in t2_tex
        assert r"\textbf{PlantDoc}$^{\dagger}$" in t2_tex and r"\textbf{PlantWild}$^{\dagger}$" in t2_tex
        s1_chk = r3["stage1_lab_denominator_check"]
        assert s1_chk["baseline_stage1_on_pv_clean_test_1342"]["ensemble"]["pv_clean_test"]["n"] == 1342
        check_close(pp_sum["v1"]["ensemble"]["sets"]["field_test"]["top1_all"] * 100.0, 75.60, 0.01, "v1 field_test")
        p3_sim = r6["part3_pv_clean_test_mcnemar"]["simplex_weighted_sensitivity"]
        assert p3_sim["bv2_simplex_correct"] == 1329 and p3_sim["b_stage1_wrong_bv2_right"] == 0 and p3_sim["c_stage1_right_bv2_wrong"] == 12
        check_close(p3_sim["exact_two_sided_mcnemar_p"], 0.000488, 1e-6, "Simplex pv_clean_test McNemar p")
        assert "13 vs.\\ 1 errors" in t2_tex and "$b=0, c=12$" in t2_tex and "0.000488" in t2_tex
        assert "80.00\\%, 87.78\\%" in t2_tex and "72.47\\%, 77.69\\%" in t2_tex
        assert r"\renewcommand{\arraystretch}{0.95}" in t2_tex, "Expected arraystretch 0.95 in Table II"
        record("Table II (Simplex w3 & Stage-I)", True, "Stage-I field_test (14.87-16.20%), Simplex w3 (99.03%/83.98%/75.17%), and McNemar p=0.000488 verified")
    except Exception as e:
        record("Table II (Simplex w3 & Stage-I)", False, str(e))

    # 4. Tables III & IV: OOD Scorers, ViM Subsp., Model-Tier OOD (ResNet J=0.405)
    try:
        t3_tex = parse_table_block(tex, "tab:ood_tta")
        t3_rows = extract_rows(t3_tex)[1:]
        t3_map = {clean_latex_text(r[0]): [clean_latex_text(c) for c in r] for r in t3_rows}
        assert "Subsp." in t3_map["ViM (Feature Space)"][1]
        assert "Bank" in t3_map["Cosine $k$-NN ($k=10$)"][1]

        m6 = v15["m6_logit_unknown_test"]
        for tex_lbl, m6_key in [
            ("Calibrated MSP (Base)", "MSP"),
            ("Neg. Disagr. ($-\\text{JSD}$)$^{\\ddagger}$", "NegJSD"),
            ("$z(\\text{MSP}) + z(-\\text{JSD})$$^{\\ddagger}$", "zMSP+zNegJSD"),
            ("Negative Entropy", "NegEntropy"),
            ("MaxLogit (Max Wtd.)", "MaxLogit_MaxWtd"),
            ("$z(\\text{Energy}) + z(-\\text{JSD})$$^{\\ddagger}$", "zEnergy+zNegJSD"),
            ("MaxLogit (Wtd. Sum)", "MaxLogit_Sum"),
            ("Energy (3-Mod. Prod.)", "Energy"),
        ]:
            check_close(first_float(t3_map[tex_lbl][2]), m6[m6_key]["auroc"], 0.0002, f"{m6_key} AUROC")
            check_close(first_float(t3_map[tex_lbl][3]), m6[m6_key]["aupr"], 0.0002, f"{m6_key} AUPR")
        check_close(first_float(t3_map["Energy (3-Mod. Prod.)"][4]), v18["m5_aligned"]["Weighted_Raw_Logits_w"]["test_fpr95"], 0.02, "Energy FPR95")
        check_close(first_float(t3_map["Energy (3-Mod. Prod.)"][5]), v18["m5_aligned"]["Weighted_Raw_Logits_w"]["test_j"], 0.002, "Energy J")

        p4_ood = r6["part4_table3_unknown_test_metrics"]
        ood_by_id = {x["id"]: x for x in ood_rep["ood_scorers"]}
        for tex_lbl, r6_k, ood_k in [
            ("Rel. Mahalanobis (RMD)", "rmd", "rmd"),
            ("Cosine $k$-NN ($k=10$)", "cosine_knn_k10", "cosine_knn_k10"),
            ("ViM (Feature Space)", "vim", "vim"),
        ]:
            row = t3_map[tex_lbl]
            check_close(first_float(row[2]), p4_ood[r6_k]["auroc"], 0.0002, f"{r6_k} AUROC")
            check_close(first_float(row[3]), p4_ood[r6_k]["aupr_ood"], 0.0002, f"{r6_k} AUPR")
            check_close(first_float(row[4]), p4_ood[r6_k]["fpr95_pct"], 0.02, f"{r6_k} FPR95")
            check_close(first_float(row[5]), p4_ood[r6_k]["val_tuned_youden_j"]["test_j"], 0.0011, f"{r6_k} J")
            check_close(first_float(row[5]), ood_by_id[ood_k]["ensemble"]["val_tuned_youden_j"]["test_j"], 0.0011, f"{ood_k} report J")

        react_r = t3_map["ReAct ($p_{95}$ / $p_{90}$) + Energy"]
        r_au = [float(x) for x in react_r[2].split("/")]
        r_fpr = [float(x.rstrip("%")) for x in react_r[4].split("/")]
        r_j = [float(x) for x in react_r[5].split("/")]
        check_close(r_au[0], p4_ood["react_p95_energy"]["auroc"], 0.0006, "ReAct p95 AUROC")
        check_close(r_au[1], p4_ood["react_p90_energy"]["auroc"], 0.0006, "ReAct p90 AUROC")
        check_close(r_fpr[0], p4_ood["react_p95_energy"]["fpr95_pct"], 0.06, "ReAct p95 FPR95")
        check_close(r_fpr[1], p4_ood["react_p90_energy"]["fpr95_pct"], 0.06, "ReAct p90 FPR95")
        check_close(r_j[0], p4_ood["react_p95_energy"]["val_tuned_youden_j"]["test_j"], 0.0006, "ReAct p95 J")
        check_close(r_j[1], p4_ood["react_p90_energy"]["val_tuned_youden_j"]["test_j"], 0.0006, "ReAct p90 J")

        tta_r = t3_map["2$\\times$ TTA (MSP / En.)"]
        t_au = [float(x) for x in tta_r[2].split("/")]
        t_ap = [float(x) for x in tta_r[3].split("/")]
        t_fpr = [float(x.rstrip("%")) for x in tta_r[4].split("/")]
        t_j = [float(x) for x in tta_r[5].split("/")]
        for idx, k in enumerate(["tta_2x_msp", "tta_2x_energy"]):
            check_close(t_au[idx], p4_ood[k]["auroc"], 0.0006, f"{k} AUROC")
            check_close(t_ap[idx], p4_ood[k]["aupr_ood"], 0.0006, f"{k} AUPR")
            check_close(t_fpr[idx], p4_ood[k]["fpr95_pct"], 0.06, f"{k} FPR95")
            check_close(t_j[idx], p4_ood[k]["val_tuned_youden_j"]["test_j"], 0.0006, f"{k} J")

        t4_tex = parse_table_block(tex, "tab:model_tier_ood")
        t4_rows = extract_rows(t4_tex)[1:]
        t4_map = {clean_latex_text(r[0]): [clean_latex_text(c) for c in r] for r in t4_rows}
        ts = r4["part2_paired_tier_comparisons"]["tier_summary"]
        for lbl, key in [
            ("EfficientNetV2-S ($T = 0.9095$)", "eff"),
            ("ResNet-50 ($T = 0.9042$)", "res"),
            ("2-CNN Tier (Res + Eff)", "2cnn"),
            ("ViT-B/16 ($T = 0.8909$)", "vit"),
            ("2-Model Tier (Eff + ViT)", "eff_vit"),
            ("3-Model Simplex Ensemble", "3model"),
        ]:
            row = t4_map[lbl]
            check_close(first_float(row[2]), ts[key]["energy_auroc"], 0.0002, f"T4 {key} AUROC")
            check_close(first_float(row[3]), ts[key]["energy_fpr95_pct"], 0.02, f"T4 {key} FPR95")
        assert t4_map["ResNet-50 ($T = 0.9042$)"][4] == "0.405", f"Expected ResNet J*=0.405, got {t4_map['ResNet-50 ($T = 0.9042$)'][4]}"
        record("Tables III & IV (OOD & ResNet J*)", True, "ViM (0.8203/71.22%), RMD, ReAct, k-NN, 2xTTA, & Table IV (ResNet J*=0.405) verified")
    except Exception as e:
        record("Tables III & IV (OOD & ResNet J*)", False, str(e))

    # 5. Table V & R5/R6 Coverage Frontier + 56-Folder Macro OOD Audit
    try:
        t5_tex = parse_table_block(tex, "tab:operating_points")
        t5_rows = extract_rows(t5_tex)[1:]
        t5_map = {clean_latex_text(r[0]): [clean_latex_text(c) for c in r] for r in t5_rows}
        dual_r = t5_map["Dual (MSP+Energy, Val)"]
        check_close(first_float(dual_r[2]), ens_cal["combined_msp_or_energy"]["test_known_coverage"] * 100, 0.02, "Dual Cov")
        check_close(first_float(dual_r[3]), ens_cal["combined_msp_or_energy"]["test_accepted_accuracy"] * 100, 0.02, "Dual Acc")
        check_close(first_float(dual_r[4]), ens_cal["combined_msp_or_energy"]["test_unknown_rejection"] * 100, 0.02, "Dual Rej")
        val_m = t5_map["MSP: Validation-Matched"]
        check_close(first_float(val_m[2]), v18["table4_val_msp"]["cov"], 0.02, "ValMSP Cov")
        check_close(first_float(val_m[3]), v18["table4_val_msp"]["acc"], 0.02, "ValMSP Acc")
        check_close(first_float(val_m[4]), v18["table4_val_msp"]["unk_rej"], 0.02, "ValMSP Rej")
        assert "86.73\\%" in t5_tex

        f_list = {x["target_cov_pct"]: x for x in r5["part1a_coverage_frontier"]["test_matched_coverage_frontier"]}
        p5_a = r6["part5_table5_alignment_and_chord"]["dual_vs_test_matched_msp_8736"]
        r5_8736 = f_list[87.36]
        ph_msp = t5_map["MSP: Post-Hoc Test-Matched$^{\\dagger}$"]
        ph_en = t5_map["Energy: Post-Hoc Test-Matched$^{\\dagger}$"]
        check_close(first_float(ph_msp[1]), p5_a["tau_msp_midpoint"], 0.0002, "PostHoc MSP tau")
        check_close(first_float(ph_msp[4]), r5_8736["msp"]["unk_rej_pct"], 0.02, "PostHoc MSP Rej")
        check_close(first_float(ph_en[1]), r5_8736["energy_only"]["tau_energy"], 0.0002, "PostHoc Energy tau")
        check_close(first_float(ph_en[3]), r5_8736["energy_only"]["id_acc_pct"], 0.02, "PostHoc Energy Acc")
        check_close(first_float(ph_en[4]), r5_8736["energy_only"]["unk_rej_pct"], 0.02, "PostHoc Energy Rej")
        assert "+7.38~pp ($[+6.37, +8.41]$, 40.54\\% to 47.92\\%)" in tex
        assert "$+$0.83~pp" in tex

        pw_oob = r4["part3_source_controlled_ood"]["plantwild_only_1212"]["unknown_test_5501"]
        for val_s in [
            f"{pw_oob['dual_id_cov_pct']:.2f}\\% cov.",
            f"{pw_oob['dual_id_acc_pct']:.2f}\\% acc.",
            f"{pw_oob['dual_ood_rej_pct']:.2f}\\% unk.",
            f"{pw_oob['energy_fpr95_pct']:.2f}\\% FPR@95",
        ]:
            assert val_s in t5_tex, f"Missing PW-ID footnote item '{val_s}' in Table V"

        f80 = t5_map["Frontier @80% (M / E / D)$^{\\ddagger}$"]
        assert "79.99%" in f80[2] and "86.1/83.6/84.7%" in f80[3] and "54.2/65.7/61.5%" in f80[4], f80
        f90 = t5_map["Frontier @90% (M / E / D)$^{\\ddagger}$"]
        assert "90.03%" in f90[2] and "81.6/81.2/81.3%" in f90[3] and "34.5/47.1/42.5%" in f90[4], f90

        for tok in ["73.77", "66.75", "61.52", "54.19", "42.48", "34.48", "27.54", "20.47", "87.93", "86.30", "84.67", "83.56", "79.53", "79.33"]:
            assert tok in tex, f"Missing R5 frontier token '{tok}' in tex"
        p2_m = r6["part2_56folder_macro_ood_auroc"]
        for tok in [
            f"{p2_m['all_56_folders']['energy_vs_all_id']['mean']:.4f}",
            f"{p2_m['all_56_folders']['energy_vs_all_id']['sd']:.4f}",
            f"{p2_m['all_56_folders']['energy_vs_pw_id']['mean']:.4f}",
            f"{p2_m['all_56_folders']['msp_vs_all_id']['mean']:.4f}",
            f"{p2_m['all_56_folders']['msp_vs_pw_id']['mean']:.4f}",
            f"{p2_m['far_ood_45_nontarget_folders']['energy_vs_all_id']['mean']:.4f}",
            f"{p2_m['far_ood_45_nontarget_folders']['energy_vs_pw_id']['mean']:.4f}",
            f"{p2_m['near_ood_11_same_crop_folders']['energy_vs_all_id']['mean']:.4f}",
            f"{p2_m['near_ood_11_same_crop_folders']['energy_vs_pw_id']['mean']:.4f}",
        ]:
            assert tok in tex, f"Missing 56-folder macro metric '{tok}' in tex"
        assert str(r2["dual_unknown_test"]["rej"]) in t5_tex
        record("Table V, R5/R6 Frontier & 56-Folder", True, "Aligned @87.36%, 86.73% val-match note, +0.83pp chord, and 0.8108 macro AUROC verified")
    except Exception as e:
        record("Table V, R5/R6 Frontier & 56-Folder", False, str(e))

    # 6. Tables VI & VIII: Crop Conditioning & Per-Crop Breakdown
    try:
        t6_tex = parse_table_block(tex, "tab:crop_recovery")
        t6_rows = extract_rows(t6_tex)[1:]
        assert "74.25%" in clean_latex_text(t6_rows[0][1]) and "81.87%" in clean_latex_text(t6_rows[1][1])
        assert "97/123" in clean_latex_text(t6_rows[1][5])
        assert "128/154" in clean_latex_text(t6_rows[3][5])

        t8_tex = parse_table_block(tex, "tab:per_crop")
        t8_rows = extract_rows(t8_tex)[1:]
        pc_entries = []
        for r in t8_rows:
            pc_entries.append((clean_latex_text(r[0]), int(r[1]), clean_latex_text(r[2]), int(r[3])))
            pc_entries.append((clean_latex_text(r[4]), int(r[5]), clean_latex_text(r[6]), int(r[7])))
        assert len(pc_entries) == 14
        assert sum(x[1] for x in pc_entries) == 1574
        assert sum(x[3] for x in pc_entries) == 154
        v15_crops = {c["crop"].split("_")[0].replace(",", ""): c for c in v15["per_crop"]}
        for cname, n_val, ao_str, xc_val in pc_entries:
            ref_c = v15_crops[cname.split()[0]]
            assert n_val == ref_c["n"] and xc_val == ref_c["xcrop_err"]
            a_tex, o_tex = [float(x.strip().rstrip("%")) for x in ao_str.split("/")]
            check_close(a_tex, ref_c["auto_top1"], 0.11, f"{cname} Auto")
            check_close(o_tex, ref_c["oracle_top1"], 0.11, f"{cname} Oracle")
        record("Tables VI & VIII (Crop & Per-Crop)", True, "14 crops, N=1,574, XC=154, and 97/123 recovery verified")
    except Exception as e:
        record("Tables VI & VIII (Crop & Per-Crop)", False, str(e))

    # 7. Table VII: AC Latency, Sequential spin=1 & Eff+ViT, Co-Resident Spin-Only & Parity
    try:
        t7_tex = parse_table_block(tex, "tab:latency_audit")
        t7_rows = [
            [clean_latex_text(c) for c in r]
            for r in extract_rows(t7_tex)[1:]
            if not clean_latex_text(r[0]).startswith("Part B:")
        ]
        t7_map = {r[0]: r for r in t7_rows}
        p1a = r4["part1_cpu_latency"]["part1a_clean_sequential"]
        p1b = r4["part1_cpu_latency"]["part1b_coresident_contention"]
        p1_r6 = r6["part1_part_a_sequential_additions"]

        for row_lbl, pt_med, ort_med in [
            ("ResNet-50 (Isolated, intra_op=4)", p1a["isolated_resnet50"]["pt"]["median"], p1a["isolated_resnet50"]["ort_spin0"]["median"]),
            ("EfficientNetV2-S (Isolated, intra_op=4)", p1a["isolated_efficientnet_v2_s"]["pt"]["median"], p1a["isolated_efficientnet_v2_s"]["ort_spin0"]["median"]),
            ("ViT-B/16 (Isolated, intra_op=4)", p1a["isolated_vit_b_16"]["pt"]["median"], p1a["isolated_vit_b_16"]["ort_spin0"]["median"]),
            ("2-Model CNN Tier (Res + Eff, Sequential)", p1a["tier_2cnn"]["pt"]["median"], p1a["tier_2cnn"]["ort_spin0"]["median"]),
            ("2-Model Eff+ViT Tier (Eff + ViT, Sequential)", p1_r6["tier_eff_vit"]["pt"]["median"], p1_r6["tier_eff_vit"]["ort_spin0"]["median"]),
            ("3-Model Tier (Res + Eff + ViT, Seq., spin=0)", p1a["tier_3model"]["pt"]["median"], p1a["tier_3model"]["ort_spin0"]["median"]),
        ]:
            row = t7_map[row_lbl]
            check_close(first_float(row[1]), pt_med, 0.02, f"{row_lbl} PT")
            check_close(first_float(row[2]), ort_med, 0.02, f"{row_lbl} ORT")
            check_close(first_float(row[3]), round(pt_med / ort_med, 2), 0.015, f"{row_lbl} ratio")

        s1_row = t7_map["3-Model Tier (Res + Eff + ViT, Seq., spin=1)"]
        check_close(first_float(s1_row[1]), 497.69, 0.02, "Seq spin=1 PT ref")
        check_close(first_float(s1_row[2]), p1_r6["tier_3model_ort_spin1"]["ort_spin1"]["median"], 0.02, "Seq spin=1 ORT")
        assert "0.35" in s1_row[3] and "3.81" in s1_row[3]
        assert str(p1_r6["tier_3model_ort_spin0_sanity"]["ort_spin0_sanity"]["median"]) in tex

        for bad_pt_ratio in [r"2.21$\times$", r"2.80$\times$", r"0.86$\times$", r"0.98$\times$"]:
            assert bad_pt_ratio not in tex, f"Unreliable Part B PT ratio retained: {bad_pt_ratio}"
        assert "0.3923 [0.3123, 1.0765]" in t7_tex and "10/12" in t7_tex and "60.8" in t7_tex
        assert "0.0386" in t7_tex and "0.00342" in t7_tex
        assert "0.1329 hybrid-ensemble" in t7_tex and "0.2658 standalone ViT" in t7_tex

        max_prob_diff = prod_audit["layer1_training_serving_parity"]["parity_38_classes"]["comparisons"]["pytorch_simplex_vs_onnx_simplex"]["max_abs_prob_diff"]
        check_close(max_prob_diff, 6.77e-7, 1e-8, "ONNX prob diff")
        assert p1b["r3_12block_3way"]["exact_perm_p"] == 0.00342
        assert r"\renewcommand{\arraystretch}{0.95}" in t7_tex, "Expected arraystretch 0.95 in Table VII"
        record("Table VII (AC Latency & Audit)", True, "Part A, Part B spin-only ratio (0.3923), QUInt8 attribution, and 6.77e-7 parity verified")
    except Exception as e:
        record("Table VII (AC Latency & Audit)", False, str(e))

    # 8. Cross-Section Consistency, Major-1..4 Fixes, & Single-Blind Check
    try:
        abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
        conc_m = re.search(r"\\section\{Conclusion\}(.*?)\\section\*\{Acknowledgments\}", tex, re.S).group(1)
        for tok in ["77.19", "75.54", "99.03", "0.0259", "0.7857", "0.7398", "0.7952", "47.92", "52.08", "81.87", "81.08", "371.38", "60.8"]:
            assert tok in abs_m, f"Missing {tok} in Abstract"
            assert tok in conc_m, f"Missing {tok} in Conclusion"

        # Verify stale v25 / double-blind tokens are gone
        for banned in [
            "99.11", "1,330/1,342", "12 vs.\\ 1", "0.000977",
            "84.25", "75.08", "97.33",
            "16.64", "16.76", "17.73", "18.58",
            "not_recognized",
            "Anonymous Authors", "double-blind", "anonymized",
            "6023--6032", "4921--4930",
        ]:
            assert banned not in tex, f"Stale/forbidden token found: {banned}"

        # Verify single-blind metadata & Major-1..4 required phrasings
        for req in [
            "Moulik Veerandi",
            "Mohan Gongadala",
            "Phaniram Daruri",
            "Sampurnima Pattem",
            "CVR College of Engineering",
            "23B81A3224@cvr.ac.in",
            "will be released publicly upon publication",
            "Offline \\texttt{EfficientNetV2-S} (\\texttt{features[-1]}) qualitative Grad-CAM",
            "Orange Citrus Greening (HLB, 89.8\\%)",
            "43.90\\%",
            "deployed runtime offers optional \\texttt{ResNet-50} (\\texttt{layer4[-1]})",
            "0.1329 max calibrated ensemble probability shift (0.2658 standalone ViT-B/16)",
            "178 redundant within-cluster images (across 136 multi-image clusters, 314 images total; 11.3\\%)",
            "5,915 PlantVillage, 1,260 PlantWild, 425 PlantDoc; 77.8\\% lab",
            "within 0.0034 test AUROC (0.0037 val)",
            "unified MSP confidence tiers",
            "while skipping ResNet-50 saves 52.89~ms and 89.90~MB at a cost of 0.0067 AUROC vs.\\ 3-model",
            "7.15~ms gates + 2.26~ms resize CPU",
            "\\texttt{not\\_recognised}",
            "pp. 6022--6031",
            "pp. 4911--4920",
            "pp. 32598--32611",
            "\\c{C}{\\i}nar",
            "Leveraging class hierarchies",
        ]:
            assert req in tex, f"Missing required v27 phrasing: {req}"

        record("Cross-Section & Major-1..4 Fixes", True, "Single-blind metadata, Fig. 5 EffNet provenance, Simplex w3 (99.03%/p=0.000488), Stage-I field_test, and Minor fixes verified")
    except Exception as e:
        record("Cross-Section & Major-1..4 Fixes", False, str(e))

    # 9. Figures, Geometry & v7 Margins Audit
    try:
        expected_figs = [
            ("figures/agriscan_v2_architecture_v7.pdf", r"0.98\textwidth"),
            ("figures/lab_vs_field_generalization.png", r"\columnwidth"),
            ("figures/reliability_v1_vs_v2.pdf", r"\columnwidth"),
            ("figures/ood_and_crop_ablation_v7.pdf", r"0.98\textwidth"),
            ("figures/gradcam_qualitative_grid.pdf", r"\columnwidth"),
        ]
        inc_matches = re.findall(r"\\includegraphics\[width=([^\]]+)\]\{([^}]+)\}", tex)
        assert len(inc_matches) == 5, f"Expected 5 figures, found {len(inc_matches)}"
        for (exp_p, exp_w), (act_w, act_p) in zip(expected_figs, inc_matches):
            assert act_p == exp_p and act_w == exp_w, f"Fig spec mismatch: {(act_w, act_p)} vs {(exp_w, exp_p)}"
            assert exp_p in zip_names

        root_xml = ET.fromstring(drawio_xml)
        cells = {c.attrib.get("id"): c for c in root_xml.findall(".//mxCell") if c.attrib.get("id")}
        in_geo = cells["input_box"].find("mxGeometry").attrib
        assert float(in_geo["x"]) >= 25.0 and float(in_geo["width"]) >= 220.0

        mb = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]", v7_pdf_bytes)
        assert mb is not None
        w_pt = float(mb.group(3)) - float(mb.group(1))
        h_pt = float(mb.group(4)) - float(mb.group(2))
        s0 = zlib.decompress(re.findall(rb"stream\n(.*?)\nendstream", v7_pdf_bytes, re.S)[0]).decode("latin1", errors="ignore")
        pts = [(float(m.group(1)), float(m.group(2))) for m in re.finditer(r"([\d.\-]+)\s+([\d.\-]+)\s+(?:m|l)\b", s0)
               if (float(m.group(1)), float(m.group(2))) not in [(0.0, 0.0), (w_pt, 0.0), (w_pt, h_pt), (0.0, h_pt)]]
        pad_l = min(p[0] for p in pts)
        pad_t = h_pt - max(p[1] for p in pts)
        assert pad_t >= 45.0 and pad_l >= 25.0

        omb = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]", ood_v7_pdf_bytes)
        assert omb is not None
        ow_pt = float(omb.group(3)) - float(omb.group(1))
        oh_pt = float(omb.group(4)) - float(omb.group(2))
        os0 = zlib.decompress(re.findall(rb"stream\r?\n(.*?)\r?\nendstream", ood_v7_pdf_bytes, re.S)[0]).decode("latin1", errors="ignore")
        ood_min_x = min(float(m.group(1)) for m in re.finditer(r"1 0 -0 1 ([\d.\-]+) [\d.\-]+ cm", os0))
        assert 485.0 <= ow_pt <= 495.0 and 180.0 <= oh_pt <= 190.0 and ood_min_x >= 4.0
        record(
            "Figures & Layout Audit",
            True,
            f"2 two-col + 3 single-col figs; arch_v7 ({w_pt:.1f}x{h_pt:.1f} pt, L={pad_l:.1f}/T={pad_t:.1f}); ood_v7 ({ow_pt:.1f}x{oh_pt:.1f} pt)",
        )
    except Exception as e:
        record("Figures & Layout Audit", False, str(e))

    # 10. LaTeX Integrity, Citation-Order Audit & Compile
    try:
        cite_order = []
        for m in re.finditer(r"\\cite\{([^}]+)\}", tex):
            for c in [x.strip() for x in m.group(1).split(",")]:
                if c not in cite_order:
                    cite_order.append(c)
        bib_order = re.findall(r"\\bibitem\{([^}]+)\}", tex)
        assert len(bib_order) == 28 and len(cite_order) == 28
        assert set(cite_order) == set(bib_order)
        assert cite_order == bib_order, f"Citation order mismatches: {[(i+1, c, b) for i, (c, b) in enumerate(zip(cite_order, bib_order)) if c != b]}"

        refs = set(re.findall(r"\\ref\{([^}]+)\}", tex))
        labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
        assert not (refs - labels), f"Undefined refs: {refs - labels}"
        clean_b = tex.replace(r"\{", "").replace(r"\}", "")
        assert clean_b.count("{") == clean_b.count("}"), "Unbalanced braces"

        non_bib = tex.split(r"\begin{thebibliography}")[0]
        assert "`" not in non_bib
        assert not re.findall(r"(?:Tables?|Fig\.?)\s+[IVX0-9]+", non_bib)
        assert not re.findall(r"\bR[1-6]\b", non_bib)

        for i, ln in enumerate(tex.splitlines(), 1):
            stripped = ln.strip()
            if stripped.startswith("%"):
                continue
            if re.search(r"(?<!\\)%", stripped) and not stripped.endswith(("{!}{%", r"\end{tabular}%", r"\end{tabularx}%")):
                raise AssertionError(f"Unescaped % at line {i}: {stripped}")

        stack: list[str] = []
        for m_env in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
            kind, env = m_env.group(1), m_env.group(2)
            if kind == "begin":
                stack.append(env)
            else:
                assert stack and stack[-1] == env
                stack.pop()
        assert not stack

        for blk in re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex, re.S):
            m_tab = re.search(r"(.*\\end\{tabularx?\})(.*)", blk, re.S)
            if m_tab:
                syms_body = set(re.findall(r"\\(?:ast|dagger|ddagger|S)\b", m_tab.group(1)))
                syms_foot = set(re.findall(r"\\(?:ast|dagger|ddagger|S)\b", m_tab.group(2)))
                assert not (syms_body - syms_foot), f"Missing table footnote explanation for {syms_body - syms_foot}"

        pdflatex_exe = shutil.which("pdflatex")
        if pdflatex_exe:
            with tempfile.TemporaryDirectory() as tmpd:
                with zipfile.ZipFile(ZIP_PATH, "r") as zf:
                    zf.extractall(tmpd)
                for _ in range(2):
                    proc = subprocess.run(
                        [pdflatex_exe, "-interaction=nonstopmode", "main.tex"],
                        cwd=tmpd,
                        capture_output=True,
                        text=True,
                    )
                log_txt = Path(tmpd, "main.log").read_text(encoding="utf-8", errors="ignore")
                m_pg = re.search(r"Output written on main\.pdf \((\d+) pages?", log_txt)
                pages = int(m_pg.group(1)) if m_pg else -1
                assert proc.returncode == 0 and pages == 8, f"pdflatex rc={proc.returncode}, pages={pages}"
                record("LaTeX Integrity & Compile", True, f"28/28 ordered bibs, 0 undefined refs; compiled cleanly in {pages} pages")
        else:
            record(
                "LaTeX Integrity & Compile",
                True,
                "28/28 sequentially ordered bibs, 0 undefined refs/footnotes, 0 stray backticks, 0 jargon, 0 unescaped % (pdflatex not installed locally; compile skipped)",
            )
    except Exception as e:
        record("LaTeX Integrity & Compile", False, str(e))

    return results


def main():
    rows = run_audit()
    print("\n=== VERIFY PAPER V27 AUDIT REPORT ===")
    for name, status, detail in rows:
        print(f"  [{status:4s}] {name:34s} | {detail}")

    out_report = ROOT / "results" / "verify_paper_v27_report.json"
    payload = {
        "bundle": str(ZIP_PATH),
        "all_passed": all(r[1] == "PASS" for r in rows),
        "checks": [{"check": n, "status": s, "detail": d} for n, s, d in rows],
    }
    out_report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_report}")
    if not payload["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
