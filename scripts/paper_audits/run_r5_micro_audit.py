# ruff: noqa: E402
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score


def assert_no_nans(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nans(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nans(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"NaN/Inf detected at {path}: {obj}")


def eval_gate(msp_id: np.ndarray, eng_id: np.ndarray, corr_id: np.ndarray,
              msp_ood: np.ndarray, eng_ood: np.ndarray,
              tau_m: float, tau_e: float, mode: str):
    if mode == "msp":
        acc_id = msp_id >= tau_m
        rej_ood = msp_ood < tau_m
    elif mode == "energy":
        acc_id = eng_id >= tau_e
        rej_ood = eng_ood < tau_e
    elif mode == "dual":
        acc_id = (msp_id >= tau_m) & (eng_id >= tau_e)
        rej_ood = (msp_ood < tau_m) | (eng_ood < tau_e)
    else:
        raise ValueError(mode)
    n_acc = int(acc_id.sum())
    cov = float(acc_id.mean() * 100.0)
    id_acc = float(corr_id[acc_id].mean() * 100.0) if n_acc > 0 else 0.0
    ood_rej = float(rej_ood.mean() * 100.0)
    return {
        "n_accepted": n_acc,
        "id_cov_pct": round(cov, 2),
        "id_acc_pct": round(id_acc, 2),
        "unk_rej_pct": round(ood_rej, 2),
    }


def main():
    run_dirs = {
        "res": ROOT / "runs" / "b_v2_resnet50" / "20261201_135846" / "eval",
        "eff": ROOT / "runs" / "b_v2_efficientnet_v2_s" / "20261201_131239" / "eval",
        "vit": ROOT / "runs" / "b_v2_vit_b_16" / "20261201_142739" / "eval",
    }
    logits = {
        k: {s: np.load(d / f"logits_{s}.npy").astype(np.float64) for s in ("field_val", "field_test", "other_pool")}
        for k, d in run_dirs.items()
    }
    probs = {
        k: {s: np.load(d / f"probs_{s}.npy").astype(np.float64) for s in ("field_val", "field_test", "other_pool")}
        for k, d in run_dirs.items()
    }

    df_ft = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_field_test.csv")
    df_op = pd.read_csv(ROOT / "results" / "stage3" / "b_v2_ensemble" / "eval" / "predictions_other_pool.csv")

    y_ft = df_ft["true_idx"].to_numpy(dtype=np.int64)
    g_op = df_op["group_id"].astype(str).to_numpy()
    ug_op = np.array(sorted(set(g_op)))
    perm_op = np.random.default_rng(42).permutation(len(ug_op))
    uval_groups = set(ug_op[perm_op[: len(ug_op) // 2]])
    mask_uval = np.isin(g_op, list(uval_groups))
    mask_utest = ~mask_uval
    assert int(mask_uval.sum()) == 5469 and int(mask_utest.sum()) == 5501

    w3 = np.array([0.23103831256354718, 0.3035288108202008, 0.46543287661625204], dtype=np.float64)
    w3 /= w3.sum()
    T3 = 0.8220114681818518

    def get_scores(split_name: str):
        p_mix = w3[0] * probs["res"][split_name] + w3[1] * probs["eff"][split_name] + w3[2] * probs["vit"][split_name]
        p_cal = softmax(np.log(np.clip(p_mix, 1e-12, 1.0)) / T3, axis=1)
        msp = p_cal.max(axis=1)
        pred = np.argmax(p_cal, axis=1)
        z_raw = w3[0] * logits["res"][split_name] + w3[1] * logits["eff"][split_name] + w3[2] * logits["vit"][split_name]
        eng = T3 * logsumexp(z_raw / T3, axis=1)
        return msp, eng, pred

    msp_fv, eng_fv, pred_fv = get_scores("field_val")
    msp_ft, eng_ft, pred_ft = get_scores("field_test")
    msp_op, eng_op, _ = get_scores("other_pool")
    corr_ft = (pred_ft == y_ft).astype(np.float64)

    msp_ut = msp_op[mask_utest]
    eng_ut = eng_op[mask_utest]

    # Sanity-verify locked Dual operating point
    tau_msp_90 = 0.43254680336411044
    tau_eng_90 = 4.025562238026182
    dual_locked = eval_gate(msp_ft, eng_ft, corr_ft, msp_ut, eng_ut, tau_msp_90, tau_eng_90, "dual")
    assert dual_locked["id_cov_pct"] == 87.36 and dual_locked["id_acc_pct"] == 82.55 and dual_locked["unk_rej_pct"] == 47.92, dual_locked

    # ------------------------------------------------------------------
    # PART 1A: Frontier at matched coverages {70%, 80%, 87.36%, 90%, 95%}
    # ------------------------------------------------------------------
    print("\n=== [1A] COVERAGE vs UNKNOWN-REJECTION + ACCEPTED-ID ACCURACY FRONTIER ===")
    targets = [0.70, 0.80, 0.8735705209656925, 0.90, 0.95]

    # Build fine validation-derived Dual quantile curve (symmetric Keep-q% on field_val)
    qs = np.linspace(0.70, 0.999, 3000)
    dual_curve = []
    for q in qs:
        tm = float(np.quantile(msp_fv, 1.0 - q))
        te = float(np.quantile(eng_fv, 1.0 - q))
        val_cov = float(((msp_fv >= tm) & (eng_fv >= te)).mean())
        test_cov = float(((msp_ft >= tm) & (eng_ft >= te)).mean())
        dual_curve.append((float(q), val_cov, test_cov, tm, te))

    frontier_test_matched = []
    frontier_val_locked = []

    for c in targets:
        # 1) Exact test-matched coverage on field_test (N=1574)
        k_ft = int(round(c * len(msp_ft)))
        # Sort descending: kth largest gives exact k_ft accepted
        msp_sorted = np.sort(msp_ft)[::-1]
        eng_sorted = np.sort(eng_ft)[::-1]
        tm_match = 0.5 * float(msp_sorted[k_ft - 1] + msp_sorted[k_ft]) if k_ft < len(msp_ft) else float(msp_sorted[-1] - 1e-9)
        te_match = 0.5 * float(eng_sorted[k_ft - 1] + eng_sorted[k_ft]) if k_ft < len(eng_ft) else float(eng_sorted[-1] - 1e-9)

        # For Dual test-matched, pick q along validation curve minimizing |n_acc - k_ft|
        # Use exact locked (0.432547, 4.025562) when c matches 1375/1574
        if k_ft == 1375:
            tm_d_m, te_d_m, q_m = tau_msp_90, tau_eng_90, 0.900474
        else:
            best = min(dual_curve, key=lambda x: abs(x[2] * len(msp_ft) - k_ft))
            q_m, _, _, tm_d_m, te_d_m = best

        r_m = eval_gate(msp_ft, eng_ft, corr_ft, msp_ut, eng_ut, tm_match, -1e9, "msp")
        r_e = eval_gate(msp_ft, eng_ft, corr_ft, msp_ut, eng_ut, -1e9, te_match, "energy")
        r_d = eval_gate(msp_ft, eng_ft, corr_ft, msp_ut, eng_ut, tm_d_m, te_d_m, "dual")
        frontier_test_matched.append({
            "target_cov_pct": round(c * 100.0, 2),
            "msp": {"tau_msp": round(tm_match, 4), **r_m},
            "energy_only": {"tau_energy": round(te_match, 4), **r_e},
            "dual_val_quantile_curve": {
                "val_q_keep": round(q_m, 4),
                "tau_msp": round(tm_d_m, 4),
                "tau_energy": round(te_d_m, 4),
                **r_d,
            },
        })

        # 2) Strictly validation-locked (calibrated quantile on field_val, N=1477)
        tm_val = float(np.quantile(msp_fv, 1.0 - c))
        te_val = float(np.quantile(eng_fv, 1.0 - c))
        best_val = min(dual_curve, key=lambda x: abs(x[1] - c))
        q_v, vc_v, _, tm_d_v, te_d_v = best_val
        rv_m = eval_gate(msp_ft, eng_ft, corr_ft, msp_ut, eng_ut, tm_val, -1e9, "msp")
        rv_e = eval_gate(msp_ft, eng_ft, corr_ft, msp_ut, eng_ut, -1e9, te_val, "energy")
        rv_d = eval_gate(msp_ft, eng_ft, corr_ft, msp_ut, eng_ut, tm_d_v, te_d_v, "dual")
        frontier_val_locked.append({
            "target_val_cov_pct": round(c * 100.0, 2),
            "msp": {"tau_msp": round(tm_val, 4), **rv_m},
            "energy_only": {"tau_energy": round(te_val, 4), **rv_e},
            "dual": {"val_q_keep": round(q_v, 4), "val_cov_pct": round(vc_v * 100.0, 2), "tau_msp": round(tm_d_v, 4), "tau_energy": round(te_d_v, 4), **rv_d},
        })

        print(
            f"  [Test-Matched {c*100:5.2f}%] "
            f"MSP(cov={r_m['id_cov_pct']:.2f}%, acc={r_m['id_acc_pct']:.2f}%, rej={r_m['unk_rej_pct']:.2f}%) | "
            f"Energy(cov={r_e['id_cov_pct']:.2f}%, acc={r_e['id_acc_pct']:.2f}%, rej={r_e['unk_rej_pct']:.2f}%) | "
            f"Dual(cov={r_d['id_cov_pct']:.2f}%, acc={r_d['id_acc_pct']:.2f}%, rej={r_d['unk_rej_pct']:.2f}%)"
        )

    # ------------------------------------------------------------------
    # PART 1B: Per-folder unknown_test breakdown (N=5,501 across 56 folders)
    # ------------------------------------------------------------------
    print("\n=== [1B] PER-FOLDER unknown_test ENERGY AUROC & DUAL REJECTION ===")
    manifest = pd.read_csv(ROOT / "data" / "manifest_v2.csv", low_memory=False)
    p2orig = dict(zip(manifest[manifest["split"] == "other_pool"]["path"], manifest[manifest["split"] == "other_pool"]["orig_label"]))
    op_folders = np.array([str(p2orig.get(p, p.split("/")[1])) for p in df_op["path"]])

    id_prefixes = (
        "apple ", "blueberry ", "cherry ", "corn ", "grape", "orange ", "citrus ",
        "peach ", "bell pepper ", "potato ", "raspberry ", "soybean ", "squash ", "strawberry ", "tomato ",
    )

    is_pw_ft = (df_ft["source"].astype(str) == "plantwild").to_numpy()
    folders_ut = op_folders[mask_utest]
    uniq_folders = sorted(set(folders_ut))
    assert len(uniq_folders) == 56, f"Expected 56 unknown_test folders, got {len(uniq_folders)}"

    folder_stats = []
    for fld in uniq_folders:
        m_f = folders_ut == fld
        n_f = int(m_f.sum())
        e_f = eng_ut[m_f]
        m_f_score = msp_ut[m_f]

        # AUROC vs all field_test (N=1574) and vs PlantWild-only field_test (N=1212)
        y_all = np.concatenate([np.ones(len(eng_ft), dtype=np.int64), np.zeros(n_f, dtype=np.int64)])
        s_all = np.concatenate([eng_ft, e_f])
        au_all = float(roc_auc_score(y_all, s_all))

        y_pw = np.concatenate([np.ones(int(is_pw_ft.sum()), dtype=np.int64), np.zeros(n_f, dtype=np.int64)])
        s_pw = np.concatenate([eng_ft[is_pw_ft], e_f])
        au_pw = float(roc_auc_score(y_pw, s_pw))

        dual_rej = float(((m_f_score < tau_msp_90) | (e_f < tau_eng_90)).mean() * 100.0)
        msp_rej = float((m_f_score < 0.4747).mean() * 100.0)
        conf_pass = float(((m_f_score >= 0.785789) & (e_f >= tau_eng_90)).mean() * 100.0)
        same_crop = bool(fld.startswith(id_prefixes))

        folder_stats.append({
            "folder": fld,
            "n": n_f,
            "same_crop_host": same_crop,
            "energy_auroc_vs_all_id": round(au_all, 4),
            "energy_auroc_vs_pw_id": round(au_pw, 4),
            "dual_rej_pct": round(dual_rej, 2),
            "msp_val_rej_pct": round(msp_rej, 2),
            "dual_confident_pass_pct": round(conf_pass, 2),
        })

    by_auroc_asc = sorted(folder_stats, key=lambda x: (x["energy_auroc_vs_all_id"], x["dual_rej_pct"]))
    by_rej_asc = sorted(folder_stats, key=lambda x: (x["dual_rej_pct"], x["energy_auroc_vs_all_id"]))
    unseen_same_crop = [x for x in by_auroc_asc if x["same_crop_host"]]

    assert len(unseen_same_crop) == 11, f"Expected 11 unseen same-crop folders, got {len(unseen_same_crop)}"
    assert sum(x["n"] for x in unseen_same_crop) == 1415

    print("  3 Hardest folders (by Energy AUROC):")
    for x in by_auroc_asc[:3]:
        print("   ", x)
    print("  3 Easiest folders (by Energy AUROC):")
    for x in reversed(by_auroc_asc[-3:]):
        print("   ", x)
    print("  3 Hardest (by Dual Rej):")
    for x in by_rej_asc[:3]:
        print("   ", x)
    print("  11 Unseen same-crop folders (N=1,415 total):")
    for x in unseen_same_crop:
        print("   ", x)

    out = {
        "protocol": "Stage-III Regime B v2 3-model calibrated ensemble (w=[0.2310, 0.3035, 0.4654], T=0.8220) on field_val (1,477), field_test (1,574), and held-out unknown_test (5,501)",
        "part1a_coverage_frontier": {
            "locked_dual_point": dual_locked,
            "test_matched_coverage_frontier": frontier_test_matched,
            "val_locked_quantile_frontier": frontier_val_locked,
        },
        "part1b_per_folder_unknown_test": {
            "n_folders_total": len(folder_stats),
            "n_unseen_same_crop_folders": len(unseen_same_crop),
            "n_unseen_same_crop_images": int(sum(x["n"] for x in unseen_same_crop)),
            "hardest_3_by_energy_auroc": by_auroc_asc[:3],
            "easiest_3_by_energy_auroc": list(reversed(by_auroc_asc[-3:])),
            "hardest_3_by_dual_rej": by_rej_asc[:3],
            "easiest_3_by_dual_rej": list(reversed(by_rej_asc[-3:])),
            "unseen_same_crop_11_folders": unseen_same_crop,
            "all_56_folders_sorted_auroc": by_auroc_asc,
        },
    }
    assert_no_nans(out)
    out_path = ROOT / "results" / "revision_r5_micro.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
