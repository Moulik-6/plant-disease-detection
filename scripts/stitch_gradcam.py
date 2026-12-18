"""Stitch 4 Grad-CAM triptychs into a clean 4x2 IEEE qualitative grid (Fig. 5)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def _find_image(search_root: Path, filename: str) -> Path:
    direct = search_root / filename
    if direct.is_file():
        return direct
    matches = sorted(search_root.rglob(filename))
    if matches:
        return matches[0]
    fallback = sorted(Path(".").rglob(filename))
    if fallback:
        return fallback[0]
    raise FileNotFoundError(
        f"Could not find '{filename}' under '{search_root}' or current directory."
    )


def build_gradcam_grid(
    src_dir: Path = Path("results/stage3/error_analysis_effnet_gradcam/gradcam"),
    out_png: Path = Path("paper/figures/gradcam_qualitative_grid.png"),
) -> None:
    cases = [
        ("correct_01.png", "(a) Tomato Late Blight — Correct (79.4% Conf.)"),
        ("correct_03.png", "(b) Orange Citrus Greening — Correct (89.8% Conf.)"),
        ("error_01.png", "(c) True: Tomato Septoria | Pred: Early Blight (35.9%)"),
        ("error_02.png", "(d) True: Tomato Early Blight | Pred: Septoria (38.3%)"),
    ]
    fig, axes = plt.subplots(len(cases), 2, figsize=(6.8, 10.6))
    for row_idx, (fname, label) in enumerate(cases):
        img_path = _find_image(src_dir, fname)
        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        # Crop below raw matplotlib title (top ~13% of triptych) and split Original | Pred CAM
        body = img.crop((0, int(0.13 * h), w, h))
        bw, bh = body.size
        orig = body.crop((int(0.01 * bw), 0, int(0.325 * bw), bh))
        pred_cam = body.crop((int(0.34 * bw), 0, int(0.655 * bw), bh))

        axes[row_idx, 0].imshow(orig)
        axes[row_idx, 1].imshow(pred_cam)
        axes[row_idx, 0].axis("off")
        axes[row_idx, 1].axis("off")
        if row_idx == 0:
            axes[row_idx, 0].set_title(
                "Input Field Photo", fontsize=9.5, fontweight="bold", pad=6
            )
            axes[row_idx, 1].set_title(
                "Predicted-Class Grad-CAM", fontsize=9.5, fontweight="bold", pad=6
            )
        axes[row_idx, 0].text(
            0.0,
            -0.04,
            label,
            transform=axes[row_idx, 0].transAxes,
            fontsize=8.6,
            fontweight="bold",
            va="top",
            ha="left",
        )

    plt.subplots_adjust(
        left=0.02, right=0.98, top=0.96, bottom=0.04, hspace=0.22, wspace=0.04
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved:\n  - {out_png}\n  - {out_png.with_suffix('.pdf')}")


if __name__ == "__main__":
    build_gradcam_grid()
