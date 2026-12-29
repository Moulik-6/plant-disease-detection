"""Train a compact pixel classifier with simulated spots on healthy leaf photographs."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.tree import DecisionTreeClassifier

from app.segmentation import segment
from app.severity import color_masks


def samples(split, n, seed):
    rng = np.random.default_rng(seed)
    root = Path("data/plantvillage_dataset/color")
    with open("data/manifest_v3.csv", encoding="utf8") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["split"] == split and r["unified_label"].lower().endswith("healthy")
        ]
    rng.shuffle(rows)
    y, x = np.indices((160, 160))
    count = 0
    groups = set()
    for row in rows:
        path = root / row["path"]
        if not path.exists() or row["group_id"] in groups:
            continue
        with Image.open(path) as im:
            pixels = np.array(im.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR))
        leaf, _ = color_masks(pixels.astype(np.float32) / 255)
        if leaf.sum() < 2000:
            continue
        groups.add(row["group_id"])
        truth = np.zeros_like(leaf)
        for _ in range(int(rng.integers(2, 10))):
            cy, cx = rng.choice(np.argwhere(leaf))
            spot = leaf & ((x - cx) ** 2 + (y - cy) ** 2 < rng.integers(3, 17) ** 2)
            color = rng.choice([[130, 75, 38], [215, 173, 51], [62, 40, 29], [180, 107, 63]])
            alpha = rng.uniform(0.55, 0.95)
            pixels[spot] = (pixels[spot] * (1 - alpha) + color * alpha).astype(np.uint8)
            truth |= spot
        yield pixels, leaf, truth, row["group_id"]
        count += 1
        if count == n:
            return
    raise ValueError("Insufficient healthy examples")


def main():
    train = list(samples("pv_train", 100, 27))
    test = list(samples("pv_test", 40, 28))
    assert not {r[3] for r in train} & {r[3] for r in test}
    clf = DecisionTreeClassifier(max_depth=6, min_samples_leaf=80, random_state=27)
    clf.fit(
        np.concatenate([a[b][::5] for a, b, _, _ in train]),
        np.concatenate([c[b][::5] for _, b, c, _ in train]),
    )
    t = clf.tree_
    model = dict(
        depth=int(t.max_depth),
        channel=t.feature.clip(0).tolist(),
        threshold=t.threshold.tolist(),
        left=np.where(t.children_left < 0, np.arange(t.node_count), t.children_left).tolist(),
        right=np.where(t.children_right < 0, np.arange(t.node_count), t.children_right).tolist(),
        positive=(t.value[:, 0, 1] > t.value[:, 0, 0]).tolist(),
    )
    scores = {"tree": [], "color": []}
    for pixels, leaf, truth, _ in test:
        estimated, baseline = color_masks(pixels.astype(np.float32) / 255)
        predicted = segment(pixels, estimated, model)
        assert np.array_equal(predicted[estimated], clf.predict(pixels[estimated]))
        for key, mask in [("tree", predicted), ("color", baseline)]:
            dice = 2 * (mask & truth).sum() / (mask.sum() + truth.sum())
            error = abs(mask.sum() / max(1, estimated.sum()) - truth.sum() / leaf.sum()) * 100
            scores[key].append([dice, error])
    result = {
        k: dict(zip(["mean_dice", "area_mae_pp"], np.mean(v, axis=0).round(5).tolist()))
        for k, v in scores.items()
    }
    result.update(
        train=len(train),
        test=len(test),
        labels="Simulated spots on proxy leaf regions, no expert labels",
    )
    Path("app/pixel_tree.json").write_text(json.dumps(model))
    Path("results/segmentation_pilot.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
