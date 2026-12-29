"""Small reproducible test of the complete API against existing field test labels."""

import csv
import gc
import json
import os
import tempfile
import time
from pathlib import Path
from statistics import median

from fastapi.testclient import TestClient


def main():
    with open("data/manifest_v3.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(APP_DB=str(Path(tmp) / "test.db"), APP_FEEDBACK_DIR=tmp)
        from app.main import create_app

        with TestClient(create_app()) as client:
            for source in ("cotton", "mango", "rice", "sugarcane", "wheat"):
                selected = set()
                for r in rows:
                    if (
                        r["split"] != "field_test"
                        or r["source"] != source
                        or r["unified_label"] in selected
                    ):
                        continue
                    path = Path(r["path"])
                    if not path.is_file():
                        continue
                    selected.add(r["unified_label"])
                    start = time.perf_counter()
                    res = client.post(
                        "/predict", files={"image": (path.name, path.read_bytes(), "image/jpeg")}
                    )
                    elapsed = round(time.perf_counter() - start, 3)
                    res.raise_for_status()
                    d = res.json()
                    accepted = d["status"] in ("confident", "uncertain")
                    votes = d["model_votes"]
                    if accepted:
                        assert len(votes) == 3
                    cases.append(
                        dict(
                            group=r["group_id"],
                            expected=r["unified_label"],
                            prediction=d["predicted_class"],
                            status=d["status"],
                            correct=accepted and d["predicted_class"] == r["unified_label"],
                            votes=sum(v["agrees"] for v in votes) if votes else None,
                            mask=bool((d.get("severity") or {}).get("experimental")),
                            seconds=elapsed,
                        )
                    )
                    if len(selected) == 4:
                        break
        gc.collect()
    report = dict(
        n=len(cases),
        correct=sum(x["correct"] for x in cases),
        median_seconds=median(x["seconds"] for x in cases),
        cases=cases,
    )
    print(report["n"], report["correct"], report["median_seconds"])
    Path("results/field_smoke.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
