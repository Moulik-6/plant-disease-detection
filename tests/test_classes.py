from pathlib import Path

import yaml


def test_unified_classes_structure():
    """Verify that unified_classes.yaml defines exactly 38 unique classes in a fixed order."""
    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = repo_root / "ml" / "configs" / "labels" / "unified_classes.yaml"
    assert cfg_path.exists(), f"Missing config file: {cfg_path}"

    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    assert "classes" in data, "unified_classes.yaml must have a 'classes' key"
    classes = data["classes"]
    assert len(classes) == 38, f"Expected exactly 38 classes, got {len(classes)}"
    assert len(set(classes)) == 38, "Class names in 'classes' must all be unique"

    if "class_to_idx" in data:
        c2i = data["class_to_idx"]
        assert len(c2i) == 38, f"Expected 38 class_to_idx mappings, got {len(c2i)}"
        for idx, name in enumerate(classes):
            assert c2i[name] == idx, f"Mapping mismatch: class '{name}' has index {c2i[name]}, expected {idx}"


def test_unified_classes_v3_structure():
    """Verify unified_classes_v3.yaml defines 102 unique classes preserving base 38 order."""
    repo_root = Path(__file__).resolve().parents[1]
    v2_path = repo_root / "ml" / "configs" / "labels" / "unified_classes.yaml"
    v3_path = repo_root / "ml" / "configs" / "labels" / "unified_classes_v3.yaml"
    assert v3_path.exists(), f"Missing config file: {v3_path}"

    v2_data = yaml.safe_load(v2_path.read_text(encoding="utf-8"))
    v3_data = yaml.safe_load(v3_path.read_text(encoding="utf-8"))

    classes = v3_data["classes"]
    assert len(classes) == 102
    assert len(set(classes)) == 102
    assert classes[:38] == v2_data["classes"]

    c2i = v3_data["class_to_idx"]
    assert len(c2i) == 102
    for idx, name in enumerate(classes):
        assert c2i[name] == idx
