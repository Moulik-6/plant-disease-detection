"""
Unit tests for the 102-class IPM knowledge base (app/knowledge/ipm_cards*.yaml)
and advisory engine (app/advisory.py).
"""

import json
from pathlib import Path

import yaml

from app.advisory import DEFAULT_IPM_CARDS_PATH, get_advisory

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIFIED_YAML = REPO_ROOT / "ml" / "configs" / "labels" / "unified_classes.yaml"
UNIFIED_V3_YAML = REPO_ROOT / "ml" / "configs" / "labels" / "unified_classes_v3.yaml"
CLASS_MAP_V3_JSON = REPO_ROOT / "runs" / "onnx_3fam_v3" / "class_map.json"


def test_ipm_cards_cover_all_102_canonical_classes():
    """Every class in unified_classes_v3.yaml (and class_map.json) has a complete, grounded card."""
    unified_v2 = yaml.safe_load(UNIFIED_YAML.read_text(encoding="utf-8"))
    unified = yaml.safe_load(UNIFIED_V3_YAML.read_text(encoding="utf-8"))
    kb = yaml.safe_load(DEFAULT_IPM_CARDS_PATH.read_text(encoding="utf-8"))

    canonical_classes = unified["classes"]
    assert len(canonical_classes) == 102
    assert canonical_classes[:38] == unified_v2["classes"]

    if CLASS_MAP_V3_JSON.is_file():
        cm = json.loads(CLASS_MAP_V3_JSON.read_text(encoding="utf-8"))
        assert set(cm["class_to_idx"].keys()) == set(canonical_classes)

    cards = kb["cards"]
    assert set(cards.keys()) == set(canonical_classes)
    assert len(cards) == 102
    assert "label" in kb["safety_note"].lower()
    assert "pre-harvest" in kb["safety_note"].lower()

    disease_count = 0
    healthy_count = 0
    for cls_name in canonical_classes:
        card = cards[cls_name]
        assert isinstance(card["symptoms_to_verify"], list) and len(card["symptoms_to_verify"]) >= 2
        assert isinstance(card["cultural_controls"], list) and len(card["cultural_controls"]) >= 1
        assert isinstance(card["organic_biological"], list) and len(card["organic_biological"]) >= 1
        assert isinstance(card["chemical_active_ingredients"], list)
        assert isinstance(card["prevention"], list) and len(card["prevention"]) >= 1

        if cls_name.endswith("___healthy"):
            healthy_count += 1
            assert card["healthy"] is True
            assert card["chemical_active_ingredients"] == []
        else:
            disease_count += 1
            assert card["healthy"] is False
            # Never include fabricated dosage strings like "2 g/L" or "1.5 ml/L"
            for ai in card["chemical_active_ingredients"]:
                assert "/l" not in ai.lower()
                assert "ml" not in ai.lower()
                assert "gram" not in ai.lower()

    assert disease_count == 76
    assert healthy_count == 26


def test_advisory_gates_chemicals_by_confidence_and_severity():
    """Chemical active ingredients appear only when status=='confident' and severity is moderate/severe."""
    mild = get_advisory(
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        severity_tier="mild",
    )
    assert mild is not None
    assert mild.advisory_mode == "cultural_first"
    assert mild.chemical_active_ingredients == []
    assert len(mild.cultural_controls) >= 1
    assert len(mild.organic_biological) >= 1

    moderate = get_advisory(
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        severity_tier="moderate",
    )
    assert moderate is not None
    assert moderate.advisory_mode == "ipm_full"
    assert "mancozeb" in moderate.chemical_active_ingredients
    assert "pre-harvest" in moderate.safety_note.lower()

    severe = get_advisory(
        predicted_class="Potato___Late_blight",
        healthy=False,
        status="confident",
        severity_tier="severe",
    )
    assert severe is not None
    assert severe.advisory_mode == "ipm_full"
    assert len(severe.chemical_active_ingredients) >= 1


def test_advisory_safe_triage_for_uncertain_and_not_recognised():
    """Uncertain or out-of-distribution scans never surface chemical spray ingredients."""
    uncertain = get_advisory(
        predicted_class="Tomato___Late_blight",
        healthy=False,
        status="uncertain",
        severity_tier="severe",
    )
    assert uncertain is not None
    assert uncertain.advisory_mode == "uncertain_triage"
    assert uncertain.chemical_active_ingredients == []
    assert len(uncertain.triage_steps) >= 3
    assert any("kvk" in s.lower() or "agronomist" in s.lower() for s in uncertain.triage_steps)
    assert len(uncertain.symptoms_to_verify) >= 2

    ood = get_advisory(
        predicted_class="Tomato___Late_blight",
        healthy=False,
        status="not_recognised",
        severity_tier="unknown",
    )
    assert ood is not None
    assert ood.advisory_mode == "uncertain_triage"
    assert ood.chemical_active_ingredients == []
    assert ood.symptoms_to_verify == []
    assert len(ood.triage_steps) >= 3


def test_advisory_healthy_and_rejected_statuses():
    """Healthy predictions give maintenance tips; rejected frames return None."""
    healthy_adv = get_advisory(
        predicted_class="Apple___healthy",
        healthy=True,
        status="confident",
        severity_tier="healthy",
    )
    assert healthy_adv is not None
    assert healthy_adv.advisory_mode == "healthy_maintenance"
    assert healthy_adv.chemical_active_ingredients == []
    assert len(healthy_adv.prevention) >= 1

    assert get_advisory("Not_a_plant", False, "not_a_plant", "unknown") is None
    assert get_advisory("Poor_quality", False, "poor_quality", "unknown") is None


def test_localized_te_and_hi_ipm_sidecars_cover_all_102_classes_and_safety_rules():
    """Telugu and Hindi IPM sidecars cover all 102 classes with active-ingredient-only rules."""
    unified = yaml.safe_load(UNIFIED_V3_YAML.read_text(encoding="utf-8"))
    canonical_classes = unified["classes"]
    assert len(canonical_classes) == 102

    for code in ("te", "hi"):
        sidecar = DEFAULT_IPM_CARDS_PATH.with_name(f"ipm_cards.{code}.yaml")
        assert sidecar.is_file(), f"Missing localized IPM sidecar: {sidecar}"
        kb = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
        assert isinstance(kb.get("safety_note"), str) and kb["safety_note"].strip()
        assert isinstance(kb.get("uncertain_triage"), dict)
        assert len(kb["uncertain_triage"]["triage_steps"]) >= 3

        cards = kb["cards"]
        assert set(cards.keys()) == set(canonical_classes)
        assert len(cards) == 102
        for cls_name in canonical_classes:
            card = cards[cls_name]
            assert isinstance(card["symptoms_to_verify"], list) and len(card["symptoms_to_verify"]) >= 2
            assert isinstance(card["cultural_controls"], list) and len(card["cultural_controls"]) >= 1
            assert isinstance(card["organic_biological"], list) and len(card["organic_biological"]) >= 1
            assert isinstance(card["prevention"], list) and len(card["prevention"]) >= 1
            if cls_name.endswith("___healthy"):
                assert card["healthy"] is True
                assert card["chemical_active_ingredients"] == []
            else:
                assert card["healthy"] is False
                for ai in card["chemical_active_ingredients"]:
                    assert "/l" not in ai.lower()
                    assert "ml" not in ai.lower()
                    assert "gram" not in ai.lower()


def test_advisory_lang_te_hi_gating_and_english_fallback(tmp_path):
    """get_advisory returns localized te/hi guidance, preserves gating, and falls back to English."""
    te_full = get_advisory(
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        severity_tier="moderate",
        lang="te",
    )
    assert te_full is not None
    assert te_full.advisory_mode == "ipm_full"
    assert "mancozeb" in te_full.chemical_active_ingredients
    assert any("\u0c00" <= ch <= "\u0c7f" for ch in te_full.summary)
    assert any("\u0c00" <= ch <= "\u0c7f" for ch in te_full.cultural_controls[0])

    hi_mild = get_advisory(
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        severity_tier="mild",
        lang="hi-IN",
    )
    assert hi_mild is not None
    assert hi_mild.advisory_mode == "cultural_first"
    assert hi_mild.chemical_active_ingredients == []
    assert any("\u0900" <= ch <= "\u097f" for ch in hi_mild.summary)
    assert any("\u0900" <= ch <= "\u097f" for ch in hi_mild.prevention[0])

    # Unknown language cleanly falls back to English
    fr_fallback = get_advisory(
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        severity_tier="moderate",
        lang="fr",
    )
    en_ref = get_advisory(
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        severity_tier="moderate",
        lang="en",
    )
    assert fr_fallback == en_ref

    # Partial localized sidecar falls back per missing key/card to base English KB
    base_yaml = tmp_path / "ipm_cards.yaml"
    base_yaml.write_text(DEFAULT_IPM_CARDS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    partial_te = tmp_path / "ipm_cards.te.yaml"
    partial_te.write_text(
        yaml.safe_dump({
            "cards": {
                "Tomato___Early_blight": {
                    "healthy": False,
                    "symptoms_to_verify": ["తెలుగు లక్షణం మాత్రమే"],
                }
            }
        }, allow_unicode=True),
        encoding="utf-8",
    )
    partial_res = get_advisory(
        predicted_class="Tomato___Early_blight",
        healthy=False,
        status="confident",
        severity_tier="moderate",
        cards_path=base_yaml,
        lang="te",
    )
    assert partial_res is not None
    assert partial_res.symptoms_to_verify == ["తెలుగు లక్షణం మాత్రమే"]
    assert partial_res.cultural_controls == en_ref.cultural_controls
    assert partial_res.chemical_active_ingredients == en_ref.chemical_active_ingredients
